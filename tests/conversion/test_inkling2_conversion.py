from types import SimpleNamespace

import pytest
import torch

from exllamav3.conversion.inkling2 import Inkling2Calibration
from exllamav3.loader.safetensors_alt import save_file
from exllamav3.modules.arch_specific.inkling2 import Inkling2ExpertLinear, dequantize_experts
from exllamav3.modules.quant.fp16 import LinearFP16Packed
from testlib.checkpoint import module_config


@pytest.mark.nogpu
@pytest.mark.parametrize("transform", ["nvfp4_nearest", "mxfp8_nearest"])
@pytest.mark.parametrize("interleaved", [False, True])
def test_inkling2_packed_expert_matches_reference(tmp_path, transform, interleaved):
    key = "experts.weight"
    experts, rows, cols = 3, 128, 128
    rng = torch.Generator().manual_seed(0)
    if transform == "nvfp4_nearest":
        tensors = {
            key: torch.randint(0, 256, (experts, rows, cols // 2), dtype = torch.uint8, generator = rng),
            key + "_scale": torch.rand((experts, rows, cols // 16), generator = rng).to(torch.float8_e4m3fn),
            key + "_amax": torch.tensor([3.102, 5.734, 6.935]),
            key + "_outer_scale_denominator": torch.tensor([13.237]),
        }
    else:
        tensors = {
            key: torch.rand((experts, rows, cols), generator = rng).to(torch.float8_e4m3fn),
            key + "_scale": torch.randint(118, 130, (experts, rows, cols // 32), dtype = torch.uint8, generator = rng),
        }
    config = module_config(tensors, tmp_path, packed_fp16_source = True)
    config.source_formats = {key: transform}
    reference = dequantize_experts(config, key, torch.bfloat16, torch.half, interleaved)
    for expert in (0, 2):
        linear = Inkling2ExpertLinear(config, f"experts.{expert}", cols, rows, fkey = key,
                                      fidx = expert, finterleaved = interleaved)
        linear.load(torch.device("cpu"))
        assert isinstance(linear.inner, LinearFP16Packed)
        assert linear.inner.storage_bytes() < reference[expert].numel() * 2
        assert torch.equal(linear.inner.dequant_weight("cpu").T, reference[expert])
        assert torch.isfinite(linear.inner.get_weight_tensor()).all()
        linear.unload()
    config.stc.close()


@pytest.mark.nogpu
def test_inkling2_calibration_replays_shared_layers(tmp_path):
    class FakeLayer:
        def __init__(self, idx):
            self.key = f"layers.{idx}"
            self.config = SimpleNamespace(stc = self)
            self.idx = idx
            self.converted = None

        def load(self, device, **_):
            self.delta = self.converted["delta"].item() if self.converted else self.idx

        def set_new_tensors(self, tensors):
            self.converted = tensors

        def close(self):
            assert self.converted is None

        def unload(self):
            self.delta = None

        def prepare_for_device(self, tensor, params):
            return tensor

        def forward(self, tensor, params):
            return tensor * 2 + self.delta + params["layer_instance"]

    layers = {i: FakeLayer(i) for i in range(1, 5)}
    core = [(layers[idx], instance, idx) for instance in range(3) for idx in (2, 3)]
    model = SimpleNamespace(config = SimpleNamespace(core_start = 1, core_end = 3), first_block_idx = 1,
                            fwd_modules = [(layers[1], 0, 1), *core, (layers[4], 0, 4)])
    replay = Inkling2Calibration(model, torch.device("cpu"), tmp_path)
    state = [torch.tensor([[1.0]], dtype = torch.bfloat16)]
    replay.prepare(state, set())
    assert state[0].item() == 1.0
    with replay.extra_inputs(3) as extra:
        assert [(visit, snapshot.get_tensor("0").item()) for visit, snapshot in extra] == [(1, 25), (2, 112)]
    with replay.extra_inputs(4) as extra:
        assert extra == []

    (tmp_path / "qtensors").mkdir()
    for idx in (2, 3):
        save_file({"delta": torch.tensor([idx + 1])}, tmp_path / "qtensors" / f"layers.{idx}.safetensors")
    state[0] = torch.tensor([14.0])
    replay.advance_quantized(state, set())
    assert state[0].item() == 292.0
    replay.cleanup()
    assert not list(replay.path.glob("*.safetensors"))
