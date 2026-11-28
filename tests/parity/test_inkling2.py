"""Compare the text-only Inkling 2 forward path with the real HF checkpoint."""

from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from exllamav3 import Config, Model


@pytest.mark.model("inkling2-mini-hf")
@pytest.mark.slow
@pytest.mark.parametrize("expert_dtype,eager_attention", [
    (torch.bfloat16, True),
    (torch.half, True),
    (torch.half, False),
], ids = ["bf16-storage", "fp16-storage", "triton"])
def test_inkling2_golden(model_dir, device, expert_dtype, eager_attention):
    data = Path(__file__).resolve().parents[1] / "data" / "inkling2"
    for length in (64, 2048):
        if not (data / str(length) / "output.safetensors").is_file():
            pytest.skip("Generate the Inkling 2 reference with tests/tools/dump_inkling2_reference.py")

    config = Config.from_directory(str(model_dir))
    model = Model.from_config(config, expert_dtype = expert_dtype)
    try:
        model.load(device = device, verbose = False)
        for layer in model.modules[model.first_block_idx:model.last_kv_module_idx + 1]:
            assert layer.w13.dtype == layer.w2.dtype == expert_dtype
            if not eager_attention and not layer.use_triton:
                pytest.skip("Inkling 2 Triton attention requires CUDA compute capability 8.0 or higher")
        failures = []
        for length in (64, 2048):
            try:
                assert_prompt_agrees(model, device, data / str(length), eager_attention)
            except AssertionError as exc:
                failures.append(f"{length} tokens: {exc}")
        assert not failures, "\n".join(failures)
    finally:
        model.unload()


def assert_prompt_agrees(model, device, golden, eager_attention = True):
    with safe_open(golden / "output.safetensors", framework = "pt") as expected:
        input_ids = expected.get_tensor("input_ids").to(device)
        expected_logits = expected.get_tensor("logits")
        expected_top1 = expected_logits.argmax(-1)

    visit = 0
    bad_outputs = []
    router_mismatches = 0

    def compare_visit(layer, instance, actual):
        nonlocal visit, router_mismatches
        with safe_open(golden / f"visit-{visit:02d}.safetensors", framework = "pt") as expected:
            assert int(expected.metadata()["layer"]) == layer
            assert set(actual) == set(expected.keys())
            ref_indices, ref_order = expected.get_tensor("router_indices").to(device).sort()
            got_indices, order = actual["router_indices"].sort()
            matching = (ref_indices == got_indices).all(-1)
            router_mismatches += (~matching).sum().item()
            for name, got in actual.items():
                if name == "router_indices":
                    continue
                ref = expected.get_tensor(name).to(device)
                assert ref.shape == got.shape, (length, visit, name)
                if name == "router_weights":
                    ref = ref.gather(-1, ref_order)[matching]
                    got = got.gather(-1, order)[matching]
                ref = ref.float()
                error = (got.float() - ref).norm() / ref.norm().clamp_min(1e-8)
                if not error <= 1e-2:
                    bad_outputs.append((float(error), visit, instance, name))
        visit += 1

    length = input_ids.shape[-1]
    logits = model.forward(input_ids, {"inkling2_trace": compare_visit,
                                       "inkling2_eager_attention": eager_attention})
    assert visit == len(model.config.layer_map) == 48
    actual_top1 = logits.argmax(-1).cpu()
    agreement = (expected_top1 == actual_top1).float().mean().item()
    print(f"{length} tokens: {visit} visits, {agreement:.3%} top-1, {router_mismatches} router mismatches")
    if eager_attention:
        assert not bad_outputs, sorted(bad_outputs, reverse = True)[:20]
        assert agreement >= 0.99, f"Top-1 agreement {agreement:.3%} at {length} tokens"
        return

    # The Triton path uses arithmetic that keeps cached decode identical to prefill, so it cannot reproduce one
    # HF run bit for bit. Small differences flip expert routing and compound over the 48 visits: two HF runs on
    # different Torch builds agree on 98.7% of top tokens (mean KL 0.0014) on the 2,048-token prompt, with layer
    # outputs up to 12% apart. Bound the first visit, where nothing has compounded, and the output distribution.
    first_visit = [bad for bad in bad_outputs if bad[1] == 0 and bad[0] > 3e-2]
    assert not first_visit, sorted(first_visit, reverse = True)
    expected_log_probs = expected_logits.to(device).float().log_softmax(-1)
    kl = (expected_log_probs.exp() * (expected_log_probs - logits.float().log_softmax(-1))).sum(-1)
    print(f"{length} tokens: mean KL {kl.mean().item():.6f}, max KL {kl.max().item():.4f}")
    assert kl.mean().item() <= 3e-3, f"Mean KL {kl.mean().item():.6f} at {length} tokens"
    # One token is 1.6% of the 64-token prompt, so its floor is looser.
    floor = 0.97 if length >= 1024 else 0.90
    assert agreement >= floor, f"Top-1 agreement {agreement:.3%} at {length} tokens"
