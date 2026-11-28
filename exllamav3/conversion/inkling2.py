from contextlib import contextmanager, ExitStack
from pathlib import Path

import torch

from ..loader.safetensors_alt import safe_open, save_file
from ..util.progress import ProgressBar


class Inkling2Calibration:
    """Replay the shared core on the same hidden-state schedule as inference."""

    def __init__(self, model, device, work_dir):
        config = model.config
        self.device = device
        self.start = model.first_block_idx + config.core_start
        self.end = model.first_block_idx + config.core_end
        self.visits = [(m, instance, idx) for m, instance, idx in model.fwd_modules if self.start <= idx < self.end]
        self.path = Path(work_dir) / "inkling2-calibration"
        self.paths = {(instance, idx): self.path / f"{instance}-{idx}.safetensors"
                      for _, instance, idx in self.visits if instance}

    def _advance(self, module, instance, state, bad_rows, converted = False):
        stc = module.config.stc
        if converted:
            with safe_open(self.path.parent / "qtensors" / f"{module.key}.safetensors") as f:
                stc.set_new_tensors({key: f.get_tensor(key) for key in f.keys()})
        try:
            module.load(self.device, keep_source_weights = True)
            stc.set_new_tensors(None)
            stc.close()
            params = {"layer_instance": instance, "inkling2_eager_attention": False}
            with ProgressBar(f" -- Inkling 2 core visit {instance + 1}: {module.key}", len(state)) as progress:
                for row, tensor in enumerate(state):
                    progress.update(row)
                    if row in bad_rows:
                        continue
                    result = module.forward(module.prepare_for_device(tensor, params), params)
                    if not torch.isfinite(result).all().item():
                        bad_rows.add(row)
                        print(f" !! Non-finite Inkling 2 hidden state in calibration row {row}, excluding row")
                    state[row] = result.cpu()
        finally:
            stc.set_new_tensors(None)
            module.unload()
            stc.close()

    def prepare(self, state, bad_rows):
        if not self.paths:
            return
        self.path.mkdir(exist_ok = True)
        replay = state.copy()
        dropped = bad_rows.copy()
        for module, instance, idx in self.visits:
            if instance:
                # Save the input before this visit. The module performs the
                # core-entry state reset and receives the actual pass number.
                save_file({str(row): tensor for row, tensor in enumerate(replay) if row not in dropped},
                          self.paths[instance, idx])
            self._advance(module, instance, replay, dropped)
        bad_rows.update(dropped)

    @contextmanager
    def extra_inputs(self, idx):
        with ExitStack() as stack:
            yield [(instance, stack.enter_context(safe_open(path)))
                   for (instance, module_idx), path in self.paths.items() if module_idx == idx]

    def advance_quantized(self, state, bad_rows):
        for module, instance, _ in self.visits:
            if instance:
                self._advance(module, instance, state, bad_rows, converted = True)

    def cleanup(self):
        for path in self.paths.values():
            path.unlink(missing_ok = True)
