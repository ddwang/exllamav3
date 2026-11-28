"""Why did eager/plain at 2048 score 99.07% in factorial.py but 100% elsewhere? Vary one thing at a time."""
import os
# Set INKLING2_REF to the folder holding the HF checkpoint ("checkpoint"), the quantized models
# ("m4-4bpw") and the second HF dump ("hf-cu130-golden"). EXL3_REPO defaults to this checkout.
REPO = os.environ.get("EXL3_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
REF = os.environ.get("INKLING2_REF", "")
import json, sys
from pathlib import Path
sys.path.insert(0, REPO)
import torch
from safetensors import safe_open
from exllamav3 import Config, Model

GOLD = Path(REPO + r"\tests\data\inkling2")
device = torch.device("cuda:0")
with safe_open(GOLD / "2048" / "output.safetensors", framework = "pt") as f:
    ids, ref = f.get_tensor("input_ids"), f.get_tensor("logits").float()

with torch.inference_mode():
    config = Config.from_directory(REF + r"\checkpoint")
    model = Model.from_config(config, expert_dtype = torch.half)
    model.load(device = device, verbose = False)
    orig = model.prepare_inputs
    force = {}
    def patched(input_ids, params):
        x = orig(input_ids, params)
        force["seen_ref"] = params.get("inkling2_reference_math")
        if "ref" in force:
            params["inkling2_reference_math"] = force["ref"]
        return x
    model.prepare_inputs = patched
    kept = []
    variants = {
        "no trace": lambda: {},
        "noop trace": lambda: {"inkling2_trace": lambda l, i, a: None},
        "trace keeps cpu copy": lambda: {"inkling2_trace": lambda l, i, a: kept.append(a["layer_output"].float().cpu())},
        "noop trace + ref forced False": lambda: (force.__setitem__("ref", False), {"inkling2_trace": lambda l, i, a: None})[1],
        "no trace + ref forced False": lambda: {},
    }
    first = None
    for name, make in variants.items():
        params = {"inkling2_eager_attention": True, **make()}
        logits = model.forward(ids.to(device), params).float().cpu()
        first = logits if first is None else first
        print(json.dumps({"variant": name, "default_reference_math": force.get("seen_ref"),
                          "top1": round((logits.argmax(-1) == ref.argmax(-1)).float().mean().item(), 5),
                          "max_diff_vs_first": (logits - first).abs().max().item()}), flush = True)
    model.unload()
