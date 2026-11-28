"""Does an eager forward's result depend on what ran before it in the same process?"""
import os
# Set INKLING2_REF to the folder holding the HF checkpoint ("checkpoint"), the quantized models
# ("m4-4bpw") and the second HF dump ("hf-cu130-golden"). EXL3_REPO defaults to this checkout.
REPO = os.environ.get("EXL3_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
REF = os.environ.get("INKLING2_REF", "")
import json
import sys
from pathlib import Path

sys.path.insert(0, REPO)
import torch
from safetensors import safe_open

from exllamav3 import Config, Model

GOLD = Path(REPO + r"\tests\data\inkling2")
CKPT = REF + r"\checkpoint"
device = torch.device("cuda:0")
steps = sys.argv[1].split(",")  # e.g. eager:2048,triton:64,eager:2048


def gold(length):
    with safe_open(GOLD / str(length) / "output.safetensors", framework = "pt") as f:
        return f.get_tensor("input_ids"), f.get_tensor("logits").float()


with torch.inference_mode():
    config = Config.from_directory(CKPT)
    model = Model.from_config(config, expert_dtype = torch.half)
    model.load(device = device, verbose = False)
    orig = model.prepare_inputs
    force = {}

    def patched(input_ids, params):
        x = orig(input_ids, params)
        if force.get("ref") is not None:
            params["inkling2_reference_math"] = force["ref"]
        return x

    model.prepare_inputs = patched
    seen = {}
    for step in steps:
        mode, length = step.split(":")
        length = int(length)
        # eager = eager attention + plain math; triton = triton attention + reference math (the test's variants)
        # tplain = triton attention + plain math; eref = eager attention + reference math
        force["ref"] = {"eager": None, "triton": None, "tplain": False, "eref": True}[mode]
        ids, ref = gold(length)
        logits = model.forward(ids.to(device), {"inkling2_eager_attention": mode in ("eager", "eref"), **({"inkling2_trace": (lambda l, i, a: None)} if len(sys.argv) > 2 else {})}).float().cpu()
        top1 = (logits.argmax(-1) == ref.argmax(-1)).float().mean().item()
        key = (mode, length)
        same = None if key not in seen else bool(torch.equal(seen[key], logits))
        maxdiff = None if key not in seen else (seen[key] - logits).abs().max().item()
        seen.setdefault(key, logits)
        print(json.dumps({"step": step, "top1_vs_golden": round(top1, 5),
                          "bit_identical_to_first_run_of_same_step": same, "max_logit_diff": maxdiff}), flush = True)
    model.unload()
