"""One fresh process: run the 2,048-token golden prompt in several modes and write a fingerprint of every traced
tensor at every visit, so separate processes can be diffed to find the first tensor that differs."""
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
device = torch.device("cuda:0")
out_path, modes = sys.argv[1], sys.argv[2].split(",")
with safe_open(GOLD / "2048" / "output.safetensors", framework = "pt") as f:
    ids, ref = f.get_tensor("input_ids"), f.get_tensor("logits").float()

result = {}
with torch.inference_mode():
    config = Config.from_directory(REF + r"\checkpoint")
    model = Model.from_config(config, expert_dtype = torch.half)
    model.load(device = device, verbose = False)
    # Fingerprint the loaded weights too: a load-time fault would show here before any forward runs.
    weights = {}
    for mi, module in enumerate(model.modules):
        for name in ("w13", "w2"):
            t = getattr(module, name, None)
            if torch.is_tensor(t):
                weights[f"{mi}.{name}"] = t.double().sum().item()
        for key, t in (getattr(module, "params", None) or {}).items():
            if torch.is_tensor(t):
                weights[f"{mi}.{key}"] = t.double().sum().item()
    result["weights"] = weights
    for mode in modes:
        prints = []

        def trace(layer, instance, actual):
            prints.append({name: [t.double().sum().item(), t.double().abs().sum().item()]
                           for name, t in sorted(actual.items())})

        logits = model.forward(ids.to(device), {"inkling2_trace": trace,
                                                "inkling2_eager_attention": mode == "eager"}).float().cpu()
        lp, lq = ref.log_softmax(-1), logits.log_softmax(-1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        result[mode] = {"top1": (logits.argmax(-1) == ref.argmax(-1)).float().mean().item(),
                        "kl_mean": kl.mean().item(), "kl_max": kl.max().item(),
                        "kl_argmax_pos": int(kl.argmax()), "visits": prints}
        print(json.dumps({"mode": mode, **{k: v for k, v in result[mode].items() if k != "visits"}}), flush = True)
    model.unload()
json.dump(result, open(out_path, "w"))
