"""In one process, repeat the Triton 2,048-token forward. For traced tensors record a fingerprint when the trace
fires, again after an explicit device sync, and again once the forward has finished (tensors kept alive).
A tensor whose fingerprint changes between those points is being written after it was handed out."""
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
repeats = int(sys.argv[1])
NAMES = ("attention_output", "mlp_output", "layer_output")
with safe_open(GOLD / "2048" / "output.safetensors", framework = "pt") as f:
    ids, ref = f.get_tensor("input_ids"), f.get_tensor("logits").float()


def fp(t):
    return t.double().sum().item()


with torch.inference_mode():
    config = Config.from_directory(REF + r"\checkpoint")
    model = Model.from_config(config, expert_dtype = torch.half)
    model.load(device = device, verbose = False)
    print(json.dumps({"torch_stream": torch.cuda.current_stream(device).cuda_stream}), flush = True)
    base = None
    for rep in range(repeats):
        now, synced, kept = [], [], []

        def trace(layer, instance, actual):
            a = {n: fp(actual[n]) for n in NAMES}
            torch.cuda.synchronize(device)
            b = {n: fp(actual[n]) for n in NAMES}
            now.append(a)
            synced.append(b)
            kept.append({n: actual[n] for n in NAMES})

        logits = model.forward(ids.to(device), {"inkling2_trace": trace, "inkling2_eager_attention": False}).float().cpu()
        torch.cuda.synchronize(device)
        final = [{n: fp(k[n]) for n in NAMES} for k in kept]
        changed_after_sync = [(v, n) for v in range(len(now)) for n in NAMES if now[v][n] != synced[v][n]]
        changed_later = [(v, n) for v in range(len(now)) for n in NAMES if synced[v][n] != final[v][n]]
        base = base or (now, logits)
        vs_first = [(v, n) for v in range(len(now)) for n in NAMES if now[v][n] != base[0][v][n]]
        lp, lq = ref.log_softmax(-1), logits.log_softmax(-1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        print(json.dumps({"rep": rep, "kl_mean": kl.mean().item(), "kl_max": kl.max().item(),
                          "logits_equal_first": bool(torch.equal(logits, base[1])),
                          "max_logit_diff_vs_first": (logits - base[1]).abs().max().item(),
                          "changed_after_sync": changed_after_sync[:6], "changed_after_forward": changed_later[:6],
                          "first_diffs_vs_first_run": vs_first[:4], "n_diffs_vs_first_run": len(vs_first)}), flush = True)
        del kept
    model.unload()
