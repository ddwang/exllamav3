"""2x2: {eager, triton} attention x {plain, reference} arithmetic on the unquantized checkpoint,
scored against two HF golden dumps (different Torch builds), plus HF-vs-HF as the noise floor."""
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
import torch.nn.functional as F
from safetensors import safe_open

from exllamav3 import Config, Model

GOLD_A = Path(REPO + r"\tests\data\inkling2")
GOLD_B = Path(REF + r"\hf-cu130-golden")
CKPT = REF + r"\checkpoint"
device = torch.device("cuda:0")


def load_logits(root, length):
    with safe_open(root / str(length) / "output.safetensors", framework = "pt") as f:
        return f.get_tensor("input_ids"), f.get_tensor("logits").float()


def score(logits, ref):
    logits, ref = logits.float().cpu().squeeze(0), ref.squeeze(0)
    p = F.log_softmax(ref, -1)
    q = F.log_softmax(logits, -1)
    kl = (p.exp() * (p - q)).sum(-1)
    return {"top1": round((logits.argmax(-1) == ref.argmax(-1)).float().mean().item(), 5),
            "kl_mean": round(kl.mean().item(), 6), "kl_max": round(kl.max().item(), 4)}


def visit_errors(root, length, actual_by_visit):
    """Per-visit relative error of layer_output against a golden dump."""
    out = []
    for visit, actual in enumerate(actual_by_visit):
        with safe_open(root / str(length) / f"visit-{visit:02d}.safetensors", framework = "pt") as f:
            ref = f.get_tensor("layer_output").float()
        got = actual.float().cpu()
        out.append(((got - ref).norm() / ref.norm().clamp_min(1e-8)).item())
    return out


def summarize(errs):
    first_bad = next((i for i, e in enumerate(errs) if e > 1e-2), None)
    return {"visit0": round(errs[0], 5), "visit3": round(errs[3], 5), "first_visit_over_1e-2": first_bad,
            "max": round(max(errs), 4), "argmax_visit": errs.index(max(errs)), "last": round(errs[-1], 4)}


with torch.inference_mode():
    for length in (64, 2048):
        ids_a, la = load_logits(GOLD_A, length)
        ids_b, lb = load_logits(GOLD_B, length)
        assert torch.equal(ids_a, ids_b)
        hf_layers = []
        for visit in range(48):
            with safe_open(GOLD_B / str(length) / f"visit-{visit:02d}.safetensors", framework = "pt") as f:
                hf_layers.append(f.get_tensor("layer_output"))
        print(json.dumps({"length": length, "run": "HF(cu130) vs HF(golden)", "logits": score(lb, la),
                          "layer_output_err": summarize(visit_errors(GOLD_A, length, hf_layers))}), flush = True)
        del hf_layers

    config = Config.from_directory(CKPT)
    model = Model.from_config(config, expert_dtype = torch.half)
    model.load(device = device, verbose = False)
    orig = model.prepare_inputs
    force = {}

    def patched(input_ids, params):
        x = orig(input_ids, params)
        if "ref" in force:
            params["inkling2_reference_math"] = force["ref"]
        return x

    model.prepare_inputs = patched
    for length in (64, 2048):
        ids, la = load_logits(GOLD_A, length)
        _, lb = load_logits(GOLD_B, length)
        for attn in ("eager", "triton"):
            for ref in (False, True):
                force["ref"] = ref
                layers = []

                def trace(layer, instance, actual):
                    layers.append(actual["layer_output"].float().cpu())

                try:
                    logits = model.forward(ids.to(device), {"inkling2_trace": trace,
                                                            "inkling2_eager_attention": attn == "eager"})
                    print(json.dumps({"length": length, "run": f"{attn} attn, {'reference' if ref else 'plain'} math",
                                      "vs_golden": score(logits, la), "vs_hf_cu130": score(logits, lb),
                                      "layer_output_err_vs_golden": summarize(visit_errors(GOLD_A, length, layers))}),
                          flush = True)
                except Exception as e:
                    print(json.dumps({"length": length, "run": f"{attn}/{ref}", "error": repr(e)[:300]}), flush = True)
    model.unload()
