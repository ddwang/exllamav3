"""Repeat the Triton 2,048-token forward and, after every repeat, check every tensor the model holds against a
baseline taken before the first forward. Reports which stored tensor changed, where, and by how much."""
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
eager = len(sys.argv) > 2 and sys.argv[2] == "eager"
with safe_open(GOLD / "2048" / "output.safetensors", framework = "pt") as f:
    ids = f.get_tensor("input_ids")


def tensors_of(model):
    found = {}

    def visit(obj, path, depth):
        if torch.is_tensor(obj):
            if obj.numel() and id(obj) not in seen:
                seen.add(id(obj))
                found[path] = obj
        elif isinstance(obj, dict) and depth < 4:
            for k, v in obj.items():
                visit(v, f"{path}[{k}]", depth + 1)
        elif isinstance(obj, (list, tuple)) and depth < 4:
            for i, v in enumerate(obj):
                visit(v, f"{path}[{i}]", depth + 1)

    seen = set()
    for mi, module in enumerate(model.modules):
        for name, value in vars(module).items():
            if name in ("config", "model"):
                continue
            visit(value, f"m{mi}.{name}", 0)
    return found


def snapshot(t):
    """Small tensors: full CPU copy. Large ones: per-row sums in float64."""
    if t.numel() * t.element_size() <= 64 << 20:
        return ("full", t.detach().cpu().clone())
    x = t.detach()
    rows = x.reshape(-1, x.shape[-1])
    return ("rows", torch.cat([c.double().sum(-1).cpu() for c in rows.split(1 << 16)]))


with torch.inference_mode():
    config = Config.from_directory(REF + r"\checkpoint")
    model = Model.from_config(config, expert_dtype = torch.half)
    model.load(device = device, verbose = False)
    held = tensors_of(model)
    base = {k: snapshot(t) for k, t in held.items()}
    print(json.dumps({"tensors": len(held), "on_gpu": sum(t.is_cuda for t in held.values()),
                      "gpu_gib": round(sum(t.numel() * t.element_size() for t in held.values() if t.is_cuda) / 2**30, 2),
                      "cpu_gib": round(sum(t.numel() * t.element_size() for t in held.values() if not t.is_cuda) / 2**30, 2)}),
          flush = True)
    first_logits = None
    for rep in range(repeats):
        logits = model.forward(ids.to(device), {"inkling2_eager_attention": eager}).float().cpu()
        torch.cuda.synchronize(device)
        first_logits = logits if first_logits is None else first_logits
        changed = []
        for k, t in held.items():
            kind, ref = base[k]
            if kind == "full":
                cur = t.detach().cpu()
                bad = (cur != ref) & ~(cur.isnan() & ref.isnan()) if cur.is_floating_point() else cur != ref
                if bad.any():
                    idx = bad.nonzero()
                    changed.append({"tensor": k, "shape": list(t.shape), "dtype": str(t.dtype), "device": str(t.device),
                                    "n_changed": int(bad.sum()), "first_idx": idx[0].tolist(), "last_idx": idx[-1].tolist(),
                                    "old": ref[bad][:6].float().tolist(), "new": cur[bad][:6].float().tolist()})
            else:
                cur = snapshot(t)[1]
                bad = (cur != ref).nonzero().flatten()
                if bad.numel():
                    width = t.shape[-1]
                    changed.append({"tensor": k, "shape": list(t.shape), "dtype": str(t.dtype), "device": str(t.device),
                                    "rows_changed": int(bad.numel()), "first_row": int(bad[0]), "last_row": int(bad[-1]),
                                    "row_width": width, "old_sum": ref[bad][:4].tolist(), "new_sum": cur[bad][:4].tolist()})
        print(json.dumps({"rep": rep, "logits_equal_first": bool(torch.equal(logits, first_logits)),
                          "max_logit_diff": (logits - first_logits).abs().max().item(),
                          "changed_tensors": len(changed)}), flush = True)
        for c in changed[:12]:
            print(json.dumps(c), flush = True)
        for c in changed:
            if c["device"] != "cpu" or "rows_changed" not in c:
                continue
            mi, attr = c["tensor"][1:].split(".")
            module = model.modules[int(mi)]
            from exllamav3.modules.arch_specific.inkling2 import dequantize_experts
            fresh = dequantize_experts(module.config, module.key + f".mlp.experts.{attr}_weight", module.dtype,
                                       module.expert_dtype)
            cur = held[c["tensor"]]
            fresh_rows = snapshot(fresh)[1]
            bad = (cur != fresh).nonzero()
            flat = (cur.reshape(-1) != fresh.reshape(-1)).nonzero().flatten()
            old_bits = fresh.reshape(-1)[flat].view(torch.int16).to(torch.int32) & 0xFFFF
            new_bits = cur.reshape(-1)[flat].view(torch.int16).to(torch.int32) & 0xFFFF
            xor = old_bits ^ new_bits
            popcount = torch.tensor([bin(int(v)).count("1") for v in xor[:4096]])
            addr = cur.data_ptr()
            print(json.dumps({
                "tensor": c["tensor"], "pinned": cur.is_pinned(), "data_ptr": hex(addr),
                "fresh_matches_baseline_rows": bool(torch.equal(fresh_rows, base[c["tensor"]][1])),
                "elements_changed": int(flat.numel()),
                "first_flat": int(flat[0]), "last_flat": int(flat[-1]), "span_elements": int(flat[-1] - flat[0] + 1),
                "first_byte_addr": hex(addr + 2 * int(flat[0])), "last_byte_addr": hex(addr + 2 * int(flat[-1])),
                "first_idx": bad[0].tolist(), "last_idx": bad[-1].tolist(),
                "gaps_between_changed": (flat[1:] - flat[:-1])[:24].tolist(),
                "old_hex": [hex(int(v)) for v in old_bits[:12]], "new_hex": [hex(int(v)) for v in new_bits[:12]],
                "xor_hex": [hex(int(v)) for v in xor[:12]],
                "bits_flipped_histogram": torch.bincount(popcount, minlength = 17).tolist(),
                "old_vals": fresh.reshape(-1)[flat][:8].float().tolist(), "new_vals": cur.reshape(-1)[flat][:8].float().tolist(),
                # Is the new content a shifted copy of nearby clean data?
                "new_equals_old_shifted_by": [s for s in (-4096, -2304, -2048, -64, -32, -16, -8, -4, -2, -1, 1, 2, 4, 8, 16, 32, 64, 2048, 2304, 4096)
                                              if 0 <= int(flat[0]) + s and int(flat[-1]) + s < fresh.numel()
                                              and bool(torch.equal(fresh.reshape(-1)[flat + s], cur.reshape(-1)[flat]))],
            }), flush = True)
        if changed:
            break
    model.unload()
