import os
# Set INKLING2_REF to the folder holding the HF checkpoint ("checkpoint"), the quantized models
# ("m4-4bpw") and the second HF dump ("hf-cu130-golden"). EXL3_REPO defaults to this checkout.
REPO = os.environ.get("EXL3_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
REF = os.environ.get("INKLING2_REF", "")
import json
from transformers import AutoTokenizer

tk = AutoTokenizer.from_pretrained(REF + r"\m4-4bpw")


def toks(f, l):
    for line in open(f):
        try:
            j = json.loads(line)
        except Exception:
            continue
        if j.get("length") == l and "tokens" in j:
            return j["tokens"]


a = toks("ab_graph49.log", 49152)
b = toks("ab_eager.log", 49152)
c = toks("ab_triton.log", 49152)
first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
print("first diff", first)
print("EAGER :", repr(tk.decode(b)))
print("TRITON:", repr(tk.decode(c)))
print("GRAPH :", repr(tk.decode(a)))
