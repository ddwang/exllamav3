"""A/B: Inkling 2 Triton attention vs eager attention. One mode per process."""
import os
# Set INKLING2_REF to the folder holding the HF checkpoint ("checkpoint"), the quantized models
# ("m4-4bpw") and the second HF dump ("hf-cu130-golden"). EXL3_REPO defaults to this checkout.
REPO = os.environ.get("EXL3_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
REF = os.environ.get("INKLING2_REF", "")
import json, sys
sys.path.insert(0, REPO + r"\tests\tools")
sys.path.insert(0, REPO)
import torch
from transformers import AutoTokenizer
import benchmark_inkling2_context as b
from exllamav3 import Cache, Config, Model, Tokenizer
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE

model_dir, lengths, mode = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
with torch.inference_mode():
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    model.enable_decode_graph = (mode == "graph")
    tokenizer = Tokenizer.from_config(config)
    chat = AutoTokenizer.from_pretrained(model_dir)
    ctx = ((max(lengths) + 257 + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    cache = Cache(model, max_num_tokens = ctx, max_batch_size = 1, max_history = PAGE_SIZE,
                  layer_type = CacheLayer_quant, k_bits = 8, v_bits = 8)
    model.load(device = torch.device("cuda:0"), verbose = False)
    orig = model.prepare_inputs
    def patched(input_ids, params):
        if mode == "eager":
            params["inkling2_eager_attention"] = True
        return orig(input_ids, params)
    model.prepare_inputs = patched
    for i, length in enumerate(lengths):
        ids = b.prompt_ids(tokenizer, chat, length, passkey = str(640927 + 111111 * i))
        try:
            toks = b.run_request(model, cache, tokenizer, ids, 64, 2048, f"{mode}@{length}")
            print(json.dumps({"mode": mode, "length": length, "tokens": toks}), flush = True)
        except Exception as e:
            import traceback; traceback.print_exc(); print(json.dumps({"mode": mode, "length": length, "error": repr(e)[:400]}), flush = True)
    model.unload()
