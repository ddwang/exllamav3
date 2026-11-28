"""Cached reference inference and recurrent-state restore on Inkling 2 Mini."""

from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from exllamav3 import Cache, Config, Generator, Model, Tokenizer
from exllamav3.constants import PAGE_SIZE

from testlib.e2e import REFERENCE_TEXT, greedy


@pytest.mark.model("inkling2-mini-hf")
@pytest.mark.slow
def test_inkling2_cached_decode(model_dir, device):
    data = Path(__file__).resolve().parents[1] / "data" / "inkling2" / "2048" / "output.safetensors"
    if not data.is_file():
        pytest.skip("Generate the Inkling 2 reference with tests/tools/dump_inkling2_reference.py")
    with safe_open(data, framework = "pt") as expected:
        ids = expected.get_slice("input_ids")[:, :320].to(device)

    model = Model.from_config(Config.from_directory(str(model_dir)))
    cache = Cache(model, max_num_tokens = 512, max_batch_size = 1, max_history = 8)
    assert len(cache.layers) == 8
    assert len(cache.recurrent_layers) == 48
    try:
        model.load(device = device, verbose = False)
        ref = model.forward(ids)[0]
        params = {"cache": cache, "batch_shape": (1, 512), "past_len": 0}
        model.forward(ids[:, :64], params)
        state, = params["recurrent_states"]
        stashed = state.stash()

        params["past_len"] = state.position
        params["recurrent_history"] = True
        model.forward(ids[:, 64:68], params)
        state.rewind(4)
        params["recurrent_history"] = False
        params["last_tokens_only"] = 1
        rewound = model.forward(ids[:, 64:65], params)[0, 0]

        state.free()
        state = cache.new_from_stashed(stashed, 64)
        params["recurrent_states"] = [state]
        print("Restored prompt and speculative state. Decoding 256 tokens.", flush = True)
        rows = []
        for idx in range(64, ids.shape[-1]):
            params["past_len"] = idx
            rows.append(model.forward(ids[:, idx:idx + 1], params)[0, 0])
            if len(rows) % 64 == 0:
                print(f"Decoded {len(rows)}/256 cached tokens", flush = True)
        got = torch.stack(rows)
        state.free()
        torch.testing.assert_close(rewound, got[0], rtol = 0, atol = 0)

        ref = ref[64:].log_softmax(dim = -1)
        got = got.log_softmax(dim = -1)
        kld = (ref.exp() * (ref - got)).sum(-1).mean().item()
        different = (ref.argmax(-1) != got.argmax(-1)).nonzero().flatten()
        matching = len(got) - len(different)
        summary = (f"{len(got)} cached tokens: {matching} top-1 matches, mean KL {kld:.7g}, "
                   f"disagreements at positions {(different + 64).tolist()}")
        print(summary)
        assert kld <= 1e-3 and matching == len(got), summary
    finally:
        model.unload()


@pytest.mark.model("inkling2-mini-hf")
@pytest.mark.slow
@pytest.mark.hf
def test_inkling2_32k_retrieval_and_prefix_reuse(model_dir, device):
    from transformers import AutoTokenizer

    config = Config.from_directory(str(model_dir))
    tokenizer = Tokenizer(config)
    model = Model.from_config(config)
    length = 32768
    cache = Cache(model, max_num_tokens = length + PAGE_SIZE, max_batch_size = 1, max_history = PAGE_SIZE)

    passkey = "640927"
    marker = "INKLING_FILLER_MARKER"
    text = (f"The passkey is {passkey}. Remember this exact number.\n\n{marker}\n\n"
            "What is the passkey given at the start? Answer with the number only.")
    hf_tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompt = hf_tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                              tokenize = False, reasoning_effort = 0)
    prefix, suffix = prompt.split(marker)
    prefix = tokenizer.encode(prefix, encode_special_tokens = True)
    suffix = tokenizer.encode(suffix, encode_special_tokens = True)
    filler = tokenizer.encode(REFERENCE_TEXT)
    needed = length - prefix.shape[-1] - suffix.shape[-1]
    filler = filler.repeat(1, (needed + filler.shape[-1] - 1) // filler.shape[-1])
    ids = torch.cat((prefix, filler[:, :needed], suffix), dim = -1)

    try:
        model.load(device = device, verbose = False)
        gen = Generator(model, cache, tokenizer, max_batch_size = 1, max_chunk_size = 2048,
                        recurrent_checkpoint_interval_pp = 2048)
        try:
            print(f"Prefilling {length:,} tokens from the shipped template", flush = True)
            fresh, _, _ = greedy(gen, ids, 16)
            reused, _, result = greedy(gen, ids, 16)
        finally:
            gen.close()
        answer = tokenizer.decode(torch.tensor([fresh]))[0]
        cached = result["eos"]["cached_tokens"]
        print(f"32K retrieval: {answer!r}, repeated request reused {cached} prompt tokens")
        assert passkey in answer
        assert cached >= length - 2048
        assert reused == fresh
    finally:
        model.unload()
