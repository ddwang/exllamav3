"""Measure Inkling 2 EXL3 on one GPU using the shipped chat template."""

import argparse
import json
from pathlib import Path
import sys
from threading import Event, Thread
from time import perf_counter

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.sampler import ArgmaxSampler
from testlib.e2e import REFERENCE_TEXT


def prompt_ids(tokenizer, chat, length, passkey = None):
    marker = "INKLING_BENCHMARK_FILLER"
    question = ("Summarize the document in detail." if passkey is None else
                "What is the passkey given at the start? Answer with the number only.")
    head = "Read the document below." if passkey is None else f"The passkey is {passkey}. Remember this exact number."
    prompt = chat.apply_chat_template([{"role": "user", "content": f"{head}\n\n{marker}\n\n{question}"}],
                                      tokenize = False, reasoning_effort = 0)
    prefix, suffix = (tokenizer.encode(s, encode_special_tokens = True) for s in prompt.split(marker))
    remaining = length - prefix.shape[-1] - suffix.shape[-1]
    filler = tokenizer.encode(REFERENCE_TEXT)
    filler = filler.repeat(1, (remaining + filler.shape[-1] - 1) // filler.shape[-1])
    return torch.cat((prefix, filler[:, :remaining], suffix), dim = -1)


def run_request(model, cache, tokenizer, ids, new_tokens, chunk_size, label):
    device = model.modules[0].device
    torch.cuda.reset_peak_memory_stats(device)
    generator = Generator(model, cache, tokenizer, max_batch_size = 1, max_chunk_size = chunk_size)
    job = Job(input_ids = ids, max_new_tokens = new_tokens, sampler = ArgmaxSampler(), stop_conditions = [])
    tokens = []
    end = None
    last_report = 0
    start = perf_counter()
    try:
        generator.enqueue(job)
        if job.max_new_tokens != new_tokens:
            generator.cancel(job)
            raise ValueError(f"{label} requested {new_tokens} output tokens but the cache allows {job.max_new_tokens}")
        print(json.dumps({"run": label, "stage": "started", "prompt_tokens": ids.shape[-1],
                          "output_budget": new_tokens}), flush = True)
        while generator.num_remaining_jobs():
            for result in generator.iterate():
                if result["stage"] == "prefill":
                    position, total = result["curr_progress"], result["max_progress"]
                    if position - last_report >= 16384 or position == total:
                        print(json.dumps({"run": label, "stage": "prefill", "tokens": position,
                                          "total": total, "elapsed_seconds": perf_counter() - start}), flush = True)
                        last_report = position
                elif result["stage"] == "streaming":
                    if result.get("token_ids") is not None:
                        tokens.extend(result["token_ids"].flatten().tolist())
                    if result["eos"]:
                        end = result
    finally:
        generator.close()
    if end is None or end["new_tokens"] != new_tokens or len(tokens) != new_tokens:
        reason = end.get("eos_reason") if end else "no completion event"
        raise RuntimeError(f"{label} returned {len(tokens)} of {new_tokens} tokens ({reason})")
    if end["cached_tokens"]:
        raise RuntimeError(f"{label} unexpectedly reused its prefix")
    print(json.dumps({
        "run": label,
        "prompt_tokens": ids.shape[-1],
        "output_tokens": len(tokens),
        "prefill_seconds": end["time_prefill"],
        "decode_tokens_per_second": (len(tokens) - 1) / end["time_generate"],
        "peak_torch_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }), flush = True)
    return tokens


@torch.inference_mode()
def main(args):
    device = torch.device(args.device)
    if args.context % PAGE_SIZE:
        raise ValueError(f"Context must be a multiple of {PAGE_SIZE}")
    config = Config.from_directory(args.model)
    model = Model.from_config(config)
    model.enable_decode_graph = args.decode_graph
    model.enable_coop_experts = args.coop_experts
    tokenizer = Tokenizer.from_config(config)
    chat = AutoTokenizer.from_pretrained(args.model)
    cache = Cache(model, max_num_tokens = args.context, max_batch_size = 1, max_history = PAGE_SIZE,
                  layer_type = CacheLayer_quant, k_bits = args.k_bits, v_bits = args.v_bits)
    stop = Event()
    device_peak = 0

    def poll_memory():
        nonlocal device_peak
        while not stop.is_set():
            free, total = torch.cuda.mem_get_info(device)
            device_peak = max(device_peak, total - free)
            stop.wait(0.1)

    torch.cuda.init()
    monitor = Thread(target = poll_memory)
    monitor.start()
    print(json.dumps({"context": args.context, "gpu": torch.cuda.get_device_name(device), "gpu_count": 1,
                      "recurrent_cache_slots": 1, "global_kv": f"{args.k_bits}/{args.v_bits}-bit", "local_kv": "BF16",
                      "decode_graph": args.decode_graph, "coop_experts": args.coop_experts}), flush = True)
    try:
        model.load(device = device, verbose = False)
        if args.coop_experts and any(block.coop_expert_counter is None
                                    for block in model.modules[model.first_block_idx:model.last_kv_module_idx + 1]):
            raise RuntimeError("Inkling 2 cooperative expert kernel is unavailable for this checkpoint or build")
        budget = 256
        # The generator reserves one cache position beyond the requested output.
        prompt_len = args.context - budget - 1
        if not (args.skip_short or args.retrieval_only):
            if args.warmup:
                warmup = prompt_ids(tokenizer, chat, min(prompt_len, 768), passkey = "584271")
                run_request(model, cache, tokenizer, warmup, 32, args.chunk_size, "short_warmup")
            run_request(model, cache, tokenizer, prompt_ids(tokenizer, chat, min(prompt_len, 1024)),
                        budget, args.chunk_size, "short_decode")
        if not args.short_only:
            if not args.retrieval_only:
                run_request(model, cache, tokenizer, prompt_ids(tokenizer, chat, prompt_len),
                            budget, args.chunk_size, "full_context")
            passkey = "640927"
            tokens = run_request(model, cache, tokenizer, prompt_ids(tokenizer, chat, prompt_len, passkey),
                                 64, args.chunk_size, "retrieval")
            answer = tokenizer.decode(torch.tensor([tokens]))[0]
            print(json.dumps({"needle_retrieved": passkey in answer, "retrieval_answer": answer}), flush = True)
            if passkey not in answer:
                raise AssertionError("Inkling 2 failed the long-context passkey check")
        if args.decode_graph and not model.decode_graphs:
            raise RuntimeError("Inkling 2 did not capture a decode graph")
    finally:
        stop.set()
        monitor.join()
        model.unload()
        print(json.dumps({"peak_device_memory_mib": device_peak / 2**20}), flush = True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("model", help = "Path to the converted Inkling 2 checkpoint")
    parser.add_argument("--context", type = int, default = 131072)
    parser.add_argument("--chunk-size", type = int, default = 2048)
    parser.add_argument("--device", default = "cuda:0")
    parser.add_argument("--k-bits", type = int, choices = range(2, 9), default = 8,
                        help = "Bits per element in the global key cache")
    parser.add_argument("--v-bits", type = int, choices = range(2, 9), default = 8,
                        help = "Bits per element in the global value cache")
    runs = parser.add_mutually_exclusive_group()
    runs.add_argument("--skip-short", action = "store_true", help = "Run only the two long-context requests")
    runs.add_argument("--short-only", action = "store_true", help = "Run only the short decode request")
    runs.add_argument("--retrieval-only", action = "store_true", help = "Run only the long-context retrieval request")
    parser.add_argument("--decode-graph", action = "store_true", help = "Replay the experimental single-slot CUDA graph")
    parser.add_argument("--coop-experts", action = "store_true", help = "Use the experimental fused expert kernel")
    parser.add_argument("--warmup", action = "store_true", help = "Run a separate request before timing short decode")
    main(parser.parse_args())
