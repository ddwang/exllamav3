"""Generate golden activations and WikiText-2 PPL with Transformers at 046bdb8."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer, Inkling2LoopForCausalLM
from transformers.models.inkling2_loop import modeling_inkling2_loop as hf


CONTROLLER_STREAMS = ("q", "k", "v", "mlp")


def capture_prompt(model, input_ids, destination):
    """Write each visit separately to keep host memory independent of prompt size."""
    destination.mkdir(parents = True, exist_ok = True)
    text = model.model
    config = text.config
    core = list(range(config.loop_layer_index_start, config.loop_layer_index_end))
    schedule = (
        list(range(config.loop_layer_index_start))
        + core * config.loop_num_passes
        + list(range(config.loop_layer_index_end, config.num_hidden_layers))
    )
    values = {}
    visit = 0

    def capture(name, value):
        values[name] = value.detach().to("cpu").contiguous()

    def finish_visit(layer_idx, layer_output):
        nonlocal visit
        if schedule[visit] != layer_idx:
            raise RuntimeError(f"Visit {visit}: expected layer {schedule[visit]}, got {layer_idx}")
        capture("layer_output", layer_output)
        save_file(values, destination / f"visit-{visit:02d}.safetensors",
                  metadata = {"layer": str(layer_idx)})
        values.clear()
        visit += 1

    eager_attention = hf.eager_attention_forward

    def record_attention(module, *args, **kwargs):
        output, weights = eager_attention(module, *args, **kwargs)
        if isinstance(module, hf.Inkling2LoopBlockAttentionResidual):
            capture(mixes[module], weights)
        elif isinstance(module, hf.Inkling2LoopMessageAttentionResidual):
            capture("message_mix_weights", weights)
        return output, weights

    def hook(module, callback):
        handle = module.register_forward_hook(callback)
        hooks.callback(handle.remove)

    mixes = {text.final_input: "final_mix_weights"}
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(hf, "eager_attention_forward", record_attention))
        for layer_idx, block in enumerate(text.layers):
            attn = block.self_attn
            for name in ("q_proj", "k_proj", "v_proj", "sink_proj", "o_proj"):
                hook(getattr(attn, name), lambda _, args, out, name = name: capture(name, out))

            bias = attn.relative_position_bias
            # Capture the distance-indexed table before the reference gathers it.
            hook(bias.norm, lambda _, args, out, bias = bias: capture("relative_table", out @ bias.proj))
            hook(block.post_attention_convolution, lambda _, args, out: capture("attention_output", out))
            hook(block.post_mlp_convolution, lambda _, args, out: capture("mlp_output", out))
            for mix_name in ("attention_input", "mlp_input"):
                mix = getattr(block, mix_name)
                if mix is not None:
                    mixes[mix] = f"{mix_name}_weights"

            def record_router(_, args, result):
                _, weights, indices = result
                capture("router_indices", indices)
                capture("router_weights", weights)

            hook(block.mlp.gate, record_router)
            for stream in CONTROLLER_STREAMS:
                controller = getattr(block, f"{stream}_message_gate", None)
                if controller is not None:
                    hook(controller, lambda _, args, out, stream = stream: capture(f"controller_{stream}", out))
            hook(block, lambda _, args, out, idx = layer_idx: finish_visit(idx, out))

        logits = model(input_ids = input_ids, use_cache = False).logits

    if visit != len(schedule):
        raise RuntimeError(f"Expected {len(schedule)} visits, captured {visit}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Reference produced nonfinite logits")
    capture("input_ids", input_ids)
    capture("logits", logits)
    save_file(values, destination / "output.safetensors")
    print(f"Saved {visit} visits and logits for {input_ids.shape[-1]} tokens to {destination}", flush = True)


def measure_ppl(model, tokens, chunk_limit, batch_size):
    total_nll = 0.0
    targets = 0
    chunks = [chunk for chunk in tokens.split(512, dim = -1)[:chunk_limit] if chunk.shape[-1] > 1]
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset:offset + batch_size]
        # Batch independent chunks to amortize expert transfers. Score each
        # chunk separately so the full-vocabulary logits do not grow with batch.
        full_chunks = [chunk for chunk in batch if chunk.shape[-1] == 512]
        groups = [torch.cat(full_chunks)] if full_chunks else []
        if batch[-1].shape[-1] != 512:
            groups.append(batch[-1])
        for input_ids in groups:
            hidden = model.model(input_ids = input_ids, use_cache = False).last_hidden_state
            for states, chunk in zip(hidden, input_ids, strict = True):
                logits = model.logit_softcap(model.lm_head(states[:-1]).float())
                labels = chunk[1:].to(logits.device)
                total_nll += F.cross_entropy(logits, labels, reduction = "sum").item()
                targets += labels.numel()
        print(f"WikiText-2 progress: {offset + len(batch)}/{len(chunks)} chunks, {targets} targets", flush = True)
    if not targets or not math.isfinite(total_nll):
        raise RuntimeError(f"Invalid reference perplexity: NLL={total_nll}, targets={targets}")
    return math.exp(total_nll / targets), targets


@torch.inference_mode()
def main():
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("checkpoint", type = Path)
    parser.add_argument("--output", type = Path,
                        default = Path(__file__).resolve().parents[1] / "data" / "inkling2")
    parser.add_argument("--device", type = torch.device, default = torch.device("cuda:0"))
    parser.add_argument("--resident-expert-layers", type = int, default = 4)
    parser.add_argument("--ppl-batch-size", type = int, default = 8)
    parser.add_argument("--ppl-chunks", type = int, help = "Limit WikiText-2 chunks for a smoke run")
    parser.add_argument("--skip-ppl", action = "store_true")
    parser.add_argument("--ppl-only", action = "store_true")
    args = parser.parse_args()
    if args.skip_ppl and args.ppl_only:
        parser.error("--skip-ppl and --ppl-only are mutually exclusive")
    if args.ppl_chunks is not None and args.ppl_chunks < 1:
        parser.error("--ppl-chunks must be at least 1")
    if args.ppl_batch_size < 1:
        parser.error("--ppl-batch-size must be at least 1")

    config = hf.Inkling2LoopConfig.from_pretrained(args.checkpoint).text_config
    if not 0 <= args.resident_expert_layers <= config.num_hidden_layers:
        parser.error("--resident-expert-layers must be between 0 and the physical layer count")
    # The BF16-expanded text weights exceed 24 GB. CPU-back the remaining experts
    # and let Accelerate move them to the GPU when their physical layer is visited.
    device_map = {"": str(args.device)}
    if args.device.type == "cuda":
        for layer_idx in range(args.resident_expert_layers, config.num_hidden_layers):
            device_map[f"model.layers.{layer_idx}.mlp.experts"] = "cpu"

    print(f"Loading BF16 reference from {args.checkpoint}", flush = True)
    model, loading_info = Inkling2LoopForCausalLM.from_pretrained(
        args.checkpoint, config = config, dtype = torch.bfloat16, device_map = device_map,
        attn_implementation = "eager", experts_implementation = "eager", output_loading_info = True,
    )
    for kind in ("missing_keys", "mismatched_keys", "conversion_errors", "error_msgs"):
        if loading_info.get(kind):
            raise RuntimeError(f"Invalid reference checkpoint ({kind}): {loading_info[kind]}")
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split = "test")
    tokens = tokenizer("\n\n".join(dataset["text"]), add_special_tokens = False,
                       return_tensors = "pt").input_ids.to(args.device)
    if not args.ppl_only:
        if tokens.shape[-1] < 2048:
            raise RuntimeError("WikiText-2 has too few tokens for the golden prompts")
        for n in (64, 2048):
            capture_prompt(model, tokens[:, :n].contiguous(), args.output / str(n))
    if not args.skip_ppl:
        ppl, targets = measure_ppl(model, tokens, args.ppl_chunks, args.ppl_batch_size)
        print(f"WikiText-2 PPL (512-token chunks, {targets} targets): {ppl:.6f}", flush = True)


if __name__ == "__main__":
    main()
