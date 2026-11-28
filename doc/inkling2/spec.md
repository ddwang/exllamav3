# Spec: Inkling 2 Mini support in ExLlamaV3

As of 2026-11-21.

## 1. Goal and scope

When this is done, stock ExLlamaV3 (a branch off `dev`) converts the official `thinkingmachines/Inkling-2-Mini` checkpoint with `convert.py`, loads it on one 24 GB Ada card (RTX 4090), and generates text whose next-token predictions match the reference closely (thresholds in section 5). It works through TabbyAPI with thinking and tool calls.

Why: the target user runs coding agents locally on an RTX 4090. Today the only way to run this model there is llama.cpp, at 54 to 69 tok/s. Basalt reaches 338 tok/s, but only on Blackwell cards.

**In scope (phase 1)**

- Architecture `inkling2_loop` (`Inkling2LoopForConditionalGeneration`), text only.
- Conversion from the official mixed NVFP4/MXFP8 checkpoint to EXL3 at 3 to 5 bpw.
- Correct looped execution, cache layout, attention variants and MoE routing.
- Chat template, thinking-effort control and tool-call format, so TabbyAPI serves it.

**Later phases (not now)**

- Image input (vision encoder plus projector).
- The DSpark speculative drafter shipped with the release (`mtp.safetensors`).
- Inkling 2 Small (594B) and multi-GPU tensor parallelism.
- Native FP4 kernels. The 4090 has no FP4 tensor cores, so EXL3's trellis kernels are the path.

## 2. Model architecture (what to implement)

Ground truth is HF transformers `models/inkling2_loop/modeling_inkling2_loop.py` (`HF:` below), cross-checked against llama.cpp `src/models/inkling2.cpp` + `inkling2-loop.cpp` (`LL:`/`LLL:`). Line numbers are from transformers @046bdb8 and llama.cpp @690b87d. Where this spec and the reference disagree, the reference wins: fix the spec.

### 2.1 Config (`config.json` → `text_config`)

| Key | Value | Meaning |
|---|---|---|
| `hidden_size` | 2304 | residual width D |
| `num_hidden_layers` | 24 | physical layers (weight sets) |
| `num_attention_heads` / `num_key_value_heads` / `head_dim` | 24 / 8 / 128 | GQA, same on SWA and global layers |
| `local_layer_ids` | all except 5, 11, 17, 23 | SWA layers; 5/11/17/23 are global |
| `sliding_window_size` | 1024 | keys including the current token |
| `d_rel` / `rel_extent` | 16 / 1024 | relative-bias rank and reach |
| `qk_l2_clip_threshold` / `rel_l2_clip_threshold` | 22.627 / 8.0 | L2 clip on q, k and r |
| `log_scaling_n_floor` / `log_scaling_alpha` | 8192 / 0.1 | τ length scaling (global layers) |
| `sconv_kernel_size` | 4 | causal depthwise short conv |
| `n_layers_per_attn_res_block` | 6 | attention-residual block size |
| `n_routed_experts` / `num_experts_per_tok` / `n_shared_experts` | 128 / 8 / 0 | MoE |
| `intermediate_size` | 1152 | per-expert FFN width |
| `mlp_gate_softcap` / `mlp_up_softcap` / `route_scale` | 4 / 25 / 8 | SwiGLU softcaps, router scale |
| `final_logit_softcapping` | 30 | `30·tanh(z/30)` |
| `vocab_size` / `unpadded_vocab_size` | 201024 / 200058 | drop logits ≥ 200058 |
| `loop_config` | core 6..17, 3 passes, `gate_rank` 64 | looped core |
| `eos_token_id` (top level, not in `text_config`) | 200006 | `<\|content_model_end_sampling\|>` |

No RoPE anywhere (LL:59-60). The config nests `text_config` inside a multimodal wrapper; the loader must read it from there.

**Embedding:** `x = RMSNorm(embed[id])` with weight `embed_norm`, eps 1e-6 (`Inkling2LoopNormedEmbedding`, HF:1240-1246). Block E is this *normed* embedding.

### 2.2 Visit schedule and caches

```
visits: L0..L5 | L6..L17 (pass 1) | L6..L17 (pass 2) | L6..L17 (pass 3) | L18..L23   = 48 visits
slot(ip, p) = ip                         for p == 1 or ip outside 6..17
            = 24 + (p-2)*12 + (ip-6)     for loop layers on pass p >= 2          (HF:1354-1357, LLL:24-31)
```

- **Each slot has its own KV cache and its own 4 conv states.** Only the weights are shared. That is 48 KV slots and 192 conv states per sequence, with nothing shared across passes (HF:1405, LLL:65-69).
- **Every pass restarts from the prelude output.** Passes 2 and 3 start again from the output of L0..L5 and its block list, not from the previous pass's output (HF:1378, 1397-1402; LLL:88-98; vLLM loop.py:353). The previous pass only feeds in through *messages* (2.4).
- **The prelude block list after L5 holds only [E]** (`num_pre_loop_blocks = 1`). L6 then pushes the L0..L5 partial as B1, which is the same in every pass, so it can be computed once and reused.

### 2.3 Attention residuals (`attn_res`)

The residual stream is not a plain running sum. Each sublayer's input is a learned attention over earlier block states.

```
Mix(blocks, partial, q):  S = rms_noγ(stack(blocks..., partial))          # eps 1e-6, keys = values = S
                          out = softmax_over_sources(q · Sᵀ / sqrt(2304)) · S     # per token, fp32   (HF:828-853, LL:179-192)
```

- **Blocks** (HF:886-910, LL:380-385):
  - Layer 0 pushes the embedding after its learned RMS norm as block E (HF:1240-1247).
  - At each layer with `l % 6 == 0`, the incoming partial sum becomes a new block, and the partial restarts as that layer's attention output. Otherwise `partial += attn_out`.
- **Layer recipe:**
  - `a = Mix_attn(blocks, x)`
  - `p = attn(a)` if `l % 6 == 0`, else `x + attn(a)`
  - `out = p + MLP(Mix_mlp(blocks, p))`
- **Learned queries:**
  - `attn_queries.i` belongs to layer **i+1**, because layer 0 has none (an index shift; CM:405-409).
  - On global layers (`attn_queries.{4,10,16,22}`) it is [3, 2304], giving separate q/k/v inputs. Otherwise it is [2304].
  - `mlp_queries.i` belongs to layer i.
  - `output_query` drives the final mix: blocks [E, B1, B2_last, B3_last] plus the partial of L18..L23, then `norm` (weighted RMS) → `unembed` → softcap 30 (HF:1442-1443, 1534-1535).

### 2.4 Cross-pass messages and controllers (passes 2 and 3)

For loop layer `j = ip − 6`:

- **Bank:** the previous pass's block B2 (sum of L6..L11) plus its final partial (L12..L17), i.e. `block_states[num_pre+1:]` (HF:1400).
- **Messages:** `msgs = AttnResMix(bank, Q[j])` with `Q[j]` of shape [4, D]. That gives one message each for the q, k, v and mlp streams (HF:145-173, 1407). `Q[j]` = `[q[2j], kv[2j], kv[2j+1], q[2j+1]]`, taken from the top-level tensors `middle_cycle_cross_pass_queries` and `middle_cycle_cross_pass_kv_queries` (each [24, 2304] fp32; CL:823-850).
- **Controllers** (HF:79-96, LL:241-249). In HF, `W_down` runs in model dtype (bf16), and the forget/gain path runs in fp32:

  ```
  g   = W_down · [rms_noγ(h); rms_noγ(m)]          # down [64, 4608]
  out = (1 − tanh(W_forget·g)) ⊙ h + tanh(W_gain·g) ⊙ m     # forget/gain [2304, 64]
  ```

  - They apply to the q, k and v attention inputs (`controllers.attn` is the q stream), before those inputs' norms.
  - `controllers.mlp` applies to the MLP input after its mix, before `mlp_norm` (HF:961-967, 1115-1119, 1143-1144).
  - On SWA loop layers this means q, k and v get *different* inputs, each normed separately by `attn_norm` (LL:313-316).

### 2.5 Attention block

All projections are plain full-rank linears; the `_du`/`_dv` suffixes are naming only. Shapes: `wq_du` [3072, 2304], `wk_dv`/`wv_dv` [1024, 2304], `wo_ud` [2304, 3072], `gate_attn` [3072, 2304], `wr_du` [384, 2304], `attn_sink_proj` [24, 2304].

```
L2clip_T(x) = x · min(1, T / (‖x‖ + 1e-6))                     # per head vector
τ(pos)      = 1 + 0.1 · ln(max(1, (pos+1)/8192))                # global layers only   (HF:205-220)

q = L2clip_22.63(q_scale ⊙ Wq·hq)          [× τ on global layers]
k = L2clip_22.63(sconv_k(Wk·hk))
v = rms_noγ(sconv_v(Wv·hv))                                     # eps 1e-6
r = L2clip_8(rel_scale ⊙ Wr·hq)            [× τ on global]      # [24 heads, 16]
bias[q,k] = (r · rel_logits_proj)[pos_q − pos_k]  if 0 ≤ d < 1024 else 0     # proj [16, 1024]   (HF:239-270)
s = Wsink·hq                                                    # one sink logit per head per query token
P = softmax([qkᵀ/√128 + bias + mask , s]) ; drop the sink column (zero value vector)   (HF:132-135, 619)
o = sconv_o(Wo · (σ(Wgate·hq) ⊙ (P·v)))                         # attn_sconv over 2304   (HF:540-543)
```

- **Inputs:** `hq`, `hk` and `hv` are normed by `attn_norm` on SWA layers. On global layers they are normed by `q_input_norm`, `k_input_norm` and `v_input_norm`, which is why only 20 layers have `attn_norm`.
- **Mask:** SWA covers 1024 keys including the current token, i.e. vLLM window (1023, 0). Global layers have no window, but the relative bias still stops at d = 1024.
- **Sinks** are per token and per head, so ExLlamaV3's per-head `AttnArgs.sinks` cannot carry them (3.3). Fold them into the bias as llama.cpp does (LL:357-369): softmax over `[logits, s]` with a zero-value sink equals the plain softmax over the logits minus `s`, with the sink's mass handled as an extra key of logit 0. **Subtract `s` from every key's logit, including keys at d ≥ 1024 on global layers where the relative bias is 0.** llama.cpp pads the table with a zero column for those keys and subtracts from all of it. Reading "bias = 0 beyond 1024" literally drops the sink there.
- **Order inside attention:** the K and V short convs run between `Wk`/`Wv` and the k L2 clip / v norm, before the cache write. `v` is RMS-normed per head (dim 128, no γ). The dynamic conv on global layers also needs the normed k/v input `hk`/`hv`.

**Short convs.** Causal and depthwise, kernel 4, state = the last 3 inputs. Each slot has four: K (1024), V (1024), attention output (2304) and MoE output (2304).

- **Static:** `y = (conv(x) + x) / √5`. The weight is [C, 1, 4] in PyTorch conv1d order, so tap 3 is the current token (HF:328-393).
- **Dynamic** (global-layer K/V, the 4 layers with `k_sconv.static_w`):

  ```
  y = (Σ_lag (static_w[lag,c] + Wp(h)[head·4+lag]) · x[t−lag] + x) / 3
  ```

  `static_w` is [4, C] with lag 0 = current token. `weight_proj` [32, 2304] is 8 heads × 4 taps, applied to the normed k/v input (HF:396-455).

### 2.6 MoE

- **Input:** `h = mlp_norm(controller_mlp(Mix_mlp(...)))`.
- **Router** (fp32; HF:1152-1172, LL:397-410):

  ```
  s   = sigmoid(W_g · h)
  idx = top8(s + gate.bias)                 # bias only selects experts
  w   = s[idx] / (Σ s[idx] + 1e-20) · 8
  ```

- **Expert:**

  ```
  g, u = split(W13ᵢ · h)                    # W13 rows INTERLEAVED: row 2i = gate i, row 2i+1 = up i
  act  = 4·tanh(g/4) · σ(g) · 25·tanh(u/25) # softcapped SwiGLU variant, as transcribed from HF:751-807
  y    = Σ wᵢ · W2ᵢ · act                   # accumulate fp32
  ```

  σ takes the **raw** `g`, not the capped one (HF:760-773; its docstring says "the sigmoid sees the raw gate"). There is no shared expert.
- **mlp_sconv:** the MoE output then passes through `mlp_sconv` before being added to the residual.

### 2.7 Source weight formats (dequantize on load)

There is no BF16 release of the experts. The release's own serving stack runs W4A4; HF and llama.cpp run dequantized weights, and so will we.

| Layers | Tensors | Format | Dequant |
|---|---|---|---|
| 0–19 | `w13_weight` U8 [128, 2304, 1152], `w2_weight` U8 [128, 2304, 576] | NVFP4: 2 E2M1 codes per byte, even column in the low nibble; `_scale` E4M3 per 16 cols; `_amax` F32 [128]; `_outer_scale_denominator` F32 [1] | `W = E2M1(code) · E4M3(scale[e,r,c/16]) · amax[e] / denom` (CL:772-820) |
| 20–23 | `w13_weight` E4M3 [128, 2304, 2304] with `_scale` U8 [128, 2304, 72]; `w2_weight` E4M3 [128, 2304, 1152] with `_scale` U8 [128, 2304, 36] | MXFP8, block 32 | `W = e4m3 · 2^(s−127)` (CL:810-812). HF computes s = 255 as `exp2(128)` (inf), not NaN; it never occurs in valid weights |
| all | dense projections, norms, controllers, queries | BF16 / F32 | as is |

E2M1 code table: {0, 0.5, 1, 1.5, 2, 3, 4, 6} and their negatives. `hf_quant_config.json` lists which tensors are in which group; read it rather than hard-coding layer ranges.

### 2.8 Tokenizer and chat template

- **Tokens:**
  - No BOS. eos 200006 `<|content_model_end_sampling|>`; pad 199999.
  - 200000 user, 200001 model, 200002 system, 200003 tool, 200004 content_text, 200008 thinking, 200010 end_message, 200024 content_xml, 200049 invoke_tool_json.
- **Thinking effort:** a system message `Thinking effort level: <x>`, default 0.9, inserted before the first non-system message. The template accepts x in [0, 0.99] and also string levels such as `"high"`.
- **Thinking output:** `<|message_model|><|content_thinking|>…<|end_message|>`. There is no dedicated end-of-thinking token, and turns end with `<|end_message|><|content_model_end_sampling|>`. TabbyAPI's reasoning parser must split on these.
- **Tools:**
  - Declaration: `<|message_system|>tool_declare<|content_xml|>[specs json]<|end_message|>`
  - Call: `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`
  - Result: `<|message_tool|>NAME…`
- **No generation prompt:** the model emits `<|message_model|>` itself. Use the shipped `chat_template.jinja`; do not hand-write a template.

## 3. ExLlamaV3 integration plan

Paths and line numbers below are from ExLlamaV3 `dev` at `bf4474e` (2026-11-21, version 1.6.7). Re-check them before editing.

### 3.1 New and changed files

| File | Change |
|---|---|
| `exllamav3/architecture/inkling2.py` (new) | `Inkling2LoopConfig` (`arch_string = "Inkling2LoopForConditionalGeneration"`, `config_key = "text_config"`) and `Inkling2LoopModel`; tensor prefix `model.llm.` |
| `exllamav3/architecture/architectures.py` | register the model in `ARCHITECTURES` |
| `exllamav3/modules/arch_specific/inkling2_*.py` (new) | the Inkling-specific modules in 3.2 |
| `exllamav3/modules/attention_fn/common.py`, `triton_paged.py` | relative-bias support (3.3) |
| `exllamav3/modules/block_sparse_mlp.py`, `block_sparse_mlp_routing.py` | softcapped SwiGLU activation (new index 4, CUDA ext too); reuse the `dots` router (3.4) |
| `exllamav3/modules/linear.py`, `modules/quant/fp16.py` | NVFP4 dequant on load; check that MXFP8 fits the existing E8M0 path (3.5) |
| `tests/…` | parity, kernel and E2E tests (section 5) |
| `README.md` | support-table row, only once parity passes |

Templates to copy from: `gpt_oss.py` (SWA/full split, sinks, biased router), `qwen3_5.py` / `qwen3_next.py` (fused `[E, 2I, H]` experts, output gate), `gemma3.py` / `gemma4.py` (`text_config`, NoPE, unweighted `v_norm`, final softcap), `lfm2.py` (`ShortConvState`), `kimi_linear.py` (separate q/k/v short convs).

### 3.2 Model structure: reuse the layer-map feature for the loop

ExLlamaV3 already supports running a physical module at several depths. `Config(layer_map=…)` (`model/config.py:127-133`) feeds `Model.prepare_layer_map` (`model/model.py:117-180`), and that gives every instance its own KV and recurrent cache (`cache/cache.py:166-184`; `params["layer_instance"]` in `model_ls.py:484,493`). Use it, set from the arch itself:

```python
layer_map = [*range(0, 6), *range(6, 18), *range(6, 18), *range(6, 18), *range(18, 24)]   # 48 instances
```

Check that this instance numbering produces the same cache slot for each visit as HF's `slot(ip, p)` (2.2). The numbering only has to be consistent with itself; it does not have to match HF's index.

Not every visit is a plain `TransformerBlock` call, though:

- **The residual stream is a set of block states, not one tensor.** Model it as a stream stack carried between modules, following the `ExpandStreams` / `HyperConnection` pattern in `modules/hyperconnections.py` (the `TransformerBlock(attn_hc=…, mlp_hc=…)` hooks). One custom block module, `Inkling2Block`, takes `(blocks, partial, bank)` in and out. It does the attn-res mixes, the controllers (pass ≥ 2, chosen by `params["layer_instance"]`) and the block push at `l % 6 == 0`.
- **Pass restarts and the bank:**
  - At the start of passes 2 and 3, the stream must reset to the saved prelude output. That is the block list after L5.
  - The previous pass's B2 and final partial must be kept as the bank.
  - Do this inside `Inkling2Block`: on layer 6 with `layer_instance ≥ 1`, swap the stream for the saved prelude state and build the bank from the previous pass. **Do not insert a separate boundary module into the layer map.** `prepare_layer_map` asserts that modules with a `layer_idx` are consecutive and treats a `layer_idx=None` module after the first layer as epilog (`model/model.py:139-149`, "Inner layers are not consecutive").
- **Final mix:** `output_query` + `norm` + `unembed` + softcap 30, with logits past 200058 dropped. The last `Linear` already supports `softcap`.
- **Short convs:** one recurrent module per layer instance holds all four conv states. Fuse them, because recurrent state is keyed by `(layer_idx, instance)` and separate conv submodules on one layer would collide (`cache/cache.py:178-184`).
  - **A model has one `recurrent_state_cls`** (`cache/cache.py:174`), keyed `(layer_idx, instance)` (`cache.py:180-184`). So if SWA visits use ring buffers (`SWAState`, see the next bullet), the ring and the four conv states must live in **one combined state class**, e.g. `Inkling2LayerState` holding the ring KV (SWA visits only) plus four conv buffers. Otherwise they collide. Decide this before M1: it fixes the module layout and whether M5's context target is reachable. Set `recurrent_state_cls` to that class and `caps["recurrent_states"] = True`.
  - **The K/V convs sit inside attention**, between `Wk`/`Wv` and the clip/norm, before the cache write (2.5). `Attention` has no hook there, so the conv state has to be reachable from inside the attention forward. Make it a custom attention module, or add a narrow hook.
  - The dynamic K/V conv on global layers needs its own kernel or a torch path.
  - The conv must be correct on prefill, single-token decode, and cache rollback (speculative rejection, prompt-cache reuse).
- **Bounded local KV for long context:** The current cache allocates `max_num_tokens` for every attention visit, including SWA. Give each of the 40 SWA visits physical KV storage proportional to its 1,024-token window, with slack for page boundaries, chunked prefill and supported rollback. Keep full paged history for the 8 global visits. Preserve absolute positions for relative bias and length scaling. Verify prompt-cache reuse and rollback after local eviction, including when a reused prefix needs its local KV restored or recomputed.
  - An existing starting point: `SlidingAttention` (`modules/sliding_attn.py:283`) is a ring-buffer SWA module whose state lives in the recurrent cache. `gpt_oss.py:84-102, 205-211` uses it for its SWA layers and plain `Attention` only for its full layers. Reusing or extending it is likely cheaper than teaching the paged cache per-layer capacities. It does not yet support the relative bias, per-token sinks or the K/V convs.
- **Known limits:** tensor parallelism is refused when a layer map is set (`model.py:731`), which is fine for phase 1 (one GPU). Layer-map blocks need consecutive `layer_idx` values, and non-block modules use `layer_idx=None`.

### 3.3 Attention

Global layers use `Attention` (`modules/attn.py:150`); SWA layers use `SlidingAttention` or its extension (3.2). Reuse what they already support:

- `rope_settings=None` (NoPE)
- output gate `key_g`
- `v_norm=RMSNorm(unweighted=True)`
- `sliding_window`: pass `1024 − 1`, as `gpt_oss.py` does, because the kernel keeps window + 1 keys. Check this against the reference mask.

**Do not use `key_sinks`.** `AttnArgs.sinks` must have shape `(n_q_heads,)` (`_prep_sinks`, `attention_fn/triton_paged.py:372`), and Inkling's sinks are per token and per head (`Wsink · hq`). Fold the sink into the relative-bias term instead, as llama.cpp does: subtract `s[q, h]` from every key's logit, including keys at d ≥ 1024 on global layers, and add one extra key with logit 0 and a zero value (2.5).

New work, in this order:

1. **Q/K/R L2 clipping and τ length scaling** in `Attention.project_qkv` / `finish_qkv` (`attn.py:640-743`). These are elementwise, so a torch implementation is fine to start.
2. **Learned relative bias.** No backend supports an additive logit bias today.
   - Add an `AttnArgs` field carrying the per-head, per-query table `T[q, head, 0..1023]` (shape [tokens, 24, 1024], from `r · rel_logits_proj`).
   - In every Triton paged kernel, add `T[q, h, pos_q − pos_k]` for `0 ≤ d < 1024` (and the folded sink term for every key) at each score site. These are `triton_paged.py:184, 302, 1004, 1439, 2392, 2416` and the quantized-cache `_qc` variants. Line 1439 has no `* scale`, so find all sites with a search for `scores =`, not from this list alone.
   - Write a torch reference first, as a standalone kernel test. It decides whether Inkling can use the fast paths at all.
   - Fallback if this blocks: a torch SDPA path with an explicit bias mask, restricted to prefill ≤ 8K and decode. It is slow but correct, and acceptable for milestone M2 only.
3. **Global-layer input norms:** `q_input_norm`, `k_input_norm` and `v_input_norm` replace `attn_norm`, with three separate mixed inputs.

### 3.4 MoE

Use `BlockSparseMLP` (`modules/block_sparse_mlp.py:131`):

- **Experts:** fused `[E, 2I, H]` experts.
  - `gate_up_interleaved=True` means row (output-feature) interleave with gate on even rows (`modules/linear.py:391-394`), which matches Inkling.
  - It is **only implemented in the MXFP4 `_blocks` branch**. The NVFP4 and MXFP8 load paths must add it, or de-interleave at load time.
- **Router:** reuse `router_type="dots"`, the same as `deepseek_v3.py:157-161`, with `key_e_score_bias="gate.bias"` and `routed_scaling_factor=8`.
  - `routing_dots` applies the selection bias through `_esb_h(cfg)` into `ext.routing_ds3_nogroup` (`block_sparse_mlp_routing.py:252-298`). That gives sigmoid, bias used only for selection, renormalise, × 8, which is Inkling's router.
  - Confirm the kernel's weight math against 2.6 with a unit test.
  - **`router_dtype=torch.float` is only allowed for `std`/`std_bias`** (`block_sparse_mlp.py:201`), and it raises with `dots`. The dots CUDA path picks top-8 from fp16 logits while HF uses fp32, so near-ties can pick different experts. Add a parity test of router top-8 against the golden dump. If it fails, add an fp32 option to the dots path.
- **Activation:** add `swiglu_softcap(g_cap = 4, u_cap = 25)` as **activation index 4**. Indices 0–3 are taken: silu, gelu, relu2, swiglu_oai. It goes in the CUDA ext fused-MoE kernels, not just Python, plus the torch fallback. `swiglu_oai`'s clamp hook (`block_sparse_mlp.py:415-430`) shows where.
- **`mlp_sconv`** runs on the MoE output, in the fused conv module from 3.2.
- **Calibration:** set `calibration_all_experts = True`.

### 3.5 Conversion (`convert.py`)

- **Dequantize on load:**
  - Add NVFP4 (E2M1 codes + E4M3 per-16 scales + per-expert `amax` / global `outer_scale_denominator`; formula in 2.7) next to the existing MXFP4 and fp8 paths in `modules/linear.py` (`_mxfp4_dequant` line 23, `apply_fp8_scales_inv_` line 168, `dequant_e8m0_blocks_` line 192).
  - `dequant_e8m0_blocks_` already handles an E4M3 scale grid as well as E8M0. So MXFP8 should fit as is, and NVFP4 needs only the E2M1 unpack plus the extra `amax[e] / denom` factor. Confirm both with a dequant test against HF's `core_model_loading.py`.
  - Check that dequantized NVFP4 values fit fp16 range (amax × E4M3 scale × 6). This hasn't been verified.
  - Support the packed in-VRAM path (`LinearFP16Packed` at `modules/quant/fp16.py:311`, `PackedSegment` at line 243) so conversion fits in 24 GB. The packed path also needs the `amax / denom` factor.
- **Calibration sees the loop.** `conversion/convert_model.py:1513` walks the physical `model.modules`, so by default calibration would see only pass 1. The Hessians for layers 6..17 must accumulate over all three passes, using activations produced by the real looped forward. Otherwise passes 2 and 3 are quantized for inputs they never see.
- **Precision rules:**
  - Keep in fp16/fp32 (not EXL3): router, mixes, controllers, query tensors, conv weights, sink, relative projections, norms.
  - Quantize to EXL3: expert W13/W2 (most of the 14.7 GiB) and the dense attention projections.
  - Default `lm_head` to 6–8 bpw.
- **Skip in phase 1:** vision and `mtp.safetensors`. They must not break loading (ignore their tensors).

## 4. Reference implementations

| Ref | What to use it for |
|---|---|
| [transformers `modeling_inkling2_loop.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py) | **Primary.** Readable Python forward; use it for golden activations |
| [transformers `configuration_inkling2_loop.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/configuration_inkling2_loop.py) | config semantics, loop schedule |
| [transformers `conversion_mapping.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/conversion_mapping.py), [`core_model_loading.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/core_model_loading.py) | tensor renames, query index shift, NVFP4/MXFP8 dequant, W13 interleave, vocab trim |
| [llama.cpp `src/models/inkling2.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2.cpp), [`inkling2-loop.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/inkling2-loop.cpp) | a second, compiled implementation: slot indirection, sink folded into bias, cache handling |
| [llama.cpp `conversion/inkling2.py`](https://github.com/ggml-org/llama.cpp/blob/master/conversion/inkling2.py) | conv tap order flips, dequant cross-check |
| [vLLM `models/inkling2/nvidia/loop.py`](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/loop.py) | production serving of the loop and the bank |
| [Basalt `docs/precision/inkling2.md`](https://github.com/jesdga95/basalt/blob/v0.5.5/docs/precision/inkling2.md) | reference PPL and KLD numbers to compare against |
| [HF checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `config.json`, `hf_quant_config.json`, `chat_template.jinja`, tokenizer |

Before writing kernels, build a **golden dump**. Run HF `Inkling2LoopForCausalLM` on a 64-token and a 2,048-token prompt, with hooks that save, per visit, the q/k/v after clip and conv, the relative-bias table, the sink logits, the attention output, the mix weights, the controller outputs, the router top-8 and the logits. Save them as `.safetensors` under `tests/` data (git-ignored), and test every new module against them.

## 5. Milestones and acceptance tests

Do the milestones in order. Each one ends with its tests passing; a milestone is not done on the agent's own judgement.

| # | Milestone | Done when |
|---|---|---|
| M0 | Golden reference | HF reference runs on the real checkpoint (BF16-dequantized experts) and the golden dump exists. HF wikitext-2 PPL (512-token chunks) recorded; Basalt reports 7.07 for this setup |
| M1 | Loads and runs unquantized | `Inkling2LoopModel` loads the dequantized FP16 weights; every per-module output matches the golden dump at rel. error ≤ 1e-2 (fp16) at all 48 visits; final logits top-1 agreement ≥ 99% vs HF on the 2,048-token prompt |
| M2 | Cache and decode correct | `tests/e2e/test_decode_consistency.py`: cached token-by-token decode equals the cache-free forward (top-1 identical over 256 tokens, KLD ≤ 1e-3); prompt-cache reuse and rollback tests pass, conv states included; passkey/needle at 32K found |
| M3 | Fast attention | relative-bias Triton kernels pass a kernel test against the torch reference (max abs logit error ≤ 1e-2) on paged decode, prefill, varlen and qc variants; M1 and M2 still pass on the Triton path |
| M4 | Quantized | `convert.py` produces 3.0, 4.0 and 5.0 bpw models within 24 GB VRAM; `eval/model_diff.py` vs the FP16 model gives mean KLD ≤ 0.02 at 4.0 bpw; `eval/ppl.py` within 3% of the HF PPL at 4.0 bpw |
| M5 | Usable on a 4090 | 4.0 bpw serves a single 131,072-token context on a 24 GB RTX 4090 with the display attached, including room to generate. Short-context decode reaches at least 100 tok/s. TabbyAPI serves chat with the shipped template, thinking effort and a tool call round-trip. |
| Stretch | 256K on a 4090 | Repeat the M5 long-context checks at 262,144 tokens on the same 4.0 bpw model and GPU. |

For each long-context run, prefill a prompt that leaves room for 256 generated tokens within the stated context limit. Generate through the end of that budget in the throughput run and run a separate retrieval check with a needle near the beginning. Configure one recurrent cache slot for these single-sequence runs. Report global and local cache precision, prompt and output token counts, peak GPU VRAM, prefill wall time, and decode tok/s at the tested length. The 100 tok/s threshold applies to short-context decode.

Report each milestone with the exact commands run and their output. Also state what was not tested.

M0 measured 8.855523 PPL on 310,930 scored tokens with the pinned BF16 Transformers reference. This used the Hugging Face WikiText-2 raw test split joined with blank lines and independent 512-token windows. Use the same corpus and scoring for the M4 comparison.

For M1, store the dequantized experts in FP16 and use the checkpoint's BF16 arithmetic for the forward comparison. A diagnostic using FP16 arithmetic against the BF16 dump reached 95.312% top-1 on the 64-token prompt and exceeded the activation tolerance. The parity thresholds apply to the BF16 arithmetic path.

The M2 eager runner recovered the passkey in a 32,768-token prompt and reused 32,512 prompt tokens on a repeat request with identical generated tokens. The one-slot cache shapes account for 2.474 GiB at 128K and 4.599 GiB at 256K with 8-bit global KV, BF16 local KV, and 256 tokens of rewind history. These are cache tensor allocations only.

The strict M2 decode comparison remains open. The default backend matched 253/256 top tokens at mean KL 0.001367192. Disabling BF16 reduced-precision GEMM accumulation produced 254/256 at 0.001068072. A cache-free control compared the same 256 positions in 320- and 384-token forwards and obtained 252/256 at 0.001474049 with default math. Both decode runs passed the exact rollback/restore comparison.

M3 uses a dedicated Inkling Triton path on CUDA. It applies relative bias and per-query sink logits without materializing the score matrix. It reads paged FP16 history and uncompanded packed KV directly, reusing the existing packed-plane readers. Synthetic attention comparisons pass for prefill, decode, split reductions, local windows, and 128K/256K decode, including packed 8-bit KV at 256K. Packed variable-length prefill also passes with unequal segment lengths. End-to-end parity remains open. The real 32K run recovered the passkey and reused 32,512 prompt tokens with identical repeat output. Triton cached decode matched 253/256 top tokens at mean KL 0.001136934. On the 2,048-token golden prompt, the two-pass Triton forward matched 98.779% of top tokens. The eager regression matched 99.414% but exceeded the intermediate-output tolerance.

The official checkpoint converted at 4.0 bpw with a 6 bpw head using 24 calibration rows of 512 tokens. Calibration covered all three core visits. On a display-attached RTX 4090, that checkpoint generated 256 tokens after a 130,815-token prompt with a one-slot 131,072-token cache. The generator reserves one cache position beyond the output budget. Global KV was 8-bit and local KV was BF16. Prefill took 251.6 seconds and decode reached 1.93 tok/s. A separate 130,815-token prompt with the passkey near its beginning recovered `640927`. Peak device memory across both requests was 20.995 GiB. The 1,024-token prompt baseline sustained 2.46 tok/s over 256 generated tokens. Source: `inkling2-reference/m5-128k-retry.log` and `inkling2-reference/m5-128k.log`.

TabbyAPI at `4728158` passed a local HTTP round-trip with the shipped template and the parser in `inkling2-reference/tabbyAPI-inkling2.patch`. The server rendered `low` as thinking effort 0.2 and `none` as 0. It returned a structured `lookup_code` call with `{"city":"Paris"}`. After receiving the tool result, its final reply was `ALPHA-724`. Stock TabbyAPI emitted the raw Inkling tool markers, so the test required the local patch.

The 4 bpw model passed both conversion quality gates. `eval/model_diff.py` compared the FP16-stored reference against EXL3 on 24 WikiText-2 rows of 512 tokens. Mean KL was 0.01129656 from the reference to EXL3 and 0.01120422 in reverse. Top-token agreement was 94.98%. The 6 bpw output head and all 48 layer visits were included. `eval/ppl.py` measured PPL 8.882542 over the same 310,930 WikiText-2 targets as the BF16 reference, an increase of 0.305% from 8.855523.

The non-graph single-token runtime reached 4.25 tok/s for 256 outputs from a 1,024-token prompt with a separate GPU evaluation running. Expert routing and grouped projections stay on the GPU. The decode path also fuses the expert softcap, recurrent convolution, and stream mixing. The optional CUDA graph matched logits exactly in a full-checkpoint, 12-token comparison across the 2,048-token split boundary. It sustained 61.64 tok/s over 256 outputs after a 1,024-token prompt on the 4090. The 100 tok/s target remains open. Source: `inkling2-reference/m5-full-graph-parity.log` and `inkling2-reference/m5-short-graph.log`.

### Local acceptance commands

Run these from the ExLlamaV3 checkout. The two environments use different Torch builds. The golden dump uses the pinned Transformers checkout and its BF16 experts.

```powershell
$r = '<reference-dir>'
$py = "$r\exllama-venv\Scripts\python.exe"
$env:PYTHONPATH = "$r\torch-extensions\exllamav3_ext"
$env:OMP_NUM_THREADS = '8'

& "$r\venv\Scripts\python.exe" tests/tools/dump_inkling2_reference.py "$r\checkpoint"
& "$r\venv\Scripts\python.exe" tests/tools/dump_inkling2_reference.py "$r\checkpoint" --ppl-only --ppl-batch-size 32
& $py -m pytest -q -s --slow --models "$r\models.local.yaml" tests/parity/test_inkling2.py
& $py -m pytest -q -s --slow --models "$r\models.local.yaml" tests/e2e/test_inkling2_cache.py
& $py -m pytest -q tests/kernels/attention/test_inkling2_attention.py tests/cache/test_inkling2_state.py
& $py convert.py -i "$r\checkpoint" -w "$r\m4-4bpw-work" -o "$r\m4-4bpw" -b 4 -cr 24 -cc 512 -cpi 0
& $py eval/model_diff.py -ma "$r\checkpoint" -mb "$r\m4-4bpw" -r 24 -l 512
& $py eval/ppl.py -m "$r\m4-4bpw" -t "$r\m4-wiki2-reference-rows.safetensors" -r 609 -nw -chunk_size 512
& $py tests/tools/benchmark_inkling2_context.py "$r\m4-4bpw" --context 131072 --skip-short
& $py tests/tools/benchmark_inkling2_context.py "$r\m4-4bpw" --context 4096 --short-only --decode-graph
& $py tests/tools/benchmark_inkling2_context.py "$r\m4-4bpw" --context 262144 --retrieval-only
```

The fixed-tile matrix multiplication experiment passed the cached decode KL limit at 0.0009643 and matched 252 of 256 top tokens. The strict test still fails. The 3 bpw process exited with Windows error `0xc0000005` in `python313.dll` after checkpointing the first 10 decoder layers. The 5 bpw build finished compiling all three shards on the 4090 with the same calibration settings and a 6 bpw head. The first 3 bpw resume reached the checkpoint for module 15, then stopped after the concurrent tests exhausted VRAM. The second resume finished in isolation. All three checkpoint indexes and shard boundaries verified. The 3, 4, and 5 bpw models occupy 11.17, 14.29, and 17.40 GB on disk respectively. See `inkling2-reference/m4-5bpw.log` and `inkling2-reference/m4-queue.log`.

The single-query attention kernel now shares each KV tile across its query group. A packed 8-bit synthetic test at 262,144 positions reduced the global attention kernel from 7.73 to 2.45 ms using 32 splits. The maximum observed difference from the eight-split output was 0.000031. This is one synthetic layer. Full-checkpoint 256K generation and the new short-context throughput still need measurement.

For the pass-by-pass comparison, the evaluator ran the same epilogue and output head after forcing the loop to exit following each core pass. Mean KL from the FP16-stored reference to 4 bpw was 0.01249039 after pass 1, 0.01762559 after pass 2, and 0.00895284 after pass 3 on the same eight WikiText-2 rows of 512 tokens. The full 24-row gate result is reported above. Source: `inkling2-reference/m4-per-pass-kl.log`.

The native CUDA SwiGLU softcap uses the packed W13 trellis directly and retains FP32 routing weights. The 48 cooperative MoE kernel tests passed, including the packed projection and native activation test. On four layers from the 4 bpw checkpoint, the native projection's worst relative difference from the grouped path was 0.31% over 12 inputs per layer. In that run the native path took 176–182 microseconds per layer and the grouped path took 151–170 microseconds, with other GPU jobs active. The native path is opt-in. The 48-visit reduced fixture matched all 12 tokens between native eager decode and native CUDA graph replay. Source: `inkling2-reference/m5-native-experts.log` and `inkling2-reference/m5-native-graph-fixture.log`.

A follow-up reference arithmetic experiment used fixed-size projection tiles, per-token normalization, consistent convolution and routing reductions, and BF16 global cache storage. It matched all 256 cached output positions at mean KL 0 and preserved exact rollback. That arithmetic is integrated for the raw CUDA model. The integrated cached-decode test passed at 256/256 top tokens and mean KL 0 after restoring the checkpoint interleave for eager projections and using the deterministic projection for the raw CUDA path. Rollback and restore matched exactly. See `inkling2-reference/m2-stable-norm-256.log` and `inkling2-reference/m2-production-rerun.log`.

The two BF16 Transformers golden dumps used the same pinned checkpoint and Transformers revision, with Torch 2.11/cu128 and four GPU-resident expert layers in the original run and Torch 2.14/cu130 with host-backed experts in the diagnostic run. Their logits picked the same top token at 63 of 64 and 2,022 of 2,048 positions. The strict 2,048-token golden gate is still open.

The 256K generation run allocated one 262,144-token cache with 8-bit global KV and BF16 local KV. The 261,887-token prompt prefilled in 551.18 seconds and generated all 256 tokens at 11.88 tok/s with CUDA graphs disabled. The Torch allocator peaked at 19,698 MiB reserved during this request. The device-wide peak was 22,088 MiB (21.57 GiB). The separate passkey request took 547.99 seconds of prefill and produced 16 tokens at 11.66 tok/s. It ended during the model's preamble, before a passkey appeared. The retrieval-only repeat used the same 261,887-token prompt and a 64-token answer budget. It recovered `640927` after 566.14 seconds of prefill, decoded at 11.85 tok/s, and peaked at 24,563.5 MiB (23.99 GiB) device-wide. Torch reserved 19,698 MiB. Both generation and retrieval now pass at 256K. See `inkling2-reference/m5-256k-retrieval-retry.log`. Source: `inkling2-reference/m5-256k.log`.

The checkpoint has 40 NVFP4 and eight MXFP8 expert tensors. The largest NVFP4 magnitude bound from the checkpoint's scales was 0.851563, comfortably within FP16 range. Every value in the four sampled expert tensors from layers 0 and 14 survived BF16 to FP16 storage and back to BF16 exactly. Source: `inkling2-reference/m1-expert-storage.log`.

The latest isolated short-context benchmark used a 1,024-token prompt and generated all 256 tokens at 64.04 tok/s with the opt-in CUDA graph. Device-wide peak memory was 16.32 GiB. The full checkpoint also matched all 12 tokens with mean KL 0 across the 2,048-token split change, with zero rewind history. The spec's 100 tok/s gate remains open. See `inkling2-reference/m5-short-graph-current.log` and `inkling2-reference/m5-full-graph-current.log`.

The updated 128K CUDA graph run used the same 130,815-token prompt and generated 256 tokens at 64.33 tok/s after 239.79 seconds of prefill. A separate 130,815-token prompt recovered `640927`, with 242.40 seconds of prefill and 66.82 tok/s over the 64-token retrieval response. Torch reserved at most 17,542 MiB (17.13 GiB). The device-wide peak returned by CUDA was 24,563.5 MiB for the two requests. The original 128K run recorded a device-wide peak of 20.995 GiB under its desktop workload. See `inkling2-reference/m5-128k-graph.log`.

The final kernel regression run passed all 78 tests. The latest 2,048-token golden comparison obtained 99.121% top-token agreement in eager mode and 98.438% in the deterministic Triton mode. Both exceeded the permitted error on some intermediate outputs, so the M1 and M3 end-to-end gates stay open. A replay of the earlier eager implementation on the current stack reached 98.828% on the same 2,048-token fixture. See `inkling2-reference/m1-restored-layout.log`, `inkling2-reference/m1-original-code.log`, and `inkling2-reference/m3-production-parity.log`.

The production 32K regression recovered `640927`, reused 32,512 of the repeated prompt's 32,768 tokens, and produced an identical continuation. The run completed in 278.37 seconds. The 256-token cache and rollback test passed separately. See `inkling2-reference/m2-production-32k.log` and `inkling2-reference/m2-production-rerun.log`.

The final short-context checks used `--context 4096 --short-only --decode-graph --warmup`. They first ran a separate 768-token prompt for 32 generated tokens to capture and warm the matching graph, then timed a fresh 1,024-token prompt with a 256-token output budget. The default grouped path delivered 100.95 tok/s. Two runs with `EXL3_INT8_GEMV=0` delivered 101.31 and 102.64 tok/s. Peak device memory was 16.32 GiB or lower. The measured cold runs are listed above. The final 81 kernel regressions passed, and the full-checkpoint graph matched all 12 tokens and mean KL 0 across the 2,048-token split change with zero rewind history. See `inkling2-reference/m5-final-warm-default.log`, `inkling2-reference/m5-final-warm-fp16-1.log`, `inkling2-reference/m5-final-warm-fp16-2.log`, `inkling2-reference/m5-final-graph-parity.log`, and `inkling2-reference/m3-final-kernels.log`.

## 6. Risks, open questions and rules

**Risks**

- **Relative bias in every attention kernel** is the biggest piece of work, and it touches shared code all models use. Keep it behind an `AttnArgs` field that defaults off, and show that the other models' tests and parity checks are unchanged.
- **Calibrating the loop:** if the Hessians cover only pass 1, the quantized model may look fine on short prompts and drift later. Measure KLD per pass, not only at the end.
- **W4A4 vs dequantized:** the release was trained and served W4A4. A dequantized BF16 forward is what HF and llama.cpp do, but small differences from the official numbers are expected. Compare against HF, not against Thinking Machines' benchmarks.
- **VRAM on a 4090 with a display:** Budget 13-15 GiB for the 4 bpw model. For a single sequence, 8-bit K and V including FP16 scales use about 12.75 GiB at 128K and 25.50 GiB at 256K if all 48 visits allocate full history. With bounded SWA storage, the theoretical cache payload is about 2.21 GiB at 128K and 4.33 GiB at 256K before page and rollback slack. Measure peak GPU VRAM during prefill and decode with the desktop running. Include recurrent state, temporary tensors, and allocator overhead in the measured budget. Prefer in-kernel dequantization for the quantized-cache path to avoid full-length FP16 K/V temporaries.
- **Upstream churn:** ExLlamaV3 `dev` moves daily. Rebase often, and keep changes to shared files small.

**Open questions (answer from the references, then record the answer here)**

- **Resolved, `gate_up_interleaved`:** row interleave, gate on even rows (`linear.py:391-394`), matching Inkling, but implemented only in the MXFP4 branch (3.4).
- **Resolved, sinks:** `AttnArgs.sinks` takes only `(n_q_heads,)` (`triton_paged.py:372`); fold the per-token sink into the bias term (3.3).
- **Resolved, SWA cache allocation:** The current cache constructor passes the full `max_num_tokens` to each layer-map instance (`exllamav3/cache/cache.py:168`). Sliding-window attention limits reads. Bounded physical KV storage is additional work for M5 (3.2).
- **Resolved, expert activation:** σ takes the raw `g` (HF:760-773).
- **Decided, recurrent layout:** Use one combined layer state per visit for the four short convs and, on local visits, the bounded KV ring. Reuse the geometry and checkpoint convention of `SlidingAttention`. Allocate paged KV only for the eight global visits. Use the convs' recorded history to reverse speculative writes and restore or replay a checkpoint for earlier rewinds.
- **Resolved, routing:** The CUDA top-k kernel uses biased sigmoid only for selection and renormalizes the unbiased scores. It rounds logits, bias and output weights to FP16. On 49,152 router inputs reconstructed from the 2,048-token golden dump, FP32 selection reproduced every HF top-8 set. Simulating FP16 rounding of logits and bias changed 82 sets. Use FP32 selection for the Inkling parity path and verify the optimized implementation against these fixtures.

**Rules for the agent**

- Work on a branch off `dev`. Do not push or open a PR until M4 passes, and ask first.
- Follow the repo's style (keyword arguments with spaces, `@override`, comments on why the code differs from HF) and `tests/README.md` (markers, `device` fixture, roles from `models.yaml`, no hard-coded paths).
- Don't change behaviour for other architectures. Any shared-file edit comes with a test showing the old path is unchanged.
- Don't touch the README until parity passes.
- The source weights are Apache-2.0 (Thinking Machines Lab). Don't commit weights or golden dumps.
- Never report a milestone as done without the test output that proves it.
