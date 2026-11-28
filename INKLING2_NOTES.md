# Inkling 2 Mini in ExLlamaV3: status notes

Work stopped on 2026-11-28. This branch is a snapshot, not a finished port. It was never submitted upstream.

## What is here

- `Inkling2LoopForConditionalGeneration` (thinkingmachines/Inkling-2-Mini): architecture, loop-aware conversion,
  NVFP4/MXFP8 expert dequantization, recurrent and KV cache state, relative-bias Triton attention, an opt-in
  CUDA decode graph, and opt-in fused prefill and cooperative MoE kernels.
- Based on upstream `dev` at `2d79ab55`. The pre-rebase state was based on `bf4474e6`.
- Tests: `tests/parity/test_inkling2.py`, `tests/e2e/test_inkling2_cache.py`,
  `tests/kernels/attention/test_inkling2_attention.py`, `tests/cache/test_inkling2_state.py`,
  `tests/conversion/test_inkling2_conversion.py`, and additions to `tests/kernels/moe/test_moe_coop.py`.
- Tools: `tests/tools/dump_inkling2_reference.py` (HF golden dump), `tests/tools/benchmark_inkling2_context.py`.

## Upstream context when work stopped

- No Inkling support in upstream `dev` or `master`.
- Upstream PR #621 (open, unreviewed): conversion and full-sequence forward only, no KV cache, so no generation.
  Its author has published EXL3 quants. Whether this branch can load them was never checked.
- Upstream issue #617 tracks the request.

## Measured on an RTX 4090, rebased code, 2026-11-27/28

- Fast suites: 99 passed.
- Cached decode: 256/256 top-token matches against the cache-free forward, mean KL 0.
- 32K retrieval: passkey recovered, 32,512 prompt tokens reused on the repeat request.
- Golden parity, eager attention (BF16 and FP16 expert storage): bit-identical to the HF dump.
- 4 bpw model, 64 generated tokens, identical output across eager, Triton and graph paths:

  | Prompt | Eager prefill / decode | Triton prefill / decode | Triton + graph decode |
  |---|---|---|---|
  | 12K | 5.4 s / 12.4 tok/s | 2.7 s / 15.2 tok/s | 88.7 tok/s |
  | 49K | 31.8 s / 12.6 tok/s | 9.9 s / 15.3 tok/s | 99.4 tok/s |

  Eager used about 3 GB more VRAM. The decode graph requires the Triton path.
- Earlier results (2026-11-21/22, pre-rebase, not rerun): 128K and 256K generation and retrieval on 24 GB,
  4 bpw mean KL 0.0113 and perplexity +0.3% against the BF16 reference, TabbyAPI tool-call round trip with a
  local TabbyAPI patch.

## Triton parity is at the reference's noise floor

On the unquantized checkpoint, 2,048-token prompt, scored against the golden HF dump:

| Run | Top-token match | Mean KL | First-visit error | Worst layer error |
|---|---|---|---|---|
| HF on a different Torch build | 98.73% | 0.0014 | 0 | 0.12 |
| Triton attention, plain math | 98.63% | 0.0016 | 0.0004 | 0.14 |
| Eager attention, reference math | 98.39% | 0.0017 | 0.009 | 0.14 |
| Triton attention, reference math | 98.44% | 0.0017 | 0.009 | 0.14 |

"Reference math" is the deterministic arithmetic that makes cached decode match prefill exactly. The Triton
variant of the parity test is therefore scored by mean KL (<= 0.003), top-token floor (97% at 2,048 tokens, 90% at
64) and a 3% first-visit bound. The eager variants keep the strict per-layer check.

## Open problem: a stored weight tensor changes between runs

This is unresolved and blocks any submission.

- Symptom: on the unquantized checkpoint, most 2,048-token forwards are bit-identical, but some runs differ.
  Usually the difference is tiny; once it was large (mean KL 0.053, worst position 8.4) and then persisted for
  every later forward in that process.
- Seen in roughly 2 of 10 fresh processes (small), 1 of 3 parity test runs (moderate), and once after 13
  in-process repeats (large). Seen once on the eager path too.
- Loaded weights were identical across ten processes, so loading is not the cause.
- A direct check found the cause of one instance: after the second forward, 7 consecutive rows (about 32 KB) of
  one expert in a host-memory `w13` tensor (shape 128 x 2304 x 2304, float16, layer module 24) held slightly
  different values from the baseline taken at load. Adjacent rows changed by equal and opposite amounts. No GPU
  tensor changed.
- The unquantized model keeps about 45 GB of expert weights in host RAM and copies each expert to the GPU per
  use. The forward pass should never write to them.
- Not established: whether software wrote there or the RAM is faulty. The next step was an element-level diff
  against a freshly dequantized copy (bit patterns and addresses). Single flipped bits would point to hardware; a
  shifted or re-rounded block to software. A RAM test on the machine would settle the hardware half.
- Quantized EXL3 models keep experts on the GPU and showed identical output across paths in the runs above, but
  they were not tested for this fault specifically.

## Other known issues

- The decode graph crashed when the context was not a multiple of 4,096 tokens (page table padded to 16 pages).
  Fixed in this branch; there is no regression test.
- Upstream `exllamav3_ext/cpu/moe_mul1.cpp` needs `/bigobj` under MSVC 19.44 (set `CL=/bigobj` for the build).
- The branch edits shared kernels (EXL3 GEMM and MoE coop headers). For upstream these should be a separate PR
  from the core architecture, cache, attention and conversion work.
- Not rerun on the rebased code: 128K/256K benchmarks, quantized KL and perplexity gates, TabbyAPI.

## Supporting material in this branch

- `doc/inkling2/spec.md`: the original spec, with the architecture description, integration plan, milestones and
  the milestone record. Its "Local acceptance commands" use `<reference-dir>` and `<repo>` placeholders.
- `doc/inkling2/diagnostics/`: the scripts used for the measurements and the weight-corruption investigation above
  (`corrupt.py` checks every stored tensor after each forward; `finger.py` and `diff_finger.py` fingerprint layer
  outputs across processes; `factorial.py` is the eager/Triton by plain/reference comparison; `ab_triton.py` is
  the speed comparison). They read `INKLING2_REF` for the folder holding the checkpoint and quantized models.
- Not preserved: the HF checkpoint, the converted 3/4/5 bpw models, the golden dumps and the Python environments
  (about 175 GB) were deleted, and the local TabbyAPI patch for Inkling tool-call parsing went with them. All
  would have to be regenerated or rewritten.

## Reproducing

Needs the HF checkpoint, a golden dump from `tests/tools/dump_inkling2_reference.py` in `tests/data/inkling2/`
(git-ignored), and a `tests/models.local.yaml` entry for the `inkling2-mini-hf` role.

```
pytest -q tests/kernels/attention/test_inkling2_attention.py tests/cache/test_inkling2_state.py \
       tests/conversion/test_inkling2_conversion.py tests/kernels/moe/test_moe_coop.py
pytest -q -s --slow --models <models.local.yaml> tests/e2e/test_inkling2_cache.py tests/parity/test_inkling2.py
python tests/tools/benchmark_inkling2_context.py <4bpw model> --context 4096 --short-only --decode-graph --warmup
```
