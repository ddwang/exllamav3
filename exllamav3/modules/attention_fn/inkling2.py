"""Tiled causal attention with Inkling's distance bias and per-query sink."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .triton_paged import _get_h32, _qc_load_kt, _qc_load_v, _rot_h32


@triton.jit
def _stage_prefill_kv(K, V, OldK, OldV, Pages, KScales, VScales, Hadamard, DenseK, DenseV,
                      QLEN: tl.constexpr, HISTORY, STRIDE,
                      HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr,
                      K_BITS: tl.constexpr, V_BITS: tl.constexpr, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    head = tl.program_id(1)
    col = start + tl.arange(0, BLOCK)
    d = tl.arange(0, DIM)
    if start < HISTORY:
        old = col < HISTORY
        phys = tl.load(Pages + col // PAGE, old, 0) * PAGE + col % PAGE
        kt = _qc_load_kt(OldK, KScales, phys, head, d, old, K_BITS, HEADS, DIM, DIM)
        vt = _qc_load_v(OldV, VScales, phys, head, d, old, V_BITS, HEADS, DIM, DIM)
        k = _rot_h32(tl.trans(kt), Hadamard, BLOCK, DIM).to(DenseK.dtype.element_ty)
        v = _rot_h32(vt, Hadamard, BLOCK, DIM).to(DenseV.dtype.element_ty)
    else:
        k = tl.full((BLOCK, DIM), 0, DenseK.dtype.element_ty)
        v = tl.full((BLOCK, DIM), 0, DenseV.dtype.element_ty)
    if start + BLOCK > HISTORY:
        new = (col >= HISTORY) & (col < HISTORY + QLEN)
        offset = ((head * QLEN + col - HISTORY)[:, None] * DIM + d[None, :])
        k = (k + tl.load(K + offset, new[:, None], 0)).to(DenseK.dtype.element_ty)
        v = (v + tl.load(V + offset, new[:, None], 0)).to(DenseV.dtype.element_ty)
    target = (head * STRIDE + col)[:, None] * DIM + d[None, :]
    tl.store(DenseK + target, k, col[:, None] < STRIDE)
    tl.store(DenseV + target, v, col[:, None] < STRIDE)


@triton.jit
def _prefill_dense(Q, K, V, Bias, Sink, Out,
                   QLEN: tl.constexpr, HISTORY, STRIDE,
                   HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, EXTENT: tl.constexpr,
                   M: tl.constexpr, N: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // (HEADS // KV_HEADS)
    row = tile * M + tl.arange(0, M)
    valid = row < QLEN
    d = tl.arange(0, DIM)
    q_index = head * QLEN + row
    q_offset = q_index[:, None] * DIM + d[None, :]
    q = tl.load(Q + q_offset, valid[:, None], 0)
    bias_row = row * HEADS + head
    maximum = tl.load(Sink + bias_row, valid, 0).to(tl.float32)
    normalizer = tl.full((M,), 1, tl.float32)
    accum = tl.full((M, DIM), 0, tl.float32)
    past = HISTORY + tile * M
    far = tl.maximum(0, past - EXTENT + 1) // N * N
    last = HISTORY + tl.minimum(QLEN, (tile + 1) * M)
    # Distant keys are causal for every row and have zero relative bias.
    for phase in tl.static_range(2):
        begin = 0 if phase == 0 else far
        end = far if phase == 0 else last
        for start in range(begin, end, N):
            col = start + tl.arange(0, N)
            offset = (kv_head * STRIDE + col)[:, None] * DIM + d[None, :]
            k = tl.load(K + offset)
            v = tl.load(V + offset)
            scores = (tl.dot(q, tl.trans(k)).to(q.dtype).to(tl.float32) * (DIM ** -0.5)).to(q.dtype).to(tl.float32)
            if phase == 1:
                dist = HISTORY + row[:, None] - col[None, :]
                rel = tl.load(Bias + bias_row[:, None] * EXTENT + dist,
                              valid[:, None] & (dist >= 0) & (dist < EXTENT), 0)
                scores = (scores + rel).to(q.dtype).to(tl.float32)
                scores = tl.where((dist >= 0) & (col[None, :] < HISTORY + QLEN), scores, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(scores, axis = 1))
            correction = tl.exp(maximum - next_max)
            p = tl.exp(scores - next_max[:, None])
            normalizer = normalizer * correction + tl.sum(p, axis = 1)
            accum = accum * correction[:, None] + tl.dot(p.to(q.dtype), v)
            maximum = next_max
    tl.store(Out + q_offset, accum / normalizer[:, None], valid[:, None])


def _inkling2_prefill(q, k, v, bias, sink, old_k, old_v, old_len, pages, quant, out):
    heads, length, dim = q.shape
    kv_heads = k.shape[0]
    blocks = triton.cdiv(old_len + length, 32)
    # Bucket the transient workspace so nearby prompt depths reuse an allocation.
    stride = triton.next_power_of_2(blocks) * 32
    dense_k, dense_v = torch.empty((2, kv_heads, stride, dim), dtype = q.dtype, device = q.device).unbind()
    sk, sv, k_bits, v_bits = quant
    _stage_prefill_kv[(blocks, kv_heads)](
        k, v, old_k, old_v, pages, sk, sv, _get_h32(q.device), dense_k, dense_v, length, old_len, stride,
        kv_heads, dim, old_k.shape[1], k_bits, v_bits, 32, num_warps = 4,
    )
    _prefill_dense[(triton.cdiv(length, 128), heads)](
        q, dense_k, dense_v, bias, sink, out, length, old_len, stride, heads, kv_heads, dim, bias.shape[-1],
        128, 32, num_warps = 8, num_stages = 2,
    )
    return out


@triton.jit
def _attention(
    Q, K, V, OldK, OldV, Pages, Bias, Sink, Out, LogSum, KScales, VScales, Hadamard, Segments,
    q_len, old_len,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
    EXTENT: tl.constexpr, WINDOW: tl.constexpr, PAGE: tl.constexpr,
    SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
    K_BITS: tl.constexpr, V_BITS: tl.constexpr, SPLITS: tl.constexpr,
    STATS_ONLY: tl.constexpr, NORMALIZE: tl.constexpr, PACKED: tl.constexpr,
    DYNAMIC_POS: tl.constexpr = False, RING_CAPACITY: tl.constexpr = 0,
    GROUP_DECODE: tl.constexpr = False, ROTATED_CACHE: tl.constexpr = False, GROUP_ROWS: tl.constexpr = 1,
):
    if DYNAMIC_POS:
        position = tl.load(old_len)
        old_len = tl.minimum(position, WINDOW - 1) if WINDOW > 0 else position
    if GROUP_DECODE:
        # Share the cache tile across sibling heads and verifier tokens.
        lane = tl.arange(0, M)
        group = lane // GROUP_ROWS
        kv_head = tl.program_id(1)
        head = kv_head * (HEADS // KV_HEADS) + group
        row = lane % GROUP_ROWS
        valid_row = group < HEADS // KV_HEADS
    else:
        head = tl.program_id(1)
        kv_head = head // (HEADS // KV_HEADS)
        row = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, DIM)
    begin = 0
    if PACKED:
        sequence = tl.program_id(2)
        begin = tl.load(Segments + sequence)
        q_len = tl.load(Segments + sequence + 1) - begin
    if not GROUP_DECODE:
        valid_row = row < q_len
    if PACKED:
        q_index = (begin + row) * HEADS + head
        offset = q_index
    else:
        q_index = head * q_len + row
        offset = tl.program_id(2) * HEADS * q_len + q_index
    q = tl.load(Q + q_index[:, None] * DIM + d[None, :], valid_row[:, None], 0)
    # The Hadamard transform is orthogonal. Apply it to the query once and
    # to the result after accumulation, instead of inverting each KV tile.
    if ROTATED_CACHE:
        q = _rot_h32(q, Hadamard, M, DIM)
    bias_row = (begin + row) * HEADS + head
    sink = tl.load(Sink + bias_row, valid_row, 0).to(tl.float32)
    # Each split owns an equal fraction of the zero-valued sink's mass.
    maximum = sink - tl.log(1.0 * SPLITS)
    normalizer = tl.full((M,), 1, tl.float32)
    accum = tl.full((M, DIM), 0, tl.float32)
    if NORMALIZE:
        row_max = tl.load(LogSum + 2 * offset, valid_row, 0)
        row_sum = tl.load(LogSum + 2 * offset + 1, valid_row, 1)
    first = 0
    if WINDOW > 0:
        first = tl.maximum(0, old_len + tl.program_id(0) * M - WINDOW + 1) // N * N
    last = old_len + tl.minimum(q_len, (tl.program_id(0) + 1) * M)
    if SPLITS > 1:
        span = tl.cdiv(last - first, SPLITS * N) * N
        first += tl.program_id(2) * span
        last = tl.minimum(last, first + span)
    for start in range(first, last, N):
        col = start + tl.arange(0, N)
        old = col < old_len
        if PAGE > 0:
            page = tl.load(Pages + col // PAGE, old, 0)
            old_idx = page * PAGE + col % PAGE
        elif RING_CAPACITY:
            old_idx = (position - old_len + col) % RING_CAPACITY
        else:
            old_idx = col
        if PACKED:
            new_index = (begin + col) * KV_HEADS + kv_head
        else:
            new_index = kv_head * q_len + col - old_len
        new_offset = new_index[:, None] * DIM + d[None, :]
        new = (~old) & (col < old_len + q_len)
        if K_BITS:
            rotated_k = _qc_load_kt(OldK, KScales, old_idx, kv_head, d, old, K_BITS, KV_HEADS, DIM, DIM)
            rotated_v = _qc_load_v(OldV, VScales, old_idx, kv_head, d, old, V_BITS, KV_HEADS, DIM, DIM)
            if ROTATED_CACHE:
                k = tl.trans(rotated_k)
                v = rotated_v
            else:
                k = _rot_h32(tl.trans(rotated_k), Hadamard, N, DIM).to(q.dtype)
                v = _rot_h32(rotated_v, Hadamard, N, DIM).to(q.dtype)
        else:
            old_offset = (old_idx[:, None] * KV_HEADS + kv_head) * DIM + d[None, :]
            k = tl.load(OldK + old_offset, old[:, None], 0).to(q.dtype)
            v = tl.load(OldV + old_offset, old[:, None], 0).to(q.dtype)
        if ROTATED_CACHE:
            if start + N > old_len:
                new_k = tl.load(K + new_offset, new[:, None], 0)
                new_v = tl.load(V + new_offset, new[:, None], 0)
                k = (k + _rot_h32(new_k, Hadamard, N, DIM).to(q.dtype)).to(q.dtype)
                v = (v + _rot_h32(new_v, Hadamard, N, DIM).to(q.dtype)).to(q.dtype)
        else:
            k = (k + tl.load(K + new_offset, new[:, None], 0)).to(q.dtype)
            v = (v + tl.load(V + new_offset, new[:, None], 0)).to(q.dtype)
        dist = old_len + row[:, None] - col[None, :]
        rel = tl.load(Bias + bias_row[:, None] * EXTENT + dist,
                      valid_row[:, None] & (dist >= 0) & (dist < EXTENT), 0)
        scores = (tl.dot(q, tl.trans(k)).to(Q.dtype.element_ty).to(tl.float32) * SCALE).to(Q.dtype.element_ty)
        scores = (scores + rel).to(Q.dtype.element_ty).to(tl.float32)
        valid = valid_row[:, None] & (col[None, :] < old_len + q_len) & (dist >= 0)
        if WINDOW > 0:
            valid &= dist < WINDOW
        scores = tl.where(valid, scores, -float("inf"))
        if NORMALIZE:
            p = tl.div_rn(libdevice.exp(scores - row_max[:, None]), row_sum[:, None])
            accum = tl.dot(p.to(q.dtype), v, accum)
        else:
            next_max = tl.maximum(maximum, tl.max(scores, axis = 1))
            if STATS_ONLY:
                correction = libdevice.exp(maximum - next_max)
                p = libdevice.exp(scores - next_max[:, None])
            else:
                correction = tl.exp(maximum - next_max)
                p = tl.exp(scores - next_max[:, None])
            normalizer = normalizer * correction + tl.sum(p, axis = 1)
            if not STATS_ONLY:
                if last - first <= N:
                    # Match the eager BF16 cast when a single tile holds all keys.
                    accum = tl.dot((p / normalizer[:, None]).to(q.dtype), v) * normalizer[:, None]
                else:
                    accum = accum * correction[:, None] + tl.dot(p.to(q.dtype), v)
            maximum = next_max
    if not STATS_ONLY:
        out = accum if NORMALIZE else accum / normalizer[:, None]
        if ROTATED_CACHE:
            out = _rot_h32(out, Hadamard, M, DIM).to(tl.float32)
        tl.store(Out + offset[:, None] * DIM + d[None, :], out, valid_row[:, None])
    if STATS_ONLY:
        tl.store(LogSum + 2 * offset, maximum, valid_row)
        tl.store(LogSum + 2 * offset + 1, normalizer, valid_row)
    elif SPLITS > 1:
        tl.store(LogSum + offset, maximum + tl.log(normalizer), valid_row)


@triton.jit
def _combine(Partial, LogSum, Out, ROWS: tl.constexpr, DIM: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    split = tl.arange(0, SPLITS)
    d = tl.arange(0, DIM)
    index = split * ROWS + row
    lse = tl.load(LogSum + index)
    weights = tl.exp(lse - tl.max(lse, axis = 0))
    partial = tl.load(Partial + index[:, None] * DIM + d[None, :])
    result = tl.sum(partial * weights[:, None], axis = 0) / tl.sum(weights, axis = 0)
    tl.store(Out + row * DIM + d, result)


def inkling2_decode_splits(old_len):
    if old_len >= 8192:
        return 32
    if old_len >= 2048:
        return 8
    return 4 if old_len >= 512 else 1


def inkling2_attention(q, k, v, bias, sink, old_k, old_v, old_len, window, pages = None,
                       quant = None, normalize = False, ring_capacity = 0, split_count = None, verify = False):
    """One sequence. New QKV is head-major, history is token-major or paged.

    The two-pass mode rounds normalized probabilities like the eager BF16 path.
    """
    heads, length, dim = q.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    bias, sink = bias.contiguous(), sink.contiguous()
    out = torch.empty_like(q)
    # A single layer's staging workspace is bounded at 128K context.
    if (quant is not None and pages is not None and not normalize and not window and split_count is None
            and not torch.is_tensor(old_len) and length >= 256 and old_len >= 4096
            and old_len + length <= 131072):
        return _inkling2_prefill(q, k, v, bias, sink, old_k, old_v, old_len, pages.contiguous(), quant, out)
    page_size = old_k.shape[1] if pages is not None else 0
    k_scales, v_scales, k_bits, v_bits = quant if quant is not None else (q, q, 0, 0)
    hadamard = _get_h32(q.device) if quant is not None else q
    dynamic_pos = torch.is_tensor(old_len)
    long_history = (split_count or 0) >= 32 if dynamic_pos else split_count is None and old_len >= 8192
    share_verification = (verify and 2 <= length <= 8 and pages is not None and quant is not None
                          and not normalize and not window and long_history and (heads // k.shape[0]) * length <= 32)
    splits = split_count or 1
    if split_count is None and not normalize and not dynamic_pos and length <= 16:
        splits = (inkling2_decode_splits(old_len) if share_verification or length == 1 and pages is not None
                  else 8 if old_len >= 2048 else 1)
    grouped_global = splits >= 4 and pages is not None
    grouped_local = splits >= 8 and window > 0
    grouped = share_verification or ((grouped_global or grouped_local) and length == 1 and 1 < heads // k.shape[0] <= 16)
    rows = max(16, triton.next_power_of_2((heads // k.shape[0]) * length)) if share_verification else 16
    partial = torch.empty((splits, *q.shape), dtype = torch.float32, device = q.device) if splits > 1 else out
    logsum = (torch.empty((splits, heads, length, 2 if normalize else 1), dtype = torch.float32, device = q.device)
              if splits > 1 or normalize else out)
    grid = (triton.cdiv(length, rows), k.shape[0] if grouped else heads, splits)
    args = (
        q, k, v, old_k, old_v, q if pages is None else pages.contiguous(), bias, sink,
        partial, logsum, k_scales, v_scales, hadamard, q,
        length, old_len, heads, k.shape[0], dim, bias.shape[-1], window, page_size,
        dim ** -0.5, rows, 64 if grouped_global and grouped and splits >= 32 else 32, k_bits, v_bits, splits,
    )
    if normalize:
        _attention[grid](*args, True, False, False, dynamic_pos, ring_capacity, num_warps = 4, num_stages = 1)
        _attention[grid](*args, False, True, False, dynamic_pos, ring_capacity, num_warps = 4, num_stages = 1)
    else:
        rotated_cache = share_verification or quant is not None and length == 1 and splits >= 32
        _attention[grid](*args, False, False, False, dynamic_pos, ring_capacity, grouped,
                         rotated_cache, length if share_verification else 1, num_warps = 4)
    if splits > 1:
        _combine[(heads * length,)](partial, logsum, out, heads * length, dim, splits)
    return out


def inkling2_varlen_attention(q, k, v, bias, sink, segments, max_length, window):
    """Cache-free packed sequences with token-major QKV and cumulative lengths."""
    total, heads, dim = q.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    stats = torch.empty((total, heads, 2), dtype = torch.float32, device = q.device)
    grid = (triton.cdiv(max_length, 16), heads, segments.numel() - 1)
    args = (
        q, k, v, k, v, q, bias.contiguous(), sink.contiguous(), out, stats, q, q, q, segments.contiguous(),
        max_length, 0, heads, k.shape[1], dim, bias.shape[-1], window, 0,
        dim ** -0.5, 16, 32, 0, 0, 1,
    )
    _attention[grid](*args, True, False, True, num_warps = 4, num_stages = 1)
    _attention[grid](*args, False, True, True, num_warps = 4, num_stages = 1)
    return out
