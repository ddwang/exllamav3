"""CUDA kernels for Inkling 2 single-token decoding."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize = ["rows"])
def _reference_linear(X, Weight, Out, rows, K: tl.constexpr, N: tl.constexpr,
                      STRIDE_N: tl.constexpr, STRIDE_K: tl.constexpr, INTERLEAVED_GATE_UP: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    w_col = (col % (N // 2)) * 2 + (col >= N // 2).to(tl.int32) if INTERLEAVED_GATE_UP else col
    k_offsets = tl.arange(0, 32)
    acc = tl.full((16, 64), 0, tl.float32)
    for tile in range(tl.cdiv(K, 32)):
        k = tile * 32 + k_offsets
        x = tl.load(X + row[:, None] * K + k[None, :], (row[:, None] < rows) & (k[None, :] < K), 0)
        w = tl.load(Weight + STRIDE_N * w_col[None, :] + STRIDE_K * k[:, None],
                    (k[:, None] < K) & (col[None, :] < N), 0)
        acc = tl.dot(x, w, acc, input_precision = "ieee")
    tl.store(Out + row[:, None] * N + col[None, :], acc, (row[:, None] < rows) & (col[None, :] < N))


def reference_linear(x, weight, interleaved_gate_up = False):
    """Use the same projection tile for prefill and individual tokens."""
    width = x.shape[-1]
    rows = x.numel() // width
    n = weight.shape[0]
    out = torch.empty((*x.shape[:-1], n), dtype = x.dtype, device = x.device)
    if rows:
        _reference_linear[(triton.cdiv(rows, 16), triton.cdiv(n, 64))](
            x.contiguous(), weight, out, rows, width, n, *weight.stride(), interleaved_gate_up, num_warps = 4)
    return out


@triton.jit
def _decode_norm(X, Weight, Out, WIDTH: tl.constexpr, WEIGHT_ROWS: tl.constexpr, PARAM: tl.constexpr,
                 CLIP: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    value = tl.load(X + row * WIDTH + cols, cols < WIDTH, 0).to(tl.float32)
    if WEIGHT_ROWS:
        offset = row * WIDTH if WEIGHT_ROWS > 1 else 0
        weight = tl.load(Weight + offset + cols, cols < WIDTH, 0)
    if CLIP:
        if WEIGHT_ROWS:
            value = value * weight
        length = tl.sqrt(tl.sum(value * value, axis = 0))
        value = value * tl.minimum(1.0, PARAM / (length + 1e-6))
    else:
        value = value * tl.rsqrt(tl.sum(value * value, axis = 0) / WIDTH + PARAM)
        if WEIGHT_ROWS:
            value = value * weight
    tl.store(Out + row * WIDTH + cols, value, cols < WIDTH)


def decode_norm(x, weight, param, clip = False, out_dtype = None):
    width = x.shape[-1]
    rows = x.numel() // width
    out = torch.empty_like(x, dtype = out_dtype or x.dtype)
    _decode_norm[(rows,)](x, x if weight is None else weight, out, width,
                          0 if weight is None else weight.numel() // width,
                          param, clip, triton.next_power_of_2(width), num_warps = 4)
    return out


@triton.jit
def _attention_gate(X, Gate, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + cols, cols < WIDTH, 0).to(tl.float32)
    gate = tl.load(Gate + cols, cols < WIDTH, 0).to(tl.float32)
    sigmoid = 1.0 / (1.0 + libdevice.exp(-gate))
    tl.store(Out + cols, (x * sigmoid).to(X.dtype.element_ty), cols < WIDTH)


def attention_gate(x, gate, out_dtype = None):
    out = torch.empty_like(x, dtype = out_dtype or x.dtype)
    _attention_gate[(triton.cdiv(x.numel(), 128),)](x, gate, out, x.numel(), 128, num_warps = 4)
    return out


@triton.jit
def _controller_down(X, Message, Weight, Out, WIDTH: tl.constexpr, RANK: tl.constexpr,
                     EPS: tl.constexpr, HIDDEN: tl.constexpr, ROWS: tl.constexpr, SHARED_X: tl.constexpr):
    stream = tl.program_id(1)
    cols = tl.arange(0, HIDDEN)
    rank = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = (cols[None, :] < WIDTH) & (rank[:, None] < RANK)
    x = tl.load(X + cols + (0 if SHARED_X else stream * WIDTH), cols < WIDTH, 0).to(tl.float32)
    msg = tl.load(Message + stream * WIDTH + cols, cols < WIDTH, 0).to(tl.float32)
    x = (x * tl.rsqrt(tl.sum(x * x, axis = 0) / WIDTH + EPS)).to(tl.bfloat16).to(tl.float32)
    msg = (msg * tl.rsqrt(tl.sum(msg * msg, axis = 0) / WIDTH + EPS)).to(tl.bfloat16).to(tl.float32)
    offset = (stream * RANK + rank[:, None]) * (2 * WIDTH) + cols[None, :]
    x_weight = tl.load(Weight + offset, valid, 0).to(tl.float32)
    msg_weight = tl.load(Weight + offset + WIDTH, valid, 0).to(tl.float32)
    value = tl.sum(x_weight * x[None, :] + msg_weight * msg[None, :], axis = 1)
    tl.store(Out + stream * RANK + rank, value, rank < RANK)


@triton.jit
def _controller_apply(X, Message, Down, Gain, Forget, Out, WIDTH: tl.constexpr, RANK: tl.constexpr,
                      ROWS: tl.constexpr, K: tl.constexpr, SHARED_X: tl.constexpr):
    stream = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rank = tl.arange(0, K)
    down = tl.load(Down + stream * RANK + rank, rank < RANK, 0).to(tl.float32)
    offset = (stream * WIDTH + rows[:, None]) * RANK + rank[None, :]
    valid = (rows[:, None] < WIDTH) & (rank[None, :] < RANK)
    gain = tl.load(Gain + offset, valid, 0)
    forget = tl.load(Forget + offset, valid, 0)
    gain = libdevice.tanh(tl.sum(gain * down[None, :], axis = 1))
    forget = libdevice.tanh(tl.sum(forget * down[None, :], axis = 1))
    x = tl.load(X + rows + (0 if SHARED_X else stream * WIDTH), rows < WIDTH, 0)
    msg = tl.load(Message + stream * WIDTH + rows, rows < WIDTH, 0)
    tl.store(Out + stream * WIDTH + rows, (1.0 - forget) * x + gain * msg, rows < WIDTH)


def controller_step(x, message, down_weight, gain_weight, forget_weight, eps):
    rank, columns = down_weight.shape[-2:]
    width = columns // 2
    streams = message.numel() // width
    shared_x = x.numel() == width
    down = torch.empty((streams, rank), dtype = torch.bfloat16, device = x.device)
    out = torch.empty_like(message, dtype = torch.float)
    _controller_down[(triton.cdiv(rank, 4), streams)](x, message, down_weight, down, width, rank, eps,
                                                      triton.next_power_of_2(width), 4, shared_x, num_warps = 8)
    _controller_apply[(triton.cdiv(width, 16), streams)](x, message, down, gain_weight, forget_weight, out,
                                                       width, rank, 16, triton.next_power_of_2(rank), shared_x,
                                                       num_warps = 4, enable_fp_fusion = False)
    return out


@triton.jit
def _static_conv_step(X, Weight, Ring, columns, valid, position,
                      WIDTH: tl.constexpr, TAPS: tl.constexpr, CAPACITY: tl.constexpr,
                      SCALE: tl.constexpr, BLOCK: tl.constexpr):
    current = tl.load(X + columns, valid, 0).to(tl.float32)
    value = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(TAPS - 1):
        index = position - TAPS + 1 + tap
        past = tl.load(Ring + (index % CAPACITY) * WIDTH + columns, valid & (index >= 0), 0).to(tl.float32)
        weight = tl.load(Weight + columns * TAPS + tap, valid, 0)
        value += past * weight
    weight = tl.load(Weight + columns * TAPS + TAPS - 1, valid, 0)
    value += current * weight
    if CAPACITY:
        tl.store(Ring + (position % CAPACITY) * WIDTH + columns, current, valid)
    return (value + current) * SCALE


@triton.jit(do_not_specialize = ["position"])
def _conv_step(X, Weight, Ring, Out, position, WIDTH: tl.constexpr, TAPS: tl.constexpr,
               CAPACITY: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr, POSITION_PTR: tl.constexpr):
    if POSITION_PTR:
        position = tl.load(position)
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < WIDTH
    value = _static_conv_step(X, Weight, Ring, columns, valid, position, WIDTH, TAPS, CAPACITY, SCALE, BLOCK)
    tl.store(Out + columns, value, valid)


def static_conv_step(x, weight, ring, position):
    width, taps = weight.shape[0], weight.shape[-1]
    out = torch.empty_like(x)
    _conv_step[(triton.cdiv(width, 128),)](x, weight, ring, out, position, width, taps, len(ring),
                                          1 / math.sqrt(taps + 1), 128, torch.is_tensor(position), num_warps = 4)
    return out


@triton.jit
def _prepare_local_kv(K, V, KeyWeight, ValueWeight, KeyRing, ValueRing, KeyOut, ValueOut, Position,
                      WIDTH: tl.constexpr, DIM: tl.constexpr, TAPS: tl.constexpr,
                      CAPACITY: tl.constexpr, SCALE: tl.constexpr, CLIP: tl.constexpr, EPS: tl.constexpr):
    position = tl.load(Position)
    columns = tl.program_id(0) * DIM + tl.arange(0, DIM)
    # Round the convolution to the input dtype before applying the head norm.
    if tl.program_id(1) == 0:
        k = _static_conv_step(K, KeyWeight, KeyRing, columns, True, position, WIDTH, TAPS, CAPACITY, SCALE, DIM)
        k = k.to(K.dtype.element_ty).to(tl.float32)
        length = tl.sqrt(tl.sum(k * k, axis = 0))
        tl.store(KeyOut + columns, k * tl.minimum(1.0, CLIP / (length + 1e-6)))
    else:
        v = _static_conv_step(V, ValueWeight, ValueRing, columns, True, position, WIDTH, TAPS, CAPACITY, SCALE, DIM)
        v = v.to(V.dtype.element_ty).to(tl.float32)
        tl.store(ValueOut + columns, v * tl.rsqrt(tl.sum(v * v, axis = 0) / DIM + EPS))


def prepare_local_kv(k, v, key_weight, value_weight, key_ring, value_ring, position, head_dim, clip, eps):
    key = torch.empty_like(k)
    value = torch.empty_like(v)
    width, taps = key_weight.shape[0], key_weight.shape[-1]
    _prepare_local_kv[(width // head_dim, 2)](
        k, v, key_weight, value_weight, key_ring, value_ring, key, value, position,
        width, head_dim, taps, len(key_ring), 1 / math.sqrt(taps + 1), clip, eps, num_warps = 4,
    )
    return key, value


@triton.jit
def _dynamic_conv_step(X, Projection, Weight, Ring, Out, Position, WIDTH: tl.constexpr,
                       HEAD_DIM: tl.constexpr, TAPS: tl.constexpr, CAPACITY: tl.constexpr,
                       SCALE: tl.constexpr, BLOCK: tl.constexpr):
    position = tl.load(Position)
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < WIDTH
    head = columns // HEAD_DIM
    current = tl.load(X + columns, valid, 0).to(tl.float32)
    gate = tl.load(Projection + head * TAPS, valid, 0)
    weight = tl.load(Weight + columns, valid, 0)
    value = current * (gate + weight)
    for tap in tl.static_range(1, TAPS):
        index = position - tap
        past = tl.load(Ring + (index % CAPACITY) * WIDTH + columns, valid & (index >= 0), 0).to(tl.float32)
        gate = tl.load(Projection + head * TAPS + tap, valid, 0)
        weight = tl.load(Weight + tap * WIDTH + columns, valid, 0)
        value += past * (gate + weight)
    tl.store(Out + columns, (value + current) * SCALE, valid)
    if CAPACITY:
        tl.store(Ring + (position % CAPACITY) * WIDTH + columns, current, valid)


def dynamic_conv_step(x, projection, weight, ring, position, head_dim):
    taps, width = weight.shape
    out = torch.empty_like(x)
    _dynamic_conv_step[(triton.cdiv(width, 128),)](x, projection, weight, ring, out, position, width,
                                                 head_dim, taps, len(ring), 1 / math.sqrt(2 * taps + 1),
                                                 128, num_warps = 4, enable_fp_fusion = False)
    return out


@triton.jit
def _prefill_conv(X, Projection, Weight, Ring, Out, position, length,
                  WIDTH: tl.constexpr, HEAD_DIM: tl.constexpr, TAPS: tl.constexpr,
                  CAPACITY: tl.constexpr, SCALE: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
                  POSITION_PTR: tl.constexpr):
    if POSITION_PTR:
        position = tl.load(position)
    row = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(0) * COLS + tl.arange(0, COLS)
    row_mask = row < length
    col_mask = col < WIDTH
    valid = row_mask[:, None] & col_mask[None, :]
    offset = row[:, None] * WIDTH + col[None, :]
    current = tl.load(X + offset, valid, 0).to(tl.float32)
    value = tl.full((ROWS, COLS), 0, tl.float32)
    for tap in tl.static_range(TAPS):
        lag = tap if HEAD_DIM else TAPS - 1 - tap
        if lag == 0:
            sample = current
        else:
            index = row - lag
            sample = tl.load(X + index[:, None] * WIDTH + col[None, :], valid & (index[:, None] >= 0), 0)
            if tl.program_id(1) == 0:
                cursor = position + index
                mask = (index < 0) & (cursor >= 0) & row_mask
                prior = tl.load(Ring + (cursor % CAPACITY)[:, None] * WIDTH + col[None, :],
                                mask[:, None] & col_mask[None, :], 0)
                sample = sample + prior
            sample = sample.to(tl.float32)
        if HEAD_DIM:
            base = (row[:, None] * (WIDTH // HEAD_DIM) + col[None, :] // HEAD_DIM) * TAPS
            gate = tl.load(Projection + base + tap, valid, 0)
            weight = tl.load(Weight + tap * WIDTH + col, col_mask, 0)[None, :] + gate
        else:
            weight = tl.load(Weight + col * TAPS + tap, col_mask, 0)[None, :]
        value += sample * weight
    tl.store(Out + offset, (value + current) * SCALE, valid)


@triton.jit
def _store_conv_rows(X, Ring, Position, start, WIDTH: tl.constexpr, CAPACITY: tl.constexpr, BLOCK: tl.constexpr):
    row = start + tl.program_id(1)
    position = tl.load(Position) + row
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = columns < WIDTH
    value = tl.load(X + row * WIDTH + columns, valid, 0)
    tl.store(Ring + (position % CAPACITY) * WIDTH + columns, value, valid)


def prefill_conv(x, weight, ring, position, projection = None, head_dim = 0):
    length, width = x.shape[-2:]
    taps = weight.shape[0] if head_dim else weight.shape[-1]
    scale = 1 / math.sqrt(1 + taps * (2 if head_dim else 1))
    out = torch.empty_like(x)
    device_position = torch.is_tensor(position)
    _prefill_conv[(triton.cdiv(width, 128), triton.cdiv(length, 4))](
        x, x if projection is None else projection, weight, ring, out, position, length,
        width, head_dim, taps, len(ring), scale, 4, 128, device_position, num_warps = 4,
        enable_fp_fusion = not head_dim,
    )
    if device_position:
        count = min(length, len(ring))
        if count:
            _store_conv_rows[(triton.cdiv(width, 128), count)](
                x, ring, position, length - count, width, len(ring), 128, num_warps = 4,
            )
    return out


@triton.jit
def _store_local_kv(K, V, KeyRing, ValueRing, Position, WIDTH: tl.constexpr,
                    CAPACITY: tl.constexpr, BLOCK: tl.constexpr, DIM: tl.constexpr, LENGTH: tl.constexpr):
    row = tl.program_id(1)
    position = tl.load(Position) + row
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = (position % CAPACITY) * WIDTH + columns
    source = (columns // DIM * LENGTH + row) * DIM + columns % DIM
    valid = columns < WIDTH
    tl.store(KeyRing + offset, tl.load(K + source, valid, 0), valid)
    tl.store(ValueRing + offset, tl.load(V + source, valid, 0), valid)


def store_local_kv(k, v, keys, values, position):
    heads, length, dim = k.shape
    width = heads * dim
    _store_local_kv[(triton.cdiv(width, 128), length)](k, v, keys, values, position, width, len(keys), 128,
                                                    dim, length, num_warps = 4)


@triton.jit
def _pack_prefill_experts(X, Order, Starts, TileEnds, TileIds, Packed, Routes,
                          WIDTH: tl.constexpr, ROWS: tl.constexpr, SLOTS: tl.constexpr,
                          BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    tile = tl.program_id(0)
    expert = tl.load(TileIds + tile).to(tl.int32)
    if expert >= 0:
        row = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = tl.program_id(2) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        first = tl.load(Starts + expert).to(tl.int32)
        last = tl.load(Starts + expert + 1).to(tl.int32)
        tile_start = tl.load(TileEnds + expert - 1, expert > 0, 0).to(tl.int32)
        sorted_row = first + (tile - tile_start) * ROWS + row
        valid = (sorted_row < last) & (row < ROWS)
        route = tl.load(Order + sorted_row, valid, 0).to(tl.int32)
        packed_row = tile * ROWS + row
        values = tl.load(X + (route // SLOTS)[:, None] * WIDTH + cols[None, :], cols[None, :] < WIDTH, 0)
        tl.store(Packed + packed_row[:, None] * WIDTH + cols[None, :], values,
                 (row[:, None] < ROWS) & (cols[None, :] < WIDTH))
        if tl.program_id(2) == 0:
            tl.store(Routes + route, packed_row, valid)


def pack_prefill_experts(x, order, starts, tile_ends, tile_ids, rows, slots):
    """Gather the expert inputs and record the packed row for each original route."""
    width = x.shape[-1]
    tiles = tile_ids.numel()
    block_cols = min(1024, triton.next_power_of_2(width))
    packed = torch.empty((tiles, rows, width), dtype = torch.half, device = x.device)
    routes = torch.empty((order.numel(),), dtype = torch.int32, device = x.device)
    _pack_prefill_experts[(tiles, triton.cdiv(rows, 8), triton.cdiv(width, block_cols))](
        x.contiguous(), order, starts, tile_ends, tile_ids, packed, routes, width, rows, slots, 8, block_cols,
        num_warps = 4)
    return packed, routes


@triton.jit
def _softcapped_swiglu(gate, up, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    activation = (GATE_CAP * libdevice.tanh(gate / GATE_CAP)) * tl.sigmoid(gate)
    return activation * (UP_CAP * libdevice.tanh(up / UP_CAP))


@triton.jit
def _expert_activation(GateUp, Out, WIDTH: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
                       BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = GateUp + expert * 2 * WIDTH + columns
    gate = tl.load(row, columns < WIDTH, 0).to(tl.float32)
    up = tl.load(row + WIDTH, columns < WIDTH, 0).to(tl.float32)
    activation = _softcapped_swiglu(gate, up, GATE_CAP, UP_CAP)
    tl.store(Out + expert * WIDTH + columns, activation, columns < WIDTH)


def expert_activation(gate_up, gate_cap, up_cap):
    slots, _, features = gate_up.shape
    width = features // 2
    out = torch.empty((slots, 1, width), dtype = gate_up.dtype, device = gate_up.device)
    _expert_activation[(slots, triton.cdiv(width, 128))](gate_up, out, width, gate_cap, up_cap, 128, num_warps = 4)
    return out


@triton.jit
def _prefill_expert_activation(GateUp, TileIds, Out, WIDTH: tl.constexpr, ROWS: tl.constexpr,
                               GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
                               BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    group = tl.program_id(0)
    expert = tl.load(TileIds + group // (ROWS // BLOCK_ROWS))
    # The grouped GEMMs skip reserved tiles without an assigned expert.
    if expert >= 0:
        rows = group * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
        offset = rows[:, None] * (2 * WIDTH) + cols[None, :]
        gate = tl.load(GateUp + offset, cols[None, :] < WIDTH, 0).to(tl.float32)
        up = tl.load(GateUp + offset + WIDTH, cols[None, :] < WIDTH, 0).to(tl.float32)
        activation = _softcapped_swiglu(gate, up, GATE_CAP, UP_CAP)
        tl.store(Out + rows[:, None] * WIDTH + cols[None, :], activation, cols[None, :] < WIDTH)


def prefill_expert_activation(gate_up, tile_ids, gate_cap, up_cap):
    tiles, rows, features = gate_up.shape
    width = features // 2
    out = torch.empty((tiles, rows, width), dtype = gate_up.dtype, device = gate_up.device)
    _prefill_expert_activation[(tiles * rows // 4, triton.cdiv(width, 256))](
        gate_up, tile_ids, out, width, rows, gate_cap, up_cap, 4, 256, num_warps = 4)
    return out


@triton.jit
def _mix_rows(inputs, query, rows, WIDTH: tl.constexpr, COUNT: tl.constexpr,
              EPS: tl.constexpr, INV_SQRT_WIDTH: tl.constexpr):
    norm = tl.rsqrt(tl.sum(inputs * inputs, axis = 1) / WIDTH + EPS)
    normalized = inputs * norm[:, None]
    logits = tl.sum(normalized * query[None, :], axis = 1) * INV_SQRT_WIDTH
    logits = tl.where(rows < COUNT, logits, -float("inf"))
    weights = tl.exp(logits - tl.max(logits, axis = 0))
    weights = weights / tl.sum(weights, axis = 0)
    return tl.sum(normalized * weights[:, None], axis = 0), weights


@triton.jit
def _mix_streams(Sources, Query, Out, Weights, WIDTH: tl.constexpr, COUNT: tl.constexpr, QUERIES: tl.constexpr,
                 EPS: tl.constexpr, INV_SQRT_WIDTH: tl.constexpr, HIDDEN: tl.constexpr, ROWS: tl.constexpr):
    query_idx = tl.program_id(0)
    token = tl.program_id(1)
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, HIDDEN)
    inputs = tl.load(Sources + (token * COUNT + rows[:, None]) * WIDTH + cols[None, :],
                     (rows[:, None] < COUNT) & (cols[None, :] < WIDTH), 0).to(tl.float32)
    query = tl.load(Query + query_idx * WIDTH + cols, cols < WIDTH, 0)
    output, weights = _mix_rows(inputs, query, rows, WIDTH, COUNT, EPS, INV_SQRT_WIDTH)
    query_row = token * QUERIES + query_idx
    tl.store(Out + query_row * WIDTH + cols, output, cols < WIDTH)
    tl.store(Weights + query_row * COUNT + rows, weights, rows < COUNT)


def mix_streams(sources, query, eps):
    count, width = sources.shape[-2:]
    queries = query.numel() // width
    tokens = sources.numel() // (count * width)
    out = torch.empty((*sources.shape[:-2], queries, width), dtype = torch.float, device = sources.device)
    weights = torch.empty((*sources.shape[:-2], queries, count), dtype = torch.float, device = sources.device)
    _mix_streams[(queries, tokens)](sources.contiguous(), query.contiguous(), out, weights,
                                    width, count, queries, eps, width ** -0.5,
                                    triton.next_power_of_2(width), triton.next_power_of_2(count), num_warps = 8)
    return out, weights


@triton.jit
def _mix_decode_streams(State, Query, Out, WIDTH: tl.constexpr, START: tl.constexpr,
                        CONTIGUOUS: tl.constexpr, EXTRA: tl.constexpr,
                        COUNT: tl.constexpr, EPS: tl.constexpr, INV_SQRT_WIDTH: tl.constexpr,
                        HIDDEN: tl.constexpr, ROWS: tl.constexpr):
    query_idx = tl.program_id(0)
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, HIDDEN)
    channel = START + rows
    state_rows = CONTIGUOUS
    if EXTRA >= 0:
        channel = tl.where(rows == CONTIGUOUS, EXTRA, channel)
        state_rows += 1
    inputs = tl.load(State + channel[:, None] * WIDTH + cols[None, :],
                     (rows[:, None] < state_rows) & (cols[None, :] < WIDTH), 0).to(tl.float32)
    query = tl.load(Query + query_idx * WIDTH + cols, cols < WIDTH, 0)
    output, _ = _mix_rows(inputs, query, rows, WIDTH, COUNT, EPS, INV_SQRT_WIDTH)
    tl.store(Out + query_idx * WIDTH + cols, output, cols < WIDTH)


def mix_decode_streams(state, query, eps, start, contiguous, extra = -1):
    count = contiguous + (extra >= 0)
    width = state.shape[-1]
    queries = query.numel() // width
    out = torch.empty((1, 1, queries, width), dtype = torch.float, device = state.device)
    _mix_decode_streams[(queries,)](state, query, out,
                                    width, start, contiguous, extra, count, eps,
                                    width ** -0.5, triton.next_power_of_2(width),
                                    triton.next_power_of_2(count), num_warps = 8)
    return out


@triton.jit
def _route_experts(Logits, Bias, Selected, Weights, COUNT: tl.constexpr,
                   SLOTS: tl.constexpr, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    ids = tl.arange(0, BLOCK)
    logits = tl.load(Logits + ids, ids < COUNT, 0)
    bias = tl.load(Bias + ids, ids < COUNT, 0)
    scores = 1.0 / (1.0 + libdevice.exp(-logits))
    rank = tl.where(ids < COUNT, scores + bias, -float("inf")).to(tl.uint32, bitcast = True)
    # Order IEEE floats as unsigned keys and retain the expert index.
    rank = tl.where(rank & 0x80000000 != 0, ~rank, rank ^ 0x80000000)
    keys = (rank.to(tl.uint64) << 32) | ids.to(tl.uint64)
    selected = tl.sort(tl.topk(keys, SLOTS).to(tl.int32))
    logits = tl.load(Logits + selected)
    scores = 1.0 / (1.0 + libdevice.exp(-logits))
    weights = scores / (tl.sum(scores, axis = 0) + 1e-20) * SCALE
    slots = tl.arange(0, SLOTS)
    tl.store(Selected + slots, selected)
    tl.store(Weights + slots, weights)


def route_experts(logits, bias, slots, scale):
    count = logits.shape[-1]
    selected = torch.empty((1, slots), dtype = torch.long, device = logits.device)
    weights = torch.empty((1, slots), dtype = torch.float, device = logits.device)
    _route_experts[(1,)](logits, bias, selected, weights, count, slots, scale,
                         triton.next_power_of_2(count), num_warps = 4)
    return selected, weights


@triton.jit
def _merge_experts(Values, Weights, Out, WIDTH: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr):
    slots = tl.arange(0, SLOTS)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Values + slots[:, None] * WIDTH + cols[None, :], cols[None, :] < WIDTH, 0)
    weights = tl.load(Weights + slots)
    out = tl.sum(values.to(tl.bfloat16).to(tl.float32) * weights[:, None], axis = 0)
    tl.store(Out + cols, out, cols < WIDTH)


def merge_experts(values, weights):
    slots, _, width = values.shape
    out = torch.empty((1, 1, width), dtype = torch.bfloat16, device = values.device)
    _merge_experts[(triton.cdiv(width, 128),)](values, weights, out, width, slots, 128, num_warps = 4)
    return out


@triton.jit
def _merge_prefill_experts(Values, Rows, Weights, Out, WIDTH: tl.constexpr, SLOTS: tl.constexpr,
                           BLOCK: tl.constexpr):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for slot in tl.static_range(SLOTS):
        offset = token * SLOTS + slot
        row = tl.load(Rows + offset)
        weight = tl.load(Weights + offset)
        value = tl.load(Values + row * WIDTH + columns, columns < WIDTH, 0)
        result += value.to(Out.dtype.element_ty).to(tl.float32) * weight
    tl.store(Out + token * WIDTH + columns, result, columns < WIDTH)


def merge_prefill_experts(values, rows, weights, dtype):
    tokens, slots = rows.shape
    width = values.shape[-1]
    out = torch.empty((tokens, width), dtype = dtype, device = values.device)
    _merge_prefill_experts[(tokens, triton.cdiv(width, 128))](values, rows, weights, out, width, slots, 128,
                                                             num_warps = 4, enable_fp_fusion = False)
    return out


@triton.jit
def _pack_decode_state(X, Residual, MLP, Out, WIDTH: tl.constexpr, CHANNELS: tl.constexpr,
                       SAVED_BLOCK: tl.constexpr, BANK_START: tl.constexpr, BANK_SOURCE: tl.constexpr,
                       BLOCK: tl.constexpr):
    row = tl.program_id(1)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < WIDTH
    if row == 0:
        residual = tl.load(Residual + cols, valid, 0)
        mlp = tl.load(MLP + cols, valid, 0).to(tl.float32)
        value = (residual + mlp).to(Out.dtype.element_ty)
    else:
        source = tl.where(row == SAVED_BLOCK, 0, row)
        if BANK_SOURCE:
            source = tl.where(row >= BANK_START, row - BANK_START + BANK_SOURCE, source)
            source = tl.where(row == CHANNELS - 1, 0, source)
        value = tl.load(X + source * WIDTH + cols, valid, 0)
    tl.store(Out + row * WIDTH + cols, value, valid)


def pack_decode_state(x, residual, mlp, saved_block = 0, bank_start = 0, bank_source = 0):
    channels, width = x.shape[-2:]
    out = torch.empty_like(x)
    _pack_decode_state[(triton.cdiv(width, 128), channels)](
        x, residual, mlp, out, width, channels, saved_block, bank_start, bank_source, 128, num_warps = 4)
    return out


@triton.jit
def _update_decode_state(X, Residual, MLP, WIDTH: tl.constexpr, CHANNELS: tl.constexpr,
                         SAVED_BLOCK: tl.constexpr, BANK_START: tl.constexpr, BANK_SOURCE: tl.constexpr,
                         BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < WIDTH
    if SAVED_BLOCK or BANK_SOURCE:
        partial = tl.load(X + cols, valid, 0)
    if SAVED_BLOCK:
        tl.store(X + SAVED_BLOCK * WIDTH + cols, partial, valid)
    if BANK_SOURCE:
        # The bank follows all block channels, so their spans are disjoint.
        for row in tl.static_range(CHANNELS - BANK_START - 1):
            value = tl.load(X + (BANK_SOURCE + row) * WIDTH + cols, valid, 0)
            tl.store(X + (BANK_START + row) * WIDTH + cols, value, valid)
        tl.store(X + (CHANNELS - 1) * WIDTH + cols, partial, valid)
    residual = tl.load(Residual + cols, valid, 0)
    mlp = tl.load(MLP + cols, valid, 0).to(tl.float32)
    tl.store(X + cols, residual + mlp, valid)


def update_decode_state(x, residual, mlp, saved_block, bank_start, bank_source):
    channels, width = x.shape[-2:]
    _update_decode_state[(triton.cdiv(width, 128),)](
        x, residual, mlp, width, channels, saved_block, bank_start, bank_source, 128, num_warps = 4)
    return x
