from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn.inkling2 import inkling2_attention, inkling2_varlen_attention


def test_device_position_reads_wrapped_local_ring(device):
    gen = torch.Generator(device = device).manual_seed(1)
    heads, kv_heads, dim = 4, 2, 128
    q = torch.randn((heads, 1, dim), device = device, generator = gen).bfloat16()
    k = torch.randn((kv_heads, 1, dim), device = device, generator = gen).bfloat16()
    v = torch.randn((kv_heads, 1, dim), device = device, generator = gen).bfloat16()
    bias = torch.zeros((1, heads, 32), device = device, dtype = q.dtype)
    sink = torch.zeros((1, heads), device = device, dtype = q.dtype)
    window, capacity, cursor = 96, 128, 259
    keys = torch.randn((capacity, kv_heads, dim), device = device, generator = gen).bfloat16()
    values = torch.randn_like(keys)
    pos = torch.tensor([cursor], device = device, dtype = torch.int32)
    order = torch.arange(cursor - window + 1, cursor, device = device) % capacity
    expected = inkling2_attention(q, k, v, bias, sink, keys[order], values[order], window - 1, window)
    actual = inkling2_attention(q, k, v, bias, sink, keys, values, pos, window, ring_capacity = capacity)
    torch.testing.assert_close(actual, expected, atol = 0, rtol = 0)


@pytest.mark.cuda_only
@pytest.mark.cc(8, 0)
@pytest.mark.parametrize("length,history,window,paged,bits", [
    (1, 1301, 0, True, None),
    (1, 4099, 0, True, None),
    (1, 8193, 0, True, (8, 4)),
    (7, 4099, 0, True, (8, 8)),
    (5, 8193, 0, True, (8, 8)),
    (5, 8193, 0, True, (8, 4)),
    (57, 1301, 0, True, None),
    (57, 1301, 0, True, (4, 6)),
    (257, 4227, 0, True, (8, 8)),
    (257, 4227, 0, True, (8, 4)),
    (57, 121, 128, False, None),
    (33, 0, 128, False, None),
    (64, 0, 128, False, None),
])
def test_relative_bias_and_query_sinks(device, length, history, window, paged, bits):
    gen = torch.Generator(device = device).manual_seed(137)

    def random(*shape):
        return torch.randn(*shape, dtype = torch.bfloat16, device = device, generator = gen)

    q = random(6, length, 128)
    k, v = random(2, length, 128), random(2, length, 128)
    bias, sink = random(length, 6, 1024), random(length, 6) * 4
    old_k, old_v = random(history, 2, 128), random(history, 2, 128)
    pages = None
    quant = None
    stored_k, stored_v = old_k, old_v
    if paged:
        size = PAGE_SIZE
        count = (history + size - 1) // size
        pages = torch.arange(count - 1, -1, -1, dtype = torch.int32, device = device)
        stored_k, stored_v = (random(count, size, 2, 128).half() for _ in range(2))
        for logical, physical in enumerate(range(count - 1, -1, -1)):
            for target, source in ((stored_k, old_k), (stored_v, old_v)):
                chunk = source[logical * size:(logical + 1) * size]
                target[physical, :len(chunk)] = chunk
    if bits:
        geometry = SimpleNamespace(num_kv_heads = 2, head_dim = 128)
        layer = CacheLayer_quant(None, geometry, 0, count * PAGE_SIZE, *bits)
        layer.alloc(device)
        length_tensor = torch.tensor([history], device = device, dtype = torch.int32)
        layer.update_kv_direct(torch.zeros_like(length_tensor), pages.unsqueeze(0),
                               old_k.unsqueeze(0).half(), old_v.unsqueeze(0).half(), history)
        dk, dv = layer.get_kv(length_tensor, pages.unsqueeze(0))
        old_k = dk.index_select(0, pages.long()).flatten(0, 1)[:history].bfloat16()
        old_v = dv.index_select(0, pages.long()).flatten(0, 1)[:history].bfloat16()
        stored_k, sk, stored_v, sv, kb, vb = layer.get_qkv()
        quant = sk, sv, kb, vb
    got = inkling2_attention(q, k, v, bias, sink, stored_k, stored_v, history, window, pages, quant,
                            verify = 2 <= length <= 8 and history >= 8192)

    keys = torch.cat((old_k.transpose(0, 1), k), dim = 1).repeat_interleave(3, dim = 0)
    values = torch.cat((old_v.transpose(0, 1), v), dim = 1).repeat_interleave(3, dim = 0)
    dist = history + torch.arange(length, device = device)[:, None] - torch.arange(history + length, device = device)
    relative = bias.transpose(0, 1).gather(-1, dist.clamp(0, 1023).expand(6, -1, -1))
    relative.masked_fill_((dist < 0) | (dist >= 1024), 0)
    scores = (q @ keys.mT) * (128 ** -0.5) + relative
    mask = (dist < 0) | ((dist >= window) if window else False)
    scores.masked_fill_(mask, -torch.inf)
    scores = torch.cat((scores, sink.T.unsqueeze(-1)), dim = -1)
    expected = scores.float().softmax(dim = -1)[..., :-1].to(q.dtype) @ values
    torch.testing.assert_close(got.float(), expected.float(), atol = 1e-2, rtol = 0)
    if history == 0:
        normalized = inkling2_attention(q, k, v, bias, sink, old_k, old_v, 0, window, normalize = True)
        torch.testing.assert_close(normalized.float(), expected.float(), atol = 1e-2, rtol = 0)


@pytest.mark.cuda_only
@pytest.mark.cc(8, 0)
@pytest.mark.parametrize("context_length,packed", [(131072, False), (131072, True), (262144, False), (262144, True)])
def test_long_paged_decode_with_sink(device, context_length, packed):
    q = torch.zeros((3, 1, 128), dtype = torch.bfloat16, device = device)
    new_k = q[:1].contiguous()
    new_v = torch.ones_like(new_k)
    bias = torch.zeros((1, 3, 1024), dtype = q.dtype, device = device)
    sink = torch.tensor([[11.0, 12.0, 13.0]], dtype = q.dtype, device = device)
    count = context_length // PAGE_SIZE
    old_k = torch.zeros((count, PAGE_SIZE, 1, 128), dtype = torch.half, device = device)
    old_v = torch.ones_like(old_k)
    pages = torch.arange(count - 1, -1, -1, dtype = torch.int32, device = device)
    quant = None
    old_value = old_v[0, 0, 0].float()
    if packed:
        geometry = SimpleNamespace(num_kv_heads = 1, head_dim = 128)
        layer = CacheLayer_quant(None, geometry, 0, context_length, 8, 8)
        layer.alloc(device)
        flat_k = old_k.view(1, -1, 1, 128)
        flat_v = old_v.view(1, -1, 1, 128)
        for start in range(0, context_length, 8192):
            offset = torch.tensor([start], device = device, dtype = torch.int32)
            layer.update_kv_direct(offset, pages.unsqueeze(0),
                                   flat_k[:, start:start + 8192], flat_v[:, start:start + 8192], 8192)
        one = torch.ones(1, device = device, dtype = torch.int32)
        _, dequantized_v = layer.get_kv(one, pages.unsqueeze(0))
        old_value = dequantized_v[-1, 0, 0].bfloat16().float()
        old_k, sk, old_v, sv, kb, vb = layer.get_qkv()
        quant = sk, sv, kb, vb
    result = inkling2_attention(q, new_k, new_v, bias, sink, old_k, old_v,
                               context_length - 1, 0, pages, quant)
    denominator = (context_length + sink.float().exp()).T.unsqueeze(-1)
    expected = ((context_length - 1) * old_value + 1) / denominator
    torch.testing.assert_close(result.float(), expected, atol = 2e-3, rtol = 0)
    if packed:
        position = torch.tensor([context_length - 1], dtype = torch.int32, device = device)
        dynamic = inkling2_attention(q, new_k, new_v, bias, sink, old_k, old_v, position, 0, pages, quant,
                                     split_count = 32)
        torch.testing.assert_close(dynamic, result, atol = 0, rtol = 0)


@pytest.mark.cuda_only
@pytest.mark.cc(8, 0)
def test_packed_segments_keep_relative_positions_local(device):
    lengths = [7, 33, 57]
    edges = [0, 7, 40, 97]
    segments = torch.tensor(edges, dtype = torch.int32, device = device)
    generator = torch.Generator(device = device).manual_seed(447)

    def tensor(*shape):
        return torch.randn(*shape, dtype = torch.bfloat16, device = device, generator = generator)

    q = tensor(edges[-1], 6, 128)
    k, v = tensor(edges[-1], 2, 128), tensor(edges[-1], 2, 128)
    bias, sink = tensor(edges[-1], 6, 32), tensor(edges[-1], 6)
    got = inkling2_varlen_attention(q, k, v, bias, sink, segments, max(lengths), 16)
    for start, end in zip(edges, edges[1:]):
        sl = slice(start, end)
        qr, kr, vr = (t[sl].transpose(0, 1) for t in (q, k, v))
        ref = inkling2_attention(qr, kr, vr, bias[sl], sink[sl], kr, vr, 0, 16, normalize = True)
        torch.testing.assert_close(got[sl], ref.transpose(0, 1), atol = 4e-3, rtol = 0)
