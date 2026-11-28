from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from exllamav3.modules.arch_specific.inkling2 import mix, rms
from exllamav3.modules.arch_specific.inkling2_ops import attention_gate, controller_step, decode_norm, dynamic_conv_step, \
    expert_activation, merge_experts, mix_decode_streams, mix_streams, pack_decode_state, prefill_conv, prepare_local_kv, \
    reference_linear, route_experts, static_conv_step, update_decode_state
from exllamav3.modules.arch_specific.inkling2_state import Inkling2LayerState, Inkling2State


@pytest.mark.nogpu
def test_rewind_and_restore_after_local_ring_wrap():
    cfg = SimpleNamespace(conv_size = 4, sliding_window = 8, hidden_size = 4)
    module = SimpleNamespace(config = cfg, kv_heads = 1, head_dim = 4, local = True)
    local = Inkling2LayerState(module, max_batch_size = 2, max_history = 4, cache_id = 0)
    with torch.inference_mode():
        local.alloc(torch.device("cpu"))
    cache = SimpleNamespace(
        model = SimpleNamespace(loaded_tp = False),
        max_history = 4,
        get_all_recurrent_layers = lambda: {(6, 1): local},
    )
    state = Inkling2State(cache, 0, 0)
    with torch.inference_mode():
        for stream, tensor in enumerate(local.tensors):
            values = torch.arange(24, dtype = torch.bfloat16).reshape(24, *([1] * (tensor.ndim - 2)))
            local.append(stream, 0, 0, values.expand(24, *tensor.shape[2:]))
    state.position = 24
    state.post_advance()
    assert state.rollback_capacity() == 4
    state.rewind(4)
    assert state.position == 20
    snapshot = state.stash()
    restored = Inkling2State(cache, 1, 20, clear = False, stashed = snapshot)
    assert restored.rollback_capacity() == 0
    for stream, keep in enumerate(local.saved_lengths):
        got = local.get(stream, restored.slot, restored.position)
        expected = torch.arange(20 - keep, 20, dtype = torch.bfloat16)
        assert torch.equal(got.reshape(keep, -1)[:, 0], expected)
    with pytest.raises(ValueError, match = "retained history"):
        restored.rewind(1)


@pytest.mark.cuda_only
def test_single_token_conv_matches_full_conv_across_wrap(device):
    gen = torch.Generator(device = device).manual_seed(0)
    values = torch.randn((1, 17, 128), device = device, generator = gen).bfloat16()
    weights = torch.randn((128, 1, 4), device = device, generator = gen).bfloat16().float()
    ring = torch.empty((3, 128), device = device, dtype = values.dtype)
    x = values.float()
    conv = F.conv1d(x.transpose(1, 2), weights, padding = 3, groups = 128)[..., :x.shape[1]]
    expected = ((conv.transpose(1, 2) + x) / (5 ** 0.5)).bfloat16()
    actual = torch.cat([static_conv_step(values[:, i:i + 1], weights, ring, i) for i in range(values.shape[1])], dim = 1)
    torch.testing.assert_close(actual, expected, atol = 2e-4, rtol = 5e-3)


@pytest.mark.cuda_only
def test_fused_local_kv_matches_separate_convolution_and_norm(device):
    gen = torch.Generator(device = device).manual_seed(81)
    heads, dim, taps, capacity = 8, 128, 4, 11
    width = heads * dim
    key_weight, value_weight = torch.randn((2, width, 1, taps), generator = gen, device = device)
    reference_rings = torch.randn((2, capacity, width), generator = gen, device = device).bfloat16()
    fused_rings = reference_rings.clone()
    position = torch.zeros((1,), device = device, dtype = torch.int32)
    for index in (0, 1, 3, capacity - 1, capacity, capacity + 1, 125952):
        position.fill_(index)
        k, v = torch.randn((2, 1, 1, width), generator = gen, device = device).bfloat16()
        key = static_conv_step(k, key_weight, reference_rings[0], position).unflatten(-1, (heads, dim))
        value = static_conv_step(v, value_weight, reference_rings[1], position).unflatten(-1, (heads, dim))
        expected_key = decode_norm(key, None, 21.0, clip = True).flatten(-2)
        expected_value = decode_norm(value, None, 1e-6).flatten(-2)
        actual_key, actual_value = prepare_local_kv(k, v, key_weight, value_weight, fused_rings[0],
                                                  fused_rings[1], position, dim, 21.0, 1e-6)
        assert torch.equal(actual_key, expected_key)
        assert torch.equal(actual_value, expected_value)
        assert torch.equal(fused_rings, reference_rings)


@pytest.mark.cuda_only
def test_dynamic_conv_matches_torch_with_device_position(device):
    gen = torch.Generator(device = device).manual_seed(0)
    values = torch.randn((17, 128), device = device, generator = gen).bfloat16()
    weight = torch.randn((4, 128), device = device, generator = gen).bfloat16().float()
    projections = torch.randn((17, 2, 4), device = device, generator = gen).bfloat16().float()
    ring = torch.empty((5, 128), device = device, dtype = values.dtype)
    position = torch.zeros((1,), dtype = torch.int32, device = device)
    outputs = []
    for i, (x, projection) in enumerate(zip(values, projections, strict = True)):
        position.fill_(i)
        outputs.append(dynamic_conv_step(x, projection, weight, ring, position, 64))
    windows = F.pad(values.float().T, (3, 0)).unfold(-1, 4, 1).flip(-1).permute(1, 2, 0)
    kernels = projections.repeat_interleave(64, dim = 1).transpose(1, 2) + weight
    reference = ((windows.mul(kernels).sum(1) + values.float()) / 3).bfloat16()
    torch.testing.assert_close(torch.stack(outputs), reference, atol = 5e-4, rtol = 5e-3)


@pytest.mark.cuda_only
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("device_position", [False, True])
def test_prefill_conv_reads_wrapped_history(device, dynamic, device_position):
    gen = torch.Generator(device = device).manual_seed(11)
    values = torch.randn((1, 31, 128), device = device, generator = gen).bfloat16()
    ring = torch.empty((7, 128), device = device, dtype = values.dtype)
    if dynamic:
        weight = torch.randn((4, 128), device = device, generator = gen)
        projection = torch.randn((1, 31, 2, 4), device = device, generator = gen)
        windows = F.pad(values[0].float().T, (3, 0)).unfold(-1, 4, 1).flip(-1).permute(1, 2, 0)
        kernels = projection[0].repeat_interleave(64, dim = 1).transpose(1, 2) + weight
        expected = (windows.mul(kernels).sum(1) + values.float()) / 3
    else:
        weight = torch.randn((128, 1, 4), device = device, generator = gen)
        conv = F.conv1d(values.float().transpose(1, 2), weight, padding = 3, groups = 128)[..., :31]
        expected = (conv.transpose(1, 2) + values.float()) / (5 ** 0.5)
    chunks = []
    for start, end in ((0, 9), (9, 20), (20, 31)):
        gates = projection[:, start:end].contiguous() if dynamic else None
        chunk = values[:, start:end].contiguous()
        position = torch.tensor([start], device = device, dtype = torch.int32) if device_position else start
        chunks.append(prefill_conv(chunk, weight, ring, position, gates, 64 if dynamic else 0))
        keep = max(start, end - len(ring))
        indices = torch.arange(keep, end, device = device) % len(ring)
        if device_position:
            torch.testing.assert_close(ring[indices], values[0, keep:end], rtol = 0, atol = 0)
        else:
            ring[indices] = values[0, keep:end]
    torch.testing.assert_close(torch.cat(chunks, dim = 1), expected.bfloat16(), atol = 5e-4, rtol = 5e-3)


@pytest.mark.cuda_only
def test_grouped_expert_softcap_matches_torch(device):
    gen = torch.Generator(device = device).manual_seed(0)
    data = (torch.randn((8, 1, 2304), device = device, generator = gen) * 5).half()
    gate, up = data.float().chunk(2, dim = -1)
    expected = ((4 * (gate / 4).tanh()) * gate.sigmoid()) * (25 * (up / 25).tanh())
    torch.testing.assert_close(expert_activation(data, 4.0, 25.0), expected.half(), atol = 1e-5, rtol = 1e-3)


@pytest.mark.cuda_only
@pytest.mark.parametrize("count,queries", [(2, 4), (5, 1)])
@pytest.mark.parametrize("tokens", [1, 5])
def test_decode_stream_mix_matches_torch(device, count, queries, tokens):
    gen = torch.Generator(device = device).manual_seed(0)
    sources = torch.randn((1, tokens, count, 2304), device = device, generator = gen).bfloat16()
    query = torch.randn((queries, 2304), device = device, generator = gen)
    actual = mix_streams(sources, query, 1e-5)
    expected = mix(sources, query, 1e-5)
    torch.testing.assert_close(actual, expected, atol = 2e-6, rtol = 3e-5)
    if tokens == 1:
        state = torch.cat((sources[..., -1:, :], sources[..., :-1, :]), dim = -2)
        direct = mix_decode_streams(state, query, 1e-5, 1, count - 1, extra = 0)
        torch.testing.assert_close(direct, actual[0], atol = 0, rtol = 0)


@pytest.mark.cuda_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float])
def test_reference_projection_matches_across_token_chunks(device, dtype):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 51, 128), device = device, generator = gen).to(dtype)
    weight = torch.randn((128, 73), device = device, generator = gen).to(dtype).mT
    full = reference_linear(x, weight)
    chunked = torch.cat([reference_linear(t, weight) for t in x.split((1, 13, 37), dim = 1)], dim = 1)
    torch.testing.assert_close(chunked, full, atol = 0, rtol = 0)


@pytest.mark.cuda_only
def test_reference_projection_deinterleaves_gate_up_weights(device):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 27, 128), device = device, generator = gen).bfloat16()
    interleaved = torch.randn((146, 128), device = device, generator = gen).bfloat16()
    separate = interleaved.reshape(73, 2, 128).transpose(0, 1).reshape(146, 128)
    actual = reference_linear(x, interleaved, interleaved_gate_up = True)
    torch.testing.assert_close(actual, reference_linear(x, separate), atol = 0, rtol = 0)


@pytest.mark.cuda_only
@pytest.mark.parametrize("saved_block,bank_source", [(0, 0), (2, 0), (0, 3)])
def test_packed_decode_state_matches_block_and_bank_update(device, saved_block, bank_source):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 1, 7, 257), device = device, generator = gen).bfloat16()
    residual = torch.randn((1, 1, 257), device = device, generator = gen)
    mlp = torch.randn((1, 1, 257), device = device, generator = gen).bfloat16()
    expected = list(x.unbind(-2))
    expected[0] = (residual + mlp).bfloat16()
    if saved_block:
        expected[saved_block] = x[..., 0, :]
    if bank_source:
        expected[5:] = [x[..., bank_source, :], x[..., 0, :]]
    expected = torch.stack(expected, dim = -2)
    actual = pack_decode_state(x, residual, mlp, saved_block, 5, bank_source)
    torch.testing.assert_close(actual, expected, atol = 0, rtol = 0)
    assert update_decode_state(x, residual, mlp, saved_block, 5, bank_source) is x
    torch.testing.assert_close(x, expected, atol = 0, rtol = 0)


@pytest.mark.cuda_only
def test_grouped_decode_routing_matches_torch(device):
    gen = torch.Generator(device = device).manual_seed(0)
    logits = torch.randn((1, 127), device = device, generator = gen)
    bias = torch.randn((127,), device = device, generator = gen) * 0.125
    indices, weights = route_experts(logits, bias, 8, 8.0)
    scores = logits.sigmoid()
    selected = (scores + bias).topk(8).indices.sort().values
    expected_weights = scores.gather(-1, selected)
    expected_weights = expected_weights / expected_weights.sum(-1, keepdim = True) * 8.0
    torch.testing.assert_close(indices, selected)
    torch.testing.assert_close(weights, expected_weights)
    values = torch.randn((8, 1, 2304), device = device, generator = gen).half()
    reference = (values.bfloat16().float() * expected_weights.view(-1, 1, 1)).sum(0, keepdim = True).bfloat16()
    torch.testing.assert_close(merge_experts(values, weights), reference, atol = 3e-4, rtol = 8e-3)


@pytest.mark.cuda_only
def test_decode_normalization_matches_torch(device):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 1, 2304), device = device, generator = gen).bfloat16()
    weight = torch.randn((2304,), device = device, generator = gen)
    torch.testing.assert_close(decode_norm(x, weight, 1e-5), rms(x, 1e-5, weight), atol = 1e-5, rtol = 8e-3)
    x = x.view(1, 1, 18, 128)
    weight = weight.view(18, 128)
    values = x.float() * weight
    clipped = values * (5 / (torch.linalg.vector_norm(values, dim = -1, keepdim = True) + 1e-6)).clamp(max = 1.0)
    torch.testing.assert_close(decode_norm(x, weight, 5.0, clip = True), clipped.bfloat16(), atol = 1e-5, rtol = 8e-3)


@pytest.mark.cuda_only
def test_single_token_attention_gate_matches_torch(device):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 1, 3072), device = device, generator = gen).bfloat16()
    gate = torch.randn(x.shape, device = device, generator = gen).bfloat16()
    expected = (x.float() * gate.float().sigmoid()).bfloat16()
    torch.testing.assert_close(attention_gate(x, gate), expected, atol = 0, rtol = 0)
    torch.testing.assert_close(attention_gate(x, gate, out_dtype = torch.half), expected.half(), atol = 0, rtol = 0)


@pytest.mark.cuda_only
def test_decode_controller_matches_torch(device):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 1, 2304), device = device, generator = gen)
    message = torch.randn((1, 1, 2304), device = device, generator = gen)
    down = (torch.randn((64, 4608), device = device, generator = gen) * 0.02).bfloat16()
    gain = torch.randn((2304, 64), device = device, generator = gen) * 0.02
    forget = torch.randn((2304, 64), device = device, generator = gen) * 0.02
    inp = torch.cat((rms(x, 1e-5), rms(message, 1e-5)), dim = -1).bfloat16()
    reduced = F.linear(inp, down).float()
    expected = (1 - F.linear(reduced, forget).tanh()) * x + F.linear(reduced, gain).tanh() * message
    actual = controller_step(x, message, down, gain, forget, 1e-5)
    torch.testing.assert_close(actual, expected, atol = 2e-4, rtol = 2e-3)


@pytest.mark.cuda_only
@pytest.mark.parametrize("shared_x", [False, True])
def test_batched_attention_controllers_match_individual_steps(device, shared_x):
    gen = torch.Generator(device = device).manual_seed(0)
    x = torch.randn((1, 1, 1 if shared_x else 3, 128), device = device, generator = gen)
    messages = torch.randn((1, 1, 3, 128), device = device, generator = gen)
    down = (torch.randn((3, 64, 256), device = device, generator = gen) * 0.02).bfloat16()
    gain = torch.randn((3, 128, 64), device = device, generator = gen) * 0.02
    forget = torch.randn((3, 128, 64), device = device, generator = gen) * 0.02
    expected = torch.stack([controller_step(x[..., 0 if shared_x else i, :], messages[..., i, :],
                                           down[i], gain[i], forget[i], 1e-5) for i in range(3)], dim = -2)
    actual = controller_step(x, messages, down, gain, forget, 1e-5)
    torch.testing.assert_close(actual, expected, atol = 0, rtol = 0)
