from __future__ import annotations

import math

import torch
from typing_extensions import override

from ...cache.fp16 import CacheLayer_fp16
from ...cache.recurrent import host_copy
from ...ext import exllamav3_ext as ext
from ..short_conv import ShortConvState


class Inkling2BF16CacheLayer(CacheLayer_fp16):
    """Unquantized global history in the same precision as projected K and V."""

    @override
    def alloc(self, device):
        super().alloc(device)
        self.k = self.k.view(torch.bfloat16)
        self.v = self.v.view(torch.bfloat16)

    @override
    def update_kv_direct(self, cache_seqlens, block_table, k, v, length):
        # The paged update copies 16-bit words without reading their values.
        ext.paged_kv_cache_update(k.view(torch.half), v.view(torch.half),
                                  self.k.view(torch.half), self.v.view(torch.half), block_table, cache_seqlens)


class Inkling2State(ShortConvState):
    # The rings retain the window plus speculative history. Rewinding only
    # changes the absolute end position, and stashing reads the active window.
    stash_by_rollback = True

    def __init__(self, cache, slot, position, **kwargs):
        super().__init__(cache, slot, position, **kwargs)
        self.rewind_floor = position

    @override
    def rollback_capacity(self):
        return self.position - self.rewind_floor

    @override
    def rewind(self, num_tokens):
        if not 0 <= num_tokens <= self.rollback_capacity():
            raise ValueError("Inkling 2 rewind exceeds the retained history")
        self.position -= num_tokens
        self.last_history = 0

    def can_stash_at(self, position):
        return 0 <= self.position - position <= self.rollback_capacity()

    @override
    def post_advance(self):
        self.rewind_floor = max(self.rewind_floor, self.position - self.cache.max_history)

    @override
    def reset(self):
        super().reset()
        self.rewind_floor = 0

    @override
    def stash_layers(self, layers):
        return {key: layer.stash(self.slot, self.position) for key, layer in layers.items()}

    @override
    def unstash(self, stashed):
        if self.position != stashed["position"]:
            raise ValueError("Inkling 2 checkpoint position does not match the cache")
        for key, layer in self.cache.get_all_recurrent_layers().items():
            layer.unstash(self.slot, self.position, stashed[key])


class Inkling2LayerState:

    def __init__(self, module, max_batch_size, max_history, cache_id):
        cfg = module.config
        self.max_history = max_history
        kv_width = module.kv_heads * module.head_dim
        self.saved_lengths = [cfg.conv_size - 1] * 4
        widths = [(kv_width,), (kv_width,), (cfg.hidden_size,), (cfg.hidden_size,)]
        if module.local:
            self.saved_lengths.extend([cfg.sliding_window - 1] * 2)
            widths.extend([(module.kv_heads, module.head_dim)] * 2)
        self.shapes = [(max_batch_size, keep + max_history, *width)
                       for keep, width in zip(self.saved_lengths, widths, strict = True)]
        self.tensors = []

    def alloc(self, device):
        self.tensors = [torch.empty(shape, dtype = torch.bfloat16, device = device) for shape in self.shapes]

    def free(self):
        self.tensors = []

    @torch.inference_mode()
    def clear(self, slot):
        for tensor in self.tensors:
            tensor[slot].zero_()

    def get_checkpoint_size(self):
        return sum(2 * keep * math.prod(shape[2:])
                   for keep, shape in zip(self.saved_lengths, self.shapes, strict = True))

    def storage_size(self):
        return sum(t.numel() * t.element_size() for t in self.tensors)

    def get_state_tensors(self):
        return self.tensors

    def get(self, stream, slot, position):
        tensor = self.tensors[stream][slot]
        count = min(position, self.saved_lengths[stream])
        if not count:
            return tensor[:0].clone()
        start = (position - count) % tensor.shape[0]
        end = start + count
        if end <= tensor.shape[0]:
            return tensor[start:end].clone()
        return torch.cat((tensor[start:], tensor[:end - tensor.shape[0]]), dim = 0)

    def append(self, stream, slot, position, values):
        tensor = self.tensors[stream][slot]
        end = position + values.shape[0]
        capacity = tensor.shape[0]
        count = min(values.shape[0], capacity)
        if count:
            start = (end - count) % capacity
            first = min(count, capacity - start)
            values = values[-count:]
            tensor[start:start + first].copy_(values[:first])
            if first < count:
                tensor[:count - first].copy_(values[first:])

    @torch.inference_mode()
    def stash(self, slot, position):
        return tuple(host_copy(self.get(stream, slot, position)) for stream in range(len(self.tensors)))

    @torch.inference_mode()
    def unstash(self, slot, position, stashed):
        for stream, values in enumerate(stashed):
            self.append(stream, slot, position - values.shape[0], values.to(self.tensors[stream].device))
