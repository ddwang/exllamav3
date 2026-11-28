from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from typing_extensions import override

from ...constants import PAGE_SIZE
from ...cache.fp16 import CacheLayer_fp16
from ...cache.quant import CacheLayer_quant
from ...ext import exllamav3_ext as ext
from ...util.tensor import get_for_device, g_tensor_cache
from ..attention_fn.inkling2 import inkling2_attention, inkling2_varlen_attention
from ..linear import Linear
from ..module import Module
from ..multilinear import MultiLinear, SlicedMultiLinear
from ..quant.fp16 import LinearFP16, PackedSegment, packed_fmt
from .inkling2_ops import attention_gate, controller_step, decode_norm, dynamic_conv_step, \
    expert_activation as expert_activation_cuda, merge_experts, merge_prefill_experts, mix_decode_streams, mix_streams, \
    pack_decode_state, \
    pack_prefill_experts, prefill_conv, prefill_expert_activation, prepare_local_kv, reference_linear, route_experts, \
    static_conv_step, store_local_kv, update_decode_state
from .inkling2_state import Inkling2BF16CacheLayer, Inkling2LayerState

if TYPE_CHECKING:
    from ...architecture.inkling2 import Inkling2LoopConfig


def rms(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None, reference_math = False):
    if reference_math:
        return decode_norm(x.contiguous(), weight, eps)
    normed = x.float()
    normed = normed * torch.rsqrt(normed.square().mean(-1, keepdim = True) + eps)
    if weight is not None:
        normed = normed * weight
    return normed.to(x.dtype)


def mix(sources: torch.Tensor, query: torch.Tensor, eps: float):
    sources = rms(sources.float(), eps)
    query = query.reshape(-1, sources.shape[-1]).expand(*sources.shape[:-2], -1, -1)
    weights = torch.softmax((query @ sources.mT) * (sources.shape[-1] ** -0.5), dim = -1)
    return weights @ sources, weights


def dequantize_experts(config: Inkling2LoopConfig, key: str, compute_dtype: torch.dtype,
                       storage_dtype: torch.dtype, interleaved: bool = False):
    stc = config.stc
    weight = stc.get_tensor(key, no_defer = True, allow_bf16 = True)

    def gate_up_layout(rows):
        if interleaved:
            # Match HF's contiguous gate/up GEMM layout. Splitting the
            # interleaved output instead can change BF16 rounding by column.
            rows = rows.unflatten(-2, (rows.shape[-2] // 2, 2)).transpose(-3, -2).flatten(-3, -2)
        return rows

    if weight.dtype in (torch.half, torch.bfloat16):
        return gate_up_layout(weight).to(storage_dtype)
    transform = config.source_formats.get(key)
    if transform not in ("nvfp4_nearest", "mxfp8_nearest"):
        raise ValueError(f"Missing or unsupported Inkling 2 expert format for {key}: {transform}")
    nvfp4 = transform == "nvfp4_nearest"
    columns = weight.shape[-1] * (2 if nvfp4 else 1)
    output = torch.empty((*weight.shape[:-1], columns), dtype = storage_dtype)
    scale = stc.get_tensor(key + "_scale", no_defer = True)
    if nvfp4:
        codes = torch.tensor((0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6))
        byte = torch.arange(256)
        unpack = torch.stack((codes[byte & 15], codes[byte >> 4]), dim = -1)
        amax = stc.get_tensor(key + "_amax", no_defer = True)
        denominator = stc.get_tensor(key + "_outer_scale_denominator", no_defer = True)
        # Transformers casts each source to the parameter dtype before
        # running the converter. Match that rounding for the reference path.
        expert_factor = amax.to(compute_dtype).float() / denominator.to(compute_dtype).float()
    for start in range(0, weight.shape[0], 8):
        experts = slice(start, start + 8)
        blocks = scale[experts].float()
        if nvfp4:
            values = unpack[weight[experts].long()].reshape(*blocks.shape, 16)
            values = (values * blocks.unsqueeze(-1)) * expert_factor[experts, None, None, None]
        else:
            values = weight[experts].float().reshape(*blocks.shape, 32)
            values = values * torch.exp2(blocks - 127).unsqueeze(-1)
        output[experts] = gate_up_layout(values.flatten(-2).to(compute_dtype))
    return output


class Inkling2ReferenceModule(Module):

    @override
    def optimizer_targets(self):
        return []

    @override
    def can_defer_load(self):
        return False


class Inkling2ExpertLinear(Linear):

    @override
    def load_fp16(self, key):
        stc = self.config.stc
        if stc.has_tensor(key + ".weight"):
            return super().load_fp16(key)
        if not stc.has_tensor(self.fkey):
            return False

        packed = stc.get_tensor(self.fkey, self.device, fidx = self.fidx, no_defer = True, arena = False)
        fmt = packed_fmt(packed)
        if fmt is None:
            return super().load_fp16(key)

        scale = stc.get_tensor(self.fkey + "_scale", self.device, fidx = self.fidx, no_defer = True, arena = False)
        transform = self.config.source_formats[self.fkey]
        factor = 1.0
        if transform == "nvfp4_nearest":
            amax = stc.get_tensor(self.fkey + "_amax", fidx = self.fidx, no_defer = True)
            denom = stc.get_tensor(self.fkey + "_outer_scale_denominator", no_defer = True)
            factor = (amax.bfloat16().float() / denom.bfloat16().float()).item()
        elif transform != "mxfp8_nearest":
            raise ValueError(f"Unsupported Inkling 2 expert format {transform} for {self.fkey}")
        if self.finterleaved:
            packed = torch.cat((packed[0::2], packed[1::2]), dim = 0)
            scale = torch.cat((scale[0::2], scale[1::2]), dim = 0)
        return self._make_packed([PackedSegment(packed, scale, fmt, precast_scale = factor,
                                                round_dtype = torch.bfloat16)], None)


class Inkling2HeadLinear(Linear):

    @override
    def load_fp16(self, key):
        stc = self.config.stc
        if not stc.has_tensor(key + ".weight"):
            return False
        weight = stc.get_tensor(key + ".weight", self.device, allow_bf16 = True, no_defer = True, arena = False)
        weight = self.pad_out(weight[:self.out_features_unpadded].T.contiguous().half())
        self.inner = LinearFP16(self.in_features, self.out_features, weight, None,
                                self.full_in_features, self.full_out_features,
                                self.first_in_feature, self.first_out_feature, key = self.key)
        self.quant_type = "fp16"
        return True


class Inkling2Embedding(Inkling2ReferenceModule):

    def __init__(self, config, key, dtype):
        super().__init__(config, key + ".embed", None)
        self.norm_key = key + ".embed_norm.weight"
        self.dtype = dtype
        self.weight = None
        self.norm = None

    @override
    def load(self, device, **kwargs):
        super().load(device, **kwargs)
        self.weight = self.config.stc.get_tensor(self.key + ".weight", device,
                                                 allow_bf16 = True, no_defer = True).to(self.dtype)
        self.norm = self.config.stc.get_tensor(self.norm_key, device, allow_bf16 = True, no_defer = True).float()

    @override
    def unload(self):
        super().unload()
        self.weight = self.norm = None

    @override
    def get_tensors(self):
        return {self.key + ".weight": self.weight}

    @override
    def forward(self, x, params, out_dtype = None):
        x = rms(F.embedding(x, self.weight), self.config.norm_eps, self.norm, params.get("inkling2_reference_math"))
        n = self.config.block_count + self.config.bank_count
        return torch.cat((x.unsqueeze(-2), x.new_zeros((*x.shape[:-1], n, x.shape[-1]))), dim = -2)


class Inkling2Block(Inkling2ReferenceModule):

    layer_state_cls = Inkling2LayerState

    def cache_layer_type(self, layer_type, kwargs):
        if layer_type is CacheLayer_fp16 and not self.experts:
            return Inkling2BF16CacheLayer, kwargs
        return layer_type, kwargs

    def __init__(self, config, prefix, layer_idx, dtype, expert_dtype, exl3 = False):
        super().__init__(config, f"{prefix}.layers.{layer_idx}", None)
        self.layer_idx = layer_idx
        self.dtype = dtype
        self.expert_dtype = expert_dtype
        self.block_idx, block_offset = divmod(layer_idx, config.block_size)
        self.boundary = block_offset == 0
        self.local = layer_idx in config.local_layers
        self.loop_layer = config.core_start <= layer_idx < config.core_end
        self.q_heads = config.swa_q_heads if self.local else config.num_q_heads
        self.kv_heads = config.swa_kv_heads if self.local else config.num_kv_heads
        self.num_kv_heads = self.kv_heads
        self.head_dim = config.swa_head_dim if self.local else config.head_dim
        self.caps.update(kv_cache = not self.local, recurrent_cache = True)
        self.cache_layers = []
        self.recurrent_layers = []
        self.use_triton = False
        self.attn_query_key = f"{prefix}.attn_res.attn_queries.{layer_idx - 1}"
        self.mlp_query_key = f"{prefix}.attn_res.mlp_queries.{layer_idx}"
        self.message_query_key = prefix + ".middle_cycle_cross_pass_queries"
        self.message_kv_key = prefix + ".middle_cycle_cross_pass_kv_queries"
        self.params = {}
        self.w13 = self.w2 = self.attn_query = self.mlp_query = self.message_query = None
        self.attn_controller = None
        self.attn_controller_norm = None
        self.decode_router_weight = None
        self.attn_aux_weight = None
        self.decode_qkv = None
        self.projections = {}
        self.experts = []
        self.expert_matrices = None
        self.ada_moe_prefill = False
        self.coop_expert_counter = None
        if exl3:
            hidden = config.hidden_size
            q_size = self.q_heads * self.head_dim
            kv_size = self.kv_heads * self.head_dim
            projections = (("wq_du", hidden, q_size), ("wk_dv", hidden, kv_size),
                           ("wv_dv", hidden, kv_size), ("wo_ud", q_size, hidden))
            for name, in_features, out_features in projections:
                key = f"attn.{name}"
                linear = Linear(config, f"{self.key}.{key}", in_features, out_features,
                                qmap = name, trim_padded_out = True)
                self.projections[key + ".weight"] = linear
                self.register_submodule(linear)
            prefix = self.key + ".mlp.experts"
            for expert in range(config.num_experts):
                w13 = Inkling2ExpertLinear(config, f"{prefix}.{expert}.w13", hidden, 2 * config.intermediate_size,
                                          qmap = "expert.input", fkey = prefix + ".w13_weight",
                                          fidx = expert, finterleaved = True, trim_padded_out = True)
                w2 = Inkling2ExpertLinear(config, f"{prefix}.{expert}.w2", config.intermediate_size, hidden,
                                         qmap = f"expert.{expert}.w2", fkey = prefix + ".w2_weight",
                                         fidx = expert, trim_padded_out = True)
                self.experts.append((w13, w2))
                self.register_submodule(w13)
                self.register_submodule(w2)

    @override
    def load(self, device, **kwargs):
        super().load(device, **kwargs)
        self.use_triton = (
            self.head_dim == 128 and torch.device(device).type == "cuda" and torch.version.hip is None
            and torch.cuda.get_device_capability(device)[0] >= 8
        )
        stc = self.config.stc

        def read(key, dtype):
            return stc.get_tensor(key, device, allow_bf16 = True, no_defer = True).to(dtype)

        dense = (
            "attn.wq_du.weight", "attn.wk_dv.weight", "attn.wv_dv.weight",
            "attn.wo_ud.weight", "attn.gate_attn.weight", "attn.attn_sink_proj.weight",
            "attn.wr_du.weight", "attn.rel_logits_proj.proj",
        )
        fp32 = (
            "attn.q_l2_clip.scale", "attn.rel_l2_clip.scale", "attn_sconv.weight",
            "mlp_sconv.weight", "mlp_norm.weight", "mlp.gate.weight", "mlp.gate.bias",
        )
        if self.local:
            fp32 += ("attn.k_sconv.weight", "attn.v_sconv.weight", "attn_norm.weight")
        else:
            fp32 += ("q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight",
                     "attn.k_sconv.static_w", "attn.v_sconv.static_w")
            dense += ("attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj")
        if self.loop_layer:
            for stream in ("attn", "k", "v", "mlp"):
                dense += (f"controllers.{stream}.down_weight",)
                fp32 += (f"controllers.{stream}.gain_weight", f"controllers.{stream}.forget_weight")
            offset = 2 * (self.layer_idx - self.config.core_start)
            q = read(self.message_query_key, torch.float)[offset:offset + 2]
            kv = read(self.message_kv_key, torch.float)[offset:offset + 2]
            self.message_query = torch.stack((q[0], kv[0], kv[1], q[1]))
        self.params = {name: read(f"{self.key}.{name}", self.dtype) for name in dense if name not in self.projections}
        self.params.update({name: read(f"{self.key}.{name}", torch.float) for name in fp32})
        if self.experts and self.use_triton:
            keys = ("attn.wr_du.weight", "attn.attn_sink_proj.weight", "attn.gate_attn.weight")
            weights = [self.params[key] for key in keys]
            self.attn_aux_weight = torch.cat(weights, dim = 0)
            slices = self.attn_aux_weight.split([weight.shape[0] for weight in weights], dim = 0)
            self.params.update(zip(keys, slices, strict = True))
            if self.local:
                qkv = [self.projections[f"attn.{name}.weight"] for name in ("wq_du", "wk_dv", "wv_dv")]
                if all(p.in_features == p.in_features_unpadded and p.out_features == p.out_features_unpadded
                       for p in qkv):
                    try:
                        bundle = SlicedMultiLinear(device, qkv)
                        widths = tuple(p.out_features for p in qkv)
                        out = torch.empty((1, 1, sum(widths)), dtype = torch.half, device = device)
                        c_ptrs = bundle.c_ptrs(list(out.split(widths, dim = -1)))
                        had = torch.empty((bundle.num_src, 1, qkv[0].in_features), dtype = torch.half, device = device)
                        carrier = out[..., :1].expand(bundle.num_slices, 1, bundle.width)
                        self.decode_qkv = bundle, widths, out, c_ptrs, had, carrier
                    except (AssertionError, ValueError):
                        pass
        if self.loop_layer and self.experts and self.use_triton:
            controller = []
            for kind in ("down_weight", "gain_weight", "forget_weight"):
                keys = [f"controllers.{stream}.{kind}" for stream in ("attn", "k", "v")]
                packed = torch.stack([self.params[key] for key in keys])
                self.params.update(zip(keys, packed.unbind(0), strict = True))
                controller.append(packed)
            self.attn_controller = tuple(controller)
            if self.local:
                self.attn_controller_norm = self.params["attn_norm.weight"]
            else:
                keys = [f"{name}_input_norm.weight" for name in "qkv"]
                self.attn_controller_norm = torch.stack([self.params[key] for key in keys])
                self.params.update(zip(keys, self.attn_controller_norm.unbind(0), strict = True))
        self.attn_query = read(self.attn_query_key, torch.float) if self.layer_idx > 0 else None
        self.mlp_query = read(self.mlp_query_key, torch.float)
        # BF16/FP16 expands the 26B-parameter checkpoint past a single GPU's
        # memory. Keep reference experts in host RAM and stage routed weights.
        if not self.experts:
            self.w13 = dequantize_experts(self.config, self.key + ".mlp.experts.w13_weight", self.dtype, self.expert_dtype)
            self.w2 = dequantize_experts(self.config, self.key + ".mlp.experts.w2_weight", self.dtype, self.expert_dtype)
        elif self.use_triton:
            if all(linear.quant_type == "exl3" and linear.in_features == linear.in_features_unpadded
                   and linear.out_features == linear.out_features_unpadded for pair in self.experts for linear in pair):
                try:
                    self.expert_matrices = tuple(MultiLinear(device, linears) for linears in zip(*self.experts))
                except AssertionError:
                    # A per-expert quantization recipe can mix bitrates or codebooks.
                    self.expert_matrices = None
            if self.expert_matrices and hasattr(torch.ops.aten.mm, "dtype"):
                # Keep FP32 weights for prefill and checkpoints that need the full precision.
                weight = self.params["mlp.gate.weight"]
                bf16_weight = weight.bfloat16()
                if torch.equal(weight, bf16_weight.float()):
                    self.decode_router_weight = bf16_weight.mT
            if self.expert_matrices and hasattr(ext, "exl3_inkling2_prefill"):
                self.ada_moe_prefill = (
                    torch.cuda.get_device_capability(device) == (8, 9)
                    and self.config.gate_cap == 4.0 and self.config.up_cap == 25.0
                    and all(m.K == 4 and m.mul1 for m in self.expert_matrices)
                    and tuple((m.in_features, m.out_features) for m in self.expert_matrices) == ((2304, 2304), (1152, 2304))
                )
            if self.expert_matrices and hasattr(ext, "exl3_moe_coop_inkling2"):
                w13, w2 = self.expert_matrices
                if w13.q_cb() == w2.q_cb() and w13.out_features == 2 * w2.in_features:
                    slots = self.config.experts_per_token * 4
                    counters = slots * (w2.in_features // 128 + 2) + w2.out_features // 128 + 3
                    self.coop_expert_counter = torch.zeros((counters,), dtype = torch.int32, device = device)
        for layer in self.cache_layers + self.recurrent_layers:
            layer.alloc(device)

    @override
    def unload(self):
        super().unload()
        self.params.clear()
        self.w13 = self.w2 = self.attn_query = self.mlp_query = self.message_query = None
        self.attn_controller = None
        self.attn_controller_norm = None
        self.decode_router_weight = None
        self.attn_aux_weight = None
        self.decode_qkv = None
        self.expert_matrices = None
        self.ada_moe_prefill = False
        self.coop_expert_counter = None
        for layer in self.cache_layers + self.recurrent_layers:
            layer.free()

    @override
    def get_tensors(self):
        return {f"{self.key}.{name}": weight for name, weight in self.params.items()}

    def linear(self, x, key, params = None):
        if key in self.projections:
            return self.projections[key].forward(x.half().contiguous(), params).to(x.dtype)
        linear = reference_linear if params is not None and params.get("inkling2_reference_math") else F.linear
        return linear(x, self.params[key])

    def norm(self, x, key, reference_math, prefill = False):
        weight = self.params[key]
        if self.experts and self.use_triton and (prefill or x.shape[:2] == (1, 1)) and weight.numel() == x.shape[-1]:
            return decode_norm(x.contiguous(), weight, self.config.norm_eps, out_dtype = self.dtype)
        return rms(x, self.config.norm_eps, weight, reference_math).to(self.dtype)

    def control(self, x, message, stream, params):
        prefix = f"controllers.{stream}"
        if self.experts and self.use_triton and x.shape[:2] == (1, 1):
            return controller_step(x.contiguous(), message.contiguous(), self.params[prefix + ".down_weight"],
                                   self.params[prefix + ".gain_weight"], self.params[prefix + ".forget_weight"],
                                   self.config.norm_eps)
        reference_math = params.get("inkling2_reference_math")
        gate_input = torch.cat((rms(x.float(), self.config.norm_eps, reference_math = reference_math),
                                rms(message.float(), self.config.norm_eps, reference_math = reference_math)), dim = -1)
        down = self.linear(gate_input.to(self.dtype), prefix + ".down_weight", params).float()
        forget = self.linear(down, prefix + ".forget_weight", params).tanh()
        gain = self.linear(down, prefix + ".gain_weight", params).tanh()
        return (1 - forget) * x + gain * message

    def conv_input(self, x, states, stream):
        if not states:
            return x
        contexts = []
        history = self.config.conv_size - 1
        for row, (layer, slot, position) in zip(x, states, strict = True):
            past = layer.get(stream, slot, position)
            contexts.append(F.pad(torch.cat((past, row)), (0, 0, history - past.shape[0], 0)))
            layer.append(stream, slot, position, row)
        return torch.stack(contexts)

    def static_conv(self, x, weight_key, states, stream, reference_math = False, verify = False):
        if self.experts and self.use_triton and states and x.shape[:2] == (1, 1):
            (layer, slot, position), = states
            return static_conv_step(x.contiguous(), self.params[weight_key], layer.tensors[stream][slot], position)
        if states and torch.is_tensor(states[0][2]):
            (layer, slot, position), = states
            return prefill_conv(x.contiguous(), self.params[weight_key], layer.tensors[stream][slot], position)
        tiled = x.shape[1] >= 256 or verify and 2 <= x.shape[1] <= 8
        if self.experts and self.use_triton and len(states) == 1 and tiled and not reference_math:
            (layer, slot, position), = states
            out = prefill_conv(x.contiguous(), self.params[weight_key], layer.tensors[stream][slot], position)
            layer.append(stream, slot, position, x[0])
            return out
        residual = x.float()
        context = self.conv_input(x, states, stream).float() if states else residual
        if reference_math:
            taps = self.config.conv_size
            length = x.shape[1]
            context = F.pad(context, (0, 0, taps - 1, 0))[:, -(length + taps - 1):]
            weight = self.params[weight_key]
            conv = torch.zeros_like(residual)
            for tap in range(taps):
                conv = torch.addcmul(conv, context[:, tap:tap + length], weight[:, 0, tap])
            return ((conv + residual) / math.sqrt(taps + 1)).to(x.dtype)
        conv = F.conv1d(context.transpose(1, 2), self.params[weight_key],
                        padding = self.config.conv_size - 1, groups = x.shape[-1])
        lag = context.shape[1] - x.shape[1]
        conv = conv[..., lag:lag + x.shape[1]].transpose(1, 2)
        return ((conv + residual) / math.sqrt(self.config.conv_size + 1)).to(x.dtype)

    def dynamic_conv(self, x, h, prefix, states, stream, params):
        bsz, seq_len, width = x.shape
        taps = self.config.conv_size
        kernel = self.linear(h, prefix + ".weight_proj", params).float().view(bsz, seq_len, self.kv_heads, 1, taps)
        weight = self.params[prefix + ".static_w"]
        if states and torch.is_tensor(states[0][2]):
            (layer, slot, position), = states
            ring = layer.tensors[stream][slot]
            if seq_len == 1:
                return dynamic_conv_step(x.contiguous(), kernel, weight, ring, position, self.head_dim)
            return prefill_conv(x.contiguous(), weight, ring, position, kernel.contiguous(), self.head_dim)
        tiled = seq_len >= 256 or params.get("recurrent_history") and 2 <= seq_len <= 8
        if (self.experts and self.use_triton and len(states) == 1 and tiled
                and not params.get("inkling2_reference_math")):
            (layer, slot, position), = states
            out = prefill_conv(x.contiguous(), weight, layer.tensors[stream][slot], position,
                               kernel.contiguous(), self.head_dim)
            layer.append(stream, slot, position, x[0])
            return out
        static = weight.T.reshape(self.kv_heads, -1, taps)
        x32 = x.float()
        context = self.conv_input(x, states, stream).float().transpose(1, 2)
        context = F.pad(context, (taps - 1, 0))[..., -(seq_len + taps - 1):]
        windows = context.unfold(-1, taps, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(bsz, seq_len, self.kv_heads, -1, taps)
        conv = (windows * (static + kernel)).sum(-1).reshape(bsz, seq_len, width)
        return ((conv + x32) / math.sqrt(2 * taps + 1)).to(x.dtype)

    def clip(self, x, threshold, scale = None, reference_math = False):
        weight = self.params[scale] if scale is not None else None
        if reference_math and weight is not None:
            weight = weight.expand(x.shape).contiguous()
        if reference_math or (self.experts and self.use_triton and x.shape[:2] == (1, 1)
                              and (weight is None or weight.numel() == x.numel())):
            return decode_norm(x.contiguous(), weight, threshold, clip = True)
        x32 = x.float()
        if weight is not None:
            x32 = x32 * weight
        length = torch.linalg.vector_norm(x32, dim = -1, keepdim = True)
        return (x32 * (threshold / (length + 1e-6)).clamp(max = 1.0)).to(x.dtype)

    def attention(self, hq, hk, hv, trace, params, states, instance):
        cfg = self.config
        reference_math = params.get("inkling2_reference_math")
        verify = bool(params.get("recurrent_history"))
        if (self.decode_qkv is not None and hq is hk is hv and hq.shape[:2] == (1, 1)
                and states and trace is None and not reference_math
                and not (params.keys() & {"capture", "ovr", "reconstruct"})):
            bundle, widths, out, pointers, had, carrier = self.decode_qkv
            ext.exl3_mgemm(hq.half().contiguous(), bundle.ptrs_trellis, carrier, bundle.ptrs_suh, had,
                          bundle.ptrs_svh, None, None, bundle.K, -1, bundle.mcg, bundle.mul1, -1, -1, 0,
                          1, bundle.size_n_list, pointers, bundle.n_stride_list, bundle.had_src_list, bundle.num_src)
            q, k, v = out.to(hq.dtype).split(widths, dim = -1)
        elif self.projections and hq is hk is hv:
            shared_input = hq.half().contiguous()
            q, k, v = (self.projections[key].forward(shared_input, params).to(hq.dtype)
                       for key in ("attn.wq_du.weight", "attn.wk_dv.weight", "attn.wv_dv.weight"))
        else:
            q = self.linear(hq, "attn.wq_du.weight", params)
            k = self.linear(hk, "attn.wk_dv.weight", params)
            v = self.linear(hv, "attn.wv_dv.weight", params)
        q = q.unflatten(-1, (self.q_heads, self.head_dim))
        if (self.local and self.experts and self.use_triton and not reference_math
                and hq.shape[:2] == (1, 1) and states and torch.is_tensor(states[0][2])
                and self.head_dim & (self.head_dim - 1) == 0):
            (layer, slot, position), = states
            k, v = prepare_local_kv(k.contiguous(), v.contiguous(), self.params["attn.k_sconv.weight"],
                                    self.params["attn.v_sconv.weight"], layer.tensors[0][slot],
                                    layer.tensors[1][slot], position, self.head_dim, cfg.qk_clip, cfg.norm_eps)
            k = k.unflatten(-1, (self.kv_heads, self.head_dim))
            v = v.unflatten(-1, (self.kv_heads, self.head_dim))
        else:
            if self.local:
                k = self.static_conv(k, "attn.k_sconv.weight", states, 0, reference_math, verify)
                v = self.static_conv(v, "attn.v_sconv.weight", states, 1, reference_math, verify)
            else:
                k = self.dynamic_conv(k, hk, "attn.k_sconv", states, 0, params)
                v = self.dynamic_conv(v, hv, "attn.v_sconv", states, 1, params)
            k = self.clip(k.unflatten(-1, (self.kv_heads, self.head_dim)), cfg.qk_clip,
                          reference_math = reference_math)
            v = v.unflatten(-1, (self.kv_heads, self.head_dim))
            v = (decode_norm(v.contiguous(), None, cfg.norm_eps)
                 if self.experts and self.use_triton and v.shape[:2] == (1, 1)
                 else rms(v, cfg.norm_eps, reference_math = reference_math))
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q = self.clip(q, cfg.qk_clip, "attn.q_l2_clip.scale", reference_math)
        single_token = self.attn_aux_weight is not None and states and hq.shape[:2] == (1, 1)
        if single_token:
            r, sink, gate = F.linear(hq, self.attn_aux_weight).split(
                (self.q_heads * cfg.rel_dim, self.q_heads, self.q_heads * self.head_dim), dim = -1)
        else:
            r = self.linear(hq, "attn.wr_du.weight", params)
            sink = self.linear(hq, "attn.attn_sink_proj.weight", params)
        r = r.unflatten(-1, (self.q_heads, cfg.rel_dim))
        r = self.clip(r, cfg.rel_clip, "attn.rel_l2_clip.scale", reference_math)
        positions = torch.arange(hq.shape[1], device = hq.device)
        if len(states) == 1:
            positions = (positions + states[0][2]).unsqueeze(0)
        elif states:
            offsets = torch.tensor([position for _, _, position in states], device = hq.device)
            positions = positions + offsets[:, None]
        if not self.local:
            scaling = 1 + cfg.log_scaling_alpha * ((positions + 1).float() / cfg.log_scaling_floor).clamp(min = 1).log()
            scaling = scaling[..., None, None]
            q = (q.float() * scaling).to(self.dtype)
            r = (r.float() * scaling).to(self.dtype)
        q = q.transpose(1, 2)
        rel_proj = self.params["attn.rel_logits_proj.proj"]
        table = reference_linear(r, rel_proj.mT) if reference_math else r @ rel_proj
        if trace is not None:
            trace.update(q_proj = q, k_proj = k, v_proj = v, relative_table = table, sink_proj = sink)

        if states:
            output = self.attend_cached(q, k, v, table, sink, positions, params, states, instance)
        elif self.use_triton and not params.get("inkling2_eager_attention", not (self.experts or reference_math)):
            window = cfg.sliding_window if self.local else 0
            batch, _, length, _ = q.shape
            if batch == 1:
                output = inkling2_attention(q[0], k[0], v[0], table[0], sink[0], k[0], v[0],
                                            0, window, normalize = True).unsqueeze(0)
            else:
                segments = torch.arange(0, (batch + 1) * length, length, dtype = torch.int32, device = q.device)
                packed = [t.transpose(1, 2).flatten(0, 1) for t in (q, k, v)]
                output = inkling2_varlen_attention(*packed, table.flatten(0, 1), sink.flatten(0, 1),
                                                   segments, length, window)
                output = output.unflatten(0, (batch, length)).transpose(1, 2)
        else:
            output = self.attend(q, k, v, table, sink, positions, positions)
        output = output.transpose(1, 2).flatten(-2)
        if single_token:
            gated = attention_gate(output.contiguous(), gate, out_dtype = torch.half)
            output = self.projections["attn.wo_ud.weight"].forward(gated, params).to(self.dtype)
        else:
            gate = self.linear(hq, "attn.gate_attn.weight", params)
            output = (output.float() * gate.float().sigmoid()).to(self.dtype)
            output = self.linear(output, "attn.wo_ud.weight", params)
        if trace is not None:
            trace["o_proj"] = output
        return self.static_conv(output, "attn_sconv.weight", states, 2, reference_math, verify)

    def attend_cached(self, q, k, v, table, sink, positions, params, states, instance):
        if torch.is_tensor(states[0][2]):
            return self.attend_graph(q, k, v, table, sink, params, states[0], instance)
        outputs = []
        past_k = past_v = None
        use_triton = self.use_triton and not params.get("inkling2_eager_attention", False)
        quant = None
        if not self.local:
            cache = params["cache"]
            lengths = get_for_device(params, "cache_seqlens", self.device)
            pages = get_for_device(params, "block_table", self.device)
            cache_layer = cache.layers[self.layer_idx, instance]
            if any(position for _, _, position in states):
                if use_triton and isinstance(cache_layer, CacheLayer_quant) and cache_layer.compand_a == 0.0:
                    past_k, sk, past_v, sv, k_bits, v_bits = cache_layer.get_qkv()
                    quant = sk, sv, k_bits, v_bits
                else:
                    past_k, past_v = cache.get_layer(self.layer_idx, lengths, pages, instance = instance)
        for row, (layer, slot, position) in enumerate(states):
            current_k = k[row].transpose(0, 1)
            current_v = v[row].transpose(0, 1)
            if self.local:
                old_k = layer.get(4, slot, position)
                old_v = layer.get(5, slot, position)
                layer.append(4, slot, position, current_k)
                layer.append(5, slot, position, current_v)
            if use_triton:
                block_table = None
                if self.local:
                    old_len = len(old_k)
                elif position:
                    old_k, old_v = past_k, past_v
                    block_table = pages[row]
                    old_len = position
                else:
                    old_k, old_v = current_k, current_v
                    old_len = 0
                output = inkling2_attention(q[row], k[row], v[row], table[row], sink[row],
                                           old_k, old_v, old_len,
                                           self.config.sliding_window if self.local else 0,
                                           block_table, quant if block_table is not None else None,
                                           normalize = bool(params.get("inkling2_reference_math")),
                                           split_count = 8 if self.local and self.expert_matrices and q.shape[-2] == 1
                                           else None, verify = bool(params.get("recurrent_history")))
                outputs.append(output.unsqueeze(0))
                continue
            if not self.local and position:
                slots = pages[row, :math.ceil(position / PAGE_SIZE)].long()
                old_k = past_k.index_select(0, slots).flatten(0, 1)[:position].to(self.dtype)
                old_v = past_v.index_select(0, slots).flatten(0, 1)[:position].to(self.dtype)
            elif not self.local:
                old_k, old_v = current_k[:0], current_v[:0]
            keys = torch.cat((old_k, current_k)).transpose(0, 1).unsqueeze(0)
            values = torch.cat((old_v, current_v)).transpose(0, 1).unsqueeze(0)
            groups = self.q_heads // self.kv_heads
            keys = keys.repeat_interleave(groups, dim = 1)
            values = values.repeat_interleave(groups, dim = 1)
            key_positions = torch.arange(position - len(old_k), position + len(current_k), device = q.device)
            # Bound the eager path's score and bias allocations even when
            # most of the global history is older than the relative table.
            q_chunk = max(1, (128 * 1024**2) // (self.q_heads * len(key_positions)))
            chunks = []
            for start in range(0, q.shape[-2], q_chunk):
                span = slice(start, start + q_chunk)
                chunks.append(self.attend(q[row:row + 1, :, span], keys, values,
                                          table[row:row + 1, span], sink[row:row + 1, span],
                                          positions[row:row + 1, span], key_positions.unsqueeze(0)))
            outputs.append(torch.cat(chunks, dim = -2))
        if not self.local:
            storage_dtype = torch.bfloat16 if isinstance(cache_layer, Inkling2BF16CacheLayer) else torch.half
            cache.update_layer_direct(self.layer_idx, lengths, pages,
                                      k.transpose(1, 2).to(storage_dtype).contiguous(),
                                      v.transpose(1, 2).to(storage_dtype).contiguous(),
                                      k.shape[-2], instance = instance)
        return torch.cat(outputs)

    def attend_graph(self, q, k, v, table, sink, params, state, instance):
        layer, slot, position = state
        if self.local:
            keys, values = (layer.tensors[stream][slot] for stream in (4, 5))
            output = inkling2_attention(q[0], k[0], v[0], table[0], sink[0], keys, values, position,
                                        self.config.sliding_window, ring_capacity = len(keys),
                                        split_count = 8 if q.shape[-2] == 1 else 1)
            if len(keys):
                store_local_kv(k[0].contiguous(), v[0].contiguous(), keys, values, position)
        else:
            cache = params["cache"]
            pages = params["block_table"]
            cache_layer = cache.layers[self.layer_idx, instance]
            quant = None
            if isinstance(cache_layer, CacheLayer_quant):
                keys, sk, values, sv, k_bits, v_bits = cache_layer.get_qkv()
                quant = sk, sv, k_bits, v_bits
            else:
                keys, values = cache.get_layer(self.layer_idx, position, pages, instance = instance)
            output = inkling2_attention(q[0], k[0], v[0], table[0], sink[0], keys, values, position, 0,
                                        pages[0], quant, split_count = params["inkling2_graph_splits"],
                                        verify = bool(params.get("recurrent_history")))
            cache.update_layer_direct(self.layer_idx, position, pages, k.transpose(1, 2).half().contiguous(),
                                      v.transpose(1, 2).half().contiguous(), k.shape[-2], instance = instance)
        return output.unsqueeze(0)

    def attend(self, q, k, v, table, sink, q_positions, k_positions):
        # This eager path mirrors the reference's arithmetic for parity checks
        # on short prompts. Long-context inference uses tiled attention.
        distance = q_positions[..., :, None] - k_positions[..., None, :]
        if distance.ndim == 3:
            distance = distance.unsqueeze(1)
        head_table = table.transpose(1, 2)
        extent = head_table.shape[-1]
        indices = distance.clamp(0, extent - 1).expand(*head_table.shape[:2], -1, -1)
        bias = head_table.gather(-1, indices)
        bias.masked_fill_((distance < 0) | (distance >= extent), 0.0)
        groups = self.q_heads // k.shape[1]
        keys = k.repeat_interleave(groups, dim = 1) if groups > 1 else k
        values = v.repeat_interleave(groups, dim = 1) if groups > 1 else v
        scores = (q @ keys.mT) * (self.head_dim ** -0.5) + bias
        mask = distance < 0
        if self.local:
            mask = mask | (distance >= self.config.sliding_window)
        scores.masked_fill_(mask, -torch.inf)
        scores = torch.cat((scores, sink.transpose(1, 2).unsqueeze(-1)), dim = -1)
        weights = scores.float().softmax(dim = -1)[..., :-1].to(self.dtype)
        return weights @ values

    def expert_activation(self, gate, up):
        cfg = self.config
        gate, up = gate.float(), up.float()
        active = (cfg.gate_cap * (gate / cfg.gate_cap).tanh()) * gate.sigmoid()
        return active * (cfg.up_cap * (up / cfg.up_cap).tanh())

    def expert_mgemm(self, x, experts, matrices, tag):
        slots = experts.numel()
        rows = x.shape[1]
        out_shape = (slots, rows, matrices.out_features)
        rot_shape = (slots, rows, matrices.in_features)
        if rows == 1:
            output = g_tensor_cache.get(x.device, out_shape, torch.half, tag + "_out")
            rotated = g_tensor_cache.get(x.device, rot_shape, torch.half, tag + "_rotated")
        else:
            output = torch.empty(out_shape, dtype = torch.half, device = x.device)
            rotated = torch.empty(rot_shape, dtype = torch.half, device = x.device)
        ext.exl3_mgemm(x, matrices.ptrs_trellis, output, matrices.ptrs_suh, rotated, matrices.ptrs_svh,
                      experts, None, matrices.K, -1, matrices.mcg, matrices.mul1, -1, -1, 0)
        return output

    def expert_prefill(self, x, experts, weights):
        w13, w2 = self.expert_matrices
        cfg = self.config
        rows = 16 if x.shape[0] < 256 else 32
        slots = experts.shape[-1]
        sorted_experts, route_order = experts.flatten().sort()
        expert_ids = torch.arange(cfg.num_experts + 1, device = x.device)
        starts = torch.searchsorted(sorted_experts, expert_ids)
        tile_ends = ((starts.diff() + rows - 1) // rows).cumsum(0)
        # Reserve the routed rows plus at most one partial tile per expert.
        tiles = (experts.numel() + rows - 1) // rows + cfg.num_experts - 1
        tile_ids = torch.searchsorted(tile_ends, torch.arange(tiles, device = x.device), right = True)
        tile_ids.masked_fill_(tile_ids == cfg.num_experts, -1)
        packed_input, routes = pack_prefill_experts(x, route_order, starts, tile_ends, tile_ids, rows, slots)
        if x.shape[0] == 2048 and self.ada_moe_prefill:
            down = ext.exl3_inkling2_prefill(packed_input, tile_ids, w13.ptrs_trellis, w13.ptrs_suh, w13.ptrs_svh,
                                            w2.ptrs_trellis, w2.ptrs_suh, w2.ptrs_svh)
            del packed_input
        else:
            indices = tile_ids.unsqueeze(0)
            gate_up = self.expert_mgemm(packed_input, indices, w13, "inkling2_prefill_w13")
            del packed_input
            active = prefill_expert_activation(gate_up, tile_ids, cfg.gate_cap, cfg.up_cap)
            del gate_up
            down = self.expert_mgemm(active, indices, w2, "inkling2_prefill_w2")

        # The reference accumulates contributions in checkpoint expert order.
        checkpoint_order = experts.argsort(dim = -1)
        routes = routes.view_as(experts).gather(1, checkpoint_order)
        return merge_prefill_experts(down.view(-1, w2.out_features), routes,
                                     weights.gather(1, checkpoint_order), self.dtype)

    def expert_verify(self, x, experts, weights):
        w13, w2 = self.expert_matrices
        cfg = self.config
        experts, order = experts.sort(dim = -1)
        weights = weights.gather(1, order)
        indices = experts.reshape(1, -1)
        source = x.half().repeat_interleave(experts.shape[-1], dim = 0).unsqueeze(1)
        gate_up = self.expert_mgemm(source, indices, w13, "inkling2_verify_w13")
        active = expert_activation_cuda(gate_up, cfg.gate_cap, cfg.up_cap)
        down = self.expert_mgemm(active, indices, w2, "inkling2_verify_w2")
        rows = torch.arange(experts.numel(), device = x.device).view_as(experts)
        return merge_prefill_experts(down.squeeze(1), rows, weights, self.dtype)

    def expert_coop(self, x, experts, weights, w13, w2):
        slots = experts.numel() * 4
        buffer = g_tensor_cache.get
        had = buffer(x.device, (slots, w13.in_features), torch.half, "inkling2_coop_had")
        gate = buffer(x.device, (slots, w2.in_features), torch.float, "inkling2_coop_gate")
        up = buffer(x.device, (slots, w2.in_features), torch.float, "inkling2_coop_up")
        active = buffer(x.device, (slots, w2.in_features), torch.half, "inkling2_coop_active")
        down = buffer(x.device, (slots, w2.out_features), torch.float, "inkling2_coop_down")
        out = buffer(x.device, (1, w2.out_features), torch.float, "inkling2_coop_out")
        ext.exl3_moe_coop_inkling2(x.half().contiguous(), experts, weights,
                                  w13.ptrs_trellis, w13.ptrs_suh, w13.ptrs_svh,
                                  w2.ptrs_trellis, w2.ptrs_suh, w2.ptrs_svh,
                                  w13.K, w2.K, w13.mcg, w13.mul1, self.config.gate_cap, self.config.up_cap,
                                  had, gate, up, active, down, self.coop_expert_counter, out)
        return out.to(self.dtype).unsqueeze(0)

    def route(self, flat, params):
        cfg = self.config
        scores = self.linear(flat.float(), "mlp.gate.weight", params).sigmoid()
        experts = (scores + self.params["mlp.gate.bias"]).topk(cfg.experts_per_token, sorted = False).indices
        if params.get("inkling2_reference_math"):
            # Normalize in a fixed order for batches and individual tokens.
            experts = experts.sort().values
        weights = scores.gather(-1, experts)
        weights = (weights / (weights.sum(-1, keepdim = True) + 1e-20)) * cfg.route_scale
        return experts, weights

    def feed_forward(self, x, trace, states, params):
        cfg = self.config
        reference_math = params.get("inkling2_reference_math")
        flat = x.flatten(0, -2)
        if self.experts and params.get("capture_only"):
            qmaps = params.get("capture_qmaps")
            aff = params.get("moe_affinity")
            if aff is not None:
                experts, weights = self.route(flat, params)
                routed = weights.new_zeros((flat.shape[0], cfg.num_experts)).scatter_(1, experts, weights)
            flat = flat.half()
            first = self.experts[0][0]
            padded = F.pad(flat, (0, first.in_features - flat.shape[-1]))
            if qmaps is None or first.qmap in qmaps:
                first.capture_H(padded, params)
                if aff is not None:
                    from ...conversion.moe_affinity import record_samples
                    record_samples(aff, self.key, padded, experts, weights, routed)
            for i, (w13, w2) in enumerate(self.experts):
                if qmaps is None or w2.qmap in qmaps:
                    gate_up = w13.inner.forward(padded, params)[..., :w13.out_features_unpadded]
                    gate, up = gate_up.chunk(2, dim = -1)
                    activated = self.expert_activation(gate, up).half()
                    capture_params = {**params, "capture_row_w": routed[:, i]} if aff is not None else params
                    w2.capture_H(F.pad(activated, (0, w2.in_features - activated.shape[-1])), capture_params)
            return torch.zeros_like(x)

        slots = cfg.experts_per_token
        if (self.expert_matrices and states and flat.shape[0] == 1 and (slots & (slots - 1)) == 0
                and trace is None and not params.get("inkling2_eager_experts")
                and not (params.keys() & {"capture", "ovr", "reconstruct"})):
            # Keep the selected expert IDs resident on the GPU. Each grouped
            # projection consumes those IDs directly, in checkpoint order.
            if self.decode_router_weight is not None and flat.dtype == torch.bfloat16 and not reference_math:
                logits = torch.mm(flat, self.decode_router_weight, out_dtype = torch.float)
            else:
                logits = self.linear(flat.float(), "mlp.gate.weight")
            experts, weights = route_experts(logits, self.params["mlp.gate.bias"], slots, cfg.route_scale)
            w13, w2 = self.expert_matrices
            if self.coop_expert_counter is not None and params.get("inkling2_coop_experts"):
                output = self.expert_coop(flat, experts, weights, w13, w2)
            else:
                gate_up = self.expert_mgemm(flat.half().unsqueeze(0), experts, w13, "inkling2_w13")
                active = expert_activation_cuda(gate_up, cfg.gate_cap, cfg.up_cap)
                down = self.expert_mgemm(active, experts, w2, "inkling2_w2")
                output = merge_experts(down, weights)
            return self.static_conv(output, "mlp_sconv.weight", states, 3)

        experts, weights = self.route(flat, params)
        if self.expert_matrices and states and params.get("recurrent_history"):
            if (2 <= flat.shape[0] <= 32 and trace is None and not reference_math
                    and not params.get("inkling2_eager_experts") and not (params.keys() & {"capture", "ovr", "reconstruct"})):
                output = self.expert_verify(flat, experts, weights)
                return self.static_conv(output.view_as(x), "mlp_sconv.weight", states, 3, verify = True)
        if (self.expert_matrices and states and 32 <= flat.shape[0] <= 2048 and trace is None and not reference_math
                and not params.get("inkling2_eager_experts")
                and not (params.keys() & {"capture", "ovr", "reconstruct"})):
            output = self.expert_prefill(flat, experts, weights)
            return self.static_conv(output.view_as(x), "mlp_sconv.weight", states, 3)
        if trace is not None:
            trace.update(router_indices = experts, router_weights = weights)
        output = torch.zeros_like(flat, dtype = torch.float)
        # Visit experts in checkpoint order, matching the reference accumulation.
        # Cached inference collects routing indices once, avoiding a device
        # synchronization for every host expert transfer. Preserve the eager
        # reference's placement and casts for cache-free golden comparisons.
        mask = F.one_hot(experts.cpu() if states else experts, num_classes = cfg.num_experts).permute(2, 1, 0)
        linear = reference_linear if reference_math else F.linear
        for expert in mask.sum((-1, -2)).nonzero().flatten().tolist():
            slot, row = torch.where(mask[expert])
            if states:
                slot = slot.to(x.device, non_blocking = True)
                row = row.to(x.device, non_blocking = True)
            if self.experts:
                w13, w2 = self.experts[expert]
                gate, up = w13.forward(flat[row].half(), params).chunk(2, dim = -1)
                expert_output = w2.forward(self.expert_activation(gate, up).half(), params).to(self.dtype)
            else:
                w13, w2 = self.w13[expert], self.w2[expert]
                w13 = (w13.to(x.device, non_blocking = True).to(self.dtype)
                       if states else w13.to(device = x.device, dtype = self.dtype))
                if reference_math:
                    gate, up = reference_linear(flat[row], w13, interleaved_gate_up = True).chunk(2, dim = -1)
                else:
                    # The reference eager path projects the checkpoint's
                    # interleaved gate/up rows before splitting its output.
                    gate, up = linear(flat[row], w13).view(-1, cfg.intermediate_size, 2).unbind(-1)
                w2 = (w2.to(x.device, non_blocking = True).to(self.dtype)
                      if states else w2.to(device = x.device, dtype = self.dtype))
                expert_output = linear(self.expert_activation(gate, up).to(self.dtype), w2)
            output.index_add_(0, row, expert_output.float() * weights[row, slot, None])
        return self.static_conv(output.to(self.dtype).view_as(x), "mlp_sconv.weight", states, 3, reference_math)

    @override
    def forward(self, x, params, out_dtype = None):
        cfg = self.config
        reference_math = params.get("inkling2_reference_math")
        channels = list(x.unbind(-2))
        partial, blocks = channels[0], channels[1:1 + cfg.block_count]
        bank = channels[1 + cfg.block_count:]
        instance = params.get("layer_instance", 0)
        graph_position = params.get("inkling2_graph_position")
        states = [(rs.cache.get_recurrent_layer((self.layer_idx, instance)), rs.slot,
                   rs.position if graph_position is None else graph_position)
                  for rs in params.get("recurrent_states") or ()]
        if params.get("cache") is not None and len(states) != x.shape[0]:
            raise ValueError("Inkling 2 cached forward requires a recurrent state per sequence")
        trace_callback = params.get("inkling2_trace")
        trace = {} if trace_callback is not None else None
        packed_decode = graph_position is not None and x.shape[:2] == (1, 1) and x.is_contiguous() and trace is None
        fast_prefill = bool(self.experts and states) and self.use_triton and x.shape[1] >= 256 and trace is None
        mix_fn = mix_streams if (reference_math or fast_prefill or
                                 self.experts and self.use_triton and states and x.shape[:2] == (1, 1)) else mix
        resume_core = self.layer_idx == cfg.core_start and instance > 0
        partial_channel = 1 + self.block_idx if resume_core else 0
        if resume_core:
            # The first core block is the saved prelude. The previous pass
            # contributes the later core blocks and the last partial only.
            bank = blocks[self.block_idx + 1:cfg.core_end // cfg.block_size] + [partial]
            partial = blocks[self.block_idx]
        messages = None
        if self.loop_layer and instance > 0:
            if packed_decode:
                bank_start = self.block_idx + 2 if resume_core else 1 + cfg.block_count
                msg = mix_decode_streams(x, self.message_query, cfg.norm_eps, bank_start,
                                         len(bank) - resume_core, extra = 0 if resume_core else -1)
            else:
                msg, weights = mix_fn(torch.stack(bank, dim = -2), self.message_query, cfg.norm_eps)
            messages = msg.unbind(-2)
            if trace is not None:
                trace["message_mix_weights"] = weights

        count = self.block_idx + (0 if self.boundary else 1)
        if self.attn_query is None:
            q = k = v = partial
        else:
            if packed_decode:
                mixed = mix_decode_streams(x, self.attn_query, cfg.norm_eps, 1, count, extra = partial_channel)
            else:
                mixed, weights = mix_fn(torch.stack(blocks[:count] + [partial], dim = -2), self.attn_query, cfg.norm_eps)
            if trace is not None:
                trace["attention_input_weights"] = weights
            if self.local:
                q = k = v = mixed.squeeze(-2)
            else:
                q, k, v = mixed.unbind(-2)
        normalized_qkv = False
        if messages is not None:
            if self.attn_controller is not None and x.shape[:2] == (1, 1):
                controlled = controller_step(mixed, msg[..., :3, :].contiguous(),
                                             *self.attn_controller, cfg.norm_eps)
                if trace is None and not reference_math and self.attn_controller_norm is not None:
                    controlled = decode_norm(controlled, self.attn_controller_norm, cfg.norm_eps,
                                             out_dtype = self.dtype)
                    normalized_qkv = True
                q, k, v = controlled.unbind(-2)
            else:
                q = self.control(q, messages[0], "attn", params)
                k = self.control(k, messages[1], "k", params)
                v = self.control(v, messages[2], "v", params)
            if trace is not None:
                trace.update(controller_q = q, controller_k = k, controller_v = v)
        if not normalized_qkv:
            if self.local:
                if messages is None:
                    q = k = v = self.norm(q, "attn_norm.weight", reference_math, fast_prefill)
                else:
                    q, k, v = (self.norm(h, "attn_norm.weight", reference_math, fast_prefill) for h in (q, k, v))
            else:
                q, k, v = (self.norm(h, f"{name}_input_norm.weight", reference_math, fast_prefill)
                           for name, h in zip("qkv", (q, k, v)))
        attn = self.attention(q, k, v, trace, params, states, instance)
        if self.boundary:
            blocks[self.block_idx] = partial
            residual = attn.float()
        else:
            residual = partial.float() + attn
        mixed, weights = mix_fn(torch.stack(blocks[:self.block_idx + 1] + [residual], dim = -2),
                                self.mlp_query, cfg.norm_eps)
        mlp_input = mixed.squeeze(-2)
        if trace is not None:
            trace.update(attention_output = attn, mlp_input_weights = weights)
        if messages is not None:
            mlp_input = self.control(mlp_input, messages[3], "mlp", params)
            if trace is not None:
                trace["controller_mlp"] = mlp_input
        mlp = self.feed_forward(self.norm(mlp_input, "mlp_norm.weight", reference_math, fast_prefill), trace, states, params)
        if self.expert_matrices and states and x.shape[:2] == (1, 1) and trace is None and x.is_contiguous():
            # The graph owns this buffer and consumes each layer's result in order.
            store = update_decode_state if packed_decode else pack_decode_state
            return store(x, residual, mlp, self.block_idx + 1 if self.boundary and not resume_core else 0,
                         1 + cfg.block_count, self.block_idx + 2 if resume_core else 0)
        output = (residual + mlp).to(self.dtype)
        if trace is not None:
            trace.update(mlp_output = mlp, layer_output = output)
            trace_callback(self.layer_idx, instance, trace)
        return torch.stack([output] + blocks + bank, dim = -2)


class Inkling2FinalNorm(Inkling2ReferenceModule):

    def __init__(self, config, key, dtype):
        super().__init__(config, key + ".norm", None)
        self.query_key = key + ".attn_res.output_query"
        self.dtype = dtype
        self.norm = self.query = None

    @override
    def load(self, device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.norm = stc.get_tensor(self.key + ".weight", device, allow_bf16 = True, no_defer = True).float()
        self.query = stc.get_tensor(self.query_key, device, no_defer = True).float()

    @override
    def unload(self):
        super().unload()
        self.norm = self.query = None

    @override
    def get_tensors(self):
        return {self.key + ".weight": self.norm}

    @override
    def forward(self, x, params, out_dtype = None):
        sources = torch.cat((x[..., 1:1 + self.config.block_count, :], x[..., :1, :]), dim = -2)
        reference_math = params.get("inkling2_reference_math")
        mix_fn = mix_streams if reference_math else mix
        mixed, _ = mix_fn(sources, self.query, self.config.norm_eps)
        return rms(mixed.squeeze(-2), self.config.norm_eps, self.norm, reference_math).to(self.dtype)


class Inkling2Head(Inkling2ReferenceModule):

    def __init__(self, config, key, dtype, exl3 = False):
        super().__init__(config, key + ".unembed", None)
        self.dtype = dtype
        self.caps["logits_output"] = True
        self.weight = None
        self.projection = None
        if exl3:
            self.projection = Inkling2HeadLinear(config, self.key, config.hidden_size, config.unpadded_vocab_size,
                                                 qmap = "head", qbits_key = "head_bits", trim_padded_out = True)
            self.register_submodule(self.projection)

    @override
    def load(self, device, **kwargs):
        super().load(device, **kwargs)
        if self.projection is None:
            weight = self.config.stc.get_tensor(self.key + ".weight", device, allow_bf16 = True, no_defer = True)
            self.weight = weight[:self.config.unpadded_vocab_size].to(self.dtype)

    @override
    def unload(self):
        super().unload()
        self.weight = None

    @override
    def forward(self, x, params, out_dtype = None):
        if self.projection is not None:
            logits = self.projection.forward(x.half().contiguous(), params, out_dtype = torch.float)
        else:
            linear = reference_linear if params.get("inkling2_reference_math") else F.linear
            logits = linear(x, self.weight).float()
        return (logits / self.config.logit_cap).tanh() * self.config.logit_cap
