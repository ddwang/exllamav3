from __future__ import annotations

import json
from pathlib import Path
from weakref import ref

import torch
from typing_extensions import override

from ..cache.fp16 import CacheLayer_fp16
from ..cache.quant import CacheLayer_quant
from ..cache.recurrent_util import prepare_for_recurrence
from ..constants import PAGE_SIZE
from ..model.config import Config, no_default
from ..model.model import Model
from ..modules.arch_specific.inkling2 import Inkling2Block, Inkling2Embedding, Inkling2FinalNorm, Inkling2Head
from ..modules.arch_specific.inkling2_state import Inkling2State
from ..modules.attention_fn.inkling2 import inkling2_decode_splits
from ..modules.attn import prepare_flash_attn


class Inkling2LoopConfig(Config):
    arch_string = "Inkling2LoopForConditionalGeneration"

    def __init__(self, directory: str, **kwargs):
        super().__init__(directory, {"text": Inkling2LoopModel}, config_key = "text_config", **kwargs)
        self.hidden_size = self.read_cfg(int, "hidden_size", no_default)
        self.num_hidden_layers = self.read_cfg(int, "num_hidden_layers", no_default)
        self.num_q_heads = self.read_cfg(int, "num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "num_key_value_heads", no_default)
        self.head_dim = self.read_cfg(int, "head_dim", no_default)
        self.swa_q_heads = self.read_cfg(int, "swa_num_attention_heads", self.num_q_heads)
        self.swa_kv_heads = self.read_cfg(int, "swa_num_key_value_heads", self.num_kv_heads)
        self.swa_head_dim = self.read_cfg(int, "swa_head_dim", self.head_dim)
        self.local_layers = set(self.read_cfg(list, "local_layer_ids", no_default))
        self.sliding_window = self.read_cfg(int, "sliding_window_size", no_default)
        self.rel_dim = self.read_cfg(int, "d_rel", no_default)
        self.rel_extent = self.read_cfg(int, "rel_extent", no_default)
        self.qk_clip = self.read_cfg(float, "qk_l2_clip_threshold", no_default)
        self.rel_clip = self.read_cfg(float, "rel_l2_clip_threshold", no_default)
        self.log_scaling_floor = self.read_cfg(int, "log_scaling_n_floor", no_default)
        self.log_scaling_alpha = self.read_cfg(float, "log_scaling_alpha", no_default)
        self.conv_size = self.read_cfg(int, "sconv_kernel_size", no_default)
        self.norm_eps = self.read_cfg(float, "rms_norm_eps", no_default)
        self.block_size = self.read_cfg(int, "n_layers_per_attn_res_block", no_default)
        self.num_experts = self.read_cfg(int, "n_routed_experts", no_default)
        self.experts_per_token = self.read_cfg(int, "num_experts_per_tok", no_default)
        self.intermediate_size = self.read_cfg(int, "intermediate_size", no_default)
        self.gate_cap = self.read_cfg(float, "mlp_gate_softcap", no_default)
        self.up_cap = self.read_cfg(float, "mlp_up_softcap", no_default)
        self.route_scale = self.read_cfg(float, "route_scale", no_default)
        self.logit_cap = self.read_cfg(float, "final_logit_softcapping", no_default)
        self.unpadded_vocab_size = self.read_cfg(int, "unpadded_vocab_size", no_default)
        self.max_position_embeddings = self.read_cfg(int, "model_max_length", self.max_position_embeddings)

        self.core_start = self.read_cfg(int, "loop_config->core_start", no_default)
        self.core_end = self.read_cfg(int, "loop_config->core_end", no_default)
        self.num_passes = self.read_cfg(int, "loop_config->num_passes", no_default)
        self.assert_cfg(bool, "loop_config->is_varloop", False, optional = True)
        self.assert_cfg(int, "n_shared_experts", 0, optional = True)
        if not 0 < self.core_start < self.core_end < self.num_hidden_layers or self.num_passes < 1:
            raise ValueError("Invalid Inkling 2 loop layout")
        if self.block_size < 1 or self.core_start % self.block_size or self.core_end % self.block_size:
            raise ValueError("Inkling 2 loop boundaries must align with attention-residual blocks")
        if self.layer_map is not None or self.layer_map_str is not None:
            raise ValueError("Inkling 2 determines its layer map from loop_config")
        self.layer_map = (
            list(range(self.core_start))
            + list(range(self.core_start, self.core_end)) * self.num_passes
            + list(range(self.core_end, self.num_hidden_layers))
        )
        self.block_count = (self.num_hidden_layers + self.block_size - 1) // self.block_size
        self.bank_count = (self.core_end - self.core_start) // self.block_size

        # The checkpoint describes source formats per tensor, including the two
        # expert matrices in each layer.
        self.source_formats = {}
        quant_config = Path(directory) / "hf_quant_config.json"
        if quant_config.is_file():
            with quant_config.open(encoding = "utf-8") as f:
                groups = json.load(f)["model"]["parameter_groups"]
            self.source_formats = {key: group["weight_transform"] for group in groups for key in group["tensors"]}


class Inkling2LoopModel(Model):
    config_class = Inkling2LoopConfig

    def __init__(self, config: Inkling2LoopConfig, expert_dtype: torch.dtype = torch.half, **kwargs):
        super().__init__(config, **kwargs)
        if expert_dtype not in (torch.half, torch.bfloat16):
            raise ValueError("Inkling 2 expert storage requires FP16 or BF16")
        # The official checkpoint's BF16 rounding is part of the reference
        # forward, independently of the dequantized expert storage dtype.
        dtype = torch.bfloat16
        prefix = "model.llm"
        first_expert = prefix + ".layers.0.mlp.experts.0.w13"
        exl3 = (config.infer_params.packed_fp16_source or config.stc.has_tensor(first_expert + ".trellis")
                or config.stc.has_tensor(first_expert + ".weight"))
        self.raw_reference = not exl3
        self.calibration_all_experts = exl3
        self.modules.append(Inkling2Embedding(config, prefix, dtype))
        self.first_block_idx = len(self.modules)
        for layer_idx in range(config.num_hidden_layers):
            self.modules.append(Inkling2Block(config, prefix, layer_idx, dtype, expert_dtype, exl3))
        self.last_kv_module_idx = len(self.modules) - 1
        self.modules.append(Inkling2FinalNorm(config, prefix, dtype))
        self.logit_layer_idx = len(self.modules)
        self.modules.append(Inkling2Head(config, prefix, dtype, exl3))
        self.recurrent_state_cls = Inkling2State
        self.caps["recurrent_states"] = True
        self.enable_decode_graph = False
        self.enable_coop_experts = False
        self.decode_graph_cache = None
        self.decode_graphs = {}

    @staticmethod
    @override
    def get_additional_compiled_tensors(config):
        keys = ["embed_norm.weight", "attn_res.output_query",
                "middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"]
        keys.extend(f"attn_res.attn_queries.{i}" for i in range(config.num_hidden_layers - 1))
        keys.extend(f"attn_res.mlp_queries.{i}" for i in range(config.num_hidden_layers))
        return {key: meta for name in keys
                for key, meta in config.stc.get_tensor_meta("model.llm." + name, optional = False).items()}

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        if input_ids.shape[-1] > 8192:
            raise ValueError("Inkling 2 eager attention is limited to 8192 tokens per forward")
        if self.raw_reference:
            # Match the arithmetic of the unquantized prefill and decode paths.
            blocks = self.modules[self.first_block_idx:self.last_kv_module_idx + 1]
            params["inkling2_reference_math"] = (not params.get("inkling2_eager_attention", False)
                                                and all(block.use_triton for block in blocks))
        if params.get("cache") is not None:
            prepare_for_recurrence(input_ids, params, self)
            return prepare_flash_attn(input_ids, params)
        return input_ids

    @override
    def forward_ls(self, x, params):
        if self.enable_coop_experts:
            params.setdefault("inkling2_coop_experts", True)
        length = x.shape[-1]
        verifying = bool(params.get("recurrent_history"))
        if (not params.get("inkling2_graph", self.enable_decode_graph) or x.shape[0] != 1
                or not params.get("recurrent_states") or (length != 1 and not verifying)):
            return super().forward_ls(x, params)
        cache = params["cache"]
        state, = params["recurrent_states"]
        cropped = params.get("last_tokens_only")
        if (cache.num_slots != 1 or (verifying and not (2 <= length <= min(8, cache.max_history)
                                                       and state.position >= 8192))
                or params.get("inkling2_eager_attention") or params.get("inkling2_eager_experts")
                or params.get("inkling2_trace") or params.get("ovr") or params.get("reconstruct")
                or params.get("export_state_layers") or cropped is not None and cropped < length):
            return super().forward_ls(x, params)
        if self.decode_graph_cache is None or self.decode_graph_cache() is not cache:
            self.decode_graphs.clear()
            self.decode_graph_cache = ref(cache)
        splits = inkling2_decode_splits(state.position)
        coop_experts = bool(params.get("inkling2_coop_experts"))
        key = (state.slot, length, splits, coop_experts)
        graph = self.decode_graphs.get(key)
        if graph is None:
            if (len({m.device for m in self.modules}) != 1
                    or any(not block.use_triton or not block.expert_matrices
                           for block in self.modules[self.first_block_idx:self.last_kv_module_idx + 1])
                    or any(not (isinstance(layer, CacheLayer_fp16) or
                                isinstance(layer, CacheLayer_quant) and layer.compand_a == 0.0)
                           for layer in cache.layers.values())):
                return super().forward_ls(x, params)
            graph = Inkling2DecodeGraph(self, x, params, state, splits, coop_experts)
            self.decode_graphs[key] = graph
        return graph.run(x, params["block_table"], state.position)

    @override
    def unload(self):
        self.decode_graphs.clear()
        self.decode_graph_cache = None
        super().unload()


class Inkling2DecodeGraph:
    """Replay decode or verification with device-resident position and page-table inputs."""

    def __init__(self, model, x, params, state, splits, coop_experts):
        device = torch.device(model.modules[0].device)
        self.input = torch.empty_like(x, device = device)
        self.position = torch.empty((1,), dtype = torch.int32, device = device)
        # The generator pads its page table to a multiple of 16 pages, which can exceed the cache's page count.
        # The padding columns are never read.
        self.pages = torch.zeros((1, (state.cache.max_num_tokens // PAGE_SIZE + 15) // 16 * 16),
                                 dtype = params["block_table"].dtype, device = device)
        self._update(x, params["block_table"], state.position)
        capture_params = {"cache": state.cache, "recurrent_states": [state], "cache_seqlens": self.position,
                          "block_table": self.pages, "inkling2_graph_position": self.position,
                          "inkling2_graph_splits": splits, "inkling2_coop_experts": coop_experts,
                          "recurrent_history": x.shape[-1] > 1}
        previous = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device = device)
        stream.wait_stream(previous)
        with torch.cuda.stream(stream):
            # Warm the launch variants at the real next position. A ring with
            # no rewind space overwrites its oldest entry, which replay still needs.
            overwritten = []
            if not state.cache.max_history:
                for layer in state.cache.recurrent_layers.values():
                    for ring in layer.tensors:
                        if ring.shape[1]:
                            row = ring[state.slot, state.position % ring.shape[1]]
                            overwritten.append((row, row.clone()))
            try:
                Model.forward_ls(model, self.input, capture_params)
            finally:
                for row, original in overwritten:
                    row.copy_(original)
        previous.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream = stream, capture_error_mode = "thread_local"):
            self.logits = Model.forward_ls(model, self.input, capture_params)

    def _update(self, x, pages, position):
        self.input.copy_(x, non_blocking = True)
        self.position.fill_(position)
        self.pages[:, :pages.shape[1]].copy_(pages, non_blocking = True)

    def run(self, x, pages, position):
        self._update(x, pages, position)
        self.graph.replay()
        return self.logits.clone()
