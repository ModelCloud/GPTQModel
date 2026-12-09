# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 text decoding with separate attention and convolution state per traversal."""

from types import SimpleNamespace

import torch
from torch import nn

from .hybrid_decoder import HybridDecoder, _HybridCache
from .inkling2_checkpoint import normalize_inkling2_index
from .inkling2_layers import (
    Inkling2DecoderLayer,
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
    Inkling2LoopNormedEmbedding,
    Inkling2LoopRMSNorm,
    Inkling2LoopSoftcap,
    inkling2_swiglu,
    run_inkling2_layers,
)
from .llama import packed_linear
from .mixtral import iter_expert_routes
from .model_config import _positive_float, _positive_int


_PACKED_ATTENTION = ("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj")
_FLOAT32_PARTS = (
    ".conv1d.", ".attention_input.", ".mlp_input.", ".final_input.", ".message_input.",
    ".forget_gate_proj.", ".message_gate_proj.", ".mlp.gate.",
)


class _Architecture(SimpleNamespace):
    def is_sliding_layer(self, index):
        return self.layer_types[index] == "sliding_attention"

    def is_loop_layer(self, index):
        return self.loop_layer_index_start <= index < self.loop_layer_index_end


def _settings(source, *, looped):
    config = {
        "hidden_size": 2304 if looped else 4608, "vocab_size": 201024,
        "num_hidden_layers": 24 if looped else 48, "num_attention_heads": 24 if looped else 48,
        "num_key_value_heads": 8, "head_dim": 128, "sliding_window_size": 1024,
        "d_rel": 16, "rel_extent": 1024, "log_scaling_n_floor": 8192 if looped else 128000,
        "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6, "eos_token_id": 200006,
        "qk_l2_clip_threshold": 22.627416997969522, "rel_l2_clip_threshold": 8.0,
        "n_layers_per_attn_res_block": 6, "n_routed_experts": 128 if looped else 384,
        "num_experts_per_tok": 8, "route_scale": 8.0, "scoring_func": "sigmoid",
        "attention_dropout": 0.0, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
        "final_logit_softcapping": 30.0, "tie_word_embeddings": False,
        "loop_layer_index_start": 6 if looped else 0, "loop_layer_index_end": 18 if looped else 0,
        "loop_num_passes": 3 if looped else 1, "loop_gate_rank": 64, "fused_message_queries": True,
        **source,
    }
    width = _positive_int(config["hidden_size"], "hidden_size")
    depth = _positive_int(config["num_hidden_layers"], "num_hidden_layers")
    block = _positive_int(config["n_layers_per_attn_res_block"], "n_layers_per_attn_res_block")
    context = _positive_int(config["sliding_window_size"], "sliding_window_size")
    config["sliding_window"] = context
    vocab = _positive_int(config["vocab_size"], "vocab_size")
    visible = _positive_int(config.setdefault("unpadded_vocab_size", min(vocab, 200058)), "unpadded_vocab_size")
    head_size = config.get("lm_head_size")
    config["lm_head_size"] = visible if head_size is None else _positive_int(head_size, "lm_head_size")
    if not visible <= config["lm_head_size"] <= vocab:
        raise ValueError("Inkling 2 head rows must cover the visible vocabulary")
    config["conv_kernel_size"] = source.get("conv_kernel_size", source.get("sconv_kernel_size", 4))
    config["moe_intermediate_size"] = config["intermediate_size"] = source.get(
        "moe_intermediate_size", source.get("intermediate_size", 1152 if looped else 2304),
    )
    for name in ("conv_kernel_size", "d_rel", "rel_extent", "log_scaling_n_floor", "loop_gate_rank"):
        _positive_int(config[name], name)
    for name in (
        "rms_norm_eps", "route_scale", "qk_l2_clip_threshold", "rel_l2_clip_threshold",
        "mlp_gate_softcap", "mlp_up_softcap", "final_logit_softcapping",
    ):
        _positive_float(config[name], name)
    if config["head_dim"] is None:
        config["head_dim"] = width // _positive_int(config["num_attention_heads"], "num_attention_heads")
    for name in ("head_dim", "num_attention_heads", "num_key_value_heads"):
        if config.get("swa_" + name) is None:
            config["swa_" + name] = config[name]
        _positive_int(config["swa_" + name], "swa_" + name)
    if config["swa_num_attention_heads"] % config["swa_num_key_value_heads"]:
        raise ValueError("Inkling 2 sliding attention heads must divide into KV groups")
    if config["scoring_func"] != "sigmoid" or any(config.get(name) for name in (
        "tie_word_embeddings", "q_bias", "o_bias", "n_shared_experts", "attention_bias", "mlp_bias",
    )):
        raise ValueError("Unsupported Inkling 2 attention or expert configuration")
    if _positive_int(config["num_experts_per_tok"], "num_experts_per_tok") > _positive_int(
        config["n_routed_experts"], "n_routed_experts",
    ):
        raise ValueError("Inkling 2 cannot route to more experts than it stores")

    if config.get("layer_types") is None:
        sliding = config.get("local_layer_ids")
        if sliding is None:
            sliding = [index for index in range(depth) if (index + 1) % block]
        if not isinstance(sliding, list) or any(type(i) is not int or not 0 <= i < depth for i in sliding):
            raise ValueError("Inkling 2 local_layer_ids must refer to physical layers")
        local_ids = set(sliding)
        config["layer_types"] = ["sliding_attention" if i in local_ids else "full_attention" for i in range(depth)]
    elif isinstance(config["layer_types"], list):
        aliases = {"hybrid": "full_attention", "hybrid_sliding": "sliding_attention"}
        config["layer_types"] = [aliases.get(kind, kind) for kind in config["layer_types"]]

    loop = source.get("loop_config")
    if loop is not None:
        if not looped or not isinstance(loop, dict) or loop.get("is_varloop"):
            raise ValueError("Unsupported Inkling 2 loop configuration")
        for field, key in (("layer_index_start", "core_start"), ("layer_index_end", "core_end"),
                           ("num_passes", "num_passes"), ("gate_rank", "gate_rank")):
            config["loop_" + field] = loop.get(key, config["loop_" + field])
        if "fused_message_queries" not in source:
            config["fused_message_queries"] = False
    if type(config["fused_message_queries"]) is not bool:
        raise ValueError("fused_message_queries must be a boolean")
    start, end, passes = (config[key] for key in ("loop_layer_index_start", "loop_layer_index_end", "loop_num_passes"))
    if looped:
        if (
            type(start) is not int or type(end) is not int or not 0 < start < end <= depth
            or start % block or end % block
        ):
            raise ValueError("Inkling 2 loop core must align with complete residual blocks")
        _positive_int(passes, "loop_num_passes")
    elif (start, end, passes) != (0, 0, 1):
        raise ValueError("Inkling 2 Small has a single, non-looped traversal")
    return config


class _Experts(nn.ModuleList):
    def __init__(self, config, group):
        width, inner = config["hidden_size"], config["moe_intermediate_size"]
        super().__init__(
            nn.ModuleDict({
                name + "_proj": packed_linear(config, inputs, outputs, group, False)
                for name, inputs, outputs in (("gate", width, inner), ("up", width, inner), ("down", inner, width))
            })
            for _ in range(config["n_routed_experts"])
        )
        self.gate_cap, self.up_cap = config["mlp_gate_softcap"], config["mlp_up_softcap"]

    def forward(self, tokens, selected, weights):
        result = torch.zeros_like(tokens, dtype=torch.float32)
        for expert, rows, slots in iter_expert_routes(self, selected):
            current = tokens[rows]
            hidden = inkling2_swiglu(
                expert["gate_proj"](current), expert["up_proj"](current),
                self.gate_cap, self.up_cap, weights[rows, slots, None],
            )
            result.index_add_(0, rows, expert["down_proj"](hidden).float())
        return result.to(tokens.dtype)


class _Inkling2Cache(_HybridCache):
    def update_conv_state(self, signal, layer_idx, state_idx=0, *, conv_kernel_size):
        return super().update_conv_state(signal, (layer_idx, state_idx), conv_kernel_size=conv_kernel_size)


def _relative_distance(hidden, offset, window):
    length = hidden.size(1)
    first = 0 if window is None else max(0, offset - window + 1)
    queries = torch.arange(offset, offset + length, device=hidden.device)
    keys = torch.arange(first, offset + length, device=hidden.device)
    return queries[:, None] - keys[None, :]


class StandaloneInkling2Text(HybridDecoder):
    family = "inkling2_text"
    looped = False
    cache_class = _Inkling2Cache

    def __init__(self, config):
        config = _settings(config, looped=self.looped)
        self.dense_projections = config.get("quantization_config") is None
        super().__init__(config, layer_builder=self._build_layers)
        start, end, passes = self.arch.loop_layer_index_start, self.arch.loop_layer_index_end, self.arch.loop_num_passes
        self.layer_windows += self.layer_windows[start:end] * (passes - 1)
        self.lm_head = nn.Linear(self.arch.hidden_size, self.arch.lm_head_size, bias=False)
        self.logit_softcap = Inkling2LoopSoftcap(self.arch.final_logit_softcapping)
        self.keep_in_fp32 = {
            name for name, _ in self.named_parameters() if any(part in "." + name for part in _FLOAT32_PARTS)
        }

    def _build_layers(self, backbone, config, heads, kv_heads, head_dim, group):
        self.arch = arch = _Architecture(**config)
        backbone.embed_tokens = Inkling2LoopNormedEmbedding(
            arch.vocab_size, arch.hidden_size, config.get("pad_token_id"), arch.rms_norm_eps,
        )
        backbone.layers = nn.ModuleList(
            Inkling2DecoderLayer(arch, index, _Experts(config, group)) for index in range(arch.num_hidden_layers)
        )
        if group is not None:
            for layer in backbone.layers:
                for path in _PACKED_ATTENTION:
                    attention = layer.self_attn
                    linear = attention.get_submodule(path)
                    parent, attr = path.rsplit(".", 1)
                    setattr(attention.get_submodule(parent), attr, packed_linear(
                        config, linear.in_features, linear.out_features, group, False,
                    ))
        backbone.norm = Inkling2LoopRMSNorm(arch.hidden_size, arch.rms_norm_eps)
        backbone.final_input = Inkling2LoopBlockAttentionResidual(arch)
        if self.looped:
            backbone.message_input = Inkling2LoopMessageAttentionResidual(arch)

    @classmethod
    def from_dense_index(cls, config, index):
        config = config.copy()
        head = index.refs.get("lm_head.weight") or index.refs.get("model.llm.unembed.weight")
        if head is not None:
            config["lm_head_size"] = head.shape[0]
        query_names = ("model.message_input.query", "model.language_model.message_input.query",
                       "model.llm.middle_cycle_cross_pass_queries")
        queries = next((index.refs[name] for name in query_names if name in index.refs), None)
        if cls.looped and queries is not None:
            config["fused_message_queries"] = len(queries.shape) == 3
        return cls(config)

    from_packed_index = from_dense_index

    def normalize_checkpoint_index(self, index):
        return self.normalize_text_index(index, layers="model.layers")

    def normalize_text_index(self, index, *, layers):
        return normalize_inkling2_index(
            index, self.arch, self.family, layers=layers, composite=layers != "model.layers",
        )

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        return position_ids, 0 if cache is None else cache.get_seq_length()

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None):
        position_ids, offset = rotations
        distances = {window: _relative_distance(x, offset, window) for window in masks}
        conv_mask = padding.get("linear_attention") if isinstance(padding, dict) else padding
        conv_mask = conv_mask[:, -x.size(1):] if isinstance(conv_mask, torch.Tensor) and conv_mask.ndim == 2 else None
        minimum = torch.finfo(x.dtype).min
        additive = {}
        for window, mask in masks.items():
            if mask is None and x.size(1) > 1:
                mask = distances[window] >= 0
            if mask is not None and mask.dtype == torch.bool:
                mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill_(~mask, minimum)
            additive[window] = mask

        def run(layer, hidden, blocks, messages=None, cache_offset=0):
            window = self.layer_windows[layer.layer_idx + cache_offset]
            next_hidden = layer(
                hidden, blocks, messages, attention_mask=additive[window], relative_distance=distances[window],
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, position_ids=position_ids,
            )
            if layer.is_block_boundary:
                blocks = torch.cat((blocks, hidden.unsqueeze(-2)), dim=-2)
            return next_hidden, blocks

        return run_inkling2_layers(self.model, self.arch, x, run)

    def project_logits(self, hidden):
        return self.logit_softcap(self.lm_head(hidden)[..., :self.arch.unpadded_vocab_size].float())

    def finalize_layers(self, hidden, cache):
        return self.decoder_output(hidden, cache)


class StandaloneInkling2LoopText(StandaloneInkling2Text):
    family = "inkling2_loop_text"
    looped = True
