# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Kolibri decoders with released-layout checkpoint conversion."""

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .checkpoint import rename_checkpoint_keys
from .kolibri_attention import IndexedTimeline, KolibriIndex
from .llama import _MLP, _Attention, _positive_int, _RMSNorm, _StandaloneDecoder
from .mixtral import SparseExpertMLP, apply_experts, normalize_expert_index, select_expert_scores


class _KolibriExperts(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(config, group, renormalize=config.get("norm_topk_prob", False))
        self.gate.register_buffer("e_score_correction_bias", torch.zeros(config["num_local_experts"], dtype=torch.float32))
        self.shared_experts = _MLP(dict(config, intermediate_size=config["shared_expert_intermediate_size"]), group)

    def router_logits(self, tokens):
        with torch.autocast(tokens.device.type, enabled=False):
            return F.linear(tokens.float(), self.gate.weight.float())

    def route(self, logits):
        selected, experts = select_expert_scores(logits, self.gate.e_score_correction_bias, self.top_k, normalize=False)
        weights = selected.sigmoid()
        if self.renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, experts

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(self.router_logits(tokens))
        routed = apply_experts(tokens, self.experts, experts, weights).reshape_as(hidden)
        return routed + self.shared_experts(hidden)


class _KolibriAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        source = config["kv_source_layers"][index]
        super().__init__(config, index, heads, kv_heads, head_dim, group, owns_kv=source == index)
        self.source = source
        later_sources = config["kv_source_layers"][index + 1:]
        self.store = index in later_sources
        self.last_consumer = source != index and source not in later_sources
        kind = config["layer_types"][index]
        self.indexer = KolibriIndex(config, index) if kind == "indexed_attention" else None
        self.q_norm = _RMSNorm(head_dim, config["rms_norm_eps"])
        if self.source == index:
            self.k_norm = _RMSNorm(head_dim, config["rms_norm_eps"])
        self.use_rope = kind == "sliding_attention" or (kind == "full_attention" and config["sliding_window"] is None)

    def forward(self, hidden, rotations, mask, cache, *, shared, pool, timeline, commit=True):
        q = self.q_norm(split_heads(self.q_proj(hidden), self.head_dim)).transpose(1, 2)
        if self.source == self.index:
            k = self.k_norm(split_heads(self.k_proj(hidden), self.head_dim)).transpose(1, 2)
            v = split_heads(self.v_proj(hidden), self.head_dim).transpose(1, 2)
            q, k, v = self.position_and_cache(q, k, v, rotations if self.use_rope else None, cache)
            if self.store and commit:
                shared[self.index] = k, v
        else:
            k, v = shared[self.source]
        if self.indexer is None:
            output = self.attend(q, k, v, mask)
        else:
            output, pool = self.indexer(q, k, v, timeline, pool)
        return self.project_output(output.transpose(1, 2).flatten(2)), pool


class _KolibriLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = _KolibriAttention(config, index, heads, kv_heads, head_dim, group)
        eps, width = config["rms_norm_eps"], config["hidden_size"]
        self.input_layernorm = _RMSNorm(width, eps)
        self.post_self_attn_layernorm = _RMSNorm(width, eps)
        self.post_attention_layernorm = _RMSNorm(width, eps)
        self.post_mlp_layernorm = _RMSNorm(width, eps)
        if index in config["mlp_only_layers"]:
            self.mlp = _MLP(dict(config, intermediate_size=config["mlp_only_intermediate_size"]), group)
        else:
            self.mlp = _KolibriExperts(config, group)

    def forward(self, hidden, rotations, mask, cache, **state):
        attended, pool = self.self_attn(self.input_layernorm(hidden), rotations, mask, cache, **state)
        hidden = hidden + self.post_self_attn_layernorm(attended)
        hidden = hidden + self.post_mlp_layernorm(self.mlp(self.post_attention_layernorm(hidden)))
        return hidden, pool


@dataclass
class _KolibriLayerState:
    timeline: IndexedTimeline | None
    shared: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    pool: torch.Tensor | None = None


def _layer_indices(values, count, name):
    if not isinstance(values, (list, tuple)) or any(type(index) is not int or not 0 <= index < count for index in values):
        raise ValueError(f"{name} must contain valid layer indices")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain distinct layer indices")
    return tuple(values)


def _kolibri_settings(config, indexed):
    defaults = {
        "hidden_size": 2560, "vocab_size": 128000, "num_hidden_layers": 50, "num_attention_heads": 48,
        "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000., "sliding_window": 513,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "mlp_only_intermediate_size": 3584,
        "num_experts_per_tok": 6, "index_num_heads": 12, "index_topk": 2048, "index_pool_size": 16384,
        "index_compression": 16, "index_num_sink_tokens": 8, "index_num_local_tokens": 128,
    }
    options = defaults | config
    depth = _positive_int(options["num_hidden_layers"], "num_hidden_layers")
    count = options.get("num_local_experts", options.get("num_experts", 384))
    options["num_local_experts"] = _positive_int(count, "num_experts")
    if _positive_int(options["num_experts_per_tok"], "num_experts_per_tok") > count:
        raise ValueError("Kolibri routes cannot select more experts than exist")
    for name in ("moe_intermediate_size", "shared_expert_intermediate_size", "mlp_only_intermediate_size"):
        _positive_int(options[name], name)
    options["intermediate_size"] = options["moe_intermediate_size"]
    if options.get("attention_bias") or options.get("mlp_bias") or options.get("attention_dropout", 0.0):
        raise ValueError("Standalone Kolibri requires bias-free attention and MLPs without dropout")
    global_kind = "indexed_attention" if indexed else "full_attention"
    sliding = options["sliding_window"] is not None
    kinds = options.get("layer_types")
    if kinds is None:
        kinds = ["sliding_attention" if sliding and layer % 5 != 4 else global_kind for layer in range(depth)]
    if not isinstance(kinds, (tuple, list)) or len(kinds) != depth or any(
        kind != global_kind and (kind != "sliding_attention" or not sliding) for kind in kinds
    ):
        raise ValueError("Kolibri needs one valid attention type per layer")
    options["layer_types"] = list(kinds)
    indexed_layers = [layer for layer, kind in enumerate(kinds) if kind == "indexed_attention"]
    indexed_set = set(indexed_layers)
    sources = options.get("kv_source_layers")
    if sources is None:
        sources = list(range(depth))
        default_sources = (0, 0, 0, 3, 4, 5, 5, 5, 5, 0)
        if len(indexed_layers) > len(default_sources):
            raise ValueError("Kolibri requires explicit KV sources with more than ten indexed layers")
        for layer, producer in zip(indexed_layers, default_sources):
            sources[layer] = indexed_layers[producer]
    if not isinstance(sources, (tuple, list)) or len(sources) != depth or any(
        type(source) is not int or not 0 <= source <= layer or sources[source] != source
        or (source != layer and (layer not in indexed_set or source not in indexed_set))
        for layer, source in enumerate(sources)
    ):
        raise ValueError("Kolibri shared KV must refer directly to an earlier indexed producer")
    options["kv_source_layers"] = tuple(sources)
    selectors = options.get("index_layers")
    if selectors is None:
        selectors = [indexed_layers[i] for i in (0, 2, 3, 5) if i < len(indexed_layers)]
    options["index_layers"] = _layer_indices(selectors, depth, "index_layers")
    if not indexed_set.issuperset(selectors) or (indexed_layers and indexed_layers[0] not in selectors):
        raise ValueError("Kolibri pool selection must begin at the first indexed attention layer")
    dense = options.get("mlp_only_layers")
    if dense is None:
        dense = tuple(range(min(2, depth))) if indexed else ()
    options["mlp_only_layers"] = _layer_indices(dense, depth, "mlp_only_layers")
    if indexed_layers:
        for name in ("index_num_heads", "index_topk", "index_pool_size", "index_compression"):
            _positive_int(options[name], name)
        for name in ("index_num_sink_tokens", "index_num_local_tokens"):
            if type(options[name]) is not int or options[name] < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        heads = _positive_int(options["num_attention_heads"], "num_attention_heads")
        groups = _positive_int(options["num_key_value_heads"], "num_key_value_heads")
        head_dim = _positive_int(options["head_dim"], "head_dim")
        if (
            head_dim % 16 or options["index_num_heads"] > heads // groups
            or options["index_pool_size"] < options["index_topk"]
            or options["index_pool_size"] % options["index_compression"]
        ):
            raise ValueError("Invalid Kolibri sparse indexing geometry")
    return options


def _release_key(name):
    for before, after in (
        (".post_attn_norm.weight", ".post_self_attn_layernorm.weight"),
        (".post_ffn_norm.weight", ".post_mlp_layernorm.weight"),
        (".moe.router.expert_bias", ".mlp.gate.e_score_correction_bias"),
    ):
        if name.startswith("model.layers.") and name.endswith(before):
            return name[:-len(before)] + after
    return name


class StandaloneKolibri1(_StandaloneDecoder):
    family = "kolibri1"
    layer_class = _KolibriLayer
    indexed = False

    def __init__(self, config):
        options = _kolibri_settings(config, self.indexed)
        super().__init__(options)
        self.keep_in_fp32 = {"e_score_correction_bias"}
        if options.get("head_dtype") == "float32":
            self.keep_in_fp32.add("lm_head.weight")

    def project_logits(self, hidden):
        return self.lm_head(hidden.to(self.lm_head.weight.dtype))

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            rename_checkpoint_keys(index, _release_key, self.family),
            self.config["num_local_experts"], self.config["hidden_size"], self.config["moe_intermediate_size"], self.family,
        )

    def initial_layer_state(self, hidden, mask=None, cache=None):
        timeline = IndexedTimeline(hidden, mask, cache) if self.indexed and None in self.layer_windows else None
        return _KolibriLayerState(timeline)

    def run_layer(self, layer, hidden, rotations, mask, cache, state, *, commit=True):
        attention = layer.self_attn
        selector = attention.indexer is not None and attention.indexer.make_pool
        pool = None if selector else state.pool
        hidden, pool = layer(
            hidden, rotations, mask, cache, shared=state.shared, pool=pool, timeline=state.timeline, commit=commit,
        )
        if commit:
            state.pool = pool
            if attention.last_consumer:
                del state.shared[attention.source]
        return hidden

    def run_layers(self, x, input_ids, rotations, masks, cache):
        state = self.initial_layer_state(x, masks.get(None), cache)
        for layer, window in zip(self.model.layers, self.layer_windows, strict=True):
            x = self.run_layer(layer, x, rotations, masks[window], cache, state)
        return x


class StandaloneKolibri1_1(StandaloneKolibri1):
    family = "kolibri1_1"
    indexed = True

    def full_attention_mask(self, mask, offset, timeline, hidden):
        # The indexed path applies the causal limit in each bounded query tile.
        return mask
