# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Mixtral decoder and native expert-bank checkpoint views."""

import re
from dataclasses import replace

import torch
from torch import nn

from .checkpoint import CheckpointIndexView, TransposedCheckpointWeight
from .llama import _MLP, _Layer, _positive_int, _StandaloneDecoder
from .nn import softmax_expert_topk


def select_expert_scores(scores, correction, top_k, *, normalize):
    ranking = scores if correction is None else scores + correction
    selected = ranking.argsort(dim=-1, descending=True, stable=True)[..., :top_k]
    weights = scores.gather(-1, selected)
    if normalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, selected


def biased_sigmoid_route(logits, correction, top_k, *, normalize=True):
    return select_expert_scores(logits.float().sigmoid(), correction, top_k, normalize=normalize)


class SparseExpertMLP(nn.Module):
    router_name = "gate"
    expert_class = _MLP
    reduce_slots = False

    def __init__(self, config, group, *, renormalize=True, stable_routing=True):
        super().__init__()
        count = config["num_local_experts"]
        self.top_k = config["num_experts_per_tok"]
        self.stable_routing = stable_routing
        self.renormalize = renormalize
        self.add_module(self.router_name, nn.Linear(config["hidden_size"], count, bias=False))
        self.experts = nn.ModuleList(self.expert_class(config, group) for _ in range(count))

    def route(self, logits):
        return softmax_expert_topk(logits, self.top_k, self.renormalize, stable=self.stable_routing)

    def router_logits(self, tokens):
        return getattr(self, self.router_name)(tokens)

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        weights, experts = self.route(self.router_logits(tokens))
        reduction = "slot_sum" if self.reduce_slots else "index_add"
        routed = apply_experts(tokens, self.experts, experts, weights.to(tokens.dtype), reduction=reduction)
        return routed.reshape_as(hidden)


def iter_expert_routes(modules, experts):
    for index, expert in enumerate(modules):
        rows, slots = torch.where(experts == index)
        if rows.numel():
            yield expert, rows, slots


def apply_experts(
    tokens, modules, experts, weights, *, reduction="index_add", accumulation_dtype=None,
    output_width=None, activation=None,
):
    by_slot, dot = reduction != "index_add", reduction == "dot"
    if output_width is None and not by_slot:
        result = torch.zeros_like(tokens, dtype=accumulation_dtype)
    else:
        shape = experts.shape if by_slot else tokens.shape[:-1]
        width = tokens.size(-1) if output_width is None else output_width
        result = tokens.new_zeros((*shape, width), dtype=accumulation_dtype)
    for expert, rows, slots in iter_expert_routes(modules, experts):
        values = expert(tokens[rows])
        if activation is not None:
            values = activation(values)
        if not dot:
            if accumulation_dtype is not None:
                values = values.to(accumulation_dtype)
            values = (values * weights[rows, slots, None]).to(result.dtype)
        if by_slot:
            result[rows, slots] = values
        else:
            result.index_add_(0, rows, values)
    if dot:
        return torch.einsum("nke,nk->ne", result, weights.to(result.dtype))
    return result.sum(dim=1) if by_slot else result


class _MixtralLayer(_Layer):
    mlp_class = SparseExpertMLP


class StandaloneMixtral(_StandaloneDecoder):
    """Mixtral with dense routing, independently packed experts, and GQA."""

    family = "mixtral"
    layer_class = _MixtralLayer
    expert_checkpoint_family = "Mixtral"

    def __init__(self, config):
        config = dict(config)
        config.setdefault("num_local_experts", 8)
        config.setdefault("num_experts_per_tok", 2)
        config.setdefault("rms_norm_eps", 1e-5)
        config.setdefault("rope_theta", 1000000.0)
        config.setdefault("num_key_value_heads", 8)
        count = _positive_int(config["num_local_experts"], "num_local_experts")
        top_k = _positive_int(config["num_experts_per_tok"], "num_experts_per_tok")
        if top_k > count:
            raise ValueError("num_experts_per_tok exceeds num_local_experts")
        if config.get("attention_bias") or config.get("mlp_bias"):
            raise ValueError("Mixtral requires bias-free attention and expert projections")
        super().__init__(config)

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_local_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            self.expert_checkpoint_family,
        )


def normalize_expert_index(
    index, count, width, inner, family, *, module="mlp", layers="model.layers", gated=True, transposed=False,
    inner_by_layer=None, count_by_layer=None,
):
    """Resolve split and fused expert tensors using bounded safetensors byte ranges."""
    refs = {}

    def insert(name, ref):
        if name in refs:
            raise ValueError(f"Conflicting {family} checkpoint aliases for {name}")
        refs[name] = ref

    up_name = "gate_up_proj" if gated else "up_proj"
    bank_pattern = re.compile(
        rf"(?P<prefix>{re.escape(layers)}\.(?P<layer>\d+)\.{re.escape(module)}\.experts)"
        rf"\.(?P<projection>{up_name}|down_proj)"
    )
    for source, ref in index.refs.items():
        name = source
        if family in ("Mixtral", "MiniMax M2", "MiniMax M3", "Phimoe"):
            name = source.replace(".block_sparse_moe.", ".mlp.")
            if family == "Phimoe":
                name = name.replace(".mlp.gate.", ".mlp.router.")
            name = re.sub(
                r"(\.mlp\.experts\.\d+)\.w([123])\.",
                lambda match: match[1] + "." + {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[match[2]] + ".",
                name,
            )
        bank = bank_pattern.fullmatch(name)
        if bank is None:
            insert(name, ref)
            continue
        projection = bank["projection"]
        parts = ("gate_proj", "up_proj") if projection == "gate_up_proj" else (projection,)
        layer = int(bank["layer"])
        layer_inner = inner if inner_by_layer is None else inner_by_layer.get(layer, inner)
        layer_count = count if count_by_layer is None else count_by_layer.get(layer, count)
        rows, columns = (width, layer_inner) if projection == "down_proj" else (layer_inner, width)
        matrix = (columns, len(parts) * rows) if transposed else (len(parts) * rows, columns)
        if not layer_count or ref.shape != (layer_count, *matrix) or ref.dtype not in (
            torch.float16,
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError(f"Invalid {family} expert bank {source}: {ref.shape}, {ref.dtype}")
        size = ref.wire.nbytes // (layer_count * len(parts))
        begin = ref.wire.begin
        for expert in range(layer_count):
            if transposed:
                end = begin + size * len(parts)
                wire = ref.wire._replace(shape=matrix, begin=begin, end=end)
                view = replace(ref, wire=wire)
                begin = end
            for part, projection in enumerate(parts):
                key = f"{bank['prefix']}.{expert}.{projection}.weight"
                if transposed:
                    insert(key, TransposedCheckpointWeight(key, view, part * rows, rows))
                else:
                    wire = ref.wire._replace(shape=(rows, columns), begin=begin, end=begin + size)
                    insert(key, replace(ref, wire=wire))
                    begin += size
    return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index
