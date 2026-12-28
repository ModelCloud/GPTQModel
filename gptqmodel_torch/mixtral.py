# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Mixtral decoder and native expert-bank checkpoint views."""

from dataclasses import replace

import pcre
import torch
from torch import nn

from .checkpoint import _FLOAT_TYPES, CheckpointIndexView, TransposedCheckpointWeight, split_checkpoint_rows
from .grouped_expert_config import mixtral_config
from .llama import _MLP, _Layer, _StandaloneDecoder
from .nn import softmax_expert_topk, stable_expert_indices


def select_expert_scores(scores, correction, top_k, *, normalize, stable=True, eps=0.0):
    """Use correction only for ranking, preserving the original scores for weighting."""
    ranking = scores if correction is None else scores + correction
    selected = stable_expert_indices(ranking, top_k) if stable else ranking.topk(top_k, dim=-1).indices
    weights = scores.gather(-1, selected)
    if normalize:
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / (total + eps if eps else total)
    return weights, selected


def biased_sigmoid_route(logits, correction, top_k, *, normalize=True):
    return select_expert_scores(logits.float().sigmoid(), correction, top_k, normalize=normalize)


class SparseExpertMLP(nn.Module):
    router_name = "router"
    expert_class = _MLP
    reduce_slots = False

    def __init__(self, config, group, *, renormalize=True, stable_routing=True):
        super().__init__()
        count = config["local_experts"]
        self.top_k = config["experts_per_token"]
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
        super().__init__(mixtral_config(config))

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["local_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            self.expert_checkpoint_family,
        )


def _split_expert_bank_rows(ref, names, rows, columns):
    flat = replace(ref, wire=ref.wire._replace(shape=(len(names) * rows, columns)))
    slices = {ref.name: flat}
    split_checkpoint_rows(slices, ref.name, [(name, rows) for name in names], (columns,))
    return slices.items()


def normalize_expert_index(
    index, count, width, inner, family, *, module="mlp", layers="model.layers", gated=True, transposed=False,
    inner_by_layer=None, count_by_layer=None, fp8_block=None,
):
    """Resolve split and fused expert tensors using bounded safetensors byte ranges."""
    refs = {}
    consumed_scales = set()

    def insert(name, ref):
        if name in refs:
            raise ValueError(f"Conflicting {family} checkpoint aliases for {name}")
        refs[name] = ref

    up_name = "gate_up_proj" if gated else "up_proj"
    bank_path = f"{module}.experts" if module else "experts"
    bank_pattern = pcre.compile(
        rf"(?P<prefix>{pcre.escape(layers)}\.(?P<layer>\d+)\.{pcre.escape(bank_path)})"
        rf"\.(?P<projection>{up_name}|down_proj|up|down)"
    )
    for source, ref in index.refs.items():
        name = source
        if family in ("Mixtral", "MiniMax-Text-01", "MiniMax M2", "MiniMax M3", "Phimoe"):
            name = source.replace(".block_sparse_moe.", ".mlp.")
            if family == "Phimoe":
                name = name.replace(".mlp.gate.", ".mlp.router.")
            name = pcre.sub(
                r"(\.mlp\.experts\.\d+)\.w([123])\.",
                lambda match: match[1] + "." + {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[match[2]] + ".",
                name,
            )
        bank = bank_pattern.fullmatch(name)
        if bank is None:
            insert(name, ref)
            continue
        projection = bank["projection"]
        if projection in ("down_proj", "down"):
            projection = "down"
        elif projection in ("up_proj", "up"):
            projection = "up"
        parts = ("gate_proj", "up_proj") if projection == "gate_up_proj" else (projection + "_proj",)
        layer = int(bank["layer"])
        layer_inner = inner if inner_by_layer is None else inner_by_layer.get(layer, inner)
        layer_count = count if count_by_layer is None else count_by_layer.get(layer, count)
        rows, columns = (width, layer_inner) if projection == "down" else (layer_inner, width)
        matrix = (columns, len(parts) * rows) if transposed else (len(parts) * rows, columns)
        scaled = fp8_block is not None and not transposed and ref.dtype == torch.float8_e4m3fn
        if not layer_count or ref.shape != (layer_count, *matrix) or (ref.dtype not in _FLOAT_TYPES and not scaled):
            raise ValueError(f"Invalid {family} expert bank {source}: {ref.shape}, {ref.dtype}")
        if not transposed:
            keys = [
                f"{bank['prefix']}.{expert}.{part}.weight"
                for expert in range(layer_count) for part in parts
            ]
            for key, view in _split_expert_bank_rows(ref, keys, rows, columns):
                insert(key, view)
            if scaled:
                row_block, col_block = fp8_block
                if columns % col_block or (len(parts) > 1 and rows % row_block):
                    raise ValueError(f"{source}: expert projection slices must align with FP8 blocks")
                scale_rows = (rows + row_block - 1) // row_block
                scale_columns = columns // col_block
                scale = index.refs.get(source + "_scale_inv")
                if scale is None or scale.dtype != torch.float32 or scale.shape != (
                    layer_count, len(parts) * scale_rows, scale_columns,
                ):
                    raise ValueError(f"{source}: invalid fused FP8 expert scales")
                scale_keys = [key + "_scale_inv" for key in keys]
                for key, view in _split_expert_bank_rows(scale, scale_keys, scale_rows, scale_columns):
                    insert(key, view)
                consumed_scales.add(name + "_scale_inv")
            continue
        size = ref.wire.nbytes // layer_count
        begin = ref.wire.begin
        for expert in range(layer_count):
            end = begin + size
            wire = ref.wire._replace(shape=matrix, begin=begin, end=end)
            view = replace(ref, wire=wire)
            for part, projection in enumerate(parts):
                key = f"{bank['prefix']}.{expert}.{projection}.weight"
                insert(key, TransposedCheckpointWeight(key, view, part * rows, rows))
            begin = end
    for name in consumed_scales:
        refs.pop(name)
    return CheckpointIndexView(refs) if refs.keys() != index.refs.keys() else index
