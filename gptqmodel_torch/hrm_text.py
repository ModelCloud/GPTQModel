# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed hierarchical text recurrence with separate KV for each invocation."""

from collections.abc import Mapping

import torch
from torch import nn

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .llama import _Attention, _Layer, _StandaloneDecoder, _UnpaddedCausalMask, packed_linear
from .model_config import _positive_float, _positive_int
from .nn import rms_norm


def _settings(config):
    config = {
        "vocab_size": 151808, "hidden_size": 1536, "intermediate_size": 4096,
        "num_hidden_layers": 16, "num_attention_heads": 12, "head_dim": 128,
        "H_cycles": 2, "L_cycles": 3, "initializer_range": 0.02, "prefix_lm": True,
        **config,
    }
    high, low = (_positive_int(config[name], name) for name in ("H_cycles", "L_cycles"))
    physical = config.get("num_layers_per_stack")
    declared = _positive_int(config["num_hidden_layers"], "num_hidden_layers")
    physical = declared if physical is None else _positive_int(physical, "num_layers_per_stack")
    invocations = physical * high * (low + 1)
    if declared not in (physical, invocations):
        raise ValueError("HRM-Text depth disagrees with num_layers_per_stack and the recurrence")
    if type(config["prefix_lm"]) is not bool or config.get("sliding_window") is not None:
        raise ValueError("HRM-Text requires full attention and a boolean prefix_lm")
    if config.get("num_key_value_heads") not in (None, config["num_attention_heads"]):
        raise ValueError("HRM-Text uses one key and value head per query head")
    scale = config.get("embedding_scale")
    if scale is None:
        scale = 1 / _positive_float(config["initializer_range"], "initializer_range")
    config["embedding_scale"] = _positive_float(scale, "embedding_scale")
    config["num_layers_per_stack"] = physical
    config["num_hidden_layers"] = invocations
    return config


class _ParameterlessNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.eps)


class _GatedAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.gate_proj = packed_linear(
            config, config["hidden_size"], heads * head_dim, group, config.get("attention_bias", False),
        )

    def attention_context(self, x, q, k, v, mask):
        context = super().attention_context(x, q, k, v, mask)
        gate = self.gate_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        return context * gate.sigmoid()


class _HrmLayer(_Layer):
    attention_class = _GatedAttention
    norm_class = _ParameterlessNorm


class _HrmStack(nn.Module):
    def __init__(self, config, heads, kv_heads, head_dim, group):
        super().__init__()
        self.layers = nn.ModuleList(
            _HrmLayer(config, i, heads, kv_heads, head_dim, group) for i in range(config["num_layers_per_stack"])
        )
        self.final_norm = _ParameterlessNorm(config["hidden_size"], config.get("rms_norm_eps", 1e-6))

    def forward(self, hidden, rotations, mask, cache, slots):
        for layer in self.layers:
            hidden = layer(hidden, rotations, mask, cache, cache_slot=next(slots))
        return self.final_norm(hidden)


def _build_hrm_stacks(backbone, config, heads, kv_heads, head_dim, group):
    backbone.L_module = _HrmStack(config, heads, kv_heads, head_dim, group)
    backbone.H_module = _HrmStack(config, heads, kv_heads, head_dim, group)
    backbone.z_L_init = nn.Parameter(torch.zeros(config["hidden_size"]), requires_grad=False)


class _PrefixDispatch:
    def __init__(self, model):
        self.model = model

    def new_context(self, processor_inputs):
        if not isinstance(processor_inputs, Mapping) or processor_inputs.keys() != {"token_type_ids"}:
            raise ValueError("HRM-Text processor_inputs requires only token_type_ids")
        return torch.as_tensor(processor_inputs["token_type_ids"], device="cpu").eq(1)

    def prepare_prompt(self, tokens, context):
        if context.shape != (len(tokens),):
            raise ValueError("HRM-Text dispatch token_type_ids must match the prompt")
        return tokens

    def forward_step(self, *, input_ids, attention_mask, cache, context, position):
        token_types = context[None].to(input_ids.device) if position == 0 else None
        return self.model(
            input_ids, attention_mask=attention_mask, cache=cache, use_cache=True, token_type_ids=token_types,
        ).logits[:, -1]


class StandaloneHrmText(_UnpaddedCausalMask, _StandaloneDecoder):
    family = "hrm_text"

    def __init__(self, config):
        super().__init__(_settings(config), layer_builder=_build_hrm_stacks)

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(index, lambda key: key.replace(".attn.o_proj.", ".self_attn.o_proj."), self.family)
        refs = dict(index.refs)
        width = self.config["hidden_size"]
        attn = self.config["num_attention_heads"] * self.head_dim
        inner = self.config["intermediate_size"]
        for stack in ("L_module", "H_module"):
            for layer in range(self.config["num_layers_per_stack"]):
                prefix = f"model.{stack}.layers.{layer}."
                for suffix, tail in ((".weight", (width,)), (".bias", ())):
                    qkv = [(prefix + f"self_attn.{part}_proj" + suffix, attn) for part in ("gate", "q", "k", "v")]
                    glu = [(prefix + f"mlp.{part}_proj" + suffix, inner) for part in ("gate", "up")]
                    split_checkpoint_rows(refs, prefix + "attn.gqkv_proj" + suffix, qkv, tail)
                    split_checkpoint_rows(refs, prefix + "mlp.gate_up_proj" + suffix, glu, tail)
        return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)

    def prepare_embeddings(self, hidden):
        return hidden * self.config["embedding_scale"]

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, token_type_ids=None,
    ):
        if token_type_ids is not None and self.config["prefix_lm"] and (cache is None or not cache.get_seq_length()):
            source = input_ids if inputs_embeds is None else inputs_embeds
            if source is None or source.ndim < 2:
                raise ValueError("HRM-Text prefix attention requires batched inputs")
            batch, length = source.shape[:2]
            if token_type_ids.shape != (batch, length):
                raise ValueError("HRM-Text token_type_ids must match the prefill inputs")
            prefix = token_type_ids.to(source.device).eq(1)
            positions = torch.arange(length, device=source.device)
            visible = (positions <= positions[:, None]) | (prefix[:, :, None] & prefix[:, None, :])
            if attention_mask is not None:
                if attention_mask.shape != prefix.shape:
                    raise ValueError("HRM-Text prefix attention requires a 2-D padding mask")
                visible = visible & attention_mask.to(source.device, dtype=torch.bool)[:, None, :]
            attention_mask = visible[:, None]
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds,
        )

    def run_layers(self, x, input_ids, rotations, masks, cache):
        low = self.model.z_L_init.expand_as(x)
        slots = iter(range(len(self.layer_windows)))
        for _ in range(self.config["H_cycles"]):
            for _ in range(self.config["L_cycles"]):
                low = self.model.L_module(x + low, rotations, masks[None], cache, slots)
            x = self.model.H_module(x + low, rotations, masks[None], cache, slots)
        return x

    def finalize_layers(self, hidden, cache):
        return self.decoder_output(hidden, cache)

    def _dispatch_settings(self, **options):
        settings = super()._dispatch_settings(**options)
        if self.config["prefix_lm"]:
            settings["conditional"] = _PrefixDispatch(self)
        return settings
