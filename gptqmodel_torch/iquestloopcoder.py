# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone IQuest two-pass looped Coder decoder."""

import torch
from torch import nn

from .attention import repeat_kv
from .checkpoint import rename_checkpoint_keys
from .llama import _CanonicalAttention, _Layer, _StandaloneDecoder
from .model_config import _positive_int
from .outputs import DecoderOutput


def _to_runtime_key(name: str) -> str:
    prefix = "model.gate_projections."
    if name.startswith(prefix):
        layer, _, leaf = name[len(prefix):].partition(".")
        return f"model.layers.{layer}.self_attn.query_gate.{leaf}"
    return (
        name.replace("model.embed_tokens.", "model.token_embedding.")
        .replace(".self_attn.q_proj.", ".self_attn.q.")
        .replace(".self_attn.k_proj.", ".self_attn.k.")
        .replace(".self_attn.v_proj.", ".self_attn.v.")
        .replace(".self_attn.o_proj.", ".self_attn.out.")
        .replace(".mlp.gate_proj.", ".mlp.gate.")
        .replace(".mlp.up_proj.", ".mlp.up.")
        .replace(".mlp.down_proj.", ".mlp.down.")
    )


def _to_checkpoint_key(name: str) -> str:
    prefix = "model.layers."
    marker = ".self_attn.query_gate."
    if name.startswith(prefix) and marker in name:
        layer = name[len(prefix):].split(".", 1)[0]
        leaf = name.rsplit(".", 1)[-1]
        return f"model.gate_projections.{layer}.{leaf}"
    if name.startswith("model.token_embedding."):
        name = "model.embed_tokens." + name[len("model.token_embedding."):]
    for canonical, released in (
        (".self_attn.q.", ".self_attn.q_proj."),
        (".self_attn.k.", ".self_attn.k_proj."),
        (".self_attn.v.", ".self_attn.v_proj."),
        (".self_attn.out.", ".self_attn.o_proj."),
        (".mlp.gate.", ".mlp.gate_proj."),
        (".mlp.up.", ".mlp.up_proj."),
        (".mlp.down.", ".mlp.down_proj."),
    ):
        name = name.replace(canonical, released)
    return name


class _IQuestCache:
    def __init__(self, layer_windows, *, window=64, loop_num=2):
        self.depth = len(layer_windows)
        self.window = window
        self.loop_num = loop_num
        self.seen = 0
        self.global_layers = {}
        self.local_layers = {}

    def get_seq_length(self, layer_idx=None):
        if layer_idx is not None and layer_idx not in self.global_layers:
            return 0
        return self.seen

    def update_global(self, key, value, index):
        old = self.global_layers.get(index)
        if old is not None:
            key = torch.cat((old[0], key), dim=2)
            value = torch.cat((old[1], value), dim=2)
        self.global_layers[index] = (key, value)
        if index == 0:
            self.seen += key.size(2) - (0 if old is None else old[0].size(2))
        return key, value

    def global_key_value(self, index):
        if index not in self.global_layers:
            raise ValueError("Pass one requires first-pass keys and values")
        return self.global_layers[index]

    def local_seq_length(self, index, pass_index):
        layer = self.local_layers.get((pass_index, index))
        return 0 if layer is None else layer[0].size(2)

    def local_key_value(self, index, pass_index):
        return self.local_layers.get((pass_index, index))

    def update_local(self, key, value, index, pass_index):
        old = self.local_layers.get((pass_index, index))
        if old is not None:
            key = torch.cat((old[0], key), dim=2)
            value = torch.cat((old[1], value), dim=2)
        full_key, full_value = key, value
        keep = max(self.window - 1, 0)
        self.local_layers[(pass_index, index)] = (
            full_key[:, :, -keep:].clone() if keep else full_key[:, :, :0].clone(),
            full_value[:, :, -keep:].clone() if keep else full_value[:, :, :0].clone(),
        )
        return full_key, full_value


class _QueryGate(nn.Module):
    def __init__(self, heads, head_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(heads, head_dim))
        self.bias = nn.Parameter(torch.zeros(heads))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, query):
        logits = (query * self.weight[None, :, None, :]).sum(dim=-1) + self.bias[None, :, None]
        return torch.sigmoid(logits).unsqueeze(-1)


class _IQuestAttention(_CanonicalAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.query_gate = _QueryGate(heads, head_dim)

    def attend(self, q, k, v, mask):
        k = repeat_kv(k, self.repeats)
        v = repeat_kv(v, self.repeats)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if mask is not None:
            if mask.dtype == torch.bool:
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            else:
                scores = scores + mask
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
        return weights @ v

    def forward(
        self,
        x,
        rotations,
        mask,
        cache,
        *,
        pass_index=0,
        local_mask=None,
        replay_global_key_value=None,
        replay_local_key_value=None,
    ):
        q, k, v = self.project_heads(x)
        q, k = self.position_qk(q, k, rotations)
        if pass_index == 0:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.update_global(k, v, self.index)
            else:
                global_key, global_value = k, v
            context = self.attend(q, global_key, global_value, mask)
        else:
            if replay_global_key_value is not None:
                global_key, global_value = replay_global_key_value
            elif cache is not None:
                global_key, global_value = cache.global_key_value(self.index)
            else:
                raise ValueError("Pass one requires first-pass keys and values")
            if replay_local_key_value is not None:
                prior_key, prior_value = replay_local_key_value
                local_key = torch.cat((prior_key, k), dim=2)
                local_value = torch.cat((prior_value, v), dim=2)
            elif cache is not None:
                local_key, local_value = cache.update_local(k, v, self.index, pass_index)
            else:
                local_key, local_value = k, v
            global_context = self.attend(q, global_key, global_value, mask)
            local_context = self.attend(q, local_key, local_value, local_mask)
            gate = self.query_gate(q)
            context = gate * global_context + (1.0 - gate) * local_context
        return self.project_output(context.transpose(1, 2).reshape(*x.shape[:2], -1))


class _IQuestLayer(_Layer):
    attention_class = _IQuestAttention

    def forward(
        self,
        hidden,
        rotations,
        mask,
        cache,
        *,
        pass_index=0,
        local_mask=None,
        replay_global_key_value=None,
        replay_local_key_value=None,
    ):
        attention = self.self_attn(
            self.input_layernorm(hidden),
            rotations,
            mask,
            cache,
            pass_index=pass_index,
            local_mask=local_mask,
            replay_global_key_value=replay_global_key_value,
            replay_local_key_value=replay_local_key_value,
        )
        hidden = hidden + attention
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class StandaloneIQuestLoopCoder(_StandaloneDecoder):
    family = "iquestloopcoder"
    layer_class = _IQuestLayer

    def __init__(self, config):
        settings = {**config, "loop_num": config.get("loop_num", 2), "loop_window_size": config.get("loop_window_size", 64)}
        self.dense_projections = config.get("quantization_config") is None
        super().__init__(settings)
        self.loop_num = _positive_int(settings["loop_num"], "loop_num")
        self.loop_window = _positive_int(settings["loop_window_size"], "loop_window_size")

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(index, _to_runtime_key, "IQuest looped Coder")

    def checkpoint_export_key(self, name):
        return _to_checkpoint_key(name)

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()

    def continuous_dispatch(self, **kwargs):
        raise NotImplementedError("StandaloneIQuestLoopCoder does not implement continuous dispatch")

    @staticmethod
    def _causal_allowed(batch, length, offset, device):
        queries = torch.arange(length, device=device) + offset
        keys = torch.arange(offset + length, device=device)
        allowed = keys[None, :] <= queries[:, None]
        return allowed[None, None].expand(batch, 1, length, offset + length)

    def _global_mask(self, attention_mask, offset, length, batch, device):
        if attention_mask is None:
            if length == 1 and offset:
                return None
            return self._causal_allowed(batch, length, offset, device)
        if attention_mask.ndim == 2:
            if attention_mask.shape != (batch, offset + length):
                raise ValueError("2-D attention_mask must cover the current and all cached tokens")
            allowed = self._causal_allowed(batch, length, offset, device)
            return allowed & attention_mask[:, None, None, :].bool()
        if attention_mask.ndim == 4:
            return attention_mask
        raise ValueError("attention_mask must be a 2-D padding mask or a 4-D attention mask")

    def _local_mask(self, global_mask, offset, local_prior, length, batch, device):
        local_length = local_prior + length
        key_offset = offset - local_prior
        if global_mask is None:
            allowed = torch.ones((batch, 1, length, local_length), dtype=torch.bool, device=device)
        else:
            if global_mask.dtype != torch.bool:
                allowed = global_mask == 0
            else:
                allowed = global_mask
            allowed = allowed[..., key_offset:key_offset + local_length]
        queries = torch.arange(length, device=device) + offset
        keys = torch.arange(local_length, device=device) + key_offset
        distance = queries[:, None] - keys[None, :]
        window = (distance >= 0) & (distance < self.loop_window)
        return allowed & window[None, None]

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        **layer_inputs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2 or not input_ids.size(1):
                raise ValueError("input_ids must be a nonempty matrix of token IDs")
            hidden = self.embed(input_ids)
        else:
            if (
                inputs_embeds.ndim != 3
                or not inputs_embeds.size(1)
                or inputs_embeds.size(-1) != self.config["hidden_size"]
            ):
                raise ValueError("inputs_embeds must have shape [batch, sequence, hidden_size]")
            hidden = inputs_embeds
        hidden = self.prepare_embeddings(hidden)
        if use_cache and cache is None:
            cache = _IQuestCache(self.layer_windows, window=self.loop_window, loop_num=self.loop_num)
        if cache is not None and not isinstance(cache, _IQuestCache):
            raise ValueError("StandaloneIQuestLoopCoder requires its package-owned loop cache")
        work_cache = cache if cache is not None else _IQuestCache(
            self.layer_windows, window=self.loop_window, loop_num=self.loop_num
        )
        offset = work_cache.get_seq_length()
        length = hidden.shape[1]
        timeline = torch.arange(length, device=hidden.device) + offset
        if position_ids is None:
            position_ids = timeline[None, :]
        self.validate_position_ids(position_ids, hidden.size(0), length)
        hidden = self.add_position_embeddings(hidden, position_ids)
        rotations = self.rotary_embeddings(position_ids, hidden.dtype)
        global_mask = self._global_mask(attention_mask, offset, length, hidden.size(0), hidden.device)
        for pass_index in range(self.loop_num):
            local_mask = None
            if pass_index:
                local_prior = work_cache.local_seq_length(0, pass_index)
                local_mask = self._local_mask(
                    global_mask, offset, local_prior, length, hidden.size(0), hidden.device
                )
            for layer in self.text_backbone.layers:
                hidden = layer(
                    hidden,
                    rotations,
                    global_mask,
                    work_cache,
                    pass_index=pass_index,
                    local_mask=local_mask,
                    **layer_inputs,
                )
        hidden = self.model.norm(hidden)
        return DecoderOutput(self.project_logits(hidden), cache if use_cache else None)
