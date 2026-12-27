# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed XLNet FFNs with two-stream attention and native generation state."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .dispatch import ContinuousDispatch
from .gpt2 import _MLP
from .llama import _positive_float, _positive_int, _StandaloneDecoder, packed_group_size
from .outputs import DecoderOutput
from .xlnet_state import xlnet_generation_inputs, xlnet_recurrent_step


@dataclass
class XLNetOutput(DecoderOutput):
    @property
    def mems(self):
        return self.cache


class _RelAttention(nn.Module):
    def __init__(self, width, heads, channels, epsilon):
        super().__init__()
        for name in ("q", "k", "v", "o", "r"):
            self.register_parameter(name, nn.Parameter(torch.empty((width, heads, channels))))
        for name in ("r_r_bias", "r_s_bias", "r_w_bias"):
            self.register_parameter(name, nn.Parameter(torch.empty((heads, channels))))
        self.seg_embed = nn.Parameter(torch.empty((2, heads, channels)))
        self.layer_norm = nn.LayerNorm(width, eps=epsilon)
        self.scale = channels**-0.5

    @staticmethod
    def project(states, weight):
        return torch.einsum("bsd,dhc->bhsc", states, weight)

    def kv(self, source):
        return self.project(source, self.k), self.project(source, self.v)

    def forward(self, states, key, value, relative_key, offsets, blocked, segments=None, mapping=None):
        q = self.project(states, self.q)
        if mapping is not None:
            q = mapping.transpose(1, 2)[:, None] @ q
        scores = (q + self.r_w_bias[None, :, None]) @ key.transpose(-1, -2)
        relative = (q + self.r_r_bias[None, :, None]) @ relative_key.transpose(-1, -2)
        scores = scores + relative.gather(-1, offsets.expand_as(scores))
        if segments is not None:
            segment_scores = torch.einsum("bhqc,khc->bhqk", q + self.r_s_bias[None, :, None], self.seg_embed)
            scores = scores + torch.where(segments[:, None], segment_scores[..., 1:], segment_scores[..., :1])
        scores = (scores * self.scale).masked_fill(blocked[:, None], torch.finfo(scores.dtype).min)
        context = F.softmax(scores, dim=-1, dtype=torch.float32).to(value.dtype) @ value
        if mapping is not None:
            context = mapping[:, None] @ context
        return self.layer_norm(states + torch.einsum("bhsc,dhc->bsd", context, self.o))


class _FeedForward(_MLP):
    input_projection_name = "up"
    output_projection_name = "down"

    def __init__(self, config, group, activation):
        super().__init__(config, group, activation)
        self.layer_norm = nn.LayerNorm(config["d_model"], eps=config["layer_norm_eps"])

    def forward(self, hidden):
        return self.layer_norm(hidden + super().forward(hidden))


class _Layer(nn.Module):
    def __init__(self, config, group, activation):
        super().__init__()
        self.rel_attn = _RelAttention(config["d_model"], config["attention_heads"], config["d_head"], config["layer_norm_eps"])
        self.mlp = _FeedForward(config, group, activation)

    def attend(self, streams, key, value, relative_key, offsets, blocked, segments=None, mapping=None):
        return self.mlp(self.rel_attn(streams, key, value, relative_key, offsets, blocked, segments, mapping))


class StandaloneXLNet(_StandaloneDecoder):
    family = "xlnet"
    token_embedding_name = "word_embedding"
    lm_projection_name = "lm_loss"
    tied_embedding_key = "transformer.word_embedding.weight"
    tied_head_key = "lm_loss.weight"

    @staticmethod
    def checkpoint_export_key(name):
        return name.replace(".mlp.", ".ff.")

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("attn_type") != "uni" or config.get("architectures") not in (
            None, [], ["XLNetLMHeadModel"],
        ):
            raise ValueError("Standalone XLNet requires XLNetLMHeadModel with attn_type='uni'")
        config = {
            "d_model": 1024, "attention_heads": 16, "layers_hidden": 24, "d_inner": 4096, "vocab": 32000,
            "layer_norm_eps": 1e-12, "tie_word_embeddings": True, "ff_activation": "gelu",
            "mem_len": 512, "reuse_len": None, "use_mems_eval": True, "same_length": False,
            "bi_data": False, "clamp_len": -1, **config,
        }
        for name in ("d_model", "attention_heads", "layers_hidden", "d_inner", "vocab"):
            _positive_int(config[name], name)
        width, heads = config["d_model"], config["attention_heads"]
        if width % 2 or (config.get("d_head") is None and width % heads):
            raise ValueError("XLNet requires even d_model and whole head dimensions or explicit d_head")
        if config.get("d_head") is None:
            config["d_head"] = width // heads
        _positive_int(config["d_head"], "d_head")
        _positive_float(config["layer_norm_eps"], "layer_norm_eps")
        for name in ("mem_len", "reuse_len", "clamp_len"):
            if config[name] is not None and type(config[name]) is not int:
                raise ValueError(f"XLNet {name} must be an integer or null")
        if config["clamp_len"] is None:
            config["clamp_len"] = -1
        group = packed_group_size(config)
        self.config = config
        self.layer_windows = (None,) * config["layers_hidden"]
        self.transformer = transformer = nn.Module()
        transformer.word_embedding = nn.Embedding(config["vocab"], width)
        transformer.mask_emb = nn.Parameter(torch.empty((1, 1, width)))
        inner = dict(config, hidden_size=width, n_inner=config["d_inner"])
        activation = ACT2FN[config["ff_activation"]]
        transformer.layer = nn.ModuleList(_Layer(inner, group, activation) for _ in range(config["layers_hidden"]))
        self.lm_loss = nn.Linear(width, config["vocab"])
        self.tie_weights()
        self.eval()

    @property
    def text_backbone(self):
        return self.transformer

    def _positions(self, hidden, largest):
        width = self.config["d_model"]
        distance = torch.arange(largest + 1, device=hidden.device, dtype=torch.float32)
        if (clamp := self.config["clamp_len"]) > 0:
            distance = distance.clamp_max(clamp)
        inv = 10000.0 ** (-torch.arange(0, width, 2, device=hidden.device, dtype=torch.float32) / width)
        angles = (distance[:, None] * inv)[None]
        if self.config["bi_data"]:
            halves, odd = divmod(hidden.size(0), 2)
            if odd:
                raise ValueError("XLNet bi_data requires forward/backward batch pairs")
            angles = torch.cat((angles.expand(halves, -1, -1), -angles.expand(halves, -1, -1)))
        return torch.cat((angles.sin(), angles.cos()), dim=-1).to(hidden.dtype)

    def forward(
        self, input_ids=None, attention_mask=None, cache=None, use_cache=None, *, inputs_embeds=None, mems=None,
        perm_mask=None, target_mapping=None, token_type_ids=None, input_mask=None, use_mems=None, logits_to_keep=0,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if attention_mask is not None and input_mask is not None:
            raise ValueError("Specify either input_mask or attention_mask")
        if cache is not None and mems is not None:
            raise ValueError("Specify either cache or mems")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.ndim != 3 or not hidden.size(0) or not hidden.size(1) or hidden.size(2) != self.config["d_model"]:
            raise ValueError("XLNet expects nonempty [batch, sequence, d_model] embeddings")
        batch, width, features = hidden.shape
        old = cache if cache is not None else mems
        if old is None:
            old = (None,) * len(self.transformer.layer)
            past = 0
        else:
            if len(old) != len(self.transformer.layer) or not isinstance(old[0], torch.Tensor) or old[0].ndim != 3:
                raise ValueError("XLNet needs one memory tensor per layer")
            past = old[0].size(0)
            if any(not isinstance(state, torch.Tensor) or state.shape != (past, batch, features) for state in old):
                raise ValueError("XLNet memories must all have shape [memory, batch, d_model]")
        query_pos = torch.arange(past, past + width, device=hidden.device)[:, None]
        key_pos = torch.arange(past + width, device=hidden.device)
        offsets = query_pos - key_pos
        blocked = offsets < 0
        if self.config["same_length"]:
            blocked = blocked | (offsets > past)
        blocked = blocked.expand(batch, -1, -1)
        if perm_mask is not None:
            if perm_mask.shape != (batch, width, width):
                raise ValueError("XLNet perm_mask must cover the current query and key positions")
            blocked = blocked | F.pad(perm_mask.bool(), (past, 0))
        padding = input_mask.bool() if input_mask is not None else None
        if attention_mask is not None:
            padding = ~attention_mask.bool()
        if padding is not None:
            if padding.shape != (batch, width):
                raise ValueError("XLNet padding mask must cover the current segment")
            blocked = blocked | F.pad(padding, (past, 0))[:, None]
        content_blocked = blocked & (offsets != 0)
        segments = None
        if token_type_ids is not None:
            if token_type_ids.shape != (batch, width):
                raise ValueError("XLNet token_type_ids must cover the current segment")
            segments = token_type_ids[:, :, None] != F.pad(token_type_ids, (past, 0))[:, None]
        probe = None
        if target_mapping is not None:
            if target_mapping.ndim != 3 or target_mapping.size(0) != batch or target_mapping.size(2) != width:
                raise ValueError("XLNet target_mapping must have shape [batch, targets, current sequence]")
            target_mapping = target_mapping.to(dtype=hidden.dtype)
            probe = self.transformer.mask_emb.expand(batch, target_mapping.size(1), -1)
        positions = self._positions(hidden, past + width)
        offsets = offsets.clamp_min(0)
        remember = use_mems if use_mems is not None else use_cache if use_cache is not None else self.config["use_mems_eval"]
        history = []
        for layer, memory in zip(self.transformer.layer, old, strict=True):
            cached = None if memory is None else memory.transpose(0, 1)
            source = hidden if cached is None else torch.cat((cached, hidden), dim=1)
            keys, values = layer.rel_attn.kv(source)
            if remember:
                retained = source
                if (reuse := self.config["reuse_len"]) is not None and reuse > 0:
                    retained = retained[:, :past + reuse]
                bound = self.config["mem_len"]
                if bound is not None and bound > 0:
                    retained = retained[:, -bound:]
                if retained.size(1) < source.size(1):
                    retained = retained.clone()
                history.append(retained.transpose(0, 1).detach())
            rel_key = layer.rel_attn.project(positions, layer.rel_attn.r)
            hidden = layer.attend(hidden, keys, values, rel_key, offsets, content_blocked, segments)
            if probe is not None:
                probe = layer.attend(probe, keys, values, rel_key, offsets, blocked, segments, target_mapping)
        output = probe if probe is not None else hidden
        select = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return XLNetOutput(self.lm_loss(output[:, select]), tuple(history) if remember else None)

    def prepare_inputs_for_generation(self, input_ids, mems=None, use_mems=None):
        return xlnet_generation_inputs(input_ids, mems, self.dtype, use_mems)

    def _segment_step(self, input_ids, cache, **kwargs):
        return xlnet_recurrent_step(
            self.forward, self.prepare_inputs_for_generation, cache, input_ids, len(self.transformer.layer),
        )

    def _paged_step(self, input_ids, cache, **kwargs):
        hidden = self.token_embedding(input_ids)
        count = cache.get_seq_length() + hidden.size(1)
        positions = self._positions(hidden, count)
        queries = torch.arange(count - hidden.size(1), count + 1, device=hidden.device)
        distances = queries[:, None] - torch.arange(count, device=hidden.device)
        blocked = (distances < 0).unsqueeze(0)
        distances = distances.clamp_min(0)
        probe = self.transformer.mask_emb.expand(hidden.size(0), -1, -1)
        for index, layer in enumerate(self.transformer.layer):
            key, val = cache.update(*layer.rel_attn.kv(hidden), index)
            rel_key = layer.rel_attn.project(positions, layer.rel_attn.r)
            streams = torch.cat((hidden, probe), dim=1)
            mixed = layer.attend(streams, key, val, rel_key, distances, blocked)
            hidden, probe = mixed[:, :-1], mixed[:, -1:]
        return DecoderOutput(self.lm_loss(probe))

    def continuous_dispatch(self, *, page_size=16, max_batch_size=8, max_prefix_pages=256):
        if self.training or self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        if self.config["bi_data"]:
            raise ValueError("XLNet paired bidirectional data requires a directly paired forward batch")
        segmented = self.config["same_length"] or any((self.config[field] or 0) > 0 for field in ("mem_len", "reuse_len"))
        return ContinuousDispatch(
            self._segment_step if segmented else self._paged_step, device=self.device, dtype=self.dtype,
            model_masks=True, full_prefill=segmented, layer_count=len(self.transformer.layer),
            vocab_size=self.config["vocab"], page_size=page_size, max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
        )
