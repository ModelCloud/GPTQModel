# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import Objective

from ..deit.modeling import DeiTClassifierOutput
from ..model_entry import TypedModelBase
from ..runtime import BaseModelOutputWithPooling, ImageClassifierOutput, can_return_tuple
from .checkpoint import normalize_checkpoint_state
from .configuration import LevitConfig


class TokenNorm(nn.BatchNorm1d):
    def forward(self, x):
        return super().forward(x.flatten(0, 1)).reshape_as(x)


class LevitAttn(nn.Module):
    def __init__(self, width, side, heads, dim, ratio, target=None):
        super().__init__()
        self.side = side
        self.attn_heads = heads
        self.head_dim = dim
        self.value_head_dim = dim * ratio
        self.subsample = target is not None
        keys = heads * dim
        values = heads * self.value_head_dim
        if self.subsample:
            self.q = nn.Linear(width, keys, bias=False)
            self.q_norm = TokenNorm(keys)
            self.fused_kv = nn.Linear(width, keys + values, bias=False)
            self.fused_kv_norm = TokenNorm(keys + values)
        else:
            self.fused_qkv = nn.Linear(width, 2 * keys + values, bias=False)
            self.qkv_norm = TokenNorm(2 * keys + values)
        self.out = nn.Linear(values, target or width, bias=False)
        self.out_norm = TokenNorm(target or width)
        self.attn_biases = nn.Parameter(torch.zeros(heads, side**2))
        coords = torch.cartesian_prod(torch.arange(side), torch.arange(side))
        query = coords.reshape(side, side, 2)[::2, ::2].flatten(0, 1) if self.subsample else coords
        delta = (query[:, None] - coords).abs()
        self.register_buffer("attn_bias_idxs", delta[..., 0] * side + delta[..., 1])

    def forward(self, x):
        if self.subsample:
            sparse = x.unflatten(1, (self.side, self.side))[:, ::2, ::2].flatten(1, 2)
            q = self.q_norm(self.q(sparse)).unflatten(-1, (self.attn_heads, self.head_dim))
            kv = self.fused_kv_norm(self.fused_kv(x)).unflatten(-1, (self.attn_heads, -1))
            k, v = kv.split((self.head_dim, self.value_head_dim), -1)
        else:
            packed = self.qkv_norm(self.fused_qkv(x)).unflatten(-1, (self.attn_heads, -1))
            q, k, v = packed.split((self.head_dim, self.head_dim, self.value_head_dim), -1)
        scores = q.transpose(1, 2) @ k.permute(0, 2, 3, 1)
        weights = (scores * self.head_dim**-0.5 + self.attn_biases[:, self.attn_bias_idxs]).softmax(-1)
        values = (weights @ v.transpose(1, 2)).transpose(1, 2).flatten(2)
        return self.out_norm(self.out(F.hardswish(values)))


class LevitMLP(nn.Module):
    def __init__(self, width, ratio):
        super().__init__()
        inner = width * ratio
        self.up = nn.Linear(width, inner, bias=False)
        self.up_norm = TokenNorm(inner)
        self.down = nn.Linear(inner, width, bias=False)
        self.down_norm = TokenNorm(width)

    def forward(self, x):
        return self.down_norm(self.down(F.hardswish(self.up_norm(self.up(x)))))


class LevitLayer(nn.Module):
    def __init__(self, width, side, heads, dim, ratio, expansion, target=None):
        super().__init__()
        self.self_attn = LevitAttn(width, side, heads, dim, ratio, target)
        self.mlp = LevitMLP(target or width, expansion)

    def forward(self, hidden_states, **kwargs):
        x = self.self_attn(hidden_states)
        if not self.self_attn.subsample:
            x = x + hidden_states
        return x + self.mlp(x)


class LevitStage(nn.Module):
    def __init__(self, c, i, side):
        super().__init__()
        w = c.hidden_sizes[i]
        self.layers = nn.ModuleList(
            LevitLayer(w, side, c.attn_heads[i], c.key_dim[i], c.attention_ratio[i], c.mlp_ratio[i])
            for _ in range(c.depths[i])
        )
        if i < 2:
            _, dim, heads, ratio, expansion, _ = c.down_ops[i]
            self.transition = LevitLayer(w, side, heads, dim, ratio, expansion, c.hidden_sizes[i + 1])
        else:
            self.transition = nn.Identity()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.transition(x)


class LevitHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.batch_norm = nn.BatchNorm1d(c.hidden_sizes[-1])
        self.linear = nn.Linear(c.hidden_sizes[-1], c.num_labels)

    def forward(self, x):
        return self.linear(self.batch_norm(x))


class LevitBase(TypedModelBase):
    config_class = LevitConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)
    no_split_modules = ["LevitLayer"]

    def __init__(self, config):
        super().__init__(config)
        prev = config.channels
        self.embedder = nn.ModuleList()
        for div in (8, 4, 2, 1):
            width = config.hidden_sizes[0] // div
            self.embedder.append(
                nn.Sequential(
                    nn.Conv2d(prev, width, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.Hardswish() if div > 1 else nn.Identity(),
                )
            )
            prev = width
        self.stages = nn.ModuleList()
        side = config.image_size // 16
        for i in range(3):
            self.stages.append(LevitStage(config, i, side))
            side = (side + 1) // 2

    def get_input_embeddings(self):
        return self.embedder[0][0]

    def _features(self, pixel_values, output_hidden_states, labels):
        if labels is not None or pixel_values.shape[-2:] != (self.config.image_size,) * 2:
            raise ValueError("LeViT requires fixed-size inference images")
        x = pixel_values.to(self.get_input_embeddings().weight.dtype)
        for block in self.embedder:
            x = block(x)
        x = x.flatten(2).transpose(1, 2)
        states = []
        for stage in self.stages:
            if output_hidden_states:
                states.append(x)
            x = stage(x)
        if output_hidden_states:
            states.append(x)
        return BaseModelOutputWithPooling(
            last_hidden_state=x, pooler_output=x.mean(1), hidden_states=tuple(states) or None
        )


class LevitModel(LevitBase):
    _keys_to_ignore_on_load_unexpected = [
        r"^classifier(_distill)?\.linear\.(weight|bias)$",
        r"^classifier(_distill)?\.batch_norm\.(weight|bias|running_mean|running_var|num_batches_tracked)$",
    ]

    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        return self._features(pixel_values, output_hidden_states, labels)


class LevitForImageClassificationWithTeacher(LevitBase):
    def __init__(self, config):
        super().__init__(config)
        self.classifier = LevitHead(config)
        self.classifier_distill = LevitHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        features = self._features(pixel_values, output_hidden_states, labels)
        pooled = features.pooler_output
        cls = self.classifier(pooled)
        teacher = self.classifier_distill(pooled)
        return DeiTClassifierOutput(
            logits=(cls + teacher) * 0.5,
            cls_logits=cls,
            distillation_logits=teacher,
            hidden_states=features.hidden_states,
        )


class LevitForImageClassification(LevitBase):
    objective = Objective.IMAGE_CLASSIFICATION
    def __init__(self, config):
        super().__init__(config)
        self.classifier = LevitHead(config)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, output_hidden_states=False, labels=None, **kwargs):
        features = self._features(pixel_values, output_hidden_states, labels)
        return ImageClassifierOutput(
            logits=self.classifier(features.pooler_output), hidden_states=features.hidden_states
        )
