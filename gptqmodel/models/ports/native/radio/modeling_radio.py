# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils import ModelOutput
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..auto import NativePreTrainedModel
from ..llama.modeling_llama import eager_attention_forward
from .configuration_radio import RadioConfig


@dataclass
class RadioModelOutput(ModelOutput):
    summary: torch.Tensor | None = None
    features: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None


class RadioInputConditioner(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("norm_mean", torch.tensor(config.norm_mean).view(-1, 1, 1))
        self.register_buffer("norm_std", torch.tensor(config.norm_std).view(-1, 1, 1))

    def forward(self, pixel_values):
        return (pixel_values - self.norm_mean) / self.norm_std


class RadioPatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.position_embedding = nn.Parameter(torch.zeros(1, (config.max_img_size // config.patch_size) ** 2, d))
        self.cls_register_token = nn.Parameter(torch.zeros(config.num_summary_tokens, d))
        self.patch_projection = nn.Linear(config.patch_dim, d, bias=False)
        if config.video_patch_dim:
            self.video_patch_projection = nn.Linear(config.video_patch_dim, d, bias=False)

    def _positions(self, h, w):
        n = math.isqrt(self.position_embedding.size(1))
        pos = self.position_embedding.reshape(1, n, n, -1).permute(0, 3, 1, 2)
        size = max(h, w)
        pos = F.interpolate(pos, (size, size), mode="bilinear", align_corners=False)
        return pos[:, :, :h, :w].flatten(2).transpose(1, 2)

    def _sequence(self, patches, h, w, project):
        token = project(patches) + self._positions(h, w)
        return torch.cat([self.cls_register_token.expand(token.shape[0], -1, -1), token], dim=1)

    def _dense(self, pixel_values, project):
        b, c, h, w = pixel_values.shape
        p = self.config.patch_size
        patches = pixel_values.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)
        return self._sequence(patches, h // p, w // p, project)

    def embed_image(self, pixel_values, image_grid_hw=None):
        if image_grid_hw is None:
            return self._dense(pixel_values, self.patch_projection)
        grids = image_grid_hw.tolist()
        groups = pixel_values.reshape(-1, pixel_values.shape[-1]).split([h * w for h, w in grids])
        return torch.cat(
            [self._sequence(group[None], h, w, self.patch_projection) for group, (h, w) in zip(groups, grids)], dim=1
        )

    def embed_video(self, pixel_values):
        return self._dense(pixel_values, self.video_patch_projection)

    def forward(self, pixel_values, image_grid_hw=None):
        if image_grid_hw is None and pixel_values.shape[1] != self.config.num_channels:
            return self.embed_video(pixel_values)
        return self.embed_image(pixel_values, image_grid_hw)


class RadioMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.activation_fn = ACT2FN[c.hidden_act]
        inner = int(c.hidden_size * c.mlp_ratio)
        self.fc1 = nn.Linear(c.hidden_size, inner)
        self.fc2 = nn.Linear(inner, c.hidden_size)

    def forward(self, x):
        return self.fc2(self.activation_fn(self.fc1(x)))


class RadioSwiGLUFFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_size
        width = math.ceil(int(d * c.mlp_ratio * 2 / 3) / 8) * 8
        self.gate_proj = nn.Linear(d, width)
        self.up_proj = nn.Linear(d, width)
        self.down_proj = nn.Linear(width, d)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RadioLayerScale(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.full((c.hidden_size,), float(c.layerscale_value)))

    def forward(self, x):
        return x * self.lambda1


class RadioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.head_dim = d // config.num_attention_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.num_key_value_groups = 1
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, nn.Linear(d, d, bias=config.qkv_bias or name == "o_proj"))

    def forward(self, hidden_states, attention_mask=None, cu_seqlens=None, **kwargs):
        shape = (*hidden_states.shape[:2], -1, self.head_dim)
        q, k, v = [
            proj(hidden_states).reshape(shape).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        backend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        if cu_seqlens is not None and self.config._attn_implementation == "eager":
            groups = torch.arange(cu_seqlens.numel() - 1, device=q.device).repeat_interleave(cu_seqlens.diff().long())
            blocked = groups[:, None] != groups
            attention_mask = q.new_zeros(blocked.shape).masked_fill(blocked, torch.finfo(q.dtype).min)[None, None]

        def attend(q, k, v):
            return backend(
                self,
                q,
                k,
                v,
                attention_mask,
                scaling=self.scaling,
                dropout=self.config.attention_probs_dropout_prob if self.training else 0.0,
                **kwargs,
            )

        if cu_seqlens is not None and self.config._attn_implementation != "eager":
            lengths = cu_seqlens.diff().tolist()
            segments = zip(*(tensor.split(lengths, dim=2) for tensor in (q, k, v)))
            out = torch.cat([attend(*part)[0] for part in segments], dim=1)
            weights = None
        else:
            out, weights = attend(q, k, v)
        return self.o_proj(out.reshape_as(hidden_states)), weights


class RadioDropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1 - self.drop_prob
        mask = x.new_empty((x.size(0),) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class RadioLayer(GradientCheckpointingLayer):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.attention = RadioAttention(c)
        self.layer_scale1 = RadioLayerScale(c)
        self.drop_path = RadioDropPath(c.drop_path_rate) if c.drop_path_rate else nn.Identity()
        self.norm2 = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.mlp = (RadioSwiGLUFFN if c.use_swiglu_ffn else RadioMLP)(c)
        self.layer_scale2 = RadioLayerScale(c)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        delta, _ = self.attention(self.norm1(hidden_states), attention_mask, **kwargs)
        hidden_states = hidden_states + self.drop_path(self.layer_scale1(delta))
        return hidden_states + self.drop_path(self.layer_scale2(self.mlp(self.norm2(hidden_states))))


class RadioPreTrainedModel(NativePreTrainedModel):
    config_class = RadioConfig
    main_input_name = "pixel_values"
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": RadioLayer, "attentions": RadioAttention}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, RadioPatchEmbeddings):
            nn.init.normal_(module.position_embedding, std=self.config.initializer_range)
            nn.init.normal_(module.cls_register_token, std=self.config.initializer_range)
        elif isinstance(module, RadioLayerScale):
            nn.init.constant_(module.lambda1, self.config.layerscale_value)
        elif isinstance(module, RadioInputConditioner):
            module.norm_mean.copy_(torch.tensor(self.config.norm_mean).view(-1, 1, 1))
            module.norm_std.copy_(torch.tensor(self.config.norm_std).view(-1, 1, 1))
        elif isinstance(module, RadioModel):
            # Derived from config, not checkpointed: Transformers replaces a
            # missing persistent buffer with empty storage, so restore it.
            module.summary_idxs.copy_(torch.tensor(self.config.summary_idxs, dtype=module.summary_idxs.dtype))


class RadioEncoder(RadioPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.layer = nn.ModuleList(RadioLayer(config) for _ in range(config.num_hidden_layers))
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states, **kwargs):
        for layer in self.layer:
            hidden_states = layer(hidden_states, **kwargs)
        return BaseModelOutput(last_hidden_state=hidden_states)


class RadioModel(RadioPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.register_buffer("summary_idxs", torch.tensor(config.summary_idxs))
        self.input_conditioner = RadioInputConditioner(config)
        self.embeddings = RadioPatchEmbeddings(config)
        self.encoder = RadioEncoder(config)
        self.post_init()

    @property
    def patch_size(self):
        return self.config.patch_size

    def make_preprocessor_external(self):
        previous = self.input_conditioner
        self.input_conditioner = nn.Identity()
        return previous

    @can_return_tuple
    def forward(self, pixel_values, image_grid_hw=None, **kwargs):
        prefix = self.config.num_summary_tokens
        if image_grid_hw is None:
            tokens = self.embeddings(self.input_conditioner(pixel_values))
            outputs = self.encoder(tokens, **kwargs)
            last = outputs.last_hidden_state
            summary = last[:, self.summary_idxs].flatten(1)
            features = last[:, prefix:]
        else:
            p = self.patch_size
            patches = self.input_conditioner(pixel_values.view(-1, self.config.num_channels, p, p)).reshape_as(
                pixel_values
            )
            tokens = self.embeddings(patches, image_grid_hw)
            lengths = image_grid_hw.prod(-1) + prefix
            offsets = F.pad(lengths.cumsum(0), (1, 0)).to(torch.int32)
            outputs = self.encoder(tokens, cu_seqlens=offsets, **kwargs)
            last = outputs.last_hidden_state[0]
            parts = last.split(lengths.tolist())
            summary = torch.stack([part[self.summary_idxs].flatten() for part in parts])
            features = torch.cat([part[prefix:] for part in parts])
        return RadioModelOutput(summary, features, last, outputs.hidden_states, outputs.attentions)


__all__ = ["RadioModel", "RadioPreTrainedModel"]
