# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Document generation from shifted-window vision features and mBART."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import softcapped_eager_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..internvl_chat.modeling_intern_vit import DropPath
from ..mbart.configuration import MBartStackConfig
from ..mbart.modeling import MBartDecoder
from ..model_entry import TypedModelBase
from ..runtime import (
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    can_return_tuple,
    capture_outputs,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from ..vision_encoder_decoder import VisionEncoderDecoderBase
from .configuration import DonutConfig, DonutVisionConfig


def _split_windows(grid, size):
    batch, height, width, channels = grid.shape
    return grid.reshape(batch, height // size, size, width // size, size, channels).transpose(2, 3).reshape(
        -1, size * size, channels,
    )


def _assemble_windows(windows, height, width, size):
    channels = windows.shape[-1]
    return windows.reshape(-1, height // size, width // size, size, size, channels).transpose(2, 3).reshape(
        -1, height, width, channels,
    )


def _shift_regions(length, window, shift, device):
    positions = torch.arange(length, device=device)
    return positions.ge(length - window).long() + positions.ge(length - shift).long()


class DonutPatchEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.proj = nn.Conv2d(config.channels, config.embed_dim, self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, pixels):
        height, width = pixels.shape[-2:]
        patch_h, patch_w = self.patch_size
        pixels = F.pad(pixels.to(self.proj.weight.dtype), (0, -width % patch_w, 0, -height % patch_h))
        grid = self.proj(pixels)
        return self.dropout(self.norm(grid.flatten(2).transpose(1, 2))), *grid.shape[-2:]


class WindowAttn(nn.Module):
    key_bias = True

    def __init__(self, config, width, heads, *, window_size=None):
        super().__init__()
        self.config = config
        self.window_size = config.window_size if window_size is None else window_size
        self.attn_heads = heads
        self.head_dim = width // heads
        self.kv_groups = 1
        self.is_causal = False
        self.scaling = self.head_dim ** -0.5
        self.q = nn.Linear(width, width, bias=config.qkv_bias)
        self.k = nn.Linear(width, width, bias=self.key_bias and config.qkv_bias)
        self.v = nn.Linear(width, width, bias=config.qkv_bias)
        self.out = nn.Linear(width, width)
        self.dropout = nn.Dropout(config.attention_dropout)

    def position_index(self, device=None):
        size = self.window_size
        offsets = torch.arange(size * size, device=device)
        rows, cols = offsets // size, offsets % size
        return (rows[:, None] - rows[None, :] + size - 1) * (2 * size - 1) + cols[:, None] - cols[None, :] + size - 1

    def _project(self, layer, windows):
        return layer(windows).unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)


class DonutWindowAttn(WindowAttn):
    def __init__(
        self, config, width, heads, *, window_size=None, divide_scaling=False, model_dtype_softmax=False
    ):
        super().__init__(config, width, heads, window_size=window_size)
        self.divide_scaling = divide_scaling
        self.model_dtype_softmax = model_dtype_softmax
        self.scaling_divisor = math.sqrt(self.head_dim)
        self.relative_position_bias = nn.Parameter(torch.zeros((2 * self.window_size - 1)**2, heads))
        self.register_buffer("relative_position_index", self.position_index())

    def rebuild_non_persistent_buffers(self):
        return {"relative_position_index": self.position_index(device="cpu")}

    def forward(self, windows, region_mask=None):
        query = self._project(self.q, windows)
        key = self._project(self.k, windows)
        value = self._project(self.v, windows)
        bias = self.relative_position_bias[self.relative_position_index].permute(2, 0, 1).contiguous()
        mask = bias.unsqueeze(0)
        if region_mask is not None:
            batch = windows.size(0) // region_mask.size(0)
            mask = (mask + region_mask[:, None]).repeat(batch, 1, 1, 1)
        attend = self.config.attention_plan.kernel or softcapped_eager_attn
        hidden, weights = attend(self, query, key, value, mask, scaling=self.scaling,
                                 dropout=self.dropout.p if self.training else 0.0)
        return self.dropout(self.out(hidden.flatten(-2))), weights


class DonutVisionMLP(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.up = nn.Linear(width, int(config.mlp_ratio * width))
        self.down = nn.Linear(self.up.out_features, width)
        self.activation = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden):
        return self.dropout(self.down(self.activation(self.up(hidden))))


class ShiftedWindowLayer(GradientCheckpointingLayer):
    attn_class = DonutWindowAttn
    runtime_shift_clamp = True

    def __init__(self, config, width, heads, *, shift, drop_path, window_size=None, shift_size=None, **attn_kwargs):
        super().__init__()
        self.window_size = config.window_size if window_size is None else window_size
        self.shift = (self.window_size // 2 if shift else 0) if shift_size is None else shift_size
        self.self_attn = self.attn_class(config, width, heads, window_size=self.window_size, **attn_kwargs)
        self.mlp = DonutVisionMLP(config, width)
        self.drop_path = DropPath(drop_path)

    def window_attn(self, hidden, height, width, always_partition):
        size = self.window_size
        shift = self.shift if always_partition or not self.runtime_shift_clamp or min(height, width) > size else 0
        grid = hidden.unflatten(1, (height, width))
        grid = F.pad(grid, (0, 0, 0, -width % size, 0, -height % size))
        padded_h, padded_w = grid.shape[1:3]
        mask = None
        if shift:
            grid = grid.roll((-shift, -shift), (1, 2))
            row_ids = _shift_regions(padded_h, size, shift, grid.device)
            col_ids = _shift_regions(padded_w, size, shift, grid.device)
            regions = _split_windows((row_ids[:, None] * 3 + col_ids[None, :])[None, :, :, None], size).squeeze(-1)
            mask = grid.new_zeros(regions.size(0), size * size, size * size).masked_fill(
                regions[:, :, None].ne(regions[:, None, :]), -100,
            )
        windows, weights = self.self_attn(_split_windows(grid, size), mask)
        restored = _assemble_windows(windows, padded_h, padded_w, size)
        if shift:
            restored = restored.roll((shift, shift), (1, 2))
        return restored[:, :height, :width].flatten(1, 2), weights


class DonutVisionLayer(ShiftedWindowLayer):
    def __init__(self, config, width, heads, *, shift, drop_path, **attn_kwargs):
        super().__init__(config, width, heads, shift=shift, drop_path=drop_path, **attn_kwargs)
        self.input_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=config.layer_norm_eps)

    def forward(self, hidden, height, width, *, always_partition=False, **kwargs):
        attn, weights = self.window_attn(self.input_layernorm(hidden), height, width, always_partition)
        hidden = hidden + self.drop_path(attn)
        return hidden + self.mlp(self.pre_mlp_layernorm(hidden)), weights


class DonutPatchMerge(nn.Module):
    norm_multiplier = 4

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(self.norm_multiplier * width)
        self.reduction = nn.Linear(4 * width, 2 * width, bias=False)

    def forward(self, hidden, height, width):
        grid = F.pad(hidden.unflatten(1, (height, width)), (0, 0, 0, width % 2, 0, height % 2))
        merged = torch.cat((grid[:, ::2, ::2], grid[:, 1::2, ::2], grid[:, ::2, 1::2], grid[:, 1::2, 1::2]), dim=-1)
        return self.reduce(merged.flatten(1, 2)), *merged.shape[1:3]

    def reduce(self, merged):
        return self.reduction(self.norm(merged))


class DonutVisionStage(GradientCheckpointingLayer):
    layer_class = DonutVisionLayer
    merge_class = DonutPatchMerge

    def __init__(self, config, width, heads, drop_rates, *, downsample, **layer_kwargs):
        super().__init__()
        self.layers = nn.ModuleList(
            self.layer_class(config, width, heads, shift=index % 2, drop_path=rate, **layer_kwargs)
            for index, rate in enumerate(drop_rates)
        )
        self.downsample = self.merge_class(width) if downsample else None

    def encode(self, hidden, height, width, *, always_partition=False):
        for layer in self.layers:
            hidden, weights = layer(hidden, height=height, width=width, always_partition=always_partition)
        return hidden, weights

    def forward(self, hidden, height, width):
        hidden, weights = self.encode(hidden, height, width)
        if self.downsample is not None:
            hidden, height, width = self.downsample(hidden, height, width)
        return hidden, height, width, weights


class DonutVisionEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("pixel_values", ("bool_masked_pos",))

    config_class = DonutVisionConfig
    stage_class = DonutVisionStage
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = EAGER
    supports_gradient_checkpointing = True
    _can_record_outputs = {
        "hidden_states": OutputRecorder(DonutVisionStage, index=0),
        "attentions": OutputRecorder(DonutVisionStage, index=3),
    }

    def __init__(self, config):
        super().__init__(config)
        self.patch_embedding = DonutPatchEmbedding(config)
        rates = torch.linspace(0, config.drop_path_rate, sum(config.depths), device="cpu").tolist()
        stages, offset = [], 0
        for index, (depth, heads) in enumerate(zip(config.depths, config.heads, strict=True)):
            stages.append(self.stage_class(config, config.embed_dim << index, heads, rates[offset:offset + depth],
                                          downsample=index + 1 < len(config.depths),
                                          **self._stage_kwargs(config, index)))
            offset += depth
        self.stages = nn.ModuleList(stages)
        self.post_init()

    def _stage_kwargs(self, config, index):
        return {"divide_scaling": True, "model_dtype_softmax": True}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DonutWindowAttn):
            init.zeros_(module.relative_position_bias)
            init.copy_(module.relative_position_index, module.position_index(module.relative_position_index.device))

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, pixel_values, *, bool_masked_pos=None, **kwargs):
        if pixel_values is None or pixel_values.ndim != 4 or not pixel_values.numel():
            raise ValueError("Donut requires a nonempty pixel tensor with shape [batch, channels, height, width]")
        hidden, height, width = self.patch_embedding(pixel_values)
        if bool_masked_pos is not None:
            if not hasattr(self.patch_embedding, "mask_token"):
                raise ValueError("Patch masking requires a mask token")
            hidden = torch.where(bool_masked_pos.unsqueeze(-1), self.patch_embedding.mask_token, hidden)
        for stage in self.stages:
            hidden, height, width, _ = stage(hidden, height, width)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden.mean(dim=1))


class DonutForConditionalGeneration(VisionEncoderDecoderBase):
    forward_traits = ForwardTraits(logits_to_keep=True, inputs_embeds=True)
    preserve_decoder_prefix = True
    text_traits = PAGED_TEXT
    config_class = DonutConfig
    no_split_modules = ["DonutVisionLayer", "Speech2TextLayer"]
    _tied_weights_keys = {"lm_head.weight": "decoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.encoder = DonutVisionEncoder(config.encoder)
        self.decoder = MBartDecoder(MBartStackConfig.from_mbart(config.decoder, decoder=True))
        src, dst = config.encoder.hidden_size, config.decoder.hidden_size
        self.encoder_projection = nn.Linear(src, dst) if src != dst else None
        self.lm_head = nn.Linear(dst, config.decoder.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.decoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.decoder.token_embedding = embeddings

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, pixel_values=None, decoder_input_ids=None, decoder_attention_mask=None, encoder_outputs=None,
                cache=None, decoder_inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        if decoder_input_ids is None and decoder_inputs_embeds is None and labels is not None:
            decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        if encoder_outputs is None:
            encoder_outputs = self.encoder(pixel_values, **kwargs)
        encoder_outputs, memory = self._prepare_decoder_memory(encoder_outputs, cache)
        decoded = self.decoder(
            decoder_input_ids, attention_mask=decoder_attention_mask, memory=memory, cache=cache,
            inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(self.lm_head, decoded.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )
