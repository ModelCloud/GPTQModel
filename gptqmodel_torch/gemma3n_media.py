# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3n audio Conformer, modality embedding and placeholder assembly."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gemma3n_layers import Gemma3nRMSNorm


class Gemma3nAudioCumulativeGroupNorm(nn.Module):
    def __init__(self, channels, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, features):
        values = features.permute(0, 2, 3, 1).contiguous()
        count = torch.ones_like(values).sum((2, 3), keepdim=True).cumsum(1).clamp_min(1)
        mean = values.sum((2, 3), keepdim=True).cumsum(1) / count
        centered = values - mean
        variance = centered.square().sum((2, 3), keepdim=True).cumsum(1) / count
        scaled = centered * (variance + self.eps).rsqrt() * self.weight
        return scaled.permute(0, 3, 1, 2).contiguous()


class Gemma3nAudioSSCPConvBlock(nn.Module):
    def __init__(self, subsampling, index, inputs):
        super().__init__()
        channels = subsampling.channels[index]
        self.conv = nn.Conv2d(
            inputs,
            channels,
            subsampling.kernels[index],
            stride=subsampling.strides[index],
            bias=False,
        )
        self.norm = Gemma3nAudioCumulativeGroupNorm(channels, subsampling.norm_eps)
        self.activation = nn.ReLU()

    def forward(self, features):
        time, frequency = self.conv.kernel_size
        padded = F.pad(features, ((frequency - 1) // 2, frequency // 2, 0, time - 1))
        return self.activation(self.norm(self.conv(padded)))


class Gemma3nAudioSubSampleConvProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        subsampling = config.subsampling_conv
        self.conv_0 = Gemma3nAudioSSCPConvBlock(subsampling, 0, 1)
        self.conv_1 = Gemma3nAudioSSCPConvBlock(subsampling, 1, subsampling.channels[0])
        bins = config.input_feat_size
        for _, stride in subsampling.strides:
            bins = math.ceil(bins / stride)
        self.input_proj_linear = nn.Linear(bins * subsampling.channels[1], config.hidden_size, bias=False)

    def forward(self, mel):
        features = self.conv_1(self.conv_0(mel.unsqueeze(1)))
        return self.input_proj_linear(features.permute(0, 2, 3, 1).contiguous().flatten(2))


class _ClippedAudioModule(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Keep the audio config so the loader can rebuild this module's
        # non-persistent ``gradient_clipping`` buffer from a CPU template when
        # the shell was built on meta and the checkpoint does not own it.
        self.config = config
        self.clip_value = config.gradient_clipping
        self.register_buffer("gradient_clipping", torch.tensor(self.clip_value), persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {"gradient_clipping": torch.tensor(self.clip_value)}

    def clip(self, x):
        return x.clamp(-self.gradient_clipping, self.gradient_clipping)


class Gemma3nAudioConformerFeedForward(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        size = config.hidden_size
        self.pre_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.ffw_layer_1 = nn.Linear(size, 4 * size, bias=False)
        self.ffw_layer_2 = nn.Linear(4 * size, size, bias=False)
        self.post_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.residual_weight = config.conf_residual_weight

    def forward(self, x):
        branch = self.pre_layer_norm(self.clip(x))
        branch = self.ffw_layer_2(F.silu(self.ffw_layer_1(branch)))
        return x + self.post_layer_norm(self.clip(branch)) * self.residual_weight


class Gemma3nAudioRelativePositionEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        # See ``_ClippedAudioModule``: the loader needs the config to rebuild
        # the init-only ``inv_timescales`` buffer on a materialized shell.
        self.config = config
        self.size = config.hidden_size
        self.pos_proj = nn.Linear(self.size, self.size, bias=False)
        self.register_buffer("inv_timescales", self.timescales(), persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {"inv_timescales": self.timescales(device="cpu")}

    def timescales(self, device=None):
        half = self.size // 2
        exponents = torch.arange(half, device=device) * (-math.log(10000.0) / max(1, half - 1))
        return exponents.exp().view(1, 1, half)

    def forward(self, positions):
        angles = positions.view(1, -1, 1) * self.inv_timescales
        return self.pos_proj(torch.cat((angles.sin(), angles.cos()), dim=-1))


class Gemma3nAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        # See ``_ClippedAudioModule``: the loader needs the config to rebuild
        # the init-only ``q_scale``/``softcap``/mask buffers on a shell.
        self.config = config
        attention = config.conformer_attention
        self.heads = attention.heads
        self.head_dim = config.hidden_size // self.heads
        self.chunk = attention.chunk_size
        self.left = attention.context_left - 1
        self.right = attention.context_right
        self.cap = attention.logit_cap
        self.per_dim_scale = nn.Parameter(torch.zeros(self.head_dim))
        self.relative_position_embedding = Gemma3nAudioRelativePositionEmbedding(config)
        for name in ("q", "k", "v"):
            setattr(self, name, nn.Linear(config.hidden_size, config.hidden_size, bias=False))
        self.register_buffer("q_scale", torch.tensor(self.query_scale()), persistent=False)
        self.register_buffer("local_causal_valid_mask", self.window_mask(), persistent=False)
        self.register_buffer("softcap", torch.tensor(self.cap), persistent=False)

    def rebuild_non_persistent_buffers(self):
        return {
            "q_scale": torch.tensor(self.query_scale()),
            "local_causal_valid_mask": self.window_mask(device="cpu"),
            "softcap": torch.tensor(self.cap),
        }

    def query_scale(self):
        return self.head_dim**-0.5 / math.log(2)

    def window_mask(self, device=None):
        offset = torch.arange(self.chunk + self.left + self.right, device=device)[None, :]
        relative = offset - torch.arange(self.chunk, device=device)[:, None]
        return (relative >= 0) & (relative <= self.left + self.right)

    def windows(self, tensor):
        batch, _, *channels = tensor.shape
        past = tensor.new_zeros((batch, self.left, *channels))
        future = tensor.new_zeros((batch, self.right + self.chunk - 1, *channels))
        padded = torch.cat((past, tensor, future), dim=1)
        return padded.unfold(1, self.chunk + self.left + self.right, self.chunk).movedim(-1, 2).contiguous()

    def forward(self, x, mask):
        batch, time, _ = x.shape
        q = self.q(x).unflatten(-1, (self.heads, self.head_dim))
        q = q * self.q_scale * F.softplus(self.per_dim_scale)
        q = F.pad(q, (0, 0, 0, 0, 0, -time % self.chunk))
        q = q.unflatten(1, (-1, self.chunk)).permute(0, 3, 1, 2, 4)
        k = self.windows(self.k(x).unflatten(-1, (self.heads, self.head_dim)))
        v = self.windows(self.v(x).unflatten(-1, (self.heads, self.head_dim)))
        content = q @ k.permute(0, 3, 1, 4, 2)
        offsets = torch.arange(self.left, -self.right - 1, -1, device=x.device)
        relative = self.relative_position_embedding(offsets).reshape(-1, self.heads, self.head_dim)
        positional = (q.flatten(2, 3) @ relative.permute(1, 2, 0)).unflatten(2, q.shape[2:4])
        shifted = F.pad(positional, (0, self.chunk)).flatten(-2)[..., : self.chunk * k.shape[2]]
        logits = (content + shifted.reshape_as(content)) / self.softcap
        logits = logits.tanh() * self.softcap
        valid = self.windows(~mask)[:, None, :, None, :] & self.local_causal_valid_mask
        probs = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(-1)
        context = probs.transpose(1, 2) @ v.permute(0, 1, 3, 2, 4)
        return context.transpose(2, 3).reshape(batch, -1, self.heads * self.head_dim)[:, :time]


class Gemma3nAudioConformerAttention(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        size = config.hidden_size
        self.pre_attn_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.attn = Gemma3nAudioAttention(config)
        self.post = nn.Linear(size, size, bias=False)
        self.post_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)

    def forward(self, x, mask):
        context = self.attn(self.pre_attn_norm(self.clip(x)), mask)
        return x + self.post_norm(self.clip(self.post(context)))


class Gemma3nAudioConformerLightConv1d(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        size = config.hidden_size
        self.pre_layer_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.linear_start = nn.Linear(size, size * 2, bias=False)
        self.depthwise_conv1d = nn.Conv1d(size, size, config.conf_conv_kernel_size, groups=size, bias=False)
        self.conv_norm = Gemma3nRMSNorm(size, config.rms_norm_eps)
        self.linear_end = nn.Linear(size, size, bias=False)

    def forward(self, x):
        branch = F.glu(self.linear_start(self.pre_layer_norm(x)), dim=-1).transpose(1, 2)
        branch = self.depthwise_conv1d(F.pad(branch, (self.depthwise_conv1d.kernel_size[0] - 1, 0))).transpose(1, 2)
        return x + self.linear_end(F.silu(self.conv_norm(self.clip(branch))))


class Gemma3nAudioConformerBlock(_ClippedAudioModule):
    def __init__(self, config):
        super().__init__(config)
        self.ffw_layer_start = Gemma3nAudioConformerFeedForward(config)
        self.self_attn = Gemma3nAudioConformerAttention(config)
        self.lconv1d = Gemma3nAudioConformerLightConv1d(config)
        self.ffw_layer_end = Gemma3nAudioConformerFeedForward(config)
        self.norm = Gemma3nRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, mask):
        x = self.self_attn(self.ffw_layer_start(x), mask)
        x = self.lconv1d(x * (~mask).unsqueeze(-1).to(x.dtype))
        return self.norm(self.clip(self.ffw_layer_end(x)))


class Gemma3nMultimodalEmbedder(nn.Module):
    def __init__(self, multimodal_config, text_config):
        super().__init__()
        self.vocab_offset = multimodal_config.vocab_offset
        self.vocab_size = multimodal_config.vocab
        size = multimodal_config.hidden_size
        eps = multimodal_config.rms_norm_eps
        self.embedding = nn.Embedding(self.vocab_size, size)
        self.hard_embedding_norm = Gemma3nRMSNorm(size, eps)
        self.soft_embedding_norm = Gemma3nRMSNorm(size, eps)
        self.embedding_projection = nn.Linear(size, text_config.hidden_size, bias=False)
        self.embedding_post_projection_norm = Gemma3nRMSNorm(text_config.hidden_size, text_config.rms_norm_eps, False)

    def forward(self, input_ids=None, inputs_embeds=None):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one input to the modality embedder")
        if input_ids is not None:
            normalized = self.hard_embedding_norm(self.embedding(input_ids - self.vocab_offset))
        else:
            normalized = self.soft_embedding_norm(inputs_embeds)
        return self.embedding_post_projection_norm(self.embedding_projection(normalized))


class AudioTower:
    def build_audio(self, config):
        self.subsample_conv_projection = Gemma3nAudioSubSampleConvProjection(config)
        self.conformer = nn.ModuleList(
            Gemma3nAudioConformerBlock(config) for _ in range(config.conf_num_hidden_layers)
        )

    def encode_audio(self, audio_mel, audio_mel_mask):
        x = self.subsample_conv_projection(audio_mel)
        stride = math.prod(s[0] for s in self.config.subsampling_conv.strides)
        indices = (torch.arange(x.shape[1], device=x.device) * stride).clamp_max(audio_mel_mask.shape[1] - 1)
        mask = audio_mel_mask.index_select(1, indices)
        for layer in self.conformer:
            x = layer(x, mask)
        step = self.config.conf_reduction_factor
        mask = mask[:, ::step]
        return x[:, ::step].masked_fill(mask.unsqueeze(-1), 0), mask


class MediaInputs:
    def get_image_features(self, pixel_values, **kwargs):
        output = self.vision_tower(pixel_values=pixel_values, do_pooling=False, return_dict=True, **kwargs)
        size = self.config.vision_config.hidden_size
        features = output.last_hidden_state.reshape(
            pixel_values.shape[0], size, self.config.vision_soft_tokens_per_image
        )
        features = features.transpose(1, 2)
        features.mul_(math.sqrt(size))
        output.pooler_output = self.embed_vision(inputs_embeds=features)
        return output

    def get_audio_features(self, input_features, input_features_mask, **kwargs):
        output = self.audio_tower(input_features, input_features_mask, return_dict=True, **kwargs)
        output.pooler_output = self.embed_audio(inputs_embeds=output.last_hidden_state)
        return output

    def get_placeholder_mask(self, input_ids=None, inputs_embeds=None, image_features=None, audio_features=None):
        masks = []
        for token, features in (
            (self.config.image_token_id, image_features),
            (self.config.audio_token_id, audio_features),
        ):
            if input_ids is None:
                token_id = torch.tensor(token, device=inputs_embeds.device)
                mask = (inputs_embeds == self.get_input_embeddings()(token_id)).all(-1)
            else:
                mask = input_ids == token
            if features is not None and mask.sum() * features.shape[-1] != features.numel():
                raise ValueError("The number of placeholder tokens must match the modality features")
            masks.append(mask.unsqueeze(-1))
        return tuple(masks)

    def prepare_modalities(
        self,
        lookup,
        input_ids,
        inputs_embeds,
        per_layer_inputs,
        pixel_values,
        input_features,
        input_features_mask,
        mm_encoder_outputs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if per_layer_inputs is None:
                per_layer_inputs = lookup(input_ids)
            for embedder in (self.embed_vision, self.embed_audio):
                end = embedder.vocab_offset + embedder.vocab_size
                mask = (input_ids >= embedder.vocab_offset) & (input_ids < end)
                features = embedder(input_ids=torch.where(mask, input_ids, end - 1))
                inputs_embeds = torch.where(mask.unsqueeze(-1), features, inputs_embeds)
        encoded = mm_encoder_outputs or {}
        image = encoded.get("image")
        if image is None and pixel_values is not None:
            image = self.get_image_features(pixel_values)
        if image is not None:
            features = image.pooler_output.to(inputs_embeds)
            mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        audio = None
        if input_features is not None and input_features_mask is not None:
            audio = self.get_audio_features(input_features, ~input_features_mask)
        if audio is not None:
            features = audio.pooler_output.to(inputs_embeds)
            pad_id = torch.tensor(
                [[self.embed_audio.vocab_offset + self.embed_audio.vocab_size - 1]], device=inputs_embeds.device
            )
            padding = self.embed_audio(input_ids=pad_id)
            features = torch.where(audio.audio_mel_mask.unsqueeze(-1), padding, features)
            missing = self.config.audio_soft_tokens_per_image - features.shape[1]
            if missing > 0:
                features = torch.cat((features, padding.expand(features.shape[0], missing, -1)), dim=1)
            _, mask = self.get_placeholder_mask(input_ids, inputs_embeds, audio_features=features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features)
        return inputs_embeds, per_layer_inputs, image, audio
