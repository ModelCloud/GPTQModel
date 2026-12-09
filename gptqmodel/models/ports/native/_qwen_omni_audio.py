# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Variable-length audio encoders for the Qwen Omni thinkers."""

import torch
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import is_flash_attention_requested, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.log_mel_encoder import log_mel_frames

from .qwen2.modeling_qwen2 import Qwen2PreTrainedModel, eager_attention_forward
from .whisper.modeling_whisper import sinusoids


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, width):
        super().__init__()
        self.length = length
        self.width = width
        self.register_buffer("positional_embedding", sinusoids(length, width), persistent=False)

    def forward(self, length):
        return self.positional_embedding[:length]


class OmniAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.encoder_attention_heads
        self.num_key_value_groups = 1
        self.scaling = (config.d_model // self.num_heads) ** -0.5
        self.is_causal = False
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=hasattr(config, "conv_chunksize"))
        self.v_proj = nn.Linear(config.d_model, config.d_model)
        self.q_proj = nn.Linear(config.d_model, config.d_model)
        self.out_proj = nn.Linear(config.d_model, config.d_model)

    def forward(self, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
        shape = (hidden_states.size(0), self.num_heads, -1)
        q, k, v = [
            proj(hidden_states).view(shape).transpose(0, 1)[None] for proj in (self.q_proj, self.k_proj, self.v_proj)
        ]
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        options = dict(
            scaling=self.scaling,
            is_causal=False,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        if is_flash_attention_requested(self.config):
            result, _ = attention(
                self,
                q,
                k,
                v,
                None,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                **options,
            )
        else:
            lengths = cu_seqlens.diff().tolist()
            blocks = zip(*(x.split(lengths, dim=2) for x in (q, k, v)))
            result = torch.cat([attention(self, *block, None, **options)[0] for block in blocks], dim=1)
        return self.out_proj(result.reshape_as(hidden_states))


class OmniAudioLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.self_attn = OmniAudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.activation_fn = ACT2FN[config.activation_function]
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)
        self.final_layer_norm = nn.LayerNorm(config.d_model)

    def forward(self, hidden_states, cu_seqlens, **kwargs):
        x = hidden_states + self.self_attn(self.self_attn_layer_norm(hidden_states), cu_seqlens, **kwargs)
        return (x + self.fc2(self.activation_fn(self.fc1(self.final_layer_norm(x)))),)


class OmniAudioEncoder(Qwen2PreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    main_input_name = "input_features"
    _can_record_outputs = {"hidden_states": OmniAudioLayer, "attentions": OmniAudioAttention}

    def __init__(self, config):
        super().__init__(config)
        width = config.d_model
        self.n_window = config.n_window
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = width**0.5 if config.scale_embedding else 1.0
        self.dropout = config.dropout
        self.spatial_conv = hasattr(config, "conv_chunksize")
        if not self.spatial_conv:
            self.conv1 = nn.Conv1d(config.num_mel_bins, width, 3, padding=1)
            self.conv2 = nn.Conv1d(width, width, 3, stride=2, padding=1)
        self.positional_embedding = SinusoidsPositionEmbedding(config.max_source_positions, width)
        if not self.spatial_conv:
            self.audio_bos_eos_token = nn.Embedding(2, config.output_dim)
        self.layers = nn.ModuleList(OmniAudioLayer(config) for _ in range(config.encoder_layers))
        self.ln_post = nn.LayerNorm(width)
        if self.spatial_conv:
            mid = config.downsample_hidden_size
            self.conv2d1 = nn.Conv2d(1, mid, 3, stride=2, padding=1)
            self.conv2d2 = nn.Conv2d(mid, mid, 3, stride=2, padding=1)
            self.conv2d3 = nn.Conv2d(mid, mid, 3, stride=2, padding=1)
            self.conv_out = nn.Linear(mid * ((config.num_mel_bins + 7) // 8), width, bias=False)
            self.proj1 = nn.Linear(width, width)
            self.act = ACT2FN[config.activation_function]
            self.proj2 = nn.Linear(width, config.output_dim)
        else:
            self.avg_pooler = nn.AvgPool1d(2, 2)
            self.proj = nn.Linear(width, config.output_dim)
        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, SinusoidsPositionEmbedding):
            table = module.positional_embedding
            table.copy_(sinusoids(*table.shape).to(table))

    def _get_feat_extract_output_lengths(self, input_lengths):
        lengths = (input_lengths + 1) // 2
        return lengths, lengths // 2

    def _encode_chunks(self, inputs, lengths):
        if self.spatial_conv:
            x = inputs[:, None]
            for conv in (self.conv2d1, self.conv2d2, self.conv2d3):
                x = nn.functional.gelu(conv(x))
            return self.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        return log_mel_frames(inputs, self.conv1, self.conv2, frame_lengths=lengths)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_features=None, feature_lens=None, aftercnn_lens=None, **kwargs):
        recordings = input_features.transpose(0, 1).split(feature_lens.tolist())
        chunks = [chunk for segment in recordings for chunk in segment.split(2 * self.n_window)]
        padded = nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2)
        chunk_lengths = [chunk.size(0) for chunk in chunks]
        hidden = self._encode_chunks(padded, chunk_lengths)
        stride = 8 if self.spatial_conv else 2
        lengths = [(length + stride - 1) // stride for length in chunk_lengths]
        hidden = hidden + self.positional_embedding(hidden.size(1)).to(hidden)
        hidden = torch.cat([chunk[:n] for chunk, n in zip(hidden, lengths)])
        if self.spatial_conv:
            grouped = []
            for segment in recordings:
                size = sum((part.size(0) + 7) // 8 for part in segment.split(2 * self.n_window))
                window = (self.config.n_window_infer // self.n_window) * ((2 * self.n_window + 7) // 8)
                grouped.extend([window] * (size // window))
                if size % window:
                    grouped.append(size % window)
        else:
            grouped = lengths
        offsets = torch.tensor([0, *grouped], device=hidden.device).cumsum(0, dtype=torch.int32)
        for layer in self.layers:
            hidden = layer(hidden, offsets, max_seqlen=max(grouped), **kwargs)[0]
        if self.spatial_conv:
            hidden = self.proj2(self.act(self.proj1(self.ln_post(hidden))))
        else:
            per_recording = aftercnn_lens if aftercnn_lens is not None else (feature_lens + 1) // 2
            hidden = torch.cat([self.avg_pooler(segment.T).T for segment in hidden.split(per_recording.tolist())])
            hidden = self.proj(self.ln_post(hidden))
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden)
