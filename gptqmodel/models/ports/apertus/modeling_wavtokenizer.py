# Copyright 2026 The SwissAI Initiative and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import initialization as init
from transformers.modeling_utils import PreTrainedAudioTokenizerBase
from transformers.utils import ModelOutput, auto_docstring, can_return_tuple

from gptqmodel_torch.wav_tokenizer import wav_code_indices, wav_encoder_layers

from .configuration_wavtokenizer import WavTokenizerConfig, WavTokenizerEncoderConfig


@auto_docstring
@dataclass
class WavTokenizerEncoderOutput(ModelOutput):
    r"""
    audio_codes (`torch.LongTensor` of shape `(batch_size, 1, codes_length)`, *optional*):
        Discrete code indices computed using `model.encode`. These represent the compressed, quantized form of the
        input audio signal (one codebook, `ceil(num_samples / hop_length)` codes).
    audio_codes_mask (`torch.Tensor` of shape `(batch_size, 1, codes_length)`, *optional*):
        Downsampled `padding_mask` indicating valid audio codes in `audio_codes`.
    """

    audio_codes: torch.LongTensor | None = None
    audio_codes_mask: torch.Tensor | None = None


class WavTokenizerEncoder(nn.Module):
    def __init__(self, config: WavTokenizerConfig):
        super().__init__()
        self.layers = wav_encoder_layers(vars(config))

    def forward(self, hidden_states):
        return self.layers(hidden_states)


class WavTokenizerEuclideanCodebook(nn.Module):
    """Codebook with Euclidean distance."""

    def __init__(self, config: WavTokenizerConfig):
        super().__init__()
        embed = torch.zeros(config.codebook_size, config.codebook_dim)

        self.codebook_size = config.codebook_size

        self.inited = nn.Buffer(torch.Tensor([True]))
        self.cluster_size = nn.Buffer(torch.zeros(config.codebook_size))
        self.embed = nn.Buffer(embed)
        self.embed_avg = nn.Buffer(embed.clone())

    def quantize(self, hidden_states):
        return wav_code_indices(hidden_states, self.embed)

    def encode(self, hidden_states):
        shape = hidden_states.shape
        # pre-process
        hidden_states = hidden_states.reshape((-1, shape[-1]))
        # quantize
        embed_ind = self.quantize(hidden_states)
        # post-process
        embed_ind = embed_ind.view(*shape[:-1])
        return embed_ind

    def decode(self, embed_ind):
        quantize = nn.functional.embedding(embed_ind, self.embed)
        return quantize


class WavTokenizerVectorQuantization(nn.Module):
    """
    Vector quantization implementation. Currently supports only euclidean distance.
    """

    def __init__(self, config: WavTokenizerConfig):
        super().__init__()
        self.codebook = WavTokenizerEuclideanCodebook(config)

    def encode(self, hidden_states):
        hidden_states = hidden_states.permute(0, 2, 1)
        token_embedding = self.codebook.encode(hidden_states)
        return token_embedding

    def decode(self, embed_ind):
        quantize = self.codebook.decode(embed_ind)
        quantize = quantize.permute(0, 2, 1)
        return quantize


@auto_docstring
class WavTokenizerPreTrainedModel(PreTrainedAudioTokenizerBase):
    config: WavTokenizerConfig
    base_model_prefix = "encoder_model"
    main_input_name = "input_values"
    input_modalities = ("audio",)

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, nn.Conv1d):
            init.kaiming_normal_(module.weight)
            if module.bias is not None:
                k = math.sqrt(module.groups / (module.in_channels * module.kernel_size[0]))
                init.uniform_(module.bias, a=-k, b=k)
        elif isinstance(module, WavTokenizerEuclideanCodebook):
            init.copy_(module.inited, torch.Tensor([True]))
            init.zeros_(module.cluster_size)
            init.zeros_(module.embed)
            init.zeros_(module.embed_avg)


@auto_docstring(
    custom_intro="""
    Encoder and quantizer of WavTokenizer for converting audio waveforms to discrete codes.
    """
)
class WavTokenizerEncoderModel(WavTokenizerPreTrainedModel):
    config: WavTokenizerEncoderConfig
    _keys_to_ignore_on_load_unexpected = [
        r"^backbone\.",
        r"^head\.",
    ]

    def __init__(self, config: WavTokenizerEncoderConfig):
        super().__init__(config)
        self.hop_length = config.hop_length
        self.encoder = WavTokenizerEncoder(config)
        self.quantizer = WavTokenizerVectorQuantization(config)
        self.post_init()

    @auto_docstring
    @can_return_tuple
    def encode(
        self,
        input_values: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple | WavTokenizerEncoderOutput:
        r"""
        input_values (`torch.Tensor` of shape `(batch_size, 1, sequence_length)`):
            Input audio waveform. Arbitrary non-zero lengths are supported; the encoder pads internally and emits
            `ceil(sequence_length / hop_length)` codes.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)` or `(batch_size, 1, sequence_length)`, *optional*):
            Mask describing padding in `input_values`; used to compute `audio_codes_mask`.
        """
        embeddings = self.encoder(input_values)
        audio_codes = self.quantizer.encode(embeddings)
        audio_codes = audio_codes.unsqueeze(1)  # single codebook: (batch_size, 1, codes_length)

        audio_codes_mask = None
        if padding_mask is not None:
            if padding_mask.dim() == 2:
                padding_mask = padding_mask.unsqueeze(1)
            audio_length = padding_mask.sum(dim=-1, keepdim=True)
            token_length = (audio_length + self.hop_length - 1) // self.hop_length
            idx = torch.arange(audio_codes.shape[-1], device=padding_mask.device).view(1, 1, -1)
            right_padded_codes_mask = idx < token_length
            left_padded_codes_mask = idx >= audio_codes.shape[-1] - token_length
            is_left_padded = padding_mask[..., :1] == 0
            audio_codes_mask = torch.where(is_left_padded, left_padded_codes_mask, right_padded_codes_mask).to(
                padding_mask.dtype
            )

        return WavTokenizerEncoderOutput(audio_codes=audio_codes, audio_codes_mask=audio_codes_mask)

    @auto_docstring
    def forward(
        self,
        input_values: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple | WavTokenizerEncoderOutput:
        r"""
        input_values (`torch.Tensor` of shape `(batch_size, 1, sequence_length)`):
            Input audio waveform.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)` or `(batch_size, 1, sequence_length)`, *optional*):
            Padding mask used to compute `audio_codes_mask`.
        """
        return self.encode(input_values, padding_mask=padding_mask, **kwargs)


__all__ = ["WavTokenizerEncoderModel"]
