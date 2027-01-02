# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kyutai speech generation with native causal text and acoustic caches."""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.llama_layers import Float32GainRMSNorm
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..moshi import MoshiMLP
from ..native.mistral.modeling_mistral import (
    MistralAttn,
    MistralDecoderLayer,
    MistralForCausalLM,
    MistralModel,
    MistralModelBase,
    MistralRotaryEmbedding,
)
from ..runtime import DynamicCache, initialization
from .checkpoint import register_mapping
from .codec import CodecLayerScale, MimiCodec
from .configuration import KyutaiSpeechToTextConfig


register_mapping()


class KyutaiSpeechToTextLayer(MistralDecoderLayer):
    mlp_class = MoshiMLP
    norm_class = Float32GainRMSNorm


class KyutaiSpeechToTextModel(MistralModel):
    config_class = KyutaiSpeechToTextConfig
    layer_class = KyutaiSpeechToTextLayer
    norm_class = Float32GainRMSNorm
    no_split_modules = ["KyutaiSpeechToTextLayer"]
    _can_record_outputs = {"hidden_states": KyutaiSpeechToTextLayer, "attentions": MistralAttn}

    def __init__(self, config):
        MistralModelBase.__init__(self, config)
        self.padding_idx = config.audio_pad_token_id
        self.vocab = config.vocab
        length = config.vocab + config.num_codebooks * config.codebook_vocab_size + 1
        self.token_embedding = nn.Embedding(length, config.hidden_size, config.audio_pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, idx) for idx in range(config.layers_hidden))
        self.norm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = MistralRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, input_ids=None, *, inputs_embeds=None, **kwargs):
        if input_ids is not None:
            if input_ids.ndim != 3 or input_ids.shape[-1] != self.config.num_codebooks + 1:
                raise ValueError("Each Kyutai decoder frame needs one text ID and every audio codebook ID")
            if inputs_embeds is not None:
                raise ValueError("Supply exactly one of input_ids and inputs_embeds")
            groups = torch.arange(self.config.num_codebooks, device=input_ids.device, dtype=input_ids.dtype)
            offsets = self.config.vocab + groups * self.config.codebook_vocab_size
            audio = input_ids[..., 1:]
            audio = torch.where(audio == self.padding_idx, audio, audio + offsets)
            token_ids = torch.cat((input_ids[..., :1], audio), dim=-1)
            inputs_embeds = self.token_embedding(token_ids).sum(dim=2)
        return super().forward(inputs_embeds=inputs_embeds, **kwargs)


class KyutaiSpeechToTextForConditionalGeneration(MistralForCausalLM):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = KyutaiSpeechToTextConfig
    _tied_weights_keys = {}
    no_split_modules = ["KyutaiSpeechToTextLayer"]
    strict_fp32_patterns = ["audio_codec"]
    _can_record_outputs = KyutaiSpeechToTextModel._can_record_outputs

    def __init__(self, config):
        MistralModelBase.__init__(self, config)
        self.model = KyutaiSpeechToTextModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.audio_codec = MimiCodec(config.codec_config)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, CodecLayerScale):
            initialization.constant_(module.scale, module.initial_value)

    def _audio_tape(self, input_values, *, audio_window_size=None):
        if input_values.ndim != 3 or input_values.shape[1] != 1 or not input_values.numel():
            raise ValueError("Kyutai STT expects nonempty mono waveform tensors of shape (batch, 1, samples)")
        frames = input_values.shape[-1] // self.config.frame_size
        if frames < 1:
            raise ValueError("Kyutai STT requires at least one complete audio frame")
        full_frames = input_values[..., :frames * self.config.frame_size]
        if audio_window_size is None:
            return self.audio_codec.encode(full_frames, self.config.num_codebooks)
        if audio_window_size <= 0:
            raise ValueError("Kyutai audio window size must be positive")
        state = self.audio_codec.new_encoder_state()
        return torch.cat([
            self.audio_codec.encode(block, self.config.num_codebooks, state)
            for block in full_frames.split(self.config.frame_size * audio_window_size, dim=-1)
        ], dim=-1)

    def _frame_inputs(self, ids, audio_codes, start):
        end = start + ids.shape[-1]
        frames = audio_codes[..., max(0, start - 1):end - 1].transpose(1, 2).to(ids.device)
        if start == 0:
            bos = ids.new_full((ids.shape[0], 1, self.config.num_codebooks), self.config.audio_bos_token_id)
            frames = torch.cat((bos, frames), dim=1)
        if frames.shape[:2] != ids.shape:
            raise ValueError("Kyutai audio codes do not cover the requested text positions")
        return torch.cat((ids.unsqueeze(-1), frames), dim=-1)

    def forward(self, input_ids=None, *, input_values=None, padding_mask=None, audio_codes=None,
                attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        if input_values is not None:
            if audio_codes is not None or input_ids is None or input_ids.ndim != 2:
                raise ValueError("Kyutai waveform forward requires a two-dimensional text token tape")
            audio_codes = self._audio_tape(input_values)
        if audio_codes is not None:
            start = cache.get_seq_length() if cache is not None else 0
            input_ids = self._frame_inputs(input_ids, audio_codes, start)
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               cache=cache, inputs_embeds=inputs_embeds, labels=labels,
                               use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs)

    def prepare_inputs_for_generation(self, input_ids, audio_codes=None, **kwargs):
        prepared = super().prepare_inputs_for_generation(input_ids, **kwargs)
        prepared["audio_codes"] = audio_codes
        return prepared

    @torch.no_grad()
    def generate(self, inputs=None, *, input_values=None, padding_mask=None, audio_window_size=None, **kwargs):
        if input_values is None:
            raise ValueError("Kyutai STT generation requires input_values from its processor")
        codes = self._audio_tape(input_values, audio_window_size=audio_window_size)
        if inputs is None and kwargs.get("input_ids") is None:
            inputs = torch.full((input_values.shape[0], 1), self.config.bos_token_id,
                                dtype=torch.long, device=self.get_input_embeddings().weight.device)
        ids = kwargs.get("input_ids") if inputs is None else inputs
        if ids.ndim != 2 or ids.shape[0] != codes.shape[0] or ids.shape[-1] == 0:
            raise ValueError("Kyutai STT requires a nonempty text prefix for each waveform")
        available = codes.shape[-1] - ids.shape[-1] + 1
        if available <= 0:
            raise ValueError("Kyutai STT text prefix already exhausts the audio frames")
        config = kwargs.get("generation_config") or self.generation_config
        requested = kwargs.get("max_new_tokens", config.max_new_tokens)
        if requested is None:
            max_length = kwargs.get("max_length")
            if max_length is not None:
                requested = max_length - ids.shape[-1]
        kwargs["max_new_tokens"] = available if requested is None else min(available, requested)
        return super().generate(inputs, audio_codes=codes, **kwargs)

    def generate_stream(self, blocks):
        """Yield tokens from successive complete frames of a processor-padded waveform."""
        text_cache = DynamicCache(config=self.config)
        codec_state = self.audio_codec.new_encoder_state()
        device = self.get_input_embeddings().weight.device
        token = torch.full((1, 1), self.config.bos_token_id, dtype=torch.long, device=device)
        audio_bos = token.new_full((1, 1, self.config.num_codebooks), self.config.audio_bos_token_id)
        frames = audio_bos
        saw_audio = False
        for block in blocks:
            if block.ndim != 3 or block.shape[:2] != (1, 1) or not block.numel():
                raise ValueError("Kyutai streaming requires one nonempty mono recording")
            saw_audio = True
            with torch.no_grad():
                codes = self.audio_codec.encode(block, self.config.num_codebooks, codec_state)
                # The i-th text query consumes audio frame i-1. Keep the last
                # frame pending until the next block, including at the final edge.
                frames = torch.cat((frames, codes.transpose(1, 2).to(device)), dim=1)
                remaining, frames = frames[:, :-1], frames[:, -1:]
            for frame in remaining.unbind(dim=1):
                with torch.no_grad():
                    ids = torch.cat((token.unsqueeze(-1), frame.unsqueeze(1)), dim=-1)
                    result = self(input_ids=ids, cache=text_cache, use_cache=True, logits_to_keep=1)
                    token = result.logits[:, -1:].argmax(dim=-1)
                yield token
        if not saw_audio:
            raise ValueError("Kyutai streaming requires at least one audio block")
