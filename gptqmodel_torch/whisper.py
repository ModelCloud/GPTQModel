# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Whisper conditional decoding from fixed-length processor log-Mel segments."""

from collections.abc import Mapping

import torch
from torch import nn

from .activations import ACT2FN
from .bart import _SourceAdapter, _SourceDecoder, _SourceLayer
from .encoder_decoder import EncoderDecoderAdapter
from .llama import _positive_int, packed_group_size
from .log_mel_encoder import LogMelEncoder
from .outputs import BackboneOutput


class _WhisperEncoder(LogMelEncoder):
    def forward(self, input_features, attention_mask=None, return_dict=True):
        # Whisper includes padded mel frames in acoustic attention.
        output = BackboneOutput(super().forward(input_features))
        return output if return_dict else output.to_tuple()


def _source_states(outputs):
    if isinstance(outputs, (tuple, list)):
        outputs = outputs[0]
    return getattr(outputs, "last_hidden_state", outputs)


class _WhisperAdapter(EncoderDecoderAdapter):
    def decoder_step_kwargs(self, input_ids, attention_mask):
        if attention_mask is None:
            return {}
        positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        return {"decoder_position_ids": positions[:, -input_ids.size(1) :]}

    def new_context(self, processor_inputs):
        if not isinstance(processor_inputs, Mapping):
            raise TypeError("Whisper processor inputs must be a mapping")
        values = dict(processor_inputs)
        if values.get("encoder_outputs") is not None:
            values["encoder_outputs"] = source = _source_states(values["encoder_outputs"])
        else:
            source = values.get("input_features")
        if not torch.is_tensor(source) or source.ndim != 3 or source.size(0) != 1:
            raise ValueError("Submit one log-Mel segment or one encoded source per Whisper request")
        return super().new_context(values)


def whisper_decoder_class(config):
    architectures = config.get("architectures")
    if architectures == ["WhisperForConditionalGeneration"]:
        return StandaloneWhisper
    decoder_only = config.get("is_decoder", False) and not config.get("is_encoder_decoder", True)
    if architectures == ["WhisperForCausalLM"] or (not architectures and decoder_only):
        return StandaloneWhisperCausal
    raise ValueError("Expected a WhisperForCausalLM or WhisperForConditionalGeneration checkpoint")


class _WhisperDecoder(_SourceDecoder):
    family = "whisper"
    head_name = "proj_out"
    tied_embedding_key = "model.decoder.embed_tokens.weight"
    tied_head_key = "proj_out.weight"

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or whisper_decoder_class(config) is not type(self):
            raise ValueError(f"Invalid Whisper checkpoint for {type(self).__name__}")
        cfg = {
            "vocab": 51865,
            "num_mel_bins": 80,
            "d_model": 384,
            "encoder_layers": 4,
            "decoder_layers": 4,
            "encoder_attention_heads": 6,
            "decoder_attention_heads": 6,
            "encoder_ffn_dim": 1536,
            "decoder_ffn_dim": 1536,
            "max_source_positions": 1500,
            "max_target_positions": 448,
            "activation_function": "gelu",
            **config,
        }
        dimensions = (
            "vocab",
            "d_model",
            "decoder_layers",
            "decoder_attention_heads",
            "decoder_ffn_dim",
            "max_target_positions",
        )
        if self.requires_source:
            dimensions += (
                "num_mel_bins",
                "encoder_layers",
                "encoder_attention_heads",
                "encoder_ffn_dim",
                "max_source_positions",
            )
        for name in dimensions:
            _positive_int(cfg[name], name)
        width = cfg["d_model"]
        if width % cfg["decoder_attention_heads"] or self.requires_source and width % cfg["encoder_attention_heads"]:
            raise ValueError("Whisper attention heads must divide d_model")
        cfg.update(
            hidden_size=width,
            num_attention_heads=cfg["decoder_attention_heads"],
            ffn_dim=cfg["decoder_ffn_dim"],
            add_cross_attention=True,
            do_layer_norm_before=True,
        )
        self.config = cfg
        self.embedding_scale = 1.0
        self.tied_weights = cfg.get("tie_word_embeddings", True)
        self.model = nn.Module()
        if self.requires_source:
            self.model.encoder = _WhisperEncoder({**cfg, "layers_hidden": cfg["encoder_layers"]})
        decoder = self.model.decoder = nn.Module()
        decoder.embed_tokens = nn.Embedding(cfg["vocab"], width)
        decoder.embed_positions = nn.Embedding(cfg["max_target_positions"], width)
        group = packed_group_size(cfg)
        decoder.layers = nn.ModuleList(
            _SourceLayer(cfg, i, group, ACT2FN[cfg["activation_function"]], key_bias=False)
            for i in range(cfg["decoder_layers"])
        )
        decoder.layer_norm = nn.LayerNorm(width)
        self.layer_windows = (None,) * len(decoder.layers)
        self.proj_out = nn.Linear(width, cfg["vocab"], bias=False)
        self.tie_weights()
        self.eval()

    @property
    def decoder(self):
        return self.model.decoder

    def position_embeddings(self, hidden, position_ids):
        return hidden + self.decoder.embed_positions(position_ids)

    def project_logits(self, hidden):
        return self.proj_out(self.decoder.layer_norm(hidden))


class StandaloneWhisper(_WhisperDecoder):
    requires_source = True

    def source_adapter(self):
        return _WhisperAdapter(self, self.device)

    def get_encoder(self):
        return self.model.encoder

    def forward(
        self,
        input_features=None,
        decoder_input_ids=None,
        attention_mask=None,
        decoder_attention_mask=None,
        encoder_outputs=None,
        cache=None,
        use_cache=False,
        decoder_position_ids=None,
        decoder_inputs_embeds=None,
        return_dict=True,
    ):
        if encoder_outputs is None and input_features is not None:
            encoder_outputs = self.get_encoder()(input_features, attention_mask=attention_mask)
        source = _source_states(encoder_outputs)
        if source is None:
            cross = getattr(cache, "cross_attention_cache", None)
            if cross is None or not all(cross.is_updated.get(i) for i in range(len(self.layer_windows))):
                raise ValueError(
                    "Whisper requires log-Mel input_features, encoder_outputs, or a populated cross-attention cache"
                )
        output = super().forward(
            input_ids=decoder_input_ids,
            inputs_embeds=decoder_inputs_embeds,
            position_ids=decoder_position_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=source,
            cache=cache,
            use_cache=use_cache,
        )
        return output if return_dict else output.to_tuple()


class _WhisperCausalAdapter(_SourceAdapter):
    source_field = "encoder_outputs"
    source_states = staticmethod(_source_states)
    accepts_source_mask = False


class StandaloneWhisperCausal(_WhisperDecoder):
    """Whisper text decoding, optionally attending to caller-supplied encoder states."""

    def source_adapter(self):
        return _WhisperCausalAdapter(self)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_outputs=None,
        cache=None,
        inputs_embeds=None,
        position_ids=None,
        use_cache=False,
        return_dict=True,
    ):
        output = super().forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            encoder_hidden_states=_source_states(encoder_outputs),
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
        )
        return output if return_dict else output.to_tuple()
