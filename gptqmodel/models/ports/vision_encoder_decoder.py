# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared checkpoint and decoder behavior for vision-encoder-decoder OCR models."""

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.execution_traits import ForwardTraits

from .configuration import ModelingConfig
from .model_entry import TypedModelBase
from .native.bart.modeling_bart import shift_tokens_right
from .runtime import BaseModelOutput, GenerationMixin
from .runtime.cache import cross_attn_is_cached
from .runtime.outputs import unpack_encoder_tuple


class VisionEncoderDecoderConfig(ModelingConfig):
    is_encoder_decoder: bool = True
    tie_word_embeddings: bool | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    pad_token_id: int | None = None
    decoder_start_token_id: int | None = None
    use_cache: bool | None = None

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        for key in ("tie_word_embeddings", "bos_token_id", "eos_token_id", "pad_token_id",
                    "decoder_start_token_id", "use_cache"):
            if getattr(self, key) is None:
                setattr(self, key, getattr(self.decoder, key))

    @classmethod
    def _normalized_checkpoint(cls, payload):
        if not cls._matches_checkpoint(payload):
            return payload
        # A generic wrapper can disable top-level tying even when the decoder ties its head.
        return {**payload, "model_type": cls.model_type,
                "tie_word_embeddings": payload["decoder"].get("tie_word_embeddings")}

    @classmethod
    def _read_config_dict(cls, src, **kwargs):
        payload, remaining = super()._read_config_dict(src, **kwargs)
        return cls._normalized_checkpoint(payload), remaining

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return super().from_dict(cls._normalized_checkpoint(config_dict), **kwargs)


class VisionEncoderDecoderBase(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(inputs_embeds=True)
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA

    def get_encoder(self, modality=None):
        return self.encoder

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None, mean_resizing=True):
        embeddings = super().resize_token_embeddings(new_num_tokens, pad_to_multiple_of, mean_resizing)
        if new_num_tokens is not None or pad_to_multiple_of is not None:
            self.config.decoder.decoder_vocab_size = self.decoder.config.vocab = embeddings.num_embeddings
        return embeddings

    def _prepare_decoder_memory(self, encoder_outputs, cache):
        if isinstance(encoder_outputs, (tuple, list)):
            patches, _, traces = unpack_encoder_tuple(encoder_outputs)
            encoder_outputs = BaseModelOutput(patches, *traces)
        memory = encoder_outputs.last_hidden_state
        if self.encoder_projection is not None and not cross_attn_is_cached(cache, self.config.decoder.layers_hidden):
            memory = self.encoder_projection(memory)
        # Even on a cache hit the decoder needs the source length and a cross-attention input.
        return encoder_outputs, memory
