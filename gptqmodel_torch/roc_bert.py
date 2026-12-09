# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Request-owned generation inputs for RoCBert."""

from .bart import _SourceAdapter
from .encoder_decoder import EncoderDecoderAdapter


class CharacterAdapter(_SourceAdapter):
    """Keep each request's character features alongside its optional cross-attention source."""

    def new_context(self, processor_inputs):
        values = dict(processor_inputs)
        decoder_mask = values.pop("attention_mask", None)
        unknown = values.keys() - {
            "input_shape_ids", "input_pronunciation_ids", "token_type_ids",
            "encoder_hidden_states", "encoder_attention_mask",
        }
        if unknown:
            raise ValueError(f"Unknown RoCBert request fields {sorted(unknown)}")
        # The source adapter owns the device copy, readiness event, mask and cross KV for this request.
        return EncoderDecoderAdapter.new_context(
            self, {"encoder_outputs": values, "decoder_attention_mask": decoder_mask}
        )

    def decode(self, *, encoder_outputs, decoder_input_ids, decoder_attention_mask, cache, **kwargs):
        values = dict(encoder_outputs)
        position = cache.get_seq_length()
        for name in ("input_shape_ids", "input_pronunciation_ids", "token_type_ids"):
            ids = values.get(name)
            if ids is not None:
                if ids.ndim != 2 or ids.size(0) != 1 or (position == 0 and ids.shape != decoder_input_ids.shape):
                    raise ValueError(f"{name} must cover one complete decoder prompt")
                if position:
                    values[name] = ids[:, -1:]
        return self.decoder(input_ids=decoder_input_ids, attention_mask=decoder_attention_mask, cache=cache, **values)
