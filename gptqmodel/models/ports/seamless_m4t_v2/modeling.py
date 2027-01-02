# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SeamlessM4T v2 speech and text translation."""

from gptqmodel_torch.execution_traits import ForwardTraits

from ..runtime import OutputRecorder, create_bidirectional_mask
from ..seamless_m4t.modeling import (
    SeamlessM4TConformer,
    SeamlessM4TForSpeechToText,
    SeamlessM4TModel,
    SeamlessM4TSpeechEncoder,
    SeamlessM4TSubsampler,
)
from ..seamless_m4t.text import SeamlessM4TForTextToText
from ..wav2vec2_bert.modeling import (
    Wav2Vec2BertAttn,
    Wav2Vec2BertEncoderLayer,
    Wav2Vec2BertRelativePositions,
)
from .configuration import (
    SeamlessM4Tv2Config,
    SeamlessM4Tv2EncoderConfig,
    SeamlessM4Tv2GenerationConfig,
    SeamlessM4Tv2TextConfig,
)


class SeamlessM4Tv2Conformer(SeamlessM4TConformer):
    layer_class = Wav2Vec2BertEncoderLayer
    _make_positions = Wav2Vec2BertRelativePositions

    def _attn_mask(self, state, attention_mask):
        chunk_size = self.config.chunk_size
        left_chunks = self.config.left_chunks
        if chunk_size is None or state.size(1) <= chunk_size:
            return super()._attn_mask(state, attention_mask)

        def chunk_mask(batch_idx, head_idx, query_idx, key_idx):
            distance = query_idx // chunk_size - key_idx // chunk_size
            return distance >= 0 if left_chunks < 0 else (distance >= 0) & (distance <= left_chunks)

        return create_bidirectional_mask(self.config, state, attention_mask, and_mask_function=chunk_mask)


class SeamlessM4Tv2SpeechEncoder(SeamlessM4TSpeechEncoder):
    config_class = SeamlessM4Tv2EncoderConfig
    encoder_class = SeamlessM4Tv2Conformer
    _can_record_outputs = {
        "hidden_states": Wav2Vec2BertEncoderLayer,
        "attentions": OutputRecorder(Wav2Vec2BertAttn, index=1, layer_name="self_attn"),
    }

    @staticmethod
    def _make_subsampler(config):
        return SeamlessM4TSubsampler(config, padding=config.adapter_stride // 2)


class SeamlessM4Tv2Model(SeamlessM4TModel):
    speech_encoder_class = SeamlessM4Tv2SpeechEncoder


class SeamlessM4Tv2GenerationMixin:
    generation_config_class = SeamlessM4Tv2GenerationConfig

    def configure_generation(self, generation_config, src, *, download_kwargs, trust_remote_code=False):
        config_class = self.generation_config_class
        if generation_config is not None:
            self.generation_config = config_class.from_dict(generation_config.to_dict())
        elif src is not None:
            try:
                self.generation_config = config_class.load(src, **download_kwargs)
            except OSError:
                self.generation_config = config_class.load(
                    src, config_file_name="config.json", model_defaults=True, **download_kwargs,
                )


class SeamlessM4Tv2ForTextToText(SeamlessM4Tv2GenerationMixin, SeamlessM4TForTextToText):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    config_class = SeamlessM4Tv2TextConfig


class SeamlessM4Tv2ForSpeechToText(SeamlessM4Tv2GenerationMixin, SeamlessM4TForSpeechToText):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    config_class = SeamlessM4Tv2Config
    model_class = SeamlessM4Tv2Model
    no_split_modules = ["Wav2Vec2BertEncoderLayer", "SeamlessM4TAdapterLayer", "Speech2TextLayer"]
