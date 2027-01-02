# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SeamlessM4T translation with two text stacks and shared embeddings."""

from gptqmodel_torch.execution_traits import ForwardTraits

from ..m2m100.configuration import M2M100Config
from ..m2m100.modeling import M2M100ForConditionalGeneration
from .modeling import target_language_prompt


class SeamlessM4TTextConfig(M2M100Config):
    model_type = "seamless_m4t"
    vocab_size: int = 256206
    max_position_embeddings: int = 4096
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3
    decoder_start_token_id: int = 3
    encoder_layerdrop: float = 0.05
    decoder_layerdrop: float = 0.05
    layer_norm_eps: float = 1e-5

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        self.encoder.layer_norm_eps = self.decoder.layer_norm_eps = self.layer_norm_eps


class SeamlessM4TForTextToText(M2M100ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    config_class = SeamlessM4TTextConfig

    def generate(self, inputs=None, *, tgt_lang=None, generation_config=None, **kwargs):
        if tgt_lang is not None:
            config = self.generation_config if generation_config is None else generation_config
            source = inputs if inputs is not None else kwargs.get("input_ids")
            if source is None:
                source = kwargs.get("inputs_embeds")
            kwargs["decoder_input_ids"] = target_language_prompt(config, tgt_lang, source, kwargs.get("encoder_outputs"))
        return super().generate(inputs, generation_config=generation_config, **kwargs)
