# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Adept Fuyu patch projection over the standalone Persimmon decoder."""

from torch import nn

from .checkpoint import rename_checkpoint_prefixes
from .llava import _ImageTokenDecoder
from .phi import StandalonePersimmon


class StandaloneFuyu(_ImageTokenDecoder):
    vision_options = frozenset({"image_patches"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "fuyu" or config.get("architectures") not in (None, [], ["FuyuForCausalLM"]):
            raise ValueError("Expected a FuyuForCausalLM checkpoint")
        self.config = config.copy()
        self.model = nn.Module()
        text = {
            **config,
            **(config.get("text_config") or {}),
            "model_type": "persimmon",
            "architectures": ["PersimmonForCausalLM"],
            "quantization_config": config["quantization_config"],
        }
        decoder = self._attach_decoder(text, StandalonePersimmon)
        self.image_token_id = config.get("image_token_id", 71011)
        self.tied_weights = decoder.config.get("tie_word_embeddings", False)
        self.model.vision_embed_tokens = nn.Linear(
            config.get("num_channels", 3) * config.get("patch_size", 30) ** 2, decoder.config["hidden_size"]
        )
        self.eval()

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_prefixes(
            index,
            (
                ("language_model.model.", "model.language_model."),
                ("language_model.lm_head.", "lm_head."),
                ("vision_embed_tokens.", "model.vision_embed_tokens."),
            ),
            "Fuyu",
        )

    def get_image_features(self, pixel_values):
        return self.model.vision_embed_tokens(pixel_values.to(self.model.vision_embed_tokens.weight))

    def forward(
        self,
        input_ids=None,
        *,
        pixel_values=None,
        image_patches=None,
        inputs_embeds=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        encoded = (mm_encoder_outputs or {}).get("image")
        if sum(v is not None for v in (pixel_values, image_patches, encoded)) > 1:
            raise ValueError("Supply one source of Fuyu image features")
        patches = pixel_values if image_patches is None else image_patches
        features = self.get_image_features(patches) if patches is not None else None
        if encoded is not None:
            features = encoded.last_hidden_state
        if features is None:
            return self._text_forward(input_ids, inputs_embeds=inputs_embeds, **kwargs)
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            slots = input_ids == self.image_token_id
        else:
            slots = (inputs_embeds == self.get_input_embeddings().weight[self.image_token_id]).all(-1)
        return self._text_forward(inputs_embeds=self.merge_features(inputs_embeds, slots, features), **kwargs)
