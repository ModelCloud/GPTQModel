# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE 4.5 checkpoint composition for windowed image and video patches."""

from torch import nn

from .exaone import StandaloneExaone4
from .exaone_config import exaone45_config
from .llava import _ModalPrefill
from .qwen2_vl import StandaloneQwen2VL, _Vision


class StandaloneExaone45(StandaloneQwen2VL):
    family = "exaone4_5"
    architecture = "Exaone4_5_ForConditionalGeneration"
    auxiliary_tensor_prefixes = ("mtp.",)
    prefill_class = _ModalPrefill

    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = exaone45_config(config)
        vision = self.config["vision_config"]
        self.tied_weights = self.config["tie_word_embeddings"]
        self.image_token_id = self.config["image_token_id"]
        self.video_token_id = self.config["video_token_id"]
        self.model = nn.Module()
        self.model.visual = _Vision(vision, True, kv_heads=vision["num_key_value_heads"])
        self._attach_decoder(self.config["text_config"], StandaloneExaone4)

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        # EXAONE counts tokens in a single sequence, including media placeholders.
        return None, None
