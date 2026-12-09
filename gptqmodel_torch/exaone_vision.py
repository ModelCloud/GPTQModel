# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXAONE 4.5 checkpoint composition for windowed image and video patches."""

from torch import nn

from .exaone import StandaloneExaone4
from .llava import _ModalPrefill
from .qwen2_vl import StandaloneQwen2VL, _Vision
from .qwen_config import _WINDOWED_VISION_DEFAULTS


class StandaloneExaone45(StandaloneQwen2VL):
    family = "exaone4_5"
    architecture = "Exaone4_5_ForConditionalGeneration"
    auxiliary_tensor_prefixes = ("mtp.",)
    prefill_class = _ModalPrefill

    def __init__(self, config):
        nn.Module.__init__(self)
        if config.get("model_type") != self.family or config.get("architectures") not in (None, [], [self.architecture]):
            raise ValueError(f"Expected an {self.architecture} checkpoint")
        text = dict(config.get("text_config") or {})
        vision = {**_WINDOWED_VISION_DEFAULTS, **(config.get("vision_config") or {})}
        if text.get("model_type") not in (None, "exaone4", "exaone4_5_text") or vision.get("model_type") not in (
            None, "exaone4_5_vision",
        ):
            raise ValueError("Unexpected EXAONE 4.5 text or vision architecture")
        if vision["out_hidden_size"] != text.get("hidden_size", 4096):
            raise ValueError("EXAONE 4.5 merged patch width must match the decoder width")
        self.config = config.copy()
        self.tied_weights = bool(config.get("tie_word_embeddings", False))
        self.image_token_id = config.get("image_token_id", 67)
        self.video_token_id = config.get("video_token_id", 68)
        self.model = nn.Module()
        self.model.visual = _Vision(vision, True, kv_heads=vision.get("num_key_value_heads", 8))
        text.update(
            model_type="exaone4",
            tie_word_embeddings=self.tied_weights,
            quantization_config=config.get("quantization_config"),
        )
        self._attach_decoder(text, StandaloneExaone4)

    def _positions(self, ids, types, mask, image_grid, video_grid, seconds):
        # EXAONE counts tokens in a single sequence, including media placeholders.
        return None, None
