# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Flat LLaVA-Qwen2 checkpoints with expanded visual prompts and physical KV positions."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from ..llama import StandaloneQwen2
from ..llava import _ClipVision, _ModalPrefill, _ModalRequest
from ..llava_config import llava_vision_config
from ..visual_tokens import LLAVA_IMAGE_TOKEN_INDEX
from .multimodal import LlavaMultimodalMixin
from .vision import MobileCLIPVisionTower, build_vision_projector, clip_config, multiscale_features


class _ClipTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = llava_vision_config({"vision_config": clip_config(config)})
        self.vision_tower = _ClipVision(vision)
        self.layer = config.mm_vision_select_layer
        self.patch_only = config.mm_vision_select_feature == "patch"
        if config.mm_vision_select_feature not in ("patch", "cls_patch"):
            raise ValueError("Expected patch or cls_patch CLIP feature selection")
        self.input_image_size = vision["image_size"]
        self.num_patches_per_side = self.input_image_size // vision["patch_size"]
        self.scales = []
        if getattr(config, "s2", False):
            self.scales = sorted(int(s) for s in getattr(config, "s2_scales", "336,672,1008").split(","))
            if self.scales[0] != self.input_image_size or any(s % self.input_image_size for s in self.scales):
                raise ValueError("S2 scales must be multiples of the configured CLIP image size")
        self.hidden_size = vision["hidden_size"] * max(len(self.scales), 1)

    def encode(self, images):
        feats = self.vision_tower(images.to(next(self.parameters())), [self.layer], False)
        return feats[:, 1:] if self.patch_only else feats

    def forward(self, images):
        return multiscale_features(self, images, self.encode) if self.scales else self.encode(images)


@dataclass
class _ImageRequest(_ModalRequest):
    extra_tokens: int = 0


class _ExpandedPrefill(_ModalPrefill):
    context_class = _ImageRequest

    def valid_prompt_token(self, token, vocab_size):
        return token == LLAVA_IMAGE_TOKEN_INDEX

    def decode_step(self, input_ids, cache, context, values):
        embeds = None
        if values.get("images") is not None:
            _, _, context.attention_mask, _, embeds, _ = self.model.prepare_inputs_labels_for_multimodal(
                input_ids, None, context.attention_mask, None, None, values["images"], values.get("image_sizes")
            )
            context.extra_tokens = embeds.size(1) - input_ids.size(1)
        length = embeds.size(1) if embeds is not None else input_ids.size(1)
        if context.extra_tokens:
            cache = cache.for_expanded_prompt(context.extra_tokens, length)
        return self.model(
            None if embeds is not None else input_ids,
            inputs_embeds=embeds,
            cache=cache,
            use_cache=True,
            attention_mask=context.attention_mask,
            position_ids=self.position_ids(context.attention_mask, length),
        ).logits[:, -1]


class StandaloneLlavaQwen2(LlavaMultimodalMixin, StandaloneQwen2):
    processor_options = frozenset({"images", "image_sizes"})

    def __init__(self, config):
        if config.get("model_type") != "llava_qwen2" or config.get("architectures") not in (
            None,
            [],
            ["LlavaQwen2ForCausalLM"],
        ):
            raise ValueError("Expected a LlavaQwen2ForCausalLM flat checkpoint")
        text = {**config, "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}
        text.pop("vision_config", None)
        super().__init__(text)
        self.config = {**self.config, **config}
        mm = {
            "mm_vision_tower": config.get("vision_tower", "mobileclip_l_1024"),
            "mm_hidden_size": 3072,
            "mm_projector_type": "mlp2x_gelu",
            "mm_patch_merge_type": "flat",
            "mm_vision_select_layer": -2,
            "mm_vision_select_feature": "patch",
            "vision_config": None,
            "tokenizer_padding_side": "right",
            **config,
        }
        self._mm = SimpleNamespace(**mm)
        if self._mm.mm_vision_tower is not None:
            tower = (
                MobileCLIPVisionTower(self._mm)
                if self._mm.mm_vision_tower.startswith("mobileclip")
                else _ClipTower(self._mm)
            )
            if tower.hidden_size != self._mm.mm_hidden_size:
                raise ValueError("mm_hidden_size must match the selected vision tower")
            self.model.vision_tower = tower
            self.model.mm_projector = build_vision_projector(self._mm)
            if "unpad" in self._mm.mm_patch_merge_type:
                self.model.image_newline = nn.Parameter(torch.empty(self.config["hidden_size"]))
        self.eval()

    @property
    def multimodal_config(self):
        return self._mm

    def get_vision_tower(self):
        return getattr(self.model, "vision_tower", None)

    def continuous_dispatch(self, **kwargs):
        engine = super().continuous_dispatch(**kwargs)
        engine.conditional = _ExpandedPrefill(self)
        return engine

    def forward(
        self,
        input_ids=None,
        *,
        images=None,
        image_sizes=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
    ):
        if inputs_embeds is None:
            input_ids, position_ids, attention_mask, cache, inputs_embeds, _ = (
                self.prepare_inputs_labels_for_multimodal(
                    input_ids, position_ids, attention_mask, cache, None, images, image_sizes
                )
            )
        elif images is not None:
            raise ValueError("Image input requires token IDs")
        return super().forward(
            input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
        )
