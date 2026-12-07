# Copyright (C) 2025 Apple Inc. All Rights Reserved.
# For licensing see accompanying LICENSE-Apple file.
# Package-local construction and explicit native CLIP configuration: ModelCloud.ai, 2026.


from torch import nn

from gptqmodel_torch.fastvlm.vision import MCi as MCi
from gptqmodel_torch.fastvlm.vision import MobileCLIPVisionTower as SharedMobileTower
from gptqmodel_torch.fastvlm.vision import clip_config, multiscale_features

from ..native.clip.configuration_clip import CLIPVisionConfig
from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..native.clip.modeling_clip import CLIPVisionModel


class MobileCLIPVisionTower(SharedMobileTower):
    def __init__(self, config):
        super().__init__(config)
        self.image_processor = CLIPImageProcessor(
            size={"shortest_edge": self.input_image_size},
            crop_size={"height": self.input_image_size, "width": self.input_image_size},
            image_mean=[0.0] * 3, image_std=[1.0] * 3,
        )


class CLIPVisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        values = clip_config(config)
        self.vision_tower = CLIPVisionModel(CLIPVisionConfig(**values))
        self.select_layer = config.mm_vision_select_layer
        self.select_feature = config.mm_vision_select_feature
        if self.select_feature not in ("patch", "cls_patch"):
            raise ValueError("CLIP feature selection must be patch or cls_patch")
        self.input_image_size = self.vision_tower.config.image_size
        self.hidden_size = self.vision_tower.config.hidden_size
        self.num_patches_per_side = self.input_image_size // self.vision_tower.config.patch_size
        self.num_patches = self.num_patches_per_side ** 2
        self.image_processor = CLIPImageProcessor(
            size={"shortest_edge": self.input_image_size},
            crop_size={"height": self.input_image_size, "width": self.input_image_size},
        )
        self.requires_grad_(getattr(config, "unfreeze_mm_vision_tower", False))

    def forward(self, images):
        parameter = next(self.parameters())
        features = self.vision_tower(images.to(device=parameter.device, dtype=parameter.dtype),
                                     output_hidden_states=True).hidden_states[self.select_layer]
        return features[:, 1:] if self.select_feature == "patch" else features


class CLIPVisionTowerS2(CLIPVisionTower):
    """S2 chessboard multiscale inference, without runtime s2wrapper imports.

    Adapted from Baifeng Shi's MIT-licensed scaling_on_scales; see NOTICE.
    """

    def __init__(self, config):
        super().__init__(config)
        self.scales = sorted(int(value) for value in getattr(config, "s2_scales", "336,672,1008").split(","))
        if not self.scales or self.scales[0] != self.input_image_size:
            raise ValueError("The smallest S2 scale must match the CLIP image size")
        if any(value % self.scales[0] for value in self.scales):
            raise ValueError("S2 scales must be positive whole multiples of the CLIP image size")
        self.hidden_size *= len(self.scales)
        self.image_processor.size["shortest_edge"] = self.scales[-1]
        self.image_processor.crop_size = {"height": self.scales[-1], "width": self.scales[-1]}

    def forward(self, images):
        return multiscale_features(self, images, super().forward)


def build_vision_tower(config):
    if config.mm_vision_tower.startswith("mobileclip"):
        tower = MobileCLIPVisionTower(config)
    else:
        tower = (CLIPVisionTowerS2 if getattr(config, "s2", False) else CLIPVisionTower)(config)
    if tower.hidden_size != config.mm_hidden_size:
        raise ValueError("mm_hidden_size does not match the actual vision tower output")
    return tower
