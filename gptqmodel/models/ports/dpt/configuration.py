# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..vit.configuration import ViTConfig


class DPTConfig(ViTConfig):
    model_type = "dpt"
    image_size: int = 384
    backbone_out_indices: list[int] | tuple[int, ...] = (2, 5, 8, 11)
    neck_hidden_sizes: list[int] | tuple[int, ...] = (96, 192, 384, 768)
    reassemble_factors: list[float] | tuple[float, ...] = (4, 2, 1, 0.5)
    fusion_hidden_size: int = 256
    readout_type: str = "project"
    head_in_index: int = -1
    is_hybrid: bool = False
    use_batch_norm_in_fusion_residual: bool = False
    backbone_config: dict | None = None
    use_auxiliary_head: bool = True
    semantic_classifier_dropout: float = 0.1
    head_hidden_size = 32
    max_depth = 1.0

    @property
    def reassemble_hidden_size(self):
        return self.hidden_size

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.architectures and self.architectures not in (["DPTModel"], ["DPTForDepthEstimation"], ["DPTForSemanticSegmentation"]):
            raise ValueError("DPT requires a ViT encoder, depth estimation or semantic segmentation checkpoint")
        if self.is_hybrid or self.backbone_config or self.readout_type != "project":
            raise ValueError("DPT requires the native ViT backbone with projected readouts")
        indices = tuple(self.backbone_out_indices)
        if (len(indices) != 4 or tuple(sorted(set(indices))) != indices or not 0 <= indices[0] <= indices[-1] < self.layers_hidden
                or len(self.neck_hidden_sizes) != 4 or tuple(self.reassemble_factors) != (4, 2, 1, 0.5)
                or self.head_in_index not in (-1, 3) or self.patch_size != 16):
            raise ValueError("DPT requires four increasing ViT stages and the final stride-16 depth pyramid")
