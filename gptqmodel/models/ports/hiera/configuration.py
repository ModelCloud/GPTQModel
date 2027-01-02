# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

from ..backbone import backbone_indices
from ..configuration import ModelingConfig


TINY_DEPTHS = (1, 2, 7, 2)


@dataclass(frozen=True, slots=True, kw_only=True)
class PatchLayout:
    raster: bool = False
    masked: bool = False


PATCH_LAYOUTS = {
    (): PatchLayout(),
    ("HieraModel",): PatchLayout(),
    ("HieraForImageClassification",): PatchLayout(),
    ("HieraBackbone",): PatchLayout(raster=True),
    ("HieraForPreTraining",): PatchLayout(masked=True),
}


class HieraConfig(ModelingConfig):
    model_type = "hiera"
    stage_names: list | tuple = ("stem", "stage1", "stage2", "stage3", "stage4")
    out_features: list | tuple | None = None
    out_indices: list | tuple | None = None
    depths: list | tuple = TINY_DEPTHS
    embed_dim: int = 96
    embed_dim_multiplier: float = 2.0
    num_heads: list | tuple = (1, 2, 4, 8)
    num_channels: int = 3
    num_query_pool: int = 3
    decoder_depth: int = 8
    decoder_hidden_size: int = 512
    decoder_num_heads: int = 16
    mask_ratio: float = 0.6
    norm_pix_loss: bool = True
    query_stride: list | tuple = (2, 2)
    masked_unit_size: list | tuple = (8, 8)
    masked_unit_attention: list | tuple = (True, True, False, False)
    image_size: list | tuple = (224, 224)
    patch_size: list | tuple = (7, 7)
    patch_stride: list | tuple = (4, 4)
    patch_padding: list | tuple = (3, 3)
    layer_norm_eps: float = 1e-6
    mlp_ratio: float = 4.0
    hidden_act: str = "gelu"
    initializer_range: float = 0.02
    use_separate_position_embedding: bool = False

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        layout = PATCH_LAYOUTS.get(tuple(self.architectures or ()))
        if layout is None:
            raise ValueError("Hiera unsupported checkpoint architecture")
        self.bind_layout(layout)

    def to_dict(self):
        data = super().to_dict()
        data.pop("masked", None)
        data.pop("raster_order", None)
        return data

    def bind_layout(self, layout):
        self.raster_order = layout.raster
        self.masked = layout.masked
        if layout.raster:
            if tuple(self.stage_names) != ("stem", "stage1", "stage2", "stage3", "stage4"):
                raise ValueError("Invalid Hiera stage names")
            self.out_indices = backbone_indices(self.stage_names, self.out_features, self.out_indices)
            self.out_features = tuple(self.stage_names[i] for i in self.out_indices)
        if tuple(self.depths) != TINY_DEPTHS or self.embed_dim_multiplier != 2:
            raise ValueError("Hiera Tiny requires depths 1, 2, 7, 2 and doubling stage widths")
        if (
            len(self.heads) != 4
            or min(self.heads) < 1
            or self.embed_dim < 1
            or any((self.embed_dim << i) % heads for i, heads in enumerate(self.heads))
        ):
            raise ValueError("Hiera stage widths must be divisible by the attention head counts")
        if (
            self.num_query_pool != (2 if self.masked else 3)
            or tuple(self.query_stride) != (2, 2)
            or tuple(self.masked_unit_size) != (8, 8)
            or len(self.masked_unit_attention) != 4
        ):
            raise ValueError("Hiera Tiny requires the configured 2x2 pooling steps per 8x8 mask unit")
        if self.use_separate_position_embedding or self.hidden_act != "gelu":
            raise ValueError("Hiera Tiny requires joint position embeddings and GELU")
        sizes = (self.image_size, self.patch_size, self.patch_stride, self.patch_padding)
        if any(len(pair) != 2 for pair in sizes) or min(self.patch_stride) < 1 or min(self.patch_size) < 1:
            raise ValueError("Invalid Hiera patch geometry")
        if any(n < 1 or n % 8 for n in self.grid_size):
            raise ValueError("Hiera patch grid must contain complete mask units")
        if self.masked:
            if tuple(self.patch_stride) != (4, 4) or tuple(self.image_size) != tuple(4 * n for n in self.grid_size):
                raise ValueError("Hiera reconstruction requires a stride-four patch grid")
            if not 0 < self.visible_units < self.grid_size[0] * self.grid_size[1] // 64:
                raise ValueError("Hiera reconstruction needs both visible and hidden units")
            if (
                min(self.decoder_hidden_size, self.decoder_depth, self.decoder_num_heads) < 1
                or self.decoder_hidden_size % self.decoder_num_heads
            ):
                raise ValueError("Invalid Hiera decoder dimensions")
        self.hidden_size = self.embed_dim << 3

    @property
    def grid_size(self):
        return tuple(
            (n + 2 * pad - kernel) // step + 1
            for n, pad, kernel, step in zip(self.image_size, self.patch_padding, self.patch_size, self.patch_stride)
        )

    @property
    def visible_units(self):
        total = self.grid_size[0] * self.grid_size[1] // 64
        return int(total * (1 - self.mask_ratio)) if self.masked else total
