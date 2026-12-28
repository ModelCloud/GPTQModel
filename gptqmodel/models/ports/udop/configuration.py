# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UDOP document canvas and position tables."""

from ..t5.configuration import T5Config, T5StackConfig


class UdopStackConfig(T5StackConfig):
    model_type = "udop_stack"
    image_size: int = 224
    patch_size: int = 16
    max_2d_position_embeddings: int = 1024
    num_channels: int = 3


class UdopConfig(T5Config):
    model_type = "udop"
    vocab_size: int = 33201
    d_model: int = 1024
    d_ff: int = 4096
    num_layers: int = 24
    num_heads: int = 16
    image_size: int = 224
    patch_size: int = 16
    max_2d_position_embeddings: int = 1024
    num_channels: int = 3
    relative_bias_args: list[dict] | None = None

    def __post_init__(self, **kwargs):
        layout_bias = [{"type": axis} for axis in ("1d", "horizontal", "vertical")]
        if self.relative_bias_args is None:
            self.relative_bias_args = layout_bias
        if self.relative_bias_args != layout_bias:
            raise ValueError("UDOP requires the published sequence, horizontal and vertical relative bias tables")
        if (
            self.patch_size < 1 or self.image_size < self.patch_size or self.image_size % self.patch_size
            or self.max_2d_position_embeddings < 1 or self.channels < 1
        ):
            raise ValueError("Invalid UDOP document image geometry")
        super().__post_init__(**kwargs)

    def _build_encoder_config(self, fields):
        return UdopStackConfig(
            **fields, num_hidden_layers=self.layers_hidden, image_size=self.image_size,
            patch_size=self.patch_size, max_2d_position_embeddings=self.max_2d_position_embeddings,
            num_channels=self.channels,
        )
