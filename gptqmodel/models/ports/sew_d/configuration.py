# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the disentangled SEW-D acoustic encoder."""

from ..sew.configuration import SEWConfig


class SEWDConfig(SEWConfig):
    model_type = "sew-d"
    feature_layer_norm_eps: float = 1e-5
    layer_norm_eps: float = 1e-7
    hidden_act: str = "gelu_python"
    max_position_embeddings: int = 512
    max_relative_positions: int = -1
    position_buckets: int = 256
    relative_attention: bool = True
    share_att_key: bool = True
    pos_att_type: list[str] | tuple[str, ...] | str | None = ("p2c", "c2p")
    norm_rel_ebd: str = "layer_norm"
    conv_kernel_size: int = 0

    @property
    def feature_projection_norm_eps(self):
        return self.feature_layer_norm_eps

    @property
    def relative_span(self):
        return self.position_buckets if self.position_buckets > 0 else self.max_relative_positions

    @property
    def normalize_relative_embeddings(self):
        return self.norm_rel_ebd == "layer_norm"

    @property
    def content_to_position(self):
        return "c2p" in self.pos_att_type

    @property
    def position_to_content(self):
        return "p2c" in self.pos_att_type

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        position_modes = self.pos_att_type or ()
        if isinstance(position_modes, str):
            position_modes = (mode.strip() for mode in position_modes.lower().split("|"))
        self.pos_att_type = tuple(position_modes)
        if set(self.pos_att_type) - {"c2p", "p2c"}:
            raise ValueError("SEW-D position attention accepts c2p and p2c")
        if self.norm_rel_ebd not in {"none", "layer_norm"}:
            raise ValueError("SEW-D relative embeddings accept none or layer_norm normalization")
        if self.max_relative_positions < 1:
            self.max_relative_positions = self.max_position_embeddings
        if self.relative_attention and (
            self.max_relative_positions < 1
            or (self.position_buckets > 0 and (
                self.position_buckets < 2 or self.max_relative_positions <= self.position_buckets // 2 + 1
            ))
        ):
            raise ValueError("SEW-D relative positions require a valid span and logarithmic bucket range")
        if self.conv_kernel_size > 0:
            raise ValueError("SEW-D CTC supports the published encoder without an auxiliary Transformer convolution")
