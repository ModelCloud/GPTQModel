# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from .decoder_geometry import DecoderGeometryOverrides


class DensePrefixMLPConfig(DecoderGeometryOverrides):
    """Resolve old dense-prefix checkpoints to a per-layer MLP schedule."""

    def __post_init__(self, **kwargs):
        if not self.mlp_layer_types:
            self.mlp_layer_types = [
                "dense" if i < self.first_k_dense_replace else "sparse" for i in range(self.num_hidden_layers)
            ]
        super().__post_init__(**kwargs)
