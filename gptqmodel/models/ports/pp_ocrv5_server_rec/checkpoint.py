# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Resolve released HGNetV2 visual weights and shared SVTR owners."""

from ..pp_ocrv5_mobile_rec.checkpoint import checkpoint_key as shared_checkpoint_key


_BACKBONE_ROOT = "model.backbone."
_STEM_PATHS = {"stem1": "0", "stem2a": "1", "stem2b": "2", "stem3": "3", "stem4": "4"}
_BACKBONE_LEAVES = {
    "convolution": "conv", "normalization": "norm", "lab": "affine",
    "conv1": "pointwise", "conv2": "depthwise",
}


def checkpoint_key(name):
    if not name.startswith(_BACKBONE_ROOT):
        return shared_checkpoint_key(name)
    path = name.removeprefix(_BACKBONE_ROOT)
    if path.startswith("embedder."):
        stage, _, weight = path.removeprefix("embedder.").partition(".")
        stem_index = _STEM_PATHS.get(stage)
        if stem_index is None:
            return name
        path = f"stem.layers.{stem_index}.{weight}"
    else:
        path = path.removeprefix("encoder.")
    owner = ".".join(_BACKBONE_LEAVES.get(part, part) for part in path.split("."))
    return f"feature_extractor.{owner}"
