# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Lossless layout conversion of the publisher's symmetric INT4 expert weights."""

from dataclasses import dataclass

import torch

from .checkpoint import _FLOAT_TYPES, CheckpointIndexView


_GROUP = 32
# Eight offset-binary copies of signed zero (unsigned code 8), as an int32.
_ZERO_WORD = 0x88888888 - (1 << 32)


def publisher_quantization(config, group_size, checkpoint_format, calibration_data):
    """Validate K2.5 source quantization and expose a clean decoder config."""
    text = config.get("text_config")
    quant = text.get("quantization_config") if isinstance(text, dict) else None
    if quant is None:
        return False
    if (
        not isinstance(quant, dict) or quant.get("quant_method") != "compressed-tensors"
        or quant.get("format") != "pack-quantized" or quant.get("quantization_status") != "compressed"
        or quant.get("kv_cache_scheme") is not None
    ):
        raise ValueError("Kimi K2.5 supports the publisher's compressed-tensors INT4 expert source")
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or len(groups) != 1:
        raise ValueError("Kimi K2.5 expects one publisher quantization group")
    group = next(iter(groups.values()))
    if (
        not isinstance(group, dict) or group.get("targets") != ["Linear"]
        or group.get("input_activations") is not None or group.get("output_activations") is not None
    ):
        raise ValueError("Kimi K2.5 publisher quantization must be weight-only")
    weights = group.get("weights")
    if (
        not isinstance(weights, dict) or weights.get("type") != "int"
        or weights.get("num_bits") != 4 or weights.get("strategy") != "group"
        or weights.get("group_size") != _GROUP or weights.get("symmetric") is not True
        or weights.get("dynamic") is not False or weights.get("actorder") is not None
        or weights.get("block_structure") is not None
    ):
        raise ValueError("Kimi K2.5 publisher quantization requires symmetric group-32 INT4 weights")
    if group_size != _GROUP or checkpoint_format != "gptq_v2" or calibration_data is not None:
        raise ValueError("Repack the Kimi K2.5 publisher checkpoint with group_size=32 and checkpoint_format='gptq_v2'")
    config["text_config"] = {name: value for name, value in text.items() if name != "quantization_config"}
    return True


@dataclass(frozen=True)
class _PublisherInt4:
    name: str
    shape: tuple
    words: object
    scale: object
    shape_ref: object

    @property
    def dtype(self):
        return self.scale.dtype

    def pack_projection(self, group_size, checkpoint_format):
        # Values and group scales are unchanged. GPTQ v2 groups the input
        # words down the first axis and stores the constant zero explicitly.
        out_features, in_features = self.shape
        if self.shape_ref.load().tolist() != [out_features, in_features]:
            raise ValueError(f"Invalid Kimi K2.5 publisher shape payload for {self.name}")
        scales = self.scale.load()
        bound = torch.finfo(scales.dtype).max / 8
        if not ((scales >= 0) & (scales <= bound)).all():
            raise ValueError(f"Invalid Kimi K2.5 publisher scales for {self.name}")
        groups = in_features // group_size
        return {
            "qweight": self.words.load().T.contiguous(),
            "qzeros": torch.full((groups, out_features // 8), _ZERO_WORD, dtype=torch.int32),
            "scales": scales.T.contiguous(),
            "g_idx": torch.arange(in_features, dtype=torch.int32) // group_size,
        }


def publisher_expert_index(index, shapes, projections):
    """Expose validated logical weights for the published expert triples."""
    experts = {name for name in projections if ".mlp.experts." in name}
    if not experts:
        raise ValueError("Kimi K2.5 publisher checkpoint needs routed experts")
    refs = dict(index.refs)
    for name in sorted(experts):
        prefix = name.removesuffix("weight")
        words, scale, shape = (refs.pop(prefix + field, None) for field in ("weight_packed", "weight_scale", "weight_shape"))
        out_features, in_features = shapes[name]
        if (
            name in refs or words is None or scale is None or shape is None
            or in_features % _GROUP or out_features % 8
            or words.shape != (out_features, in_features // 8) or words.dtype != torch.int32
            or scale.shape != (out_features, in_features // _GROUP) or scale.dtype not in _FLOAT_TYPES
            or shape.shape != (2,) or shape.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(f"Invalid Kimi K2.5 publisher INT4 expert tensors for {name}")
        refs[name] = _PublisherInt4(name, (out_features, in_features), words, scale, shape)
    return CheckpointIndexView(refs), experts
