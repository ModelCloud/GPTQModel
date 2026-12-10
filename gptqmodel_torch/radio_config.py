# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalize the published C-RADIOv4-H vision architecture metadata."""


def c_radio_config(config):
    if "args" not in config:
        return config
    settings = dict(config)
    args = settings.pop("args") or {}
    settings.pop("model_type", None)
    if not isinstance(args, dict) or args.get("model", "vit_huge_patch16_224") != "vit_huge_patch16_224":
        raise ValueError("Unqualified legacy RADIO architecture in Nemotron Omni")
    if any(settings.get(key) for key in (
        "adaptor_names", "adaptor_configs", "feature_normalizer_config",
        "inter_feature_normalizer_config", "vitdet_window_size",
    )):
        raise ValueError("Legacy RADIO adaptors/normalizers/window attention require explicit qualification")
    teachers = args.get("teachers")
    summary_count = (
        sum(bool(teacher.get("use_summary", True)) for teacher in teachers if isinstance(teacher, dict))
        if teachers else 3
    )
    return dict(
        settings, hidden_size=1280, num_hidden_layers=32, num_attention_heads=16, mlp_ratio=4.0,
        max_img_size=settings.get("max_resolution", 2048), num_cls_tokens=summary_count,
        num_registers=args.get("register_multiple", 10) - 3,
    )
