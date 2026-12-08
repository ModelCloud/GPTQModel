# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BitNet online activation and latent-weight quantization."""

import torch


def ternary_weights(weight):
    scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
    return ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)


def bitnet_input(x, online):
    if not online:
        return x
    value = x.float()
    scale = 127 / value.abs().amax(-1, keepdim=True).clamp_min(1e-5)
    rounded = ((value * scale).round().clamp(-128, 127) / scale).to(x.dtype)
    return x + (rounded - x).detach() if torch.is_grad_enabled() and x.requires_grad else rounded


def normalize_online_source(config):
    quant = config["quantization_config"]
    if not isinstance(quant, dict) or (
        quant.get("quant_method") != "bitnet" or quant.get("linear_class") != "autobitlinear"
        or quant.get("quantization_mode") != "online" or quant.get("modules_to_not_convert")
        or quant.get("use_rms_norm")
    ):
        raise ValueError("BitNet conversion requires a dense online AutoBitLinear source")
    del config["quantization_config"]
    config["bitnet_online"] = True
