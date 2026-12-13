# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch

from gptqmodel.models.ports.native.kimi_linear.modeling_kimi_linear import (
    KimiLinearAttention,
    KimiLinearConfig,
    KimiLinearForCausalLM,
)


def test_hybrid_kimi_linear_reaches_native_full_attention():
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "kimi_linear.json"
    config = KimiLinearConfig.from_dict(json.loads(fixture.read_text())["config"])
    model = KimiLinearForCausalLM(config).eval()
    assert any(isinstance(layer.self_attn, KimiLinearAttention) for layer in model.model.layers)
    with torch.inference_mode():
        logits = model(torch.tensor([[2, 3, 4, 5]]), use_cache=False).logits
    assert logits.shape == (1, 4, config.vocab)
    assert torch.isfinite(logits).all()
