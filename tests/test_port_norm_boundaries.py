# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from gptqmodel.models.ports.native.whisper.feature_extraction_whisper import WhisperFeatureExtractor
from gptqmodel.models.ports.step5.modeling_step5 import Step5LayerNorm


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_step5_layernorm_rounds_after_affine(dtype):
    layer = Step5LayerNorm(16)
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(0.2, 1.8, 16))
        layer.bias.copy_(torch.linspace(0.1, -0.4, 16))
    x = torch.linspace(-256, 512, 48).reshape(3, 16).to(dtype)
    values = x.float()
    centered = values - values.mean(dim=-1, keepdim=True)
    normed = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + layer.eps)
    expected = (normed * layer.weight + layer.bias).to(dtype)
    early = (normed * layer.weight).to(dtype) + layer.bias.to(dtype)
    assert not torch.equal(early, expected)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)


def test_whisper_uses_only_valid_samples_for_statistics():
    samples = np.array([1., 3., 1000.], dtype=np.float32)
    normalize = WhisperFeatureExtractor.zero_mean_unit_var_norm
    masked, = normalize([samples], [[1, 1, 0]], padding_value=-3.)
    np.testing.assert_allclose(masked, [-1., 1., -3.], atol=1e-6)
    unmasked, = normalize([samples], None)
    np.testing.assert_array_equal(unmasked, (samples - samples.mean()) / np.sqrt(samples.var() + 1e-7))
