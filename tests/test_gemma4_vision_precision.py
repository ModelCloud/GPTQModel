# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 vision retains precision through patch centering and standardization."""

import pytest
import torch


def _vision_models(dtype, *, standardize):
    from transformers import Gemma4VisionConfig, Gemma4VisionModel

    from gptqmodel_torch.dimensions import model_dimensions
    from gptqmodel_torch.gemma4_composite import _VisionTower

    config = {
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 0, "num_attention_heads": 4,
        "num_key_value_heads": 4, "head_dim": 8, "patch_size": 2, "pooling_kernel_size": 2,
        "position_embedding_size": 16, "standardize": standardize,
    }
    native = _VisionTower(model_dimensions(config)).to(dtype=dtype).eval()
    reference = Gemma4VisionModel(Gemma4VisionConfig(**config)).to(dtype=dtype).eval()
    return native, reference


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_vision_standardization_precedes_low_precision_rounding(dtype):
    native, reference = _vision_models(dtype, standardize=True)
    native.patch_embedder.input_proj.weight.zero_()
    native.patch_embedder.input_proj.weight[:, 0] = 20_000
    native.patch_embedder.position_embedding_table.zero_()
    native.std_bias.fill_(60_000)
    native.std_scale.fill_(0.001)
    reference.load_state_dict(native.state_dict(), strict=True)

    # The pooled value is about 20,000. Multiplying by sqrt(32) exceeds
    # FP16 range until the standardization offset and scale are applied.
    pixels = torch.ones(1, 4, 12, dtype=dtype)
    positions = torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1]]])
    expected = reference(pixel_values=pixels, pixel_position_ids=positions).last_hidden_state
    actual = native.features(pixels, positions)
    assert expected.dtype == actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_vision_centers_float32_pixels_before_casting_to_weight_dtype(dtype):
    native, reference = _vision_models(dtype, standardize=False)
    native.patch_embedder.input_proj.weight.zero_()
    native.patch_embedder.input_proj.weight[:, 0] = 1
    native.patch_embedder.position_embedding_table.zero_()
    reference.load_state_dict(native.state_dict(), strict=True)
    pixels = torch.full((1, 4, 12), 129 / 255, dtype=torch.float32)
    positions = torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1]]])
    expected = reference(pixel_values=pixels, pixel_position_ids=positions).last_hidden_state
    actual = native.features(pixels, positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
