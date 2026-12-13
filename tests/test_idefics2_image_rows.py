# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.native.idefics2.configuration_idefics2 import Idefics2Config
from gptqmodel.models.ports.native.idefics2.modeling_idefics2 import Idefics2ForConditionalGeneration


def _model():
    spec = json.loads((Path(__file__).parent / "fixtures/ports/native_parity/idefics2.json").read_text())
    return Idefics2ForConditionalGeneration(Idefics2Config.from_dict(spec["config"])).eval()


def test_idefics2_keeps_valid_zero_image_and_discards_masked_image():
    model = _model()
    side = model.config.vision_config.image_size
    image = model.config.image_token_id
    pixels = torch.rand(2, 2, 3, side, side)
    pixels[0, 0].zero_()
    valid = torch.ones(2, 2, side, side, dtype=torch.bool)
    valid[:, 1].zero_()
    ids = torch.tensor([[1, image, image, 3, 4], [1, image, image, 5, 6]])
    with torch.inference_mode():
        output = model(ids, pixel_values=pixels, pixel_attention_mask=valid, use_cache=False)
        features = model.get_image_features(pixels, valid).pooler_output
        assert [item.size(0) for item in features] == [2, 2]
        logits = [model(ids[i:i+1], pixel_values=pixels[i:i+1, :1],
                        pixel_attention_mask=valid[i:i+1, :1], use_cache=False).logits for i in range(2)]
    torch.testing.assert_close(output.logits, torch.cat(logits), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("precomputed", [False, True])
def test_idefics2_rejects_placeholder_counts_that_disagree_per_image_row(precomputed):
    model = _model()
    side = model.config.vision_config.image_size
    image = model.config.image_token_id
    pixels = torch.rand(2, 1, 3, side, side)
    mask = torch.ones(2, 1, side, side, dtype=torch.bool)
    ids = torch.tensor([[1, image, 3, 4, 7], [1, image, image, image, 8]])
    with torch.inference_mode():
        if precomputed:
            kwargs = {"mm_encoder_outputs": {"image": model.get_image_features(pixels, mask)}}
        else:
            kwargs = {"pixel_values": pixels, "pixel_attention_mask": mask}
        with pytest.raises(ValueError, match="each batch row"):
            model(ids, use_cache=False, **kwargs)
