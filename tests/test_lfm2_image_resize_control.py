# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.native.lfm2_vl.image_processing_lfm2_vl import Lfm2VlImageProcessor


@pytest.mark.parametrize("split", [False, True])
def test_lfm2_image_processor_keeps_aligned_unresized_pixels(split):
    torch.manual_seed(42)
    processor = Lfm2VlImageProcessor(encoder_patch_size=4, downsample_factor=2, do_image_splitting=split,
                                    min_image_tokens=32, max_image_tokens=64)
    pixels = torch.rand(3, 16, 24)
    opts = {"do_rescale": False, "do_normalize": False, "return_tensors": "pt", "return_row_col_info": True}
    unresized = processor.preprocess(pixels, do_resize=False, **opts)
    resized = processor.preprocess(pixels, do_resize=True, **opts)
    assert unresized["spatial_shapes"].tolist() == [[4, 6]]
    assert unresized["image_sizes"].tolist() == [[16, 24]]
    assert unresized["pixel_attention_mask"].sum().item() == 24
    assert resized["spatial_shapes"].tolist() != [[4, 6]]
    expected = pixels.reshape(3, 4, 4, 6, 4).permute(1, 3, 2, 4, 0).reshape(24, -1)
    torch.testing.assert_close(unresized["pixel_values"][0, :24], expected, rtol=0, atol=0)


def test_lfm2_unresized_prompt_and_token_budget_use_the_input_size():
    from gptqmodel.models.ports.native.lfm2_vl.processing_lfm2_vl import Lfm2VlProcessor
    from tests.test_standalone_gemma4_unified import _media_tokenizer

    image_processor = Lfm2VlImageProcessor(encoder_patch_size=4, downsample_factor=2, do_image_splitting=False,
                                          min_image_tokens=32, max_image_tokens=64)
    proc = Lfm2VlProcessor(image_processor, _media_tokenizer())
    image = torch.rand(3, 16, 24)
    values = proc(text=["read <image> here"], images=[[image]], do_resize=False,
                  use_image_special_tokens=False, return_tensors="pt")
    expected = proc._get_num_multimodal_tokens(image_sizes=[[16, 24]], do_resize=False)
    count = values["input_ids"].eq(proc.image_token_id).sum().item()
    assert count == expected.num_image_tokens[0] == 6
    assert values["spatial_shapes"].tolist() == [[4, 6]]
