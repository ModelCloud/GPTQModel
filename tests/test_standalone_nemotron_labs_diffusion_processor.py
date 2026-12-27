# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pcre
import pytest
import torch

from gptqmodel_torch.nemotron_labs_diffusion_processor import NemotronLabsDiffusionVLMProcessor


class _Tokenizer:
    marker_ids = {
        "<|image_start|>": 18, "<|image_pad|>": 19, "<|image_break|>": 20, "<|image_end|>": 21,
    }

    def encode(self, text, *, add_special_tokens):
        tokens = [1] if add_special_tokens else []
        for part in pcre.findall(r"<\|image_[a-z]+\|>|[a-z]+", text):
            tokens.append(self.marker_ids.get(part, 2))
        return tokens


def test_load_reads_vision_config(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "nemotron_labs_diffusion_vlm",
        "vision_config": {"patch_size": 4},
        "spatial_merge_size": 3,
    }))
    monkeypatch.setattr("gptqmodel_torch.nemotron_labs_diffusion_processor.load_tokenizer", lambda path: _Tokenizer())
    processor = NemotronLabsDiffusionVLMProcessor.load(src=tmp_path, max_image_size=48)
    assert processor.tile_size == 12
    assert processor.max_image_size == 48


def test_processor_preserves_multiple_image_markers_and_pads_heterogeneous_grids():
    processor = NemotronLabsDiffusionVLMProcessor(_Tokenizer(), patch_size=4, max_image_size=16)
    wide = torch.full((3, 8, 16), 220, dtype=torch.uint8)
    tall = torch.full((3, 16, 8), 100, dtype=torch.uint8)
    pair = processor("read <|image_start|> and <|image_start|> here", images=[wide, tall])
    assert pair["input_ids"].tolist() == [[1, 2, 18, 19, 19, 21, 2, 18, 19, 20, 19, 21, 2]]
    assert pair["image_sizes"].tolist() == [[8, 16], [16, 8]]
    assert pair["pixel_values"].shape == (2, 3, 16, 16)
    for index, raw in enumerate((wide, tall)):
        single = processor("<|image_start|>", images=raw)
        height, width = single["image_sizes"][0].tolist()
        torch.testing.assert_close(
            single["pixel_values"][0], pair["pixel_values"][index, :, :height, :width], atol=0, rtol=0,
        )
    assert pair["pixel_values"][0, :, 8:].count_nonzero() == 0
    assert pair["pixel_values"][1, :, :, 8:].count_nonzero() == 0
    assert processor("text only", add_special_tokens=False)["input_ids"].tolist() == [[2, 2]]
    with pytest.raises(ValueError, match="one image per"):
        processor("<|image_start|> and <|image_start|>", images=wide)


def test_processor_resizes_raw_inputs_to_the_merged_pixtral_grid():
    processor = NemotronLabsDiffusionVLMProcessor(_Tokenizer(), patch_size=4, max_image_size=16)
    batched = torch.full((2, 3, 13, 31), 128, dtype=torch.uint8)
    output = processor("<|image_start|> <|image_start|>", images=batched)
    assert output["image_sizes"].tolist() == [[8, 16], [8, 16]]
    assert output["input_ids"].tolist() == [[1, 18, 19, 19, 21, 18, 19, 19, 21]]
    for sample in output["pixel_values"]:
        torch.testing.assert_close(sample, sample[:, :1, :1].expand_as(sample), atol=1e-6, rtol=0)
