# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP


# Reviewed inventory of every definition that declares a calibration vision
# tower, including inherited declarations and model-type aliases.
EXPECTED = {
    "aria": ("model.vision_tower", ("pixel_values",)),
    "blip": ("vision_model", ("pixel_values",)),
    "blip-2": ("vision_model", ("pixel_values",)),
    "deepseek_ocr2": ("model.vision_tower", ("pixel_values",)),
    "deepseek_vl": ("model.vision_model", ("pixel_values",)),
    "deepseek_vl_hybrid": ("model.vision_model", ("pixel_values",)),
    "deepseek_vl_v2": ("vision", ("images",)),
    "git": ("git.image_encoder", ("pixel_values",)),
    "granite4_vision": ("model.vision_tower", ("pixel_values",)),
    "hyperclovax_vision_v2": ("model.vision_tower", ("pixel_values",)),
    "idefics": ("model.vision_model", ("pixel_values",)),
    "instructblip": ("vision_model", ("pixel_values",)),
    "instructblipvideo": ("vision_model", ("pixel_values",)),
    "janus": ("model.vision_tower", ("pixel_values",)),
    "kimi_vl": ("vision_tower", ("pixel_values", "image_grid_hws")),
    "kosmos-2": ("vision_model", ("pixel_values",)),
    "kosmos-2.5": ("vision_model", ("pixel_values",)),
    "lighton_ocr": ("model.vision_tower", ("pixel_values",)),
    "llava": ("model.vision_tower", ("pixel_values",)),
    "llava_next": ("model.vision_tower", ("pixel_values",)),
    "llava_next_video": ("model.vision_tower", ("pixel_values",)),
    "llava_onevision": ("model.vision_tower", ("pixel_values",)),
    "locateanything": ("vision_model", ("pixel_values",)),
    "mistral_large4": ("model.vision_tower", ("pixel_values",)),
    "molmo2": ("model.vision_tower", ("pixel_values",)),
    "nemotron_parse": ("encoder", ("pixel_values",)),
    "paddleocr_vl": ("visual", ("pixel_values",)),
    "paligemma": ("model.vision_tower", ("pixel_values",)),
    "phi3_v": ("vision_tower", ("pixel_values",)),
    "video_llama_3": ("model.vision_tower", ("pixel_values",)),
    "video_llava": ("model.vision_tower", ("pixel_values",)),
    "vipllava": ("model.vision_tower", ("pixel_values",)),
}


def test_declared_vision_towers_match_reviewed_inventory():
    declared = {
        model_type: (cls.calibration_vision_module, cls.calibration_vision_input_keys)
        for model_type, cls in MODEL_MAP.items()
        if cls.calibration_vision_module is not None
    }
    assert declared == EXPECTED


@pytest.mark.parametrize("model_type", sorted(EXPECTED))
def test_declared_tower_casts_its_key_and_text_rows_skip_the_tower(model_type):
    path, keys = EXPECTED[model_type]
    root = node = nn.Module()
    *parents, leaf = path.split(".")
    for name in parents:
        setattr(node, name, nn.Module())
        node = getattr(node, name)
    setattr(node, leaf, nn.Linear(2, 2).to(torch.bfloat16))
    qmodel = object.__new__(MODEL_MAP[model_type])
    nn.Module.__init__(qmodel)
    qmodel.model = root
    pixels = torch.ones(1, 2)
    grids = torch.tensor([[2, 4]], dtype=torch.long)
    example = {"input_ids": torch.tensor([1, 2]), "other_pixels": pixels.clone(), "name": "row"}
    for key in keys:
        example[key] = grids.clone() if key == "image_grid_hws" else pixels.clone()

    out = qmodel.move_input_capture_example(example, torch.device("cpu"))

    for key in keys:
        if key == "image_grid_hws":
            assert out[key].dtype is torch.long and torch.equal(out[key], grids)
        else:
            assert out[key].dtype is torch.bfloat16 and torch.equal(out[key].float(), pixels)
    assert out["other_pixels"].dtype is torch.float32
    assert out["input_ids"].shape == (1, 2) and out["name"] == "row"

    # Mixed-modality text rows: the old overrides read the tower only for a pixel tensor.
    qmodel.model = nn.Module()
    out = qmodel.move_input_capture_example({"input_ids": torch.tensor([[1, 2]])}, torch.device("cpu"))
    assert out["input_ids"].tolist() == [[1, 2]]
