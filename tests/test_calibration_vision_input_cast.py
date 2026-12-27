# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP


# Tower path and input key each removed move_input_capture_example override
# read on origin/main 8d52eb918.
EXPECTED = {
    "aria": ("model.vision_tower", ("pixel_values",)),
    "deepseek_ocr2": ("model.vision_tower", ("pixel_values",)),
    "deepseek_vl": ("model.vision_model", ("pixel_values",)),
    "deepseek_vl_v2": ("vision", ("images",)),
    "git": ("git.image_encoder", ("pixel_values",)),
    "kimi_vl": ("vision_tower", ("pixel_values", "image_grid_hws")),
    "llava": ("model.vision_tower", ("pixel_values",)),
    "locateanything": ("vision_model", ("pixel_values",)),
    "mistral_large4": ("model.vision_tower", ("pixel_values",)),
}


def test_only_the_converted_definitions_declare_a_vision_tower():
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
