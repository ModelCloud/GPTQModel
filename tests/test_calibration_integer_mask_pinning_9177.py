# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.utils import calibration
from gptqmodel.utils.load_policy import PlacementConfig


def test_integer_masks_avoid_the_collection_wide_float_convention_scan(tmp_path, monkeypatch):
    native, _ = _tiny_native(tmp_path, "llama")
    generator = torch.Generator().manual_seed(385)
    ids = torch.randint(3, 128, (8, 32), generator=generator)
    masks = torch.ones_like(ids)
    masks[::2, :2] = 0

    classifier_calls = []
    classify = calibration._columnar_attn_mask_is_binary

    def record_classification(column):
        classifier_calls.append(len(column))
        return classify(column)

    monkeypatch.setattr(calibration, "_columnar_attn_mask_is_binary", record_classification)

    def quantize(dtype):
        cfg = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
        model = GPTQModel.load(str(native), quantization=cfg, backend=BACKEND.TORCH)
        items = [{"input_ids": row.tolist(), "attention_mask": mask.tolist()}
                 for row, mask in zip(ids, masks.to(dtype))]
        prepared = model.prepare_dataset(items, batch_size=2, calibration_data_min_length=1)
        model.quantize(CalibrationConfig(dataset=items, batch_size=2, min_length=1), backend=BACKEND.TORCH)
        payload = {
            name: tensor.clone()
            for name, tensor in model.model.state_dict().items()
            if name.endswith(("qweight", "qzeros", "scales", "g_idx"))
        }
        return prepared, payload

    integer_rows, integer_packed = quantize(torch.long)
    assert classifier_calls == []
    float_rows, float_packed = quantize(torch.float32)
    assert classifier_calls == [8, 8]
    assert len(integer_packed) == 56
    torch.testing.assert_close(integer_rows, float_rows, rtol=0, atol=0)
    torch.testing.assert_close(integer_packed, float_packed, rtol=0, atol=0)
