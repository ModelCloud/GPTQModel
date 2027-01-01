# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from test_checkpoint_quantization import _tiny_native

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig


@pytest.mark.parametrize("columnar", [False, True], ids=["list", "columnar"])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_fractional_positive_calibration_mask_keeps_the_same_hessian_rows(tmp_path, columnar, device):
    native, _ = _tiny_native(tmp_path, "llama")
    rng = torch.Generator().manual_seed(8)
    rows = torch.randint(3, 128, (8, 16), generator=rng)

    def quantize(positive_value):
        config = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False))
        model = GPTQModel.load(str(native), quantization=config, backend=BACKEND.TORCH)
        masks = torch.ones_like(rows, dtype=torch.float32)
        masks[:, 0] = 0
        masks[:, 1:7] = positive_value
        if columnar:
            dataset = {"input_ids": rows, "attention_mask": masks}
        else:
            dataset = [{"input_ids": row, "attention_mask": mask} for row, mask in zip(rows, masks)]
        prepared = model.prepare_dataset(dataset, batch_size=1, calibration_data_min_length=1)
        model.quantize(CalibrationConfig(dataset=dataset, batch_size=1, min_length=1), backend=BACKEND.TORCH)
        packed = {
            name: tensor.cpu().clone()
            for name, tensor in model.model.state_dict().items()
            if name.endswith(("qweight", "qzeros", "scales", "g_idx"))
        }
        return prepared, packed

    prepared_binary, packed_binary = quantize(1.0)
    prepared_positive, packed_positive = quantize(0.5)
    assert sum(int(batch["attention_mask"].sum()) for batch in prepared_binary) == 120
    torch.testing.assert_close(prepared_positive, prepared_binary, rtol=0, atol=0)
    assert len(packed_binary) == 56
    torch.testing.assert_close(packed_positive, packed_binary, rtol=0, atol=0)
