# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import CalibrationConfig, OffloadConfig, QuantizeConfig


@pytest.mark.parametrize("field", ["offload_to_disk", "offload_to_disk_path", "calibration_data_device"])
def test_quantizer_rejects_retired_controls(field):
    with pytest.raises(TypeError, match=field):
        QuantizeConfig(**{field: None})


def test_scratch_is_run_local():
    policy = OffloadConfig()
    first = QuantizeConfig(offload=policy)
    second = QuantizeConfig(offload=policy)
    assert policy.path is None
    assert first.offload.path != second.offload.path
    assert first.offload.path and second.offload.path


def test_checkpoint_offload_boundary(tmp_path):
    quant = QuantizeConfig(offload=OffloadConfig(enabled=False, path=tmp_path))
    payload = quant.to_dict()
    assert payload["meta"]["offload_to_disk"] is False
    assert "offload_to_disk_path" not in payload["meta"]
    rebuilt = QuantizeConfig.from_quant_config(payload)
    assert rebuilt.offload.enabled is False
    assert rebuilt.offload.path is None


def test_calibration_owns_capture_device():
    assert CalibrationConfig(device="BALANCED").device == "balanced"
    assert CalibrationConfig(device="cuda:3").device == torch.device("cuda:3")
    with pytest.raises(TypeError, match="device"):
        CalibrationConfig(device=False)


def test_top_level_checkpoint_offload_does_not_mutate_metadata(tmp_path):
    payload = {
        "bits": 4, "group_size": 128, "quant_method": "gptq",
        "offload_to_disk": False, "offload_to_disk_path": str(tmp_path),
        "meta": {"offload_to_disk": True},
    }
    rebuilt = QuantizeConfig.from_quant_config(payload)
    assert rebuilt.offload.enabled is False
    assert rebuilt.offload.path == str(tmp_path)
    assert payload["meta"] == {"offload_to_disk": True}
    assert payload["offload_to_disk"] is False
