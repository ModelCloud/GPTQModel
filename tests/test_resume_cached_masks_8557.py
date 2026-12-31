# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import load_file
from test_checkpoint_quantization import _tiny_native, assert_identical_tensors

from gptqmodel import BACKEND, CalibrationConfig, CheckpointConfig, EagerAttn, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.looper import stage_inputs_capture
from gptqmodel.looper.checkpoint import CheckpointExtension, CheckpointStopped
from gptqmodel.utils.load_policy import PlacementConfig


def test_resume_preserves_replay_mask_reuse_and_packed_tensors(tmp_path, monkeypatch):
    native, _ = _tiny_native(tmp_path, "llama")
    rows = [{"input_ids": list(range(4, 4 + n))} for n in (9, 10, 12, 13)]
    checkpoint = CheckpointConfig(tmp_path / "resume")
    calibration = CalibrationConfig(dataset=rows, batch_size=2, min_length=1)
    reductions = []
    # Patch the name the capture stage actually calls. ``stage_inputs_capture``
    # binds the helper with ``from ... import``, so patching the defining module
    # only works when this test happens to import it first (#8557 order bug).
    original_normalize = stage_inputs_capture.normalize_replay_keep_mask

    def track(mask, layer_input):
        if torch.is_tensor(mask) and mask.ndim == 4:
            reductions.append(mask.shape)
        return original_normalize(mask, layer_input)

    def run(label, checkpoint):
        qcfg = QuantizeConfig(
            bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True, path=str(tmp_path / f'offload-{label}')),
        )
        model = GPTQModel.load(
            str(native), quantization=qcfg, backend=BACKEND.TORCH, attn=EagerAttn(),
        )
        model.quantize(calibration, backend=BACKEND.TORCH, checkpoint=checkpoint)
        model.save(tmp_path / label)
        return load_file(tmp_path / label / "model.safetensors")

    original_boundary = CheckpointExtension.on_boundary

    def stop(extension, boundary):
        if boundary.step.index == 0:
            extension.request_stop()
        return original_boundary(extension, boundary)

    monkeypatch.setattr(stage_inputs_capture, "normalize_replay_keep_mask", track)
    expected = run("uninterrupted", CheckpointConfig(tmp_path / "full"))
    expected_capture_reductions = reductions.copy()
    assert len(expected_capture_reductions) == 2
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointExtension, "on_boundary", stop)
        with pytest.raises(CheckpointStopped):
            run("interrupted", checkpoint)
    reductions.clear()
    actual = run("resumed", checkpoint)

    assert_identical_tensors(expected, actual)
    assert reductions == expected_capture_reductions
