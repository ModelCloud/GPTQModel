# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import sys

import pytest
import torch
from test_requant_embed_endpoint_5116 import _quantized_checkpoint, _requantize_input

from gptqmodel import DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.looper import stage_inputs_capture
from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA embedding")
def test_requantization_keeps_normalized_source_ids_on_cpu(monkeypatch):
    checkpoint = _quantized_checkpoint()
    original_move = stage_inputs_capture.move_to
    orig_capture = stage_inputs_capture.StageInputsCapture.cache_inputs
    cuda = torch.device("cuda:0")
    captured_ids = []
    source_bytes = []

    def track_source_copy(value, device, **kwargs):
        # _capture_layer_inputs legitimately copies rotary positions. Record
        # the transfer in the outer loop that saved the source IDs instead.
        if (sys._getframe(1).f_code.co_name == "cache_inputs" and torch.is_tensor(value)
                and value.dtype == torch.long and value.device.type == "cuda" and torch.device(device).type == "cpu"):
            source_bytes.append(value.nbytes)
        return original_move(value, device, **kwargs)

    def track_capture(stage, *args, **kwargs):
        result = orig_capture(stage, *args, **kwargs)
        assert result.src_inputs
        captured_ids.append([row[0].clone() for row in result.src_inputs])
        return result

    monkeypatch.setattr(stage_inputs_capture, "move_to", track_source_copy)
    monkeypatch.setattr(stage_inputs_capture.StageInputsCapture, "cache_inputs", track_capture)

    def requantize(*, force_source_copy):
        model = GPTQModel.load(checkpoint, placement=PlacementConfig(plan="cuda:0"), dtypes=DtypeConfig(compute=torch.bfloat16))
        rotary = model.model.model.rotary_emb
        add_hook_to_module(rotary, AlignDevicesHook(cuda, io_same_device=True))
        if force_source_copy:
            monkeypatch.setattr(model, "input_capture_source_ids", lambda _original, staged: staged.cpu(), raising=False)
        ids = _requantize_input(model, device="cuda:0")
        with torch.inference_mode():
            logits = model.model(input_ids=ids).logits
        assert torch.isfinite(logits).all()
        return model.get_input_embeddings().state_dict(), logits

    packed, logits = requantize(force_source_copy=False)
    assert source_bytes == []
    reference_packed, reference_logits = requantize(force_source_copy=True)
    assert len(captured_ids) == 2
    torch.testing.assert_close(captured_ids[0], captured_ids[1], rtol=0, atol=0)
    torch.testing.assert_close(packed, reference_packed, rtol=0, atol=0)
    torch.testing.assert_close(logits, reference_logits, rtol=0, atol=0)
