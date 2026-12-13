# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import QuantizeConfig
from gptqmodel.looper.stage_inputs_capture import StageInputsCapture
from gptqmodel.models.definitions.qwen3_vl import Qwen3_VLQModel
from gptqmodel.models.ports.native.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from gptqmodel.models.ports.native.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration


class PreparedQwen3VL(Qwen3_VLQModel):
    def _resolve_processor(self, model_local_path):
        return None


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_vlm_capture_leaves_prepared_image_batches_on_the_host(device):
    config = Qwen3VLConfig(
        text_config={
            "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "max_position_embeddings": 128,
        },
        vision_config={
            "depth": 1, "hidden_size": 32, "num_heads": 2, "patch_size": 16, "in_channels": 3,
            "spatial_merge_size": 2, "temporal_patch_size": 2, "out_hidden_size": 32,
            "num_position_embeddings": 64, "deepstack_visual_indexes": (),
        },
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
    )
    model = Qwen3VLForConditionalGeneration(config).eval()
    qconfig = QuantizeConfig(bits=4, group_size=32, device=torch.device(device), offload_to_disk=False)
    wrapper = PreparedQwen3VL(model, False, qconfig)
    looper = SimpleNamespace(gptq_model=wrapper, _batch_row_count=lambda inputs: inputs[0].shape[0])
    batches = [
        {
            "input_ids": torch.tensor([[62, 60, 60, 60, 60, 63, 4, 5, 6]]),
            "attention_mask": torch.ones(1, 9, dtype=torch.long),
            "pixel_values": torch.rand(16, 1536),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0, 0, 0, 0]]),
        }
        for _ in range(3)
    ]
    source_pixels = [batch["pixel_values"] for batch in batches]
    first_layer = model.model.language_model.layers[0]

    def capture():
        with torch.inference_mode():
            return StageInputsCapture(looper).cache_inputs(
                [first_layer], batches, use_cache=False, layer_names=["model.language_model.layers.0"],
            )

    first = capture()
    assert len(first.layer_inputs) == len(batches)
    assert all(batch["pixel_values"] is pixels for batch, pixels in zip(batches, source_pixels))
    second = capture()
    for first_batch, second_batch in zip(first.layer_inputs, second.layer_inputs):
        torch.testing.assert_close(first_batch[0], second_batch[0], atol=0, rtol=0)
