# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import OffloadConfig, QuantizeConfig
from gptqmodel.models.definitions.inkling2_loop import Inkling2LoopQModel
from gptqmodel.models.ports.inkling2_loop import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration
from gptqmodel.utils.load_policy import PlacementConfig


class PreparedInkling2Loop(Inkling2LoopQModel):
    def _resolve_processor(self, model_local_path):
        return None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_looped_capture_reuses_host_mask_storage_within_a_source_batch():
    config = Inkling2LoopConfig(
        text_config={
            "vocab_size": 64, "unpadded_vocab_size": 64, "hidden_size": 32,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "moe_intermediate_size": 8, "n_routed_experts": 2,
            "num_experts_per_tok": 1, "n_layers_per_attn_res_block": 1, "d_rel": 2,
            "rel_extent": 4, "sliding_window_size": 4, "max_position_embeddings": 128,
            "loop_layer_index_start": 2, "loop_layer_index_end": 4, "loop_num_passes": 4,
        },
        vision_config={
            "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 2,
            "posemb_grid_size": 4, "projection_hidden_dim": 16, "text_hidden_size": 32,
        },
    )
    model = Inkling2LoopForConditionalGeneration(config).eval()
    qconfig = QuantizeConfig(bits=4, group_size=32, placement=PlacementConfig(device=torch.device("cuda:0")), offload=OffloadConfig(enabled=False))
    wrapper = PreparedInkling2Loop(model, False, qconfig)
    layers = list(model.model.language_model.layers)
    layer_names = [f"model.language_model.layers.{index}" for index in range(len(layers))]

    source_masks = {}

    def remember_source(layer, args, kwargs):
        key = (id(layer), wrapper._looped_capture_batch_index)
        source_masks.setdefault(key, []).append(kwargs["attention_mask"])

    masks = torch.ones(2, 64, dtype=torch.long)
    masks[0, -4:] = 0
    masks[1, -8:] = 0
    rows = [
        {"input_ids": (torch.arange(64).remainder(48) + 4).unsqueeze(0), "attention_mask": mask.unsqueeze(0)}
        for mask in masks
    ]

    handles = [layer.register_forward_pre_hook(remember_source, with_kwargs=True) for layer in layers]
    try:
        with torch.inference_mode():
            cache = wrapper.build_quantization_input_cache(
                layers=layers, calibration_data=rows, use_cache=False, layer_names=layer_names,
            )
    finally:
        for handle in handles:
            handle.remove()

    expected = [[], []]
    retained = [[], []]
    for layer in layers:
        captured = cache.looped_per_layer[id(layer)]["attention_masks"]
        offset = 0
        for batch_index in range(len(rows)):
            original = source_masks[id(layer), batch_index]
            expected[batch_index].extend(original)
            retained[batch_index].extend(captured[offset:offset + len(original)])
            offset += len(original)

    for references, snapshots in zip(expected, retained):
        assert len(references) == len(snapshots) == 10
        assert all(mask is references[0] for mask in references)
        assert len({mask.untyped_storage().data_ptr() for mask in snapshots}) == 1
        torch.testing.assert_close(snapshots[0], references[0].cpu(), atol=0, rtol=0)
    assert retained[0][0].untyped_storage().data_ptr() != retained[1][0].untyped_storage().data_ptr()
    assert not torch.equal(retained[0][0], retained[1][0])
