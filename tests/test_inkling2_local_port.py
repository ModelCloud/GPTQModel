# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from native_parity_naming import load_oracle_state
from transformers import Inkling2Config as ReferenceConfig
from transformers import Inkling2ForConditionalGeneration as ReferenceModel

from gptqmodel.models.definitions.inkling2 import Inkling2QModel
from gptqmodel.models.ports.inkling2 import Inkling2Config, Inkling2TextConfig, Inkling2VisionConfig


def tiny_config():
    return {
        "image_token_id": 47,
        "text_config": {
            "vocab_size": 48,
            "unpadded_vocab_size": 48,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "swa_head_dim": 8,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "d_rel": 4,
            "rel_extent": 12,
            "n_layers_per_attn_res_block": 2,
            "sliding_window_size": 4,
            "layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding"],
        },
        "vision_config": {
            "hidden_size": 32,
            "text_hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "projection_hidden_dim": 32,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "posemb_grid_size": 4,
        },
    }


def test_release_attn_queries_start_at_the_second_decoder_layer():
    from gptqmodel_torch.inkling2_checkpoint_names import release_key

    with torch.device("meta"):
        model = Inkling2QModel.loader.build(Inkling2Config(**tiny_config()), attn_implementation="eager")
    layers = model.model.language_model.layers
    assert layers[0].attn_input is None
    for index in (0, 1):
        target = release_key(f"model.llm.attn_res.attn_queries.{index}", composite=True)
        assert target == f"model.language_model.layers.{index + 1}.attn_input.query"
        assert model.get_parameter(target) is layers[index + 1].attn_input.query


@pytest.mark.parametrize("with_image", [False, True])
def test_small_matches_checkpoint_shape_logits_cache_and_reload(tmp_path, with_image):
    with torch.random.fork_rng():
        torch.manual_seed(14)
        reference = ReferenceModel(ReferenceConfig(**tiny_config(), attn_implementation="eager")).eval()
        config = Inkling2Config(**tiny_config())
        model = Inkling2QModel.loader.build(config, attn_implementation="eager").eval()
        load_oracle_state(model, reference.state_dict())
        assert isinstance(config.text_config, Inkling2TextConfig)
        assert isinstance(config.vision_config, Inkling2VisionConfig)
        assert not any("message_input" in name for name, _ in model.named_parameters())
        ids = torch.tensor([[1, 47 if with_image else 5, 6, 7, 3]])
        media = (
            {"pixel_values": torch.randn(1, 4, 4, 3), "image_grid_thw": torch.tensor([[1, 1, 1]])}
            if with_image
            else {}
        )
        with torch.inference_mode():
            expected = reference(ids, **media, use_cache=True)
            actual = model(ids, **media, use_cache=True)
            torch.testing.assert_close(actual.logits, expected.logits, atol=3e-6, rtol=2e-5)
            next_id = expected.logits[:, -1].argmax(-1, keepdim=True)
            next_logits = model(next_id, cache=actual.cache, use_cache=True).logits
            expected_logits = reference(next_id, cache=expected.cache, use_cache=True).logits
            torch.testing.assert_close(next_logits, expected_logits, atol=3e-6, rtol=2e-5)
            model.save(tmp_path)
            restored = Inkling2QModel.loader.load(tmp_path, attn_implementation="eager")
            # The reload must preserve every tensor bit for bit. The forward is
            # a fresh CPU matmul graph, so compare its logits with the same
            # rounding tolerance used for the oracle above.
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(restored(ids, **media).logits, actual.logits, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize("original", [True, False])
def test_loop_reloads_both_public_weight_layouts(tmp_path, original):
    from transformers import Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

    from gptqmodel.models.definitions.inkling2_loop import Inkling2LoopQModel

    cfg = tiny_config()
    cfg["text_config"].update(
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_num_passes=2,
        loop_gate_rank=8,
    )
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(73)
        reference = Inkling2LoopForConditionalGeneration(Inkling2LoopConfig(**cfg, attn_implementation="eager")).eval()
        # Nonzero queries make the four independent residual controllers observable.
        reference.model.language_model.message_input.query.normal_(std=0.08)
        reference.save_pretrained(tmp_path, save_original_format=original)
        model = Inkling2LoopQModel.loader.load(tmp_path, attn_implementation="eager").eval()
        assert model.config.text_config.fused_message_queries == (not original)
        ids = torch.tensor([[1, 4, 6, 7, 3]])
        torch.testing.assert_close(model(ids).logits, reference(ids).logits, atol=3e-6, rtol=2e-5)


def test_loop_interval_preserves_physical_depth_and_checkpoint_fields(tmp_path):
    from gptqmodel.models.ports.inkling2_loop.configuration import Inkling2LoopTextConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    loop = Inkling2LoopTextConfig.LoopConfig(start=2, end=4, passes=3)
    options = {"layers_hidden": 4, "n_layers_per_attn_res_block": 2}
    cfg = Inkling2LoopTextConfig(**options, loop=loop)
    assert cfg.to_dict() == Inkling2LoopTextConfig(**options, **loop.to_checkpoint()).to_dict()
    assert cfg.layers_hidden == 4 and cfg.total_num_hidden_layers == 8
    assert [cfg.is_loop_layer(i) for i in range(5)] == [False, False, True, True, False]
    cfg.save(tmp_path)
    restored = Inkling2LoopTextConfig.load(tmp_path, loop={"passes": 1})
    assert restored.total_num_hidden_layers == 4
    assert restored.to_dict()["loop_num_passes"] == 1 and "loop" not in restored.to_dict()
    source = {"model_type": "inkling2_loop_text", **loop.to_checkpoint()}
    runtime = model_dimensions(source)
    assert runtime["loop"] == loop and not loop.wire_fields.keys() & runtime.keys()
    assert checkpoint_dimensions(runtime, source=source) == source
    assert Inkling2TextConfig().loop.length == 0
    with pytest.raises(ValueError, match="Conflicting"):
        Inkling2LoopTextConfig(**options, loop=loop, loop_num_passes=2)


def test_loop_initialization_uses_text_initializer_range():
    from transformers import Inkling2LoopConfig as ReferenceLoopConfig
    from transformers import Inkling2LoopForConditionalGeneration as ReferenceLoopModel

    from gptqmodel.models.ports.inkling2_loop.configuration import (
        Inkling2LoopConfig as LocalLoopConfig,
    )
    from gptqmodel.models.ports.inkling2_loop.modeling import (
        Inkling2LoopForConditionalGeneration as LocalLoopModel,
    )

    cfg = tiny_config()
    cfg["text_config"].update(
        n_layers_per_attn_res_block=1,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_num_passes=2,
        loop_gate_rank=8,
        initializer_range=0.2,
    )
    with torch.random.fork_rng():
        torch.manual_seed(73)
        reference = ReferenceLoopModel(ReferenceLoopConfig(**cfg)).eval()
        torch.manual_seed(73)
        local = LocalLoopModel(LocalLoopConfig(**cfg)).eval()

    reference_text = reference.model.language_model
    local_text = local.model.language_model
    pairs = (
        (reference_text.layers[0].mlp.gate.weight, local_text.layers[0].mlp.router.weight),
        (
            reference_text.layers[0].self_attn.relative_position_bias.proj,
            local_text.layers[0].self_attn.relative_position_bias.proj,
        ),
        (
            reference_text.layers[0].mlp.experts.gate_up_proj,
            local_text.layers[0].mlp.experts.fused_gate_up,
        ),
        (
            reference_text.layers[0].mlp.experts.down_proj,
            local_text.layers[0].mlp.experts.down,
        ),
    )
    for expected, actual in pairs:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
