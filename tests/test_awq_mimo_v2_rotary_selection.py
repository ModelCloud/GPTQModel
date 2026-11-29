# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""MiMo-V2 AWQ replay must use each layer's own rotary variant.

MiMo-V2 alternates full-attention and sliding-window layers whose rotary
embeddings differ (``rope_theta`` vs ``swa_rope_theta``, ``head_dim`` vs
``swa_head_dim``). The generic AWQ replay rebuilt ``position_embeddings`` from
the model-root rotary, which is the full-attention variant, so a sliding-window
layer was replayed with the wrong cos/sin. That is silent: no shape error, just
wrong activations and a miscalibrated AWQ scale (issue #6303).
"""

import threading

import pytest
import torch
from torch import nn

from gptqmodel.looper.awq_processor import _AWQ_ROTARY_POSITION_IDS, AWQProcessor
from gptqmodel.models.definitions.mimo_v2 import MimoV2QModel
from gptqmodel.models.ports.mimo_v2.configuration_mimo_v2 import MiMoV2Config
from gptqmodel.models.ports.mimo_v2.modeling_mimo_v2 import MiMoV2ForCausalLM


SEQ_LEN = 6


def _tiny_model():
    config = MiMoV2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        v_head_dim=8,
        max_position_embeddings=32,
        # The two rotary variants must be numerically distinguishable, otherwise
        # the replay cannot prove which one it handed to the layer.
        rope_theta=10000.0,
        swa_rope_theta=100.0,
        partial_rotary_factor=1.0,
        sliding_window=4,
        hybrid_layer_pattern=[0, 1],
        moe_layer_freq=[0, 0],
        attention_projection_layout="split",
        attention_dropout=0.0,
        attention_bias=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    return MiMoV2ForCausalLM._from_config(
        config, dtype=torch.float32, attn_implementation="eager"
    ).eval()


def _definition(model):
    definition = object.__new__(MimoV2QModel)
    nn.Module.__init__(definition)
    definition.model = model
    return definition


def _processor(definition, model):
    # `_prepare_module_forward` only needs the model and the rotary resolution
    # state; skip the full processor setup so the test stays focused on replay.
    processor = AWQProcessor.__new__(AWQProcessor)
    processor.gptq_model = definition
    processor.model = model
    processor._rotary_lock = threading.Lock()
    processor._rotary_cache = {}
    processor._rotary_source_id = None
    return processor


def _fixture():
    model = _tiny_model()
    definition = _definition(model)
    processor = _processor(definition, model)
    assert [layer.attention_type for layer in model.model.layers] == [
        "full_attention",
        "sliding_window_attention",
    ]

    x = torch.randn(1, SEQ_LEN, model.config.hidden_size)
    position_ids = torch.arange(SEQ_LEN).unsqueeze(0)
    full = model.model.rotary_emb(x, position_ids)
    swa = model.model.swa_rotary_emb(x, position_ids)
    assert not torch.equal(full[0], swa[0])
    assert not torch.equal(full[1], swa[1])
    return model, definition, processor, x, position_ids, full, swa


def _assert_variant(actual, expected, label, variant, other_variant):
    assert torch.equal(actual[0], expected[0]), (
        f"AWQ replayed {label} with the {other_variant} cos, expected the {variant} one"
    )
    assert torch.equal(actual[1], expected[1]), (
        f"AWQ replayed {label} with the {other_variant} sin, expected the {variant} one"
    )


@pytest.mark.parametrize("packed_rows", [False, True], ids=["batched", "packed"])
def test_awq_replay_selects_mimo_rotary_variant_per_layer(packed_rows):
    model, definition, processor, x, position_ids, full, swa = _fixture()

    # AWQ usually replays packed `[tokens, hidden]` rows; the batched form is
    # the same code path before/after the batch promotion.
    replay_x = x[0] if packed_rows else x
    for layer in model.model.layers:
        attention = layer.self_attn
        _, prepared = processor._prepare_module_forward(
            replay_x,
            attention,
            {
                "position_embeddings": full,
                "position_ids": position_ids,
                "attention_mask": None,
            },
        )
        cos, sin = prepared["position_embeddings"]
        if layer.attention_type == "full_attention":
            # Full-attention layers keep the model-root rotary they always had.
            assert torch.equal(cos, full[0])
            assert torch.equal(sin, full[1])
        else:
            _assert_variant(
                (cos, sin),
                swa,
                layer.attention_type,
                "sliding-window",
                "full-attention",
            )
    # The definition opts out of the generic root-rotary rebuild so its hook can
    # supply the per-layer variant.
    assert MimoV2QModel.awq_preserve_explicit_position_embeddings is True


def test_awq_replay_uses_packed_positions_for_the_swa_rotary():
    model, definition, processor, x, position_ids, full, swa = _fixture()
    packed_positions = torch.tensor([[5, 6, 7, 8, 9, 10]])
    packed_expected = model.model.swa_rotary_emb(x, packed_positions)

    _, prepared = processor._prepare_module_forward(
        x[0],
        model.model.layers[1].self_attn,
        {
            # Captured from another sample; AWQ keeps the replay's own packed
            # positions under the processor's private key.
            "position_embeddings": full,
            "position_ids": position_ids[:, :3],
            _AWQ_ROTARY_POSITION_IDS: packed_positions,
            "attention_mask": None,
        },
    )

    cos, sin = prepared["position_embeddings"]
    assert torch.equal(cos, packed_expected[0])
    assert torch.equal(sin, packed_expected[1])
    assert not torch.equal(cos, full[0])


def test_gptq_replay_selects_mimo_rotary_variant_per_layer():
    model, definition, _, x, position_ids, full, swa = _fixture()
    captured = definition.capture_first_layer_input_kwargs(
        (x,),
        {
            "hidden_states": x,
            "position_ids": position_ids,
            "attention_mask": None,
            "position_embeddings": full,
        },
        torch.device("cpu"),
        {},
    )

    for layer in model.model.layers:
        prepared = definition.prepare_layer_replay_kwargs(
            layer,
            [x],
            {**captured, "position_ids": position_ids, "use_cache": False},
            torch.device("cpu"),
        )
        cos, sin = prepared["position_embeddings"]
        if layer.attention_type == "full_attention":
            assert torch.equal(cos, full[0])
            assert torch.equal(sin, full[1])
        else:
            _assert_variant(
                (cos, sin),
                swa,
                layer.attention_type,
                "sliding-window",
                "full-attention",
            )
