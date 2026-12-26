# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for MuseGlimmer decoder-layer replay kwargs."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.definitions.muse_glimmer import MuseGlimmerQModel
from gptqmodel.models.ports.native.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerTextConfig,
)
from gptqmodel.models.ports.native.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextModel,
    create_causal_mask,
    create_sliding_window_causal_mask,
)
from gptqmodel.utils.inspect import bound_forward_argument


def _tiny_text_config() -> MuseGlimmerTextConfig:
    config = MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=[
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
        sliding_window=2,
        bos_token_id=1,
        eos_token_id=2,
        rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
    )
    config._attn_implementation = "eager"
    return config


def _replay_model(
    model: MuseGlimmerTextModel,
    qmodel: MuseGlimmerQModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
):
    captured = {}
    device = torch.device("cpu")

    def capture_first_layer(module, args, kwargs):
        captured["hidden_states"] = args[0].detach().clone()
        captured["attention_mask"] = bound_forward_argument(module, args, kwargs, "attention_mask")
        captured["position_ids"] = bound_forward_argument(module, args, kwargs, "position_ids")
        layer_input_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("hidden_states", "attention_mask", "position_ids")
        }
        layer_input_kwargs = qmodel.capture_first_layer_input_kwargs(
            args=args,
            kwargs=kwargs,
            batch_device=device,
            layer_input_kwargs=layer_input_kwargs,
        )
        layer_input_kwargs = qmodel.capture_layer_type_replay_kwargs(
            args=args,
            kwargs=kwargs,
            batch_device=device,
            layer_input_kwargs=layer_input_kwargs,
        )
        captured["layer_input_kwargs"] = layer_input_kwargs

    handle = model.layers[0].register_forward_pre_hook(capture_first_layer, with_kwargs=True)
    qmodel.begin_input_capture_example(
        {"input_ids": input_ids, "attention_mask": attention_mask},
        device,
    )
    try:
        with torch.inference_mode():
            dense_output = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
    finally:
        handle.remove()
        qmodel.end_input_capture_example()

    hidden_states = captured["hidden_states"]
    replay_kwargs_by_layer = []
    with torch.inference_mode():
        for layer in model.layers:
            additional_inputs = dict(captured["layer_input_kwargs"])
            additional_inputs["attention_mask"] = captured["attention_mask"]
            if captured["position_ids"] is not None:
                additional_inputs["position_ids"] = captured["position_ids"]
            additional_inputs["use_cache"] = False
            replay_kwargs = qmodel.prepare_layer_replay_kwargs(
                layer=layer,
                layer_input=[hidden_states],
                additional_inputs=additional_inputs,
                target_device=device,
            )
            replay_kwargs_by_layer.append(replay_kwargs)
            hidden_states = layer(hidden_states, **replay_kwargs)
        replay_output = model.norm(hidden_states)

    return dense_output, replay_output, replay_kwargs_by_layer


def test_muse_glimmer_port_layer_replay_matches_dense_forward():
    torch.manual_seed(0)
    model = MuseGlimmerTextModel(_tiny_text_config()).eval()

    root = nn.Module()
    root.model = nn.Module()
    root.model.language_model = model
    root.config = SimpleNamespace(text_config=model.config)

    qmodel = object.__new__(MuseGlimmerQModel)
    nn.Module.__init__(qmodel)
    qmodel.model = root

    input_ids = torch.tensor([[1, 3, 4, 5, 6, 7], [1, 8, 9, 10, 11, 12]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]], dtype=torch.long)

    dense_output, replay_output, replay_kwargs_by_layer = _replay_model(model, qmodel, input_ids, attention_mask)
    torch.testing.assert_close(replay_output, dense_output, rtol=0, atol=0)

    # Sliding-window layers must get the sliding mask and RoPE embeddings; the
    # full-attention NoPE layer gets a full causal mask and no rotary tuple.
    for layer_index in range(3):
        assert replay_kwargs_by_layer[layer_index]["position_embeddings"] is not None
    assert replay_kwargs_by_layer[3]["position_embeddings"] is None

    def masked_entries(mask):
        if torch.is_floating_point(mask):
            return (mask < 0).sum().item()
        return (~mask).sum().item()

    sliding_masked = masked_entries(replay_kwargs_by_layer[0]["attention_mask"])
    full_masked = masked_entries(replay_kwargs_by_layer[3]["attention_mask"])
    assert sliding_masked > full_masked


@pytest.mark.parametrize("layer_index", [0, 3])
def test_muse_glimmer_port_layer_replay_kwargs_match_layer_signature(layer_index):
    torch.manual_seed(0)
    model = MuseGlimmerTextModel(_tiny_text_config()).eval()
    layer = model.layers[layer_index]

    root = nn.Module()
    root.model = nn.Module()
    root.model.language_model = model
    root.config = SimpleNamespace(text_config=model.config)

    qmodel = object.__new__(MuseGlimmerQModel)
    nn.Module.__init__(qmodel)
    qmodel.model = root

    hidden_states = model.token_embedding(torch.tensor([[1, 3, 4, 5]]))
    position_ids = torch.arange(hidden_states.shape[1]).unsqueeze(0)
    replay_kwargs = qmodel.prepare_layer_replay_kwargs(
        layer=layer,
        layer_input=[hidden_states],
        additional_inputs={
            "attention_mask": None,
            "position_ids": position_ids,
            "use_cache": False,
        },
        target_device=torch.device("cpu"),
    )
    kind = model.config.layer_types[layer_index]
    builder = create_sliding_window_causal_mask if kind == "sliding_attention" else create_causal_mask
    attention_mask = builder(
        config=model.config,
        inputs_embeds=hidden_states,
        attention_mask=None,
        cache=None,
        position_ids=position_ids,
        layer_idx=layer_index,
    )
    position_embeddings = (
        model.rotary_emb(hidden_states, position_ids) if model.config.layer_rope_theta[layer_index] else None
    )
    with torch.inference_mode():
        expected = layer(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=None,
        )
        actual = layer(hidden_states, **replay_kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
