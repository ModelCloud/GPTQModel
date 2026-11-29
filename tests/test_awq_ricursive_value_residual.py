# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Calibration replay must restore Ricursive's layer-0 value residual.

``RicursiveModel.forward`` seeds ``value_residual`` from the (scaled) input
embeddings and passes it to every decoder layer positionally. The cached
calibration replay keeps only positional ``hidden_states``, so without a
definition hook the replayed attention receives ``value_residual=None`` and
``v_proj`` reads the current hidden state instead of the layer-0 residual.
Nothing raises: AWQ just scores the wrong block and emits a wrong scale.

The residual is exactly the embedding lookup of the same token rows, so the
definition keeps the token ids and rebuilds the residual at replay time.
"""

import torch
from ricursive_test_utils import make_model
from torch import nn

from gptqmodel.models.base import BaseQModel
from gptqmodel.models.definitions.llama import LlamaQModel
from gptqmodel.models.definitions.ricursive import RicursiveQModel


def _wrapper(model):
    wrapper = RicursiveQModel.__new__(RicursiveQModel)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    return wrapper


def _capture_layer0(model, input_ids=None, inputs_embeds=None):
    """Run one native forward and keep layer 0's inputs plus attention/v_proj inputs."""

    layer = model.model.layers[0]
    captured = {}
    attention = {}
    v_proj = {}

    def record_layer(module, args, kwargs):
        captured["args"] = args
        captured["kwargs"] = dict(kwargs)

    def record_attention(module, args, kwargs):
        attention["hidden_states"] = args[0]
        attention["value_residual"] = kwargs.get("value_residual")

    def record_v_proj(module, args):
        v_proj["input"] = args[0]

    handles = [
        layer.register_forward_pre_hook(record_layer, with_kwargs=True),
        layer.self_attn.register_forward_pre_hook(record_attention, with_kwargs=True),
        layer.self_attn.v_proj.register_forward_pre_hook(record_v_proj),
    ]
    try:
        with torch.inference_mode():
            if inputs_embeds is not None:
                model(inputs_embeds=inputs_embeds, use_cache=False)
            else:
                model(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return layer, captured, attention, v_proj


def _capture_and_replay_layer0(
    model, input_ids=None, *, use_value_residual=True, inputs_embeds=None
):
    """Capture layer 0 exactly like the calibration hook and replay it like the looper."""

    layer, captured, native, native_v_proj = _capture_layer0(
        model, input_ids, inputs_embeds=inputs_embeds
    )
    wrapper = _wrapper(model)

    positional = wrapper.capture_first_layer_positional_inputs(
        captured["args"], captured["kwargs"], torch.device("cpu")
    )
    # The capture stage exposes the raw calibration example here before the
    # first-layer hook runs; the definition reads `input_ids` from it.
    example = {}
    if inputs_embeds is not None:
        example["inputs_embeds"] = inputs_embeds
    else:
        example["input_ids"] = input_ids
    wrapper.begin_input_capture_example(
        example=example, batch_device=torch.device("cpu")
    )
    try:
        replay_kwargs = wrapper.capture_first_layer_input_kwargs(
            captured["args"], captured["kwargs"], torch.device("cpu"), {}
        )
    finally:
        wrapper.end_input_capture_example()
    if use_value_residual:
        # The provenance needed to rebuild the residual must be captured: the
        # token ids when the model embeds them, otherwise the exact residual.
        assert torch.is_tensor(replay_kwargs.get("input_ids")) or torch.is_tensor(
            replay_kwargs.get("value_residual")
        )
    additional = wrapper.prepare_layer_replay_kwargs(
        layer, positional, replay_kwargs, torch.device("cpu")
    )
    # `ForwardExecutor` re-adds the mask/positions captured separately from the
    # layer kwargs; without them layer 0's sliding attention has no rotary data.
    replay_inputs = {
        "attention_mask": captured["kwargs"].get("attention_mask"),
        "position_ids": captured["kwargs"].get("position_ids"),
    }
    replay_inputs.update(additional)

    replayed = {}

    def record_attention(module, args, kwargs):
        replayed["value_residual"] = kwargs.get("value_residual")

    def record_v_proj(module, args):
        replayed["v_proj_input"] = args[0]

    handles = [
        layer.self_attn.register_forward_pre_hook(record_attention, with_kwargs=True),
        layer.self_attn.v_proj.register_forward_pre_hook(record_v_proj),
    ]
    try:
        with torch.inference_mode():
            # This is the call `ForwardExecutor` makes: cached positional inputs
            # plus `prepare_layer_replay_kwargs` output.
            layer(*positional, **replay_inputs)
    finally:
        for handle in handles:
            handle.remove()
    return layer, captured, native, native_v_proj, replayed


def test_layer_replay_restores_value_residual_and_v_proj_input():
    torch.manual_seed(0)
    model = make_model()
    input_ids = torch.randint(2, 60, (1, 8), generator=torch.Generator().manual_seed(3))

    _layer, _captured, native, native_v_proj, replayed = _capture_and_replay_layer0(model, input_ids)

    assert native["value_residual"] is not None
    assert replayed["value_residual"] is not None, (
        "the cached layer replay dropped Ricursive's positional value_residual; "
        "attention then reads the current hidden state for v_proj"
    )
    torch.testing.assert_close(
        replayed["value_residual"], native["value_residual"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        replayed["v_proj_input"], native_v_proj["input"], rtol=0, atol=0
    )


def test_awq_attention_block_replay_rebuilds_value_residual():
    """The AWQ module replay hook must supply the same residual for attention."""

    torch.manual_seed(0)
    model = make_model()
    input_ids = torch.randint(2, 60, (1, 8), generator=torch.Generator().manual_seed(3))
    layer, _captured, native, native_v_proj = _capture_layer0(model, input_ids)

    wrapper = _wrapper(model)
    replayed = {}

    def record_v_proj(module, args):
        replayed["input"] = args[0]

    handle = layer.self_attn.v_proj.register_forward_pre_hook(record_v_proj)
    try:
        with torch.inference_mode():
            x, kwargs = wrapper.awq_module_replay_inputs(
                layer.self_attn,
                native["hidden_states"],
                {"input_ids": input_ids, "position_ids": _captured["kwargs"]["position_ids"]},
            )
            layer.self_attn(x, **kwargs)
    finally:
        handle.remove()

    assert kwargs.get("value_residual") is not None, (
        "AWQ attention replay ran without the layer-0 value residual"
    )
    torch.testing.assert_close(replayed["input"], native_v_proj["input"], rtol=0, atol=0)


def test_value_residual_disabled_replays_without_one():
    """Without `use_valres` replay must not invent a residual."""

    torch.manual_seed(0)
    model = make_model(use_valres=False)
    input_ids = torch.randint(2, 60, (1, 8), generator=torch.Generator().manual_seed(3))

    _layer, _captured, native, native_v_proj, replayed = _capture_and_replay_layer0(
        model, input_ids, use_value_residual=False
    )

    assert native["value_residual"] is None
    assert replayed["value_residual"] is None
    torch.testing.assert_close(
        replayed["v_proj_input"], native_v_proj["input"], rtol=0, atol=0
    )


def test_inputs_embeds_calibration_keeps_the_captured_residual():
    """`inputs_embeds` overrides the token lookup, so keep the exact residual."""

    torch.manual_seed(0)
    model = make_model()
    inputs_embeds = torch.randn(
        1, 8, model.config.hidden_size, generator=torch.Generator().manual_seed(5)
    )

    _layer, _captured, native, native_v_proj, replayed = _capture_and_replay_layer0(
        model, inputs_embeds=inputs_embeds
    )

    assert native["value_residual"] is not None
    assert replayed["value_residual"] is not None
    torch.testing.assert_close(
        replayed["value_residual"], native["value_residual"], rtol=0, atol=0
    )
    torch.testing.assert_close(
        replayed["v_proj_input"], native_v_proj["input"], rtol=0, atol=0
    )


def test_non_ricursive_models_keep_base_replay_contract():
    """The fix must stay scoped to the Ricursive definition."""

    assert LlamaQModel.capture_first_layer_input_kwargs is BaseQModel.capture_first_layer_input_kwargs
    assert LlamaQModel.prepare_layer_replay_kwargs is BaseQModel.prepare_layer_replay_kwargs
    assert LlamaQModel.awq_module_replay_inputs is BaseQModel.awq_module_replay_inputs

    hidden_states = torch.randn(1, 4, 8)
    residual = torch.randn(1, 4, 8)
    captured = LlamaQModel.capture_first_layer_positional_inputs(
        None, (hidden_states, residual), {}, torch.device("cpu")
    )
    assert len(captured) == 1 and captured[0] is hidden_states

    class _Attention(nn.Module):
        def forward(self, hidden_states, value_residual=None):
            return hidden_states

    input_ids = torch.zeros(1, 4, dtype=torch.long)
    out_x, out_kwargs = LlamaQModel.awq_module_replay_inputs(
        None, _Attention(), hidden_states, {"input_ids": input_ids}
    )
    assert out_x is hidden_states
    assert set(out_kwargs) == {"input_ids"}
    assert out_kwargs["input_ids"] is input_ids
