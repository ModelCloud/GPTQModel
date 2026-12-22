# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned guarded initializers used by port ``_init_weights``."""

import tempfile

import pytest
import torch
import transformers.initialization as framework_init
from torch import nn

from gptqmodel.models.ports.native.minimax.configuration_minimax import MiniMaxConfig
from gptqmodel.models.ports.native.minimax.modeling_minimax import MiniMaxForCausalLM
from gptqmodel.models.ports.native.radio.modeling_radio import RadioConfig, RadioModel
from gptqmodel.models.ports.runtime import initialization as init
from gptqmodel.models.ports.runtime.model_base import PreTrainedModel


CASES = {
    "uniform_": (torch.empty(4, 4), {}),
    "normal_": (torch.empty(4, 4), {"std": 0.5}),
    "constant_": (torch.empty(4, 4), {"val": 0.25}),
    "ones_": (torch.empty(4, 4), {}),
    "zeros_": (torch.empty(4, 4), {}),
    "eye_": (torch.empty(4, 4), {}),
    "dirac_": (torch.empty(8, 4, 2, 2), {}),
    "xavier_uniform_": (torch.empty(4, 4), {}),
    "xavier_normal_": (torch.empty(8, 4), {}),
    "kaiming_uniform_": (torch.empty(8, 4), {"a": 0.1}),
    "kaiming_normal_": (torch.empty(8, 4), {"nonlinearity": "relu"}),
    "trunc_normal_": (torch.empty(8, 4), {"std": 0.5}),
    "orthogonal_": (torch.empty(8, 8), {}),
    "sparse_": (torch.empty(8, 8), {"sparsity": 0.5}),
    "lecun_normal_": (torch.empty(16, 16), {}),
    "default_flax_embed_init_": (torch.empty(16, 16), {}),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_the_framework_initializer(name):
    shape, kwargs = CASES[name]
    torch.manual_seed(1234)
    expected = getattr(framework_init, name)(shape.clone(), **kwargs)
    torch.manual_seed(1234)
    actual = getattr(init, name)(shape.clone(), **kwargs)
    assert torch.equal(actual, expected), name


def test_copy_matches_the_framework():
    source = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    expected = framework_init.copy_(torch.zeros(4, 4), source)
    actual = init.copy_(torch.zeros(4, 4), source)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_loaded_parameter_is_never_overwritten(name):
    shape, kwargs = CASES[name]
    tensor = torch.full(shape.shape, 7.0)
    tensor._is_hf_initialized = True
    getattr(init, name)(tensor, **kwargs)
    assert torch.equal(tensor, torch.full(shape.shape, 7.0)), name


def test_torch_init_functions_are_snapshotted():
    # A process-wide ``torch.nn.init`` swap must not affect the snapshot.
    original = init.TORCH_INIT_FUNCTIONS["normal_"]
    torch.nn.init.normal_ = lambda *args, **kwargs: None
    try:
        assert init.TORCH_INIT_FUNCTIONS["normal_"] is original
    finally:
        torch.nn.init.normal_ = original


def test_multihead_attention_partial_load_keeps_loaded_tensors():
    from types import SimpleNamespace

    model = object.__new__(PreTrainedModel)
    model.config = SimpleNamespace(initializer_range=0.02)
    attention = nn.MultiheadAttention(embed_dim=8, num_heads=2)
    loaded_weight = 0.123
    with torch.no_grad():
        attention.in_proj_weight.fill_(loaded_weight)
        attention.in_proj_bias.fill_(0.456)
    attention.in_proj_weight._is_hf_initialized = True

    model._init_weights(attention)

    torch.testing.assert_close(attention.in_proj_weight, torch.full_like(attention.in_proj_weight, loaded_weight))
    torch.testing.assert_close(attention.in_proj_bias, torch.zeros_like(attention.in_proj_bias))


@pytest.mark.parametrize("missing_buffer", ["query_decay", "key_decay", "diagonal_decay"])
def test_minimax_partial_load_rebuilds_decay_from_checkpoint_slope(missing_buffer):
    config = MiniMaxConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_local_experts=2,
        block_size=3,
    )
    state_dict = MiniMaxForCausalLM(config).state_dict()
    prefix = "model.layers.1.self_attn."
    slope = torch.tensor([0.25, 0.5]).view(2, 1, 1)
    state_dict[prefix + "slope_rate"] = slope.clone()
    offsets = torch.arange(config.block_size)
    state_dict[prefix + "query_decay"] = (-slope * (offsets[:, None] + 1)).exp()
    state_dict[prefix + "key_decay"] = (-slope * offsets.flip(0)[:, None]).exp()
    relative_offsets = offsets[:, None] - offsets
    state_dict[prefix + "diagonal_decay"] = (-slope * relative_offsets).exp().tril().unsqueeze(0)

    full = MiniMaxForCausalLM.from_pretrained(
        None, config=config, state_dict={key: value.clone() for key, value in state_dict.items()}
    )
    key = prefix + missing_buffer
    expected_decay = state_dict.pop(key)
    partial = MiniMaxForCausalLM.from_pretrained(None, config=config, state_dict=state_dict)

    torch.testing.assert_close(partial.get_buffer(prefix + "slope_rate"), slope, rtol=0, atol=0)
    torch.testing.assert_close(partial.get_buffer(key), expected_decay, rtol=0, atol=0)
    input_ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.inference_mode():
        torch.testing.assert_close(partial(input_ids, use_cache=False).logits, full(input_ids, use_cache=False).logits)


@pytest.mark.parametrize(
    "missing_key",
    [
        None,
        "embeddings.position_embedding",
        "embeddings.cls_register_token",
    ],
)
def test_radio_partial_load_preserves_supplied_patch_embeddings(missing_key):
    torch.manual_seed(41)
    model = RadioModel(
        RadioConfig(
            hidden_size=32,
            num_attention_heads=4,
            num_hidden_layers=2,
            image_size=32,
            patch_size=8,
            max_img_size=32,
        )
    )
    state_dict = model.state_dict()
    if missing_key is not None:
        state_dict.pop(missing_key)

    with tempfile.TemporaryDirectory() as checkpoint_dir:
        model.save_pretrained(checkpoint_dir, state_dict=state_dict, save_original_format=False)
        reloaded = RadioModel.from_pretrained(checkpoint_dir).state_dict()

    for key, tensor in state_dict.items():
        assert torch.equal(reloaded[key], tensor), key
    if missing_key is not None:
        assert missing_key in reloaded
