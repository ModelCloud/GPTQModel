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
from gptqmodel.models.ports.runtime.model_base import ModelBase
from gptqmodel_torch.init_state import mark_initialized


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
    mark_initialized(tensor)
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

    model = object.__new__(ModelBase)
    model.config = SimpleNamespace(initializer_range=0.02)
    attn = nn.MultiheadAttention(embed_dim=8, num_heads=2)
    loaded_weight = 0.123
    with torch.no_grad():
        attn.in_proj_weight.fill_(loaded_weight)
        attn.in_proj_bias.fill_(0.456)
    mark_initialized(attn.in_proj_weight)

    model._init_weights(attn)

    torch.testing.assert_close(attn.in_proj_weight, torch.full_like(attn.in_proj_weight, loaded_weight))
    torch.testing.assert_close(attn.in_proj_bias, torch.zeros_like(attn.in_proj_bias))


def test_nested_pretrained_model_in_plain_wrapper_uses_its_own_initializer():
    class Nested(ModelBase):
        def __init__(self):
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.empty(2))
            self.linear = nn.Linear(2, 2)
            self.seen = []

        def _init_weights(self, module):
            self.seen.append(module)
            if module is self:
                module.weight.data.fill_(4.0)
            elif isinstance(module, nn.Linear):
                module.weight.data.fill_(2.0)
                module.bias.data.fill_(3.0)

    class Wrapper(nn.Module):
        def __init__(self, nested):
            super().__init__()
            self.nested = nested
            self.linear = nn.Linear(2, 2)

    class Parent(ModelBase):
        def __init__(self):
            nn.Module.__init__(self)
            self.direct = Nested()
            self.wrapper = Wrapper(Nested())
            self.linear = nn.Linear(2, 2)
            self.seen = []

        def _init_weights(self, module):
            self.seen.append(module)
            if isinstance(module, nn.Linear):
                module.weight.data.fill_(1.0)
                module.bias.data.fill_(0.0)

    model = Parent()
    model.initialize_weights()

    for nested in (model.direct, model.wrapper.nested):
        torch.testing.assert_close(nested.weight, torch.full_like(nested.weight, 4.0))
        torch.testing.assert_close(nested.linear.weight, torch.full_like(nested.linear.weight, 2.0))
        torch.testing.assert_close(nested.linear.bias, torch.full_like(nested.linear.bias, 3.0))
        assert nested in nested.seen
        assert nested.linear in nested.seen
        assert nested not in model.seen
        assert nested.linear not in model.seen

    for linear in (model.linear, model.wrapper.linear):
        torch.testing.assert_close(linear.weight, torch.full_like(linear.weight, 1.0))
        torch.testing.assert_close(linear.bias, torch.full_like(linear.bias, 0.0))
    assert model.wrapper in model.seen
    assert model.wrapper.linear in model.seen


@pytest.mark.parametrize("missing", ["rope_type", "inv_freq"])
def test_generic_initializer_skips_incomplete_rotary_embedding(missing):
    from types import SimpleNamespace

    class IncompleteRotaryEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            if missing != "rope_type":
                self.rope_type = "default"
            if missing != "inv_freq":
                self.register_buffer("inv_freq", torch.zeros(2))
            self.register_buffer("original_inv_freq", torch.zeros(2))

        def compute_default_rope_parameters(self, config):
            raise AssertionError("incomplete rotary embedding must be skipped")

    model = object.__new__(ModelBase)
    model.config = SimpleNamespace(initializer_range=0.02)
    module = IncompleteRotaryEmbedding()

    model._init_weights(module)

    if missing != "inv_freq":
        torch.testing.assert_close(module.inv_freq, torch.zeros(2))
    torch.testing.assert_close(module.original_inv_freq, torch.zeros(2))


def test_generic_initializer_updates_complete_rotary_embedding():
    from types import SimpleNamespace

    class CompleteRotaryEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.rope_type = "default"
            self.register_buffer("inv_freq", torch.zeros(2))
            self.register_buffer("original_inv_freq", torch.zeros(2))

        def compute_default_rope_parameters(self, config):
            return torch.tensor([1.0, 2.0]), 1.0

    model = object.__new__(ModelBase)
    model.config = SimpleNamespace(initializer_range=0.02)
    module = CompleteRotaryEmbedding()

    model._init_weights(module)

    torch.testing.assert_close(module.inv_freq, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(module.original_inv_freq, torch.tensor([1.0, 2.0]))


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

    full = MiniMaxForCausalLM.load(
        None, config=config, state_dict={key: value.clone() for key, value in state_dict.items()}
    )
    key = prefix + missing_buffer
    expected_decay = state_dict.pop(key)
    partial = MiniMaxForCausalLM.load(None, config=config, state_dict=state_dict)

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
        model.save(checkpoint_dir, state_dict=state_dict, save_original_format=False)
        reloaded = RadioModel.load(checkpoint_dir).state_dict()

    for key, tensor in state_dict.items():
        assert torch.equal(reloaded[key], tensor), key
    if missing_key is not None:
        assert missing_key in reloaded


def test_cross_module_initializer_destination_tracking():
    from types import SimpleNamespace

    class NoDirectParamParent(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

    class DeclaredChildTargetParent(nn.Module):
        _init_target_attrs = ("proj.weight", "proj.bias")

        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.empty(4))
            self.proj = nn.Linear(4, 4)

    class ToyModel(ModelBase):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(initializer_range=0.02)
            self.no_direct = NoDirectParamParent()
            self.declared = DeclaredChildTargetParent()
            self.calls = []

        def _init_weights(self, module):
            super()._init_weights(module)
            self.calls.append(module)
            if isinstance(module, NoDirectParamParent):
                init.constant_(module.proj.weight, 0.25)
                init.constant_(module.proj.bias, -0.5)
            elif isinstance(module, DeclaredChildTargetParent):
                init.constant_(module.scale, 3.0)
                init.constant_(module.proj.weight, 0.75)
                init.constant_(module.proj.bias, -0.25)

    # 1. Parent with no direct parameters: missing child gets custom init, supplied sibling preserved.
    model = ToyModel()
    with torch.no_grad():
        model.no_direct.proj.bias.fill_(9.0)
    mark_initialized(model.no_direct.proj.bias)
    # 2. Fully loaded parent with a missing child declared in _init_target_attrs:
    # parent must not skip, missing child weight gets custom init (not generic normal), loaded tensors preserved.
    with torch.no_grad():
        model.declared.scale.fill_(5.0)
        model.declared.proj.bias.fill_(8.0)
    mark_initialized(model.declared.scale)
    mark_initialized(model.declared.proj.bias)

    model.initialize_weights()

    torch.testing.assert_close(model.no_direct.proj.weight, torch.full_like(model.no_direct.proj.weight, 0.25))
    torch.testing.assert_close(model.no_direct.proj.bias, torch.full_like(model.no_direct.proj.bias, 9.0))
    torch.testing.assert_close(model.declared.scale, torch.full_like(model.declared.scale, 5.0))
    torch.testing.assert_close(model.declared.proj.weight, torch.full_like(model.declared.proj.weight, 0.75))
    torch.testing.assert_close(model.declared.proj.bias, torch.full_like(model.declared.proj.bias, 8.0))
    assert model.declared in model.calls

    # 3. Incomplete parent (direct param missing) with a supplied child:
    # parent runs for its missing direct param while preserving supplied child tensors.
    model_incomplete = ToyModel()
    with torch.no_grad():
        model_incomplete.declared.proj.weight.fill_(6.0)
        model_incomplete.declared.proj.bias.fill_(7.0)
    mark_initialized(model_incomplete.declared.proj.weight)
    mark_initialized(model_incomplete.declared.proj.bias)

    model_incomplete.initialize_weights()

    torch.testing.assert_close(model_incomplete.declared.scale, torch.full_like(model_incomplete.declared.scale, 3.0))
    torch.testing.assert_close(
        model_incomplete.declared.proj.weight, torch.full_like(model_incomplete.declared.proj.weight, 6.0)
    )
    torch.testing.assert_close(
        model_incomplete.declared.proj.bias, torch.full_like(model_incomplete.declared.proj.bias, 7.0)
    )

    # 4. Fully loaded parent AND fully loaded declared child: parent is skipped without consuming RNG.
    model_complete = ToyModel()
    for param in model_complete.declared.parameters():
        mark_initialized(param)
    for param in model_complete.no_direct.parameters():
        mark_initialized(param)
    rng_before = torch.get_rng_state()
    model_complete.initialize_weights()
    assert model_complete.declared not in model_complete.calls
    assert torch.equal(torch.get_rng_state(), rng_before)


def test_nested_owner_with_declared_child_targets():
    from types import SimpleNamespace

    class DeclaredParent(nn.Module):
        _init_target_attrs = ("proj",)

        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.empty(2))
            self.proj = nn.Linear(2, 2)

    class NestedModel(ModelBase):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(initializer_range=0.02)
            self.block = DeclaredParent()
            self.seen = []

        def _init_weights(self, module):
            super()._init_weights(module)
            self.seen.append(module)
            if isinstance(module, DeclaredParent):
                init.constant_(module.scale, 4.0)
                init.constant_(module.proj.weight, 2.5)
                init.constant_(module.proj.bias, -1.5)

    class OuterModel(ModelBase):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(initializer_range=0.02)
            self.nested = NestedModel()
            self.seen = []

        def _init_weights(self, module):
            super()._init_weights(module)
            self.seen.append(module)

    outer = OuterModel()
    with torch.no_grad():
        outer.nested.block.scale.fill_(11.0)
        outer.nested.block.proj.bias.fill_(12.0)
    mark_initialized(outer.nested.block.scale)
    mark_initialized(outer.nested.block.proj.bias)

    outer.initialize_weights()

    assert outer.nested.block in outer.nested.seen
    assert outer.nested.block not in outer.seen
    torch.testing.assert_close(outer.nested.block.scale, torch.full_like(outer.nested.block.scale, 11.0))
    torch.testing.assert_close(outer.nested.block.proj.weight, torch.full_like(outer.nested.block.proj.weight, 2.5))
    torch.testing.assert_close(outer.nested.block.proj.bias, torch.full_like(outer.nested.block.proj.bias, 12.0))


def test_mamba_ssm_partial_load_missing_dt_proj_bias_only():
    from gptqmodel.models.ports.mamba_ssm import MambaConfig, MambaForCausalLM

    torch.manual_seed(80)
    config = MambaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        state_size=4,
        conv_kernel=4,
        expand=2,
    )
    model = MambaForCausalLM(config).eval()
    mixer = model.backbone.layers[0].mixer
    with torch.no_grad():
        mixer.A_log.fill_(-2.5)
        mixer.D.fill_(1.75)
        mixer.dt_proj.weight.fill_(0.25)

    state = {k: v.clone() for k, v in model.state_dict().items() if k != "backbone.layers.0.mixer.dt_proj.bias"}
    loaded = MambaForCausalLM.load(None, config=config, state_dict=state).eval()
    loaded_state = loaded.state_dict()

    for key, value in state.items():
        torch.testing.assert_close(loaded_state[key], value, atol=0, rtol=0)
    bias = loaded_state["backbone.layers.0.mixer.dt_proj.bias"]
    steps = torch.nn.functional.softplus(bias)
    assert torch.isfinite(bias).all()
    assert (steps >= config.time_step_floor - 1e-7).all()
    assert (steps <= config.time_step_max + 1e-6).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_loaded_parameter_guard_survives_rewrapping(device):
    from gptqmodel.weight_loader.tensors import init_on_device, set_module_tensor_to_device
    from gptqmodel_torch.init_state import is_initialized

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    module = nn.Module()
    source = nn.Parameter(torch.full((2, 3), 7.0))
    mark_initialized(source)
    with init_on_device("cpu"):
        module.register_parameter("weight", source)
    assert is_initialized(module.weight)
    set_module_tensor_to_device(module, "weight", device, value=source.detach())
    assert module.weight is not source
    assert is_initialized(module.weight)
    init.zeros_(module.weight)
    torch.testing.assert_close(module.weight.cpu(), torch.full((2, 3), 7.0))
    assert not is_initialized(module.state_dict()["weight"])
