# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import DtypeConfig, GPTQModel, PlacementConfig, RuntimeConfig
from gptqmodel.utils.backend_config import resolve_backend_config
from gptqmodel.utils.kernel import KernelConfig


def test_dtype_config_required_for_dtypes(tmp_path):
    with pytest.raises(TypeError, match="DtypeConfig"):
        GPTQModel.load(tmp_path, dtypes=torch.float16)


def test_kernel_and_runtime_compose():
    _, policy = resolve_backend_config(
        "auto", KernelConfig(cpu_bf16x3_matmul=False), RuntimeConfig(cpu_workers=2),
    )
    assert policy.cpu_workers == 2
    assert policy.cpu_bf16x3_matmul is False


def test_mixed_dense_forward_and_reload(tmp_path):
    from test_resave_preserves_checkpoint_dtypes_4379 import _save_tokenizer, _tiny_source

    from gptqmodel import DtypeConfig

    source = _tiny_source(tmp_path / "source")
    policy = DtypeConfig(
        compute=torch.bfloat16, weights=torch.float16,
        dynamic={"model.layers.*.input_layernorm": torch.float32, "lm_head": torch.float32},
    )
    wrapped = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=policy)
    model = wrapped.model
    assert model.dtype == torch.bfloat16
    assert model.model.layers[0].self_attn.q.weight.dtype == torch.float16
    assert model.model.layers[0].input_layernorm.weight.dtype == torch.float32
    assert model.lm_head.weight.dtype == torch.float32
    assert wrapped.dtypes.for_module("lm_head") == torch.float32
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        logits = model(ids).logits
        assert torch.isfinite(logits).all()
    wrapped.save(tmp_path / "saved")
    _save_tokenizer(tmp_path / "saved")
    restored = GPTQModel.load(tmp_path / "saved", placement=PlacementConfig(device="cpu"), dtypes=policy)
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(ids).logits, logits, rtol=0, atol=0)


def test_compute_only_preserves_dense_checkpoint_storage(tmp_path):
    from test_resave_preserves_checkpoint_dtypes_4379 import _tiny_source

    from gptqmodel import DtypeConfig

    source = _tiny_source(tmp_path / "source")
    loaded = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert loaded.model.lm_head.weight.dtype == torch.bfloat16
    assert loaded.model.dtype == torch.float32
    assert loaded.model(torch.tensor([[1, 2, 3]])).logits.dtype == torch.float32


def test_plan_protects_exact_storage_and_ties():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    model.all_tied_weights_keys = {"1.weight": "0.weight"}
    with pytest.raises(ValueError, match="tied"):
        DtypePlan.resolve(model, DtypeConfig(dynamic={"0": torch.float16}), torch.float32)
    model.all_tied_weights_keys = {}
    model[0].CHECKPOINT_EXACT_DTYPE_PARAMETERS = ("weight",)
    plan = DtypePlan.resolve(model, DtypeConfig(weights=torch.float16), torch.float32)
    assert plan.for_module("0") == torch.float32
    assert plan.for_module("1") == torch.float16
    with pytest.raises(ValueError, match="no eligible"):
        DtypePlan.resolve(model, DtypeConfig(dynamic={"missing": torch.float16}), torch.float32)


def test_invalid_dtype_controls(tmp_path):
    from gptqmodel import DtypeConfig

    with pytest.raises(TypeError, match="DtypeConfig"):
        GPTQModel.load(tmp_path, dtype=torch.bfloat16, dtypes=DtypeConfig())
    for kwargs in ({"weights": torch.int8}, {"compute": "fp16"}, {"dynamic": {"lm_head": None}}):
        with pytest.raises(TypeError):
            DtypeConfig(**kwargs)


def test_packed_float_budget_uses_storage_width():
    from gptqmodel.weight_loader import Placement

    model = torch.nn.Linear(4, 4, bias=False, device="meta").to(torch.float8_e4m3fn)
    assert Placement.budget({"cpu": 16}).bind(model, dtype=torch.bfloat16).is_bound


def test_typed_backend_owns_its_tuning():
    from gptqmodel import EXL3CUDAConfig, ParoCUDAConfig

    assert EXL3CUDAConfig(tile_batch=2).to_kernel_config().exl3_tile_batch == 2
    assert ParoCUDAConfig(rotate_autotune=False).to_kernel_config().paro_rotate_autotune is False
    with pytest.raises(TypeError):
        RuntimeConfig(cpu_bf16x3_matmul=False)


def test_storage_is_not_rounded_through_compute(tmp_path):
    from safetensors.torch import load_file, save_file
    from test_resave_preserves_checkpoint_dtypes_4379 import _tiny_source

    from gptqmodel import DtypeConfig

    source = _tiny_source(tmp_path / "source")
    file = source / "model.safetensors"
    tensors = load_file(file)
    weight = tensors["lm_head.weight"].float() + 0.000123
    tensors["lm_head.weight"] = weight
    save_file(tensors, file)
    policy = DtypeConfig(compute=torch.bfloat16, dynamic={"lm_head": torch.float32})
    loaded = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=policy)
    torch.testing.assert_close(loaded.model.lm_head.weight, weight, atol=0, rtol=0)
    with pytest.raises(TypeError, match="DtypeConfig"):
        GPTQModel.load(source, placement=PlacementConfig(device="cpu"), **{"dtype": torch.bfloat16})


@pytest.mark.parametrize("stored", ["embed.weight", "head.weight"])
def test_tied_checkpoint_infers_shared_storage(stored):
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(8, 4)
    model.head = torch.nn.Linear(4, 8, bias=False)
    model.head.weight = model.embed.weight
    model.all_tied_weights_keys = {"head.weight": "embed.weight"}
    state = {stored: model.embed.weight.half()}
    plan = DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)
    assert plan.for_module("embed") == plan.for_module("head") == torch.float16
    state["head.weight" if stored == "embed.weight" else "embed.weight"] = model.embed.weight
    with pytest.raises(ValueError, match="tied"):
        DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)


def test_installed_plan_reports_all_shared_tensor_names():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(8, 4)
    model.head = torch.nn.Linear(4, 8, bias=False)
    model.head.weight = model.embed.weight
    model.all_tied_weights_keys = {"head.weight": "embed.weight"}
    shared = torch.arange(4)
    model.register_buffer("positions", shared)
    model.register_buffer("positions_alias", shared)
    plan = DtypePlan.resolve(model, DtypeConfig(weights=torch.float16), torch.float32)
    model.half()
    plan.install(model)

    assert model.head.weight is model.embed.weight
    assert model.dtypes.for_module("head") == model.dtypes.for_module("embed") == torch.float16
    assert model.dtypes.for_tensor("positions_alias") == model.dtypes.for_tensor("positions") == torch.int64
    assert model.head(model.embed(torch.tensor([1]))).dtype == torch.float32


@pytest.mark.parametrize("storage,compute,bias", [
    (torch.float16, torch.float32, True),
    (torch.bfloat16, torch.float16, False),
])
def test_layernorm_keeps_checkpoint_storage(storage, compute, bias):
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(torch.nn.LayerNorm((2, 4), eps=0.002, bias=bias, dtype=compute)).eval()
    state = {"0.weight": torch.randn(2, 4, dtype=storage)}
    if bias:
        state["0.bias"] = torch.randn(2, 4, dtype=storage)
    plan = DtypePlan.resolve(model, DtypeConfig(), compute, state)
    assert plan.for_module("0") == storage
    model.load_state_dict(state, assign=True)
    plan.install(model)
    x = torch.randn(3, 2, 4, dtype=compute)
    expected = torch.nn.functional.layer_norm(
        x, (2, 4), state["0.weight"].to(compute), state["0.bias"].to(compute) if bias else None, 0.002
    )
    torch.testing.assert_close(model(x), expected)
    assert not model[0].training
    assert all(p.dtype == storage for p in model.parameters())


def test_custom_layernorm_rejects_unsupported_storage():
    from gptqmodel import DtypeConfig, DtypePlan

    class CustomNorm(torch.nn.LayerNorm):
        pass

    model = torch.nn.Sequential(CustomNorm(4))
    with pytest.raises(ValueError, match="layer normalization"):
        DtypePlan.resolve(model, DtypeConfig(dynamic={"0": torch.float16}), torch.float32)


@pytest.mark.parametrize("kind", [torch.nn.Linear, torch.nn.LayerNorm])
@pytest.mark.parametrize("weight_dtype,bias_dtype", [
    (torch.float16, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.bfloat16, torch.float16),
])
def test_independent_bias_storage(kind, weight_dtype, bias_dtype):
    from gptqmodel import DtypeConfig, DtypePlan

    module = kind(4, 4) if kind is torch.nn.Linear else kind(4)
    model = torch.nn.Sequential(module)
    state = {
        "0.weight": torch.randn_like(module.weight, dtype=weight_dtype),
        "0.bias": torch.randn_like(module.bias, dtype=bias_dtype),
    }
    plan = DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)
    assert plan.for_tensor("0.weight") == weight_dtype
    assert plan.for_tensor("0.bias") == bias_dtype
    model.load_state_dict(state, assign=True)
    plan.install(model)
    x = torch.randn(3, 4)
    weight, bias = state["0.weight"].float(), state["0.bias"].float()
    expected = (torch.nn.functional.linear(x, weight, bias) if kind is torch.nn.Linear
                else torch.nn.functional.layer_norm(x, (4,), weight, bias))
    torch.testing.assert_close(model(x), expected)
    assert model[0].bias.dtype == bias_dtype


def test_dynamic_conversion_overrides_checkpoint_bias():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    config = DtypeConfig(dynamic={"0": torch.bfloat16})
    plan = DtypePlan.resolve(model, config, torch.float32, model.state_dict())
    assert plan.for_tensor("0.weight") == plan.for_tensor("0.bias") == torch.bfloat16


@pytest.mark.parametrize("kind", [torch.nn.Linear, torch.nn.LayerNorm])
def test_dtype_install_preserves_shared_module_and_hooks(kind):
    from gptqmodel import DtypeConfig, DtypePlan

    layer = kind(4, 4) if kind is torch.nn.Linear else kind(4)
    model = torch.nn.Module()
    model.first = model.second = layer
    calls = []

    def record(module, inputs, output):
        calls.append(module)

    handle = layer.register_forward_hook(record)
    plan = DtypePlan.resolve(model, DtypeConfig(dynamic={"first": torch.float16}), torch.float32)
    model.half()
    plan.install(model)

    x = torch.randn(2, 4)
    expected = model.first(x)
    assert calls == [layer]
    assert model.first is model.second is layer
    handle.remove()
    torch.testing.assert_close(model.second(x), expected)
    assert calls == [layer]


def test_dynamic_rule_can_select_shared_layer_by_second_name():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Module()
    model.first = model.second = torch.nn.Linear(4, 4)
    config = DtypeConfig(dynamic={"second": torch.float16})
    plan = DtypePlan.resolve(model, config, torch.float32)
    for slot in ("weight", "bias"):
        assert plan.for_tensor(f"first.{slot}") == plan.for_tensor(f"second.{slot}") == torch.float16
    conflict = DtypeConfig(dynamic={"first": torch.float32, "second": torch.float16})
    with pytest.raises(ValueError, match="shared"):
        DtypePlan.resolve(model, conflict, torch.float32)
    model.half()
    plan.install(model)
    assert not model.first._forward_hooks
    assert model.second(torch.randn(2, 4)).dtype == torch.float32


def test_shared_layer_infers_checkpoint_from_either_name():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Module()
    model.first = model.second = torch.nn.Linear(4, 4)
    state = {"second.weight": model.second.weight.half(), "first.bias": model.first.bias.bfloat16()}
    plan = DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)
    for name in ("first", "second"):
        assert plan.for_module(name) == torch.float16
        assert plan.for_tensor(f"{name}.bias") == torch.bfloat16
    state["first.weight"] = model.first.weight
    with pytest.raises(ValueError, match="shared"):
        DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)


@pytest.mark.parametrize("slot", ["weight", "bias"])
@pytest.mark.parametrize("stored", ["0", "1"])
def test_implicit_parameter_ties(slot, stored):
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    parameter = getattr(model[0], slot)
    setattr(model[1], slot, parameter)
    state = {f"{stored}.{slot}": parameter.half()}
    if slot == "weight":
        state.update({"0.bias": model[0].bias, "1.bias": model[1].bias})
    plan = DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)
    for index in range(2):
        assert plan.for_tensor(f"{index}.{slot}") == torch.float16
        other = "weight" if slot == "bias" else "bias"
        assert plan.for_tensor(f"{index}.{other}") == torch.float32
    state[f"{1 - int(stored)}.{slot}"] = parameter
    with pytest.raises(ValueError, match="tied"):
        DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)
    with pytest.raises(ValueError, match="tied"):
        DtypePlan.resolve(model, DtypeConfig(dynamic={"0": torch.float16}), torch.float32)


def test_independent_meta_parameters_do_not_imply_a_tie():
    from gptqmodel import DtypeConfig, DtypePlan

    with torch.device("meta"):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    config = DtypeConfig(dynamic={"0": torch.float16})
    plan = DtypePlan.resolve(model, config, torch.float32)
    assert plan.for_module("0") == torch.float16
    assert plan.for_module("1") == torch.float32


@pytest.mark.parametrize("stored", [0, 1, 2])
@pytest.mark.parametrize("kind", ["chain", "cycle", "mixed"])
def test_transitive_ties_resolve_from_any_saved_copy(stored, kind):
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(*(torch.nn.Linear(4, 4, bias=False) for _ in range(3)))
    ties = {"2.weight": "1.weight"}
    if kind == "mixed":
        model[1].weight = model[0].weight
        ties = {"1.weight": "2.weight"}
    else:
        ties["1.weight"] = "0.weight"
        if kind == "cycle":
            ties["0.weight"] = "2.weight"
    model.all_tied_weights_keys = ties
    state = {f"{stored}.weight": model[stored].weight.half()}
    plan = DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)
    assert all(plan.for_module(str(i)) == torch.float16 for i in range(3))

    state[f"{(stored + 1) % 3}.weight"] = model[0].weight
    with pytest.raises(ValueError, match="tied"):
        DtypePlan.resolve(model, DtypeConfig(), torch.float32, state)


def test_dynamic_rules_are_immutable_and_reusable():
    from copy import deepcopy
    from dataclasses import asdict, replace

    from gptqmodel import DtypeConfig

    rules = {"head": torch.float16, "*": torch.bfloat16}
    config = DtypeConfig(dynamic=rules)
    rules["head"] = torch.float32
    assert config.dynamic["head"] == torch.float16
    with pytest.raises(TypeError):
        config.dynamic["head"] = torch.int64
    assert deepcopy(config) == config
    assert DtypeConfig(**asdict(config)) == config
    assert replace(config, compute=torch.float32).dynamic == config.dynamic


def test_dynamic_rule_order_affects_config_equality():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    specific = DtypeConfig(dynamic={"0": torch.float16, "*": torch.bfloat16})
    general = DtypeConfig(dynamic={"*": torch.bfloat16, "0": torch.float16})
    assert DtypePlan.resolve(model, specific, torch.float32).for_module("0") == torch.float16
    assert DtypePlan.resolve(model, general, torch.float32).for_module("0") == torch.bfloat16
    assert specific != general
    assert len({specific, general, DtypeConfig(dynamic=specific.dynamic)}) == 2


@pytest.mark.parametrize("field", ["parameters", "buffers"])
def test_dtype_plan_snapshots_storage(field):
    from copy import deepcopy

    from gptqmodel import DtypePlan

    entries = {"a": torch.float16, "b": torch.int64}
    plan = DtypePlan(torch.float32, **{"parameters": {}, field: entries})
    entries.clear()
    assert plan.for_tensor("a") == torch.float16
    assert plan.for_tensor("b") == torch.int64
    with pytest.raises(TypeError):
        getattr(plan, field)["a"] = torch.float32
    reverse = {"b": torch.int64, "a": torch.float16}
    reordered = DtypePlan(torch.float32, **{"parameters": {}, field: reverse})
    assert plan == reordered == deepcopy(plan)
    assert hash(plan) == hash(reordered)


def test_installed_dtype_metadata_is_read_only():
    from gptqmodel import DtypeConfig, DtypePlan

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    plan = DtypePlan.resolve(model, DtypeConfig(weights=torch.float16), torch.float32)
    model.half()
    plan.install(model)
    with pytest.raises(TypeError):
        model.dtypes.parameters["0.weight"] = torch.float32
    with pytest.raises(TypeError):
        plan.parameters["0.weight"] = torch.float32
    assert model._planned_storage_dtypes["0.weight"] == model[0].weight.dtype


def test_renamed_checkpoint_preserves_weight_and_bias_storage(tmp_path):
    from safetensors.torch import load_file, save_file
    from test_resave_preserves_checkpoint_dtypes_4379 import _tiny_source

    from gptqmodel import DtypeConfig

    source = _tiny_source(tmp_path / "renamed")
    path = source / "model.safetensors"
    state = load_file(path)
    prefix = "model.layers.0.self_attn.q_proj"
    state[f"{prefix}.bias"] = torch.randn_like(state[f"{prefix}.bias"], dtype=torch.float16)
    save_file(state, path, metadata={"format": "pt"})
    wrapped = GPTQModel.load(source, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    projection = wrapped.model.model.layers[0].self_attn.q
    torch.testing.assert_close(projection.weight, state[f"{prefix}.weight"], rtol=0, atol=0)
    torch.testing.assert_close(projection.bias, state[f"{prefix}.bias"], rtol=0, atol=0)
    assert wrapped.model(torch.tensor([[1, 2, 3]])).logits.dtype == torch.float32


def test_cli_compute_precision():
    assert DtypeConfig.from_compute("auto").compute is None
    assert DtypeConfig.from_compute("torch.float16").compute is torch.float16
    with pytest.raises(ValueError):
        DtypeConfig.from_compute("unknown")
