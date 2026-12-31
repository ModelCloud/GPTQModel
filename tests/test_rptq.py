# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""RPTQ config, registry, linear, and checkpoint tests."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel import CalibrationConfig, OffloadConfig, SinkTokenPolicy
from gptqmodel.looper.checkpoint_modules import packed_module_config, restore_packed_module
from gptqmodel.looper.checkpoint_store import CheckpointError
from gptqmodel.looper.checkpoint_tensor_schema import (
    capture_tensor_schema,
    restore_tensor_schema,
)
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.rptq_processor import RPTQProcessor
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.nn_modules.qlinear._checkpoint_layout import rptq_tensor_rules
from gptqmodel.nn_modules.qlinear.rptq import RPTQLinear
from gptqmodel.quantization.config import (
    FORMAT,
    METHOD,
    QuantizeConfig,
    RPTQConfig,
    resolve_quant_format,
)
from gptqmodel.quantization.module_config import (
    resolve_module_constructor_config,
)
from gptqmodel.quantization.rptq import solve_rptq_weight
from gptqmodel.quantization.rptq_codec import (
    LAYOUT_ID,
    pack_codes,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import iter_quant_linear_kernels, select_quant_linear
from tests.rptq_oracle import fp64_dynamic_activation_reference


class _DispatchRecorder(TorchDispatchMode):
    def __init__(self):
        self.scalar_reads = 0
        self.repeat_interleave = 0
        self.cat = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name == "aten._local_scalar_dense.default":
            self.scalar_reads += 1
        elif "repeat_interleave" in name:
            self.repeat_interleave += 1
        elif name.startswith("aten.cat"):
            self.cat += 1
        return func(*args, **(kwargs or {}))


def _config(**kwargs):
    options = {"offload": OffloadConfig(enabled=False)}
    options.update(kwargs)
    return RPTQConfig(**options)


def test_config_defaults_and_validation():
    config = _config()
    assert config.method is METHOD.RPTQ
    assert config.format is FORMAT.RPTQ
    assert config.bits == 4
    assert config.activation_bits == 4
    assert config.activation_dynamic is True
    assert config.clusters == 32
    assert config.group_size == -1
    assert config.desc_act is False
    assert config.sym is False
    assert config.solver == "gptq"
    assert config.hessian_mode == "full"
    assert config.layout_version == LAYOUT_ID
    assert config.damp_percent == pytest.approx(0.01)
    assert config.damp_auto_increment is not None
    assert resolve_quant_format(FORMAT.RPTQ, METHOD.RPTQ) is FORMAT.RPTQ

    for bits in (2, 3, 4, 8):
        assert _config(bits=bits).bits == bits
    for bad in (1, 5, 16, 2.5, True):
        with pytest.raises(ValueError):
            _config(bits=bad)
    for bad in (2, 5, True):
        with pytest.raises(ValueError):
            _config(activation_bits=bad)
    with pytest.raises(TypeError):
        _config(activation_dynamic=1)
    for bad in (0, -1, True):
        with pytest.raises(ValueError):
            _config(clusters=bad)
    for bad in ("bad",):
        with pytest.raises(ValueError):
            _config(solver=bad)
        with pytest.raises(ValueError):
            _config(hessian_mode=bad)
    with pytest.raises(ValueError):
        _config(group_size=128)
    with pytest.raises(ValueError):
        _config(desc_act=True)
    with pytest.raises(ValueError):
        _config(sym=True)
    with pytest.raises(ValueError):
        _config(cluster_iters=0)
    with pytest.raises(ValueError):
        _config(cluster_seed=-1)
    with pytest.raises(ValueError):
        _config(blocksize=0)
    with pytest.raises(ValueError):
        _config(layout_version="rptq-cluster-v0")


def test_config_serialization_and_factory_dispatch():
    config = _config(
        bits=3,
        activation_bits=8,
        clusters=7,
        solver="rtn",
        hessian_mode="block",
        cluster_iters=9,
        cluster_seed=13,
        blocksize=32,
        damp_percent=0.02,
        dynamic={r"+:^model\\.layers\\.0\\.self_attn\\.q$": {"activation_bits": 16}},
    )
    payload = config.to_dict()
    assert payload["method"] == "rptq"
    assert payload["format"] == "rptq"
    assert payload["bits"] == 3
    assert payload["activation_bits"] == 8
    assert payload["activation_dynamic"] is True
    assert payload["clusters"] == 7
    assert payload["solver"] == "rtn"
    assert payload["hessian_mode"] == "block"
    assert payload["layout_version"] == LAYOUT_ID
    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, RPTQConfig)
    assert reloaded.to_dict() == payload
    direct = QuantizeConfig(
        method="rptq",
        bits=4,
        activation_bits=16,
        clusters=4,
        offload=OffloadConfig(enabled=False),
    )
    assert isinstance(direct, RPTQConfig)
    assert direct.clusters == 4


def test_dynamic_overrides_allow_bits_and_activation_bits_only():
    config = _config(
        dynamic={
            r"+:^model\\.layers\\.0\\.self_attn\\.q$": {
                "bits": 2,
                "activation_bits": 8,
            }
        }
    )
    rule = next(iter(config.dynamic.values()))
    assert rule["bits"] == 2
    assert rule["activation_bits"] == 8
    for bad_key, value in (
        ("clusters", 4),
        ("group_size", 64),
        ("solver", "rtn"),
    ):
        with pytest.raises(ValueError):
            _config(dynamic={r"+:^model\\.layers\\.0\\.self_attn\\.q$": {bad_key: value}})


def test_dynamic_activation_bits_reaches_module_constructor_config():
    config = _config(
        bits=4,
        activation_bits=4,
        clusters=4,
        dynamic={r"+:^proj$": {"bits": 2, "activation_bits": 8}},
    )
    resolved = config.resolve_module_config("proj")
    module_config = resolve_module_constructor_config(
        bits=config.bits,
        group_size=config.group_size,
        desc_act=config.desc_act,
        sym=config.sym,
        pack_dtype=config.pack_dtype,
        format=FORMAT.RPTQ,
        init_kwargs=config.quant_linear_init_kwargs(),
        overrides=resolved.overrides,
    )
    assert module_config.bits == 2
    assert module_config.options_dict()["activation_bits"] == 8
    assert module_config.options_dict()["activation_dynamic"] is True
    assert module_config.options_dict()["clusters"] == 4


def test_kernel_selection_and_declarations():
    kernel = select_quant_linear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.RPTQ,
        quant_method=METHOD.RPTQ,
        pack=True,
    )
    assert kernel is RPTQLinear
    assert RPTQLinear.CONSTRAINTS.methods == (METHOD.RPTQ,)
    assert RPTQLinear.CONSTRAINTS.formats == {FORMAT.RPTQ: 100}
    assert RPTQLinear.CONSTRAINTS.bits == (2, 3, 4, 8)
    assert RPTQLinear.CONSTRAINTS.backends == (BACKEND.RPTQ_TORCH,)
    assert BACKEND.RPTQ_TORCH.value == "rptq_torch"
    assert RPTQLinear.CONSTRAINTS.devices == (DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM)
    assert any(cls is RPTQLinear for cls in iter_quant_linear_kernels())
    RPTQLinear.verify_supports_params()


def test_kernel_validation_rejects_unsupported_options():
    ok, err = RPTQLinear.validate(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        pack_dtype=torch.int32,
        dtype=torch.float32,
        in_features=16,
        activation_bits=4,
        clusters=4,
    )
    assert ok and err is None
    cases = (
        {"bits": 5},
        {"sym": True},
        {"desc_act": True},
        {"group_size": 128},
        {"activation_bits": 2},
        {"clusters": 0},
        {"clusters": 17},
    )
    for override in cases:
        args = {
            "bits": 4,
            "group_size": -1,
            "desc_act": False,
            "sym": False,
            "pack_dtype": torch.int32,
            "dtype": torch.float32,
            "in_features": 16,
            "activation_bits": 4,
            "clusters": 4,
        }
        args.update(override)
        ok, err = RPTQLinear.validate(**args)
        assert not ok and isinstance(err, (NotImplementedError, ValueError)), override


def test_processor_plan_registration():
    config = _config(bits=4, clusters=4)
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.RPTQ,
        pack_backend=BACKEND.RPTQ_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.RPTQ
    assert plan.format is FORMAT.RPTQ
    assert plan.processors == (ProcessorStep.RPTQ,)
    assert plan.checkpoint_supported is True
    assert processor_class(ProcessorStep.RPTQ) is RPTQProcessor
    assert RPTQProcessor.method is METHOD.RPTQ
    assert RPTQProcessor.format is FORMAT.RPTQ


def _make_fixture(
    *,
    activation_bits=4,
    activation_dynamic=True,
    bits=4,
    clusters=4,
    rows=6,
    columns=16,
    bias=True,
    seed=11,
):
    torch.manual_seed(seed)
    linear = torch.nn.Linear(columns, rows, bias=bias)
    inputs = torch.randn(5, columns)
    channel_min = inputs.min(dim=0).values
    channel_max = inputs.max(dim=0).values
    result = solve_rptq_weight(
        linear.weight.detach(),
        None,
        channel_min,
        channel_max,
        bits=bits,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        clusters=clusters,
        solver="rtn",
        cluster_seed=3,
    )
    module = RPTQLinear(
        bits=bits,
        in_features=columns,
        out_features=rows,
        bias=bias,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        clusters=clusters,
        format=FORMAT.RPTQ,
    )
    module.pack(linear, rptq_result=result)
    module.post_init()
    return linear, inputs, result, module


def _oracle_fake_quant_activation(values, result):
    permuted = values.float()[:, result.perm.to(device=values.device, dtype=torch.long)]
    if result.activation_bits == 16:
        return permuted
    if getattr(result, "activation_dynamic", False):
        return fp64_dynamic_activation_reference(permuted, result.bounds, result.activation_bits)
    out = permuted.clone()
    bounds = result.bounds.tolist()
    lo = -(1 << (result.activation_bits - 1))
    hi = (1 << (result.activation_bits - 1)) - 1
    for cluster in range(result.clusters):
        start, stop = bounds[cluster], bounds[cluster + 1]
        scale = float(result.act_scales[cluster])
        zero = int(result.act_zeros[cluster])
        codes = torch.round(out[:, start:stop] / scale) + zero
        codes = codes.clamp(min=lo, max=hi)
        out[:, start:stop] = scale * (codes - zero)
    return out


def _permuted_weight(result):
    return result.quantized_weight.float()[:, result.perm.long()]


@pytest.mark.parametrize("activation_bits", [4, 8, 16])
@pytest.mark.parametrize("activation_dynamic", [False, True])
def test_module_forward_matches_independent_oracle(
    activation_bits, activation_dynamic
):
    linear, inputs, result, module = _make_fixture(
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        bits=4,
        clusters=4,
    )
    fake_x = _oracle_fake_quant_activation(inputs, result)
    expected = F.linear(
        fake_x,
        _permuted_weight(result),
        linear.bias.float() if linear.bias is not None else None,
    )
    actual = module(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        module.dequantize_weight(torch.float32),
        result.quantized_weight.float(),
        rtol=0,
        atol=0,
    )


def test_dynamic_activation_oracle_allows_scale_above_static_limit():
    values = torch.tensor([[-160000.0, 160000.0]], dtype=torch.float32)
    result = SimpleNamespace(
        perm=torch.tensor([0, 1], dtype=torch.int32),
        activation_bits=4,
        activation_dynamic=True,
        bounds=torch.tensor([0, 2], dtype=torch.int32),
    )
    expected = torch.tensor([[-160000.0, 140000.0]], dtype=torch.float32)
    torch.testing.assert_close(
        _oracle_fake_quant_activation(values, result),
        expected,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_module_forward_dynamic_activations_match_fp64_reference(device):
    linear, _, result, module = _make_fixture(
        activation_bits=4,
        activation_dynamic=True,
        bits=4,
        clusters=1,
        rows=2,
        columns=2,
        bias=True,
        seed=17,
    )
    module = module.to(device)
    inputs_by_case = (
        torch.tensor(
            [[-160000.0, 160000.0], [0.0, 0.0]],
            dtype=torch.float32,
            device=device,
        ),
        torch.tensor(
            [[-1.5, 0.5], [2.0, -0.25]],
            dtype=torch.float32,
            device=device,
        ),
    )
    for inputs in inputs_by_case:
        expected_fake = _oracle_fake_quant_activation(inputs, result)
        expected = F.linear(
            expected_fake,
            _permuted_weight(result).to(device),
            linear.bias.float().to(device),
        )
        torch.testing.assert_close(module(inputs), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tile_rows", [None, 2])
def test_forward_with_input_grad_does_not_save_decoded_weight(tile_rows):
    linear, inputs, result, module = _make_fixture(
        activation_bits=4,
        activation_dynamic=True,
        bits=4,
        clusters=4,
        rows=5,
        columns=16,
    )
    module = module.eval()
    if tile_rows is not None:
        module.DECODE_TILE_VALUES = tile_rows * module.in_features
    x = inputs[:2].requires_grad_()
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        out = module(x)
    assert out.numel() > 0
    assert out.grad_fn is None
    assert not out.requires_grad
    assert not saved_shapes
    with torch.no_grad():
        expected = module(x.detach())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_module_uses_non_self_inverse_permutation():
    perm = torch.tensor([1, 2, 0, 3], dtype=torch.int32)
    bounds = torch.tensor([0, 2, 4], dtype=torch.int32)
    signed = torch.tensor([[1, -2, 0, 3], [2, -1, 1, 0]], dtype=torch.int32)
    packed = pack_codes(signed, 4)
    scales = torch.tensor([[0.25, 0.5], [0.125, 0.25]], dtype=torch.float16)
    zeros = torch.tensor([[0, 2], [1, -1]], dtype=torch.int16)
    act_scales = torch.ones(2, dtype=torch.float16)
    act_zeros = torch.zeros(2, dtype=torch.int16)
    fake_result = SimpleNamespace(
        codes=packed,
        scales=scales,
        zeros=zeros,
        perm=perm,
        bounds=bounds,
        act_scales=act_scales,
        act_zeros=act_zeros,
        in_features=4,
        out_features=2,
        bits=4,
        activation_bits=16,
        clusters=2,
    )
    linear = torch.nn.Linear(4, 2, bias=True)
    module = RPTQLinear(
        bits=4,
        in_features=4,
        out_features=2,
        bias=True,
        activation_bits=16,
        clusters=2,
    )
    module.pack(linear, rptq_result=fake_result)
    module.post_init()
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    decoded = torch.empty((2, 4), dtype=torch.float32)
    for new_col in range(4):
        old_col = int(perm[new_col])
        cluster = 0 if new_col < 2 else 1
        for row in range(2):
            decoded[row, old_col] = float(scales[row, cluster]) * (
                int(signed[row, new_col]) - int(zeros[row, cluster])
            )
    expected = F.linear(x, decoded, linear.bias)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("activation_bits", [4, 16])
def test_module_forward_on_device(device, activation_bits):
    linear, inputs, result, module = _make_fixture(
        activation_bits=activation_bits, clusters=4
    )
    module = module.to(device)
    x = inputs[:3].to(device)
    fake_x = _oracle_fake_quant_activation(x, result)
    expected = F.linear(
        fake_x,
        _permuted_weight(result).to(device),
        linear.bias.float().to(device) if linear.bias is not None else None,
    )
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize(
    ("activation_bits", "activation_dynamic", "expected_reads"),
    [(16, False, 0), (4, False, 0), (4, True, 1)],
)
def test_forward_reuses_cluster_metadata_and_streams_tiles(
    device, activation_bits, activation_dynamic, expected_reads
):
    linear, inputs, result, module = _make_fixture(
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        bits=4,
        clusters=4,
        rows=12,
        columns=16,
    )
    module = module.to(device)
    module.DECODE_TILE_VALUES = 4 * module.in_features  # 3 tiles
    x = inputs.to(device)
    with torch.no_grad():
        expected = module(x)
        recorder = _DispatchRecorder()
        with recorder:
            actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert recorder.scalar_reads == expected_reads
    assert recorder.repeat_interleave == 0
    assert recorder.cat == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator stream")
def test_cluster_columns_are_rebuilt_on_a_different_stream():
    linear, _, result, module = _make_fixture(
        activation_bits=16, bits=4, clusters=4, rows=12, columns=16
    )
    module = module.cuda().eval()
    module.DECODE_TILE_VALUES = 4 * module.in_features
    x = torch.eye(module.in_features, device=module.rptq_codes.device)[:3]
    ready = torch.cuda.Event()
    ready.record()
    first, second = torch.cuda.Stream(), torch.cuda.Stream()
    first.wait_event(ready)
    second.wait_event(ready)
    recorder = _DispatchRecorder()
    with recorder, torch.cuda.stream(first):
        a = module(x)
        module(x)
    with recorder, torch.cuda.stream(second):
        b = module(x)
        module(x)
        assert recorder.repeat_interleave == 2
        c = deepcopy(module)(x)
    first.synchronize()
    second.synchronize()
    assert recorder.repeat_interleave == 3
    expected = result.quantized_weight[:, :3].T + linear.bias
    torch.testing.assert_close(a.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(b.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(c.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_forward_streaming_detaches_grad_input(device):
    linear, inputs, result, module = _make_fixture(
        activation_bits=16,
        activation_dynamic=False,
        bits=4,
        clusters=4,
        rows=12,
        columns=16,
    )
    module = module.to(device)
    module.DECODE_TILE_VALUES = 4 * module.in_features  # 3 tiles
    x = inputs.to(device)
    with torch.no_grad():
        reference = module(x)
    grad_input = x.clone().requires_grad_(True)
    recorder = _DispatchRecorder()
    with recorder:
        out = module(grad_input)
    assert not out.requires_grad
    assert recorder.cat == 0
    torch.testing.assert_close(out, reference, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
        (torch.float32, 1e-5, 1e-5),
    ],
)
def test_forward_dtype_contract_and_empty_batch(dtype, rtol, atol):
    linear, inputs, result, module = _make_fixture(
        activation_bits=16, clusters=4, rows=4, columns=8
    )
    x = inputs[:3].to(dtype)
    fake_x = _oracle_fake_quant_activation(x, result)
    expected = F.linear(
        fake_x,
        _permuted_weight(result),
        linear.bias.float(),
    ).to(dtype)
    output = module(x)
    assert output.dtype == dtype
    torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(module(x), output, rtol=0, atol=0)

    empty = torch.empty((0, 8), dtype=dtype)
    empty_output = module(empty)
    assert empty_output.shape == (0, 4)
    assert empty_output.dtype == dtype
    with pytest.raises(RuntimeError, match="expected input width"):
        module(torch.empty((0, 7), dtype=dtype))
    with pytest.raises(RuntimeError, match="expected input width"):
        module(torch.empty((2, 7), dtype=dtype))

    other = torch.float32 if dtype != torch.float32 else torch.float16
    with pytest.raises(RuntimeError, match="never switches activation dtype"):
        module(torch.ones((1, 8), dtype=other))
    with pytest.raises(RuntimeError, match="cannot change the module dtype"):
        module.to(other)
    with pytest.raises(RuntimeError, match="cannot pack"):
        module.pack(linear, rptq_result=result)


def test_wide_bias_epilogue_under_autocast():
    perm = torch.tensor([0], dtype=torch.int32)
    bounds = torch.tensor([0, 1], dtype=torch.int32)
    packed = pack_codes(torch.ones((3, 1), dtype=torch.int32), 4)
    scales = torch.tensor([[257.0], [257.0], [257.0]], dtype=torch.float16)
    zeros = torch.zeros((3, 1), dtype=torch.int16)
    fake_result = SimpleNamespace(
        codes=packed,
        scales=scales,
        zeros=zeros,
        perm=perm,
        bounds=bounds,
        act_scales=torch.ones(1, dtype=torch.float16),
        act_zeros=torch.zeros(1, dtype=torch.int16),
        in_features=1,
        out_features=3,
        bits=4,
        activation_bits=16,
        clusters=1,
    )
    linear = torch.nn.Linear(1, 3, bias=True)
    with torch.no_grad():
        linear.bias.copy_(torch.tensor([-256.0, -128.0, 0.0]))
    module = RPTQLinear(
        bits=4, in_features=1, out_features=3, bias=True,
        activation_bits=16, clusters=1,
    )
    module.pack(linear, rptq_result=fake_result)
    module.post_init()
    x = torch.ones((2, 1), dtype=torch.bfloat16)
    expected = torch.tensor([1.0, 129.0, 257.0]).expand(2, 3).to(x.dtype)
    with torch.inference_mode():
        torch.testing.assert_close(module(x), expected, rtol=0, atol=0)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_no_dense_weight_cache_and_model_frame_weight_is_caller_owned():
    linear, inputs, result, module = _make_fixture(clusters=4)
    state = module.state_dict()
    assert {"rptq_codes", "rptq_scales", "rptq_zeros", "rptq_perm", "rptq_bounds",
            "rptq_act_scales", "rptq_act_zeros", "bias"} <= set(state)
    assert "weight" not in state
    for key, tensor in state.items():
        assert tensor.shape != (linear.out_features, linear.in_features), key
    _ = module(inputs[:2])
    for key, tensor in module.state_dict().items():
        assert tensor.shape != (linear.out_features, linear.in_features), key
    assert tuple(module.iter_runtime_weight_tensors()) == ()

    assert module.supports_model_frame_weight() is True
    first = module.model_frame_weight(dtype=torch.float32)
    expected = module.dequantize_weight(torch.float32)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    first.add_(123.0)
    second = module.model_frame_weight(dtype=torch.float32)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)


def test_pack_rejects_invalid_payload_without_changing_buffers():
    linear, _, result, module = _make_fixture(clusters=4)
    before = {name: tensor.clone() for name, tensor in module.state_dict().items()}
    bad = replace(result, scales=result.scales[:, :-1])
    with pytest.raises((ValueError, RuntimeError)):
        module.pack(linear, rptq_result=bad)
    with pytest.raises(ValueError, match="activation_dynamic"):
        module.pack(linear, rptq_result=replace(result, activation_dynamic=False))
    for name, tensor in module.state_dict().items():
        assert torch.equal(before[name], tensor), name


def test_checkpoint_tensor_rules_restore_and_dtype_preservation():
    linear, inputs, result, module = _make_fixture(
        bits=4, activation_bits=4, clusters=4
    )
    rules = rptq_tensor_rules(
        {
            "in_features": 16,
            "out_features": 6,
            "bits": 4,
            "bias": True,
            "options": {"activation_bits": 4, "clusters": 4},
        }
    )
    assert set(rules) == {
        "rptq_codes", "rptq_scales", "rptq_zeros", "rptq_perm", "rptq_bounds",
        "rptq_act_scales", "rptq_act_zeros", "bias",
    }
    for name, rule in rules.items():
        tensor = getattr(module, name)
        assert rule.accepts(tuple(tensor.shape), tensor.dtype)

    config = _config(bits=4, activation_bits=4, clusters=4)
    payload = packed_module_config(module, config, module_name="test.layer")
    restored = restore_packed_module(
        payload,
        name="test.layer",
        config=config,
        kernel=RPTQLinear,
        lm_head_name=None,
    )
    restored.load_state_dict(module.state_dict(), assign=True)
    restored.post_init()
    torch.testing.assert_close(
        restored(inputs[:3]), module(inputs[:3]), rtol=0, atol=0
    )

    cast_module = RPTQLinear(
        bits=4,
        in_features=16,
        out_features=6,
        bias=True,
        activation_bits=4,
        clusters=4,
    )
    cast_module.pack(linear, rptq_result=result)
    cast_module.post_init()
    before = {
        name: tensor.dtype for name, tensor in cast_module.state_dict().items()
    }
    cast_module.to(torch.bfloat16)
    after = {
        name: tensor.dtype for name, tensor in cast_module.state_dict().items()
    }
    assert after == before
    assert cast_module.rptq_scales.dtype == torch.float16
    assert cast_module.rptq_zeros.dtype == torch.int16
    assert cast_module.bias.dtype == torch.float32
    assert cast_module.rptq_codes.dtype == torch.uint8


def test_meta_restore_and_checkpoint_descriptor_validation():
    config = _config(bits=4, activation_bits=4, clusters=4)
    with torch.device("meta"):
        module = RPTQLinear(
            bits=4,
            in_features=16,
            out_features=6,
            bias=True,
            activation_bits=4,
            clusters=4,
            register_buffers=True,
        )
    assert all(tensor.device.type == "meta" for tensor in module.state_dict().values())
    source = RPTQLinear(
        bits=4,
            in_features=16,
            out_features=6,
            bias=True,
            activation_bits=4,
            clusters=4,
    )
    spec = packed_module_config(source, config, module_name="proj")
    restored = restore_packed_module(
        spec,
        name="proj",
        config=config,
        kernel=RPTQLinear,
        lm_head_name="lm_head",
    )
    assert all(tensor.device.type == "meta" for tensor in restored.state_dict().values())

    module_config = packed_module_config(module, config, module_name="proj")
    rules = RPTQLinear.checkpoint_tensor_rules(module_config)
    assert rules["rptq_scales"].accepts((6, 4), torch.float16)
    module.rptq_scales = module.rptq_scales.to(torch.float32)
    schema = capture_tensor_schema(module)
    with pytest.raises(CheckpointError):
        restore_tensor_schema(
            module,
            schema,
            kernel=RPTQLinear,
            module_config=module_config,
            name="proj",
        )


def test_loaded_state_validation_catches_corruption():
    linear, _, result, module = _make_fixture(clusters=4)
    module.post_init()
    module.rptq_scales[0, 0] = float("nan")
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        module.post_init()
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        module.dequantize_weight()


def test_processor_capture_and_quantize_path():
    calibration = CalibrationConfig(
        attention_sink=[SinkTokenPolicy(weight=4.0)]
    )
    processor = RPTQProcessor(
        tokenizer=None,
        qcfg=_config(bits=4, activation_bits=16, clusters=2),
        calibration=calibration,
    )
    assert processor.name() == "rptq"


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("activation_bits,activation_dynamic", [(4, True), (4, False), (16, True)])
def test_processor_replay_matches_packed_projection(
    monkeypatch, device, activation_bits, activation_dynamic,
):
    qcfg = _config(
        clusters=1, solver="rtn", activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
    )
    # The wide decoded weight is 257, which the source BF16 weight cannot
    # represent. After adding the bias, the wide output is 1.
    linear = torch.nn.Linear(1, 1, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        linear.weight.fill_(256)
        linear.bias.fill_(-256)
    named = NamedModule(HookedLinear.from_linear(linear), "proj", "proj", 0)
    processor = RPTQProcessor(tokenizer=None, qcfg=qcfg, calibration=CalibrationConfig())
    monkeypatch.setattr(processor, "draw_progress", lambda *args: None)
    monkeypatch.setattr(processor, "record_stat_row", lambda *args, **kwargs: None)
    processor.preprocess(named)
    task = processor.tasks["proj"]
    x = torch.ones((2, 1), dtype=torch.bfloat16, device=device)
    task.add_batch(x)
    result, _, _ = task.quantize()
    result.codes = pack_codes(torch.ones((1, 1), dtype=torch.int32), 4)
    result.scales.fill_(257)
    result.zeros.zero_()
    monkeypatch.setattr(task, "quantize", lambda: (result, 0.0, 0.0))

    packed = RPTQLinear(
        bits=4,
        in_features=1,
        out_features=1,
        bias=True,
        activation_bits=activation_bits,
        activation_dynamic=activation_dynamic,
        clusters=1,
    )
    packed.pack(linear, rptq_result=result)
    packed.to(device)
    processor.process(named)
    replica = deepcopy(named.module)
    hook_calls = []
    replica.forward_hook = lambda module, inputs, output: hook_calls.append(module)
    expected = torch.ones_like(x)
    torch.testing.assert_close(packed(x), expected, rtol=0, atol=0)
    torch.testing.assert_close(replica(x), expected, rtol=0, atol=0)
    assert hook_calls == [replica]
    processor.prepare_layer_post_quantize(
        model=None, layer_module=named.module, layer_index=0,
        processed_modules={"proj": named}, is_lm_head_module=False,
    )
    assert "forward" not in named.module.__dict__
    assert "_rptq_replay" not in dict(named.module.named_children())


@pytest.mark.parametrize(
    "name,expected",
    [("rptq", 8), ("rptq_static", 8), ("rptq4_block", 4)],
)
def test_rptq_benchmark_uses_requested_activation_bits(name, expected):
    from scripts.benchmark_rptq_ppl import build_config, config_activation_bits

    args = SimpleNamespace(activation_bits=8, bits=4, clusters=32, device="cpu")
    assert build_config(name, args).activation_bits == expected
    assert config_activation_bits(name, args) == expected
