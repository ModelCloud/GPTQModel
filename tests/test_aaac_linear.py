# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AAAC linear kernel tests against an independent packed-payload decoder."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from gptqmodel.looper.aaac_processor import AAACProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import aaac_tensor_rules
from gptqmodel.nn_modules.qlinear.aaac import AAACLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization import aaac_codec as codec
from gptqmodel.quantization.aaac import aaac_solve
from gptqmodel.utils.backend import BACKEND


def _unpack_nibbles(packed, rows, padded_cols):
    out = torch.empty((rows, padded_cols), dtype=torch.int64)
    for row in range(rows):
        for byte_index in range(padded_cols // 2):
            byte = int(packed[row, byte_index].item())
            out[row, 2 * byte_index] = byte & 0x0F
            out[row, 2 * byte_index + 1] = byte >> 4
    return out


def _decode_fp16(pair):
    bits = int(pair[0]) | (int(pair[1]) << 8)
    return torch.tensor([bits], dtype=torch.uint16).view(torch.float16).item()


def _decode_fp8(byte):
    return torch.tensor([int(byte)], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item()


def _independent_decode(result):
    """Decode from raw bytes without calling production decode helpers."""

    n, k = result.out_features, result.in_features
    g, s = result.group_size, result.selection_group_size
    kp = ((k + g - 1) // g) * g
    codes = _unpack_nibbles(result.indices, n, kp)
    scale_groups = kp // g
    selection_groups = kp // s
    tables = result.tables.float()
    scales = torch.empty((n, scale_groups), dtype=torch.float64)
    sign_sigma = torch.zeros((n, scale_groups), dtype=torch.bool)
    for row in range(n):
        for gi in range(scale_groups):
            if g == 128:
                lo, hi = result.scales[row, gi].tolist()
                sign = bool(hi & 0x80)
                hi_clear = hi & 0x7F
                magnitude = _decode_fp16([lo, hi_clear])
                scales[row, gi] = magnitude
                sign_sigma[row, gi] = sign
            else:
                byte = int(result.scales[row, gi, 0].item())
                sign_sigma[row, gi] = bool(byte & 0x80)
                scales[row, gi] = _decode_fp8(byte & 0x7F)
    if s == g:
        sigma = sign_sigma
    else:
        bits = []
        for byte in result.selection.tolist():
            for bit in range(8):
                bits.append(bool((byte >> bit) & 1))
        sigma = torch.tensor(bits[: n * selection_groups], dtype=torch.bool).reshape(
            n, selection_groups
        )
    out = torch.empty((n, k), dtype=torch.float64)
    for row in range(n):
        for col in range(k):
            sg = col // g
            jg = col // s
            code = int(codes[row, col].item())
            table = int(sigma[row, jg].item())
            out[row, col] = scales[row, sg] * tables[table, code].double()
    return out


@pytest.mark.parametrize(
    "group_size,selection_group_size",
    [(16, 16), (16, 4), (128, 128), (128, 16)],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="accelerator unavailable",
))])
def test_aaac_linear_forward_matches_independent_decode(group_size, selection_group_size, device):
    torch.manual_seed(group_size + selection_group_size)
    in_features = 17 if group_size == 16 else 131
    out_features = 4
    weight = torch.randn(out_features, in_features, dtype=torch.float64)
    importance = torch.rand(in_features, dtype=torch.float64) + 0.2
    result = aaac_solve(
        weight, importance,
        group_size=group_size,
        selection_group_size=selection_group_size,
        outer_iters=1,
        inner_iters=1,
    )
    module = AAACLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        group_size=group_size,
        selection_group_size=selection_group_size,
        format=FORMAT.AAAC,
        backend=BACKEND.AAAC_TORCH,
        dtype=torch.float32,
    ).to(device)
    linear = nn.Linear(in_features, out_features, bias=True).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        linear.bias.copy_(torch.linspace(-0.5, 0.5, out_features))
    module.pack(linear=linear, aaac_result=result)
    module.post_init()

    expected_weight = _independent_decode(result).to(device)
    x = torch.randn(5, in_features, dtype=torch.float32, device=device)
    expected = x.double() @ expected_weight.T + linear.bias.double()
    out = module(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-5)

    decoded = module.dequantize_weight(torch.float32)
    torch.testing.assert_close(decoded.double(), expected_weight, rtol=1e-6, atol=1e-6)


def test_aaac_kernel_declarations_and_rules():
    AAACLinear.verify_supports_params()
    assert AAACLinear.CONSTRAINTS.backends == (BACKEND.AAAC_TORCH,)
    assert AAACLinear.CONSTRAINTS.methods == (METHOD.AAAC,)
    assert AAACLinear.CONSTRAINTS.formats == {FORMAT.AAAC: 100}
    assert AAACLinear.CONSTRAINTS.bits == (4,)
    assert AAACLinear.CONSTRAINTS.desc_act == (False,)
    assert AAACLinear.CONSTRAINTS.sym == (False,)
    assert AAACLinear.CONSTRAINTS.devices == (DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM)
    assert AAACLinear.QUANT_TYPE == "aaac"
    assert AAACLinear.PACK_ARGS == ()
    rules16 = AAACLinear.checkpoint_tensor_rules({
        "in_features": 16, "out_features": 4, "group_size": 16,
        "selection_group_size": 16, "bias": True,
    })
    assert rules16["aaac_indices"].accepts((4, 8), torch.uint8)
    rules = aaac_tensor_rules({
        "in_features": 17, "out_features": 4, "group_size": 128,
        "selection_group_size": 16, "bias": True,
    })
    assert set(rules) == {
        "aaac_indices", "aaac_scales", "aaac_tables", "aaac_selection", "bias"
    }
    assert rules["aaac_indices"].accepts((4, 64), torch.uint8)
    assert rules["aaac_scales"].accepts((4, 1, 2), torch.uint8)
    assert rules["aaac_selection"].accepts((4,), torch.uint8)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bits": 3},
        {"bits": 5},
        {"group_size": 32},
        {"group_size": -1},
        {"selection_group_size": 0},
        {"selection_group_size": 24},
        {"selection_group_size": 24, "group_size": 128},
        {"desc_act": True},
        {"sym": True},
        {"dtype": torch.float64},
        {"pack_dtype": torch.int16},
    ],
)
def test_aaac_linear_validation_rejects_invalid_contracts(kwargs):
    base = {
        "bits": 4, "in_features": 16, "out_features": 4, "group_size": 16,
        "selection_group_size": 16, "desc_act": False, "sym": False,
        "pack_dtype": torch.int32, "dtype": torch.float32,
    }
    ok, err = AAACLinear.validate(**(base | kwargs))
    assert not ok
    assert isinstance(err, (ValueError, NotImplementedError, TypeError))


def test_aaac_linear_pack_validation_and_no_dense_weight_state():
    torch.manual_seed(21)
    weight = torch.randn(3, 16, dtype=torch.float64)
    result = aaac_solve(weight, torch.ones(16), group_size=16, selection_group_size=16, outer_iters=1, inner_iters=1)
    module = AAACLinear(bits=4, in_features=16, out_features=3, bias=False, group_size=16, selection_group_size=16)
    linear = nn.Linear(16, 3, bias=False)
    module.pack(linear=linear, aaac_result=result)
    module.post_init()
    assert "weight" not in module.state_dict()
    assert set(module.state_dict()) == {
        "aaac_indices", "aaac_scales", "aaac_tables", "aaac_selection"
    }
    state_before = {key: value.clone() for key, value in module.state_dict().items()}

    bad = type("Bad", (), {})()
    bad.indices = result.indices.clone()
    bad.scales = result.scales.clone()
    bad.tables = torch.zeros_like(result.tables)
    bad.tables[0, 0] = float("nan")
    bad.selection = result.selection.clone()
    bad.in_features = result.in_features
    bad.out_features = result.out_features
    bad.group_size = result.group_size
    bad.selection_group_size = result.selection_group_size
    bad.scale_type = result.scale_type
    bad.bits = 4
    bad.layout_version = codec.AAAC_LAYOUT_VERSION
    with pytest.raises((ValueError, TypeError)):
        module.pack(linear=linear, aaac_result=bad)

    for _ in range(3):
        module(torch.randn(4, 16))
    assert set(module.state_dict()) == set(state_before)
    for key, value in state_before.items():
        assert torch.equal(module.state_dict()[key], value)
    assert not any("weight" in key for key in vars(module))


def test_aaac_linear_tiled_forward_and_accumulated_bias():
    torch.manual_seed(23)
    result = aaac_solve(
        torch.randn(6, 16, dtype=torch.float64),
        torch.ones(16),
        group_size=16,
        selection_group_size=16,
        outer_iters=1,
        inner_iters=1,
    )
    module = AAACLinear(bits=4, in_features=16, out_features=6, bias=True, group_size=16, selection_group_size=16)
    linear = nn.Linear(16, 6, bias=True)
    with torch.no_grad():
        linear.bias.copy_(torch.linspace(-2.0, 2.0, 6))
    module.pack(linear=linear, aaac_result=result)
    module.post_init()
    module.DECODE_TILE_VALUES = 16
    x = torch.randn(2, 3, 16, dtype=torch.float32)
    expected_weight = _independent_decode(result)
    expected = (x.reshape(-1, 16).double() @ expected_weight.T + linear.bias.double()).reshape(2, 3, 6)
    out = module(x)
    assert out.shape == (2, 3, 6)
    torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-5)


def test_aaac_calibration_replay_rounds_after_bias():
    source = nn.Linear(16, 1, bias=True, dtype=torch.bfloat16)
    with torch.no_grad():
        source.weight.zero_()
        source.weight[0, 0] = 1
        source.bias.fill_(-3)
    named = NamedModule(source, name="projection", full_name="projection", layer_index=0)
    result = aaac_solve(
        source.weight.detach(), torch.ones(16), group_size=16, selection_group_size=16,
        outer_iters=1, inner_iters=1,
    )
    # Construct a packed scaled weight of 3.0078125, which BF16 rounds to 3.
    result.tables.zero_()
    result.tables[0, 0] = 1.203125
    result.scales.fill_(0x42)  # E4M3FN 2.5.
    result.indices.zero_()
    x = torch.zeros(1, 16, dtype=torch.bfloat16)
    x[0, 0] = 1
    original = source(x).detach()
    processor = AAACProcessor.__new__(AAACProcessor)
    task = SimpleNamespace(qcfg=SimpleNamespace(pack_dtype=torch.int32))
    processor._install_packed_replay(named, task, result)
    expected = (x.double() @ _independent_decode(result).T + source.bias.double()).to(x.dtype)
    torch.testing.assert_close(source(x), expected, rtol=0, atol=0)
    assert expected.item() == 0.0078125
    processor._remove_packed_replay(named)
    assert not hasattr(source, "_aaac_replay")
    torch.testing.assert_close(source(x), original, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="accelerator unavailable",
    )),
])
def test_aaac_linear_output_dtype_matches_input(dtype, device):
    torch.manual_seed(29)
    result = aaac_solve(
        torch.randn(3, 16, dtype=torch.float64), torch.ones(16),
        group_size=16, selection_group_size=16, outer_iters=1, inner_iters=1,
    )
    module = AAACLinear(bits=4, in_features=16, out_features=3, bias=False, group_size=16, selection_group_size=16)
    linear = nn.Linear(16, 3, bias=False)
    module.pack(linear=linear, aaac_result=result)
    module.to(device)
    module.post_init()
    x = torch.randn(2, 16, dtype=dtype, device=device, requires_grad=True)
    expected_weight = _independent_decode(result).to(device)
    saved_shapes = []

    def record_saved_tensor(tensor):
        saved_shapes.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record_saved_tensor, lambda tensor: tensor):
        out = module(x)
    assert out.dtype == dtype
    torch.testing.assert_close(out, (x.detach().double() @ expected_weight.T).to(dtype), atol=2e-3, rtol=2e-3)
    assert (3, 16) not in saved_shapes and (16, 3) not in saved_shapes
    out.sum().backward()
    torch.testing.assert_close(x.grad, expected_weight.sum(dim=0).to(dtype).expand_as(x), atol=2e-3, rtol=2e-3)
