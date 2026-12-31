# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import FITQConfig, OffloadConfig
from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import TetraConfig
from gptqmodel.quantization.fitq import FITQ
from gptqmodel.quantization.tetra import Tetra


@pytest.fixture(scope="module")
def tetra_fixture():
    torch.manual_seed(11682)
    linear = torch.nn.Linear(26, 8, bias=True)
    hessian = torch.eye(26, dtype=torch.float32)
    task = Tetra(
        linear,
        TetraConfig(search_effort="fast", percdamp=0.05, offload=OffloadConfig(enabled=False)),
    )
    task.nsamples = 256
    result, _ = task.quantize_weight(linear.weight.detach().float(), hessian)
    return linear, result


@pytest.fixture(scope="module")
def fitq_fixture():
    torch.manual_seed(11682)
    linear = torch.nn.Linear(32, 16, bias=True)
    inputs = torch.randn(128, 32)
    task = FITQ(
        linear,
        FITQConfig(bits=3, keep=16, offload=OffloadConfig(enabled=False)),
        bits=3,
    )
    task.add_batch(inputs)
    result, _, _ = task.quantize()
    return linear, result


def _tetra_module(linear):
    return TetraLinear(
        bits=2,
        in_features=linear.in_features,
        out_features=linear.out_features,
        bias=linear.bias is not None,
        register_buffers=False,
    )


def _fitq_module(linear):
    return FITQLinear(
        bits=3,
        in_features=linear.in_features,
        out_features=linear.out_features,
        bias=linear.bias is not None,
        register_buffers=False,
    )


def _snapshot(module):
    return {name: tensor.clone() for name, tensor in module.state_dict().items()}


def _assert_unchanged(module, before):
    after = module.state_dict()
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor), name


@pytest.mark.parametrize(
    "field,mutate",
    [
        ("codes", lambda value: value[:1]),
        ("codes", lambda value: value[0]),
        ("codes", lambda value: value.to(torch.int16)),
        ("row_scales", lambda value: value[:1]),
        ("row_scales", lambda value: value.to(torch.float64)),
        ("row_scales", lambda value: torch.full_like(value, float("nan"))),
        ("gain_centroids", lambda value: value[:1]),
        ("gain_centroids", lambda value: value.to(torch.float64)),
        ("gain_centroids", lambda value: torch.tensor([0.0, 1.0])),
        ("rotation_signs", lambda value: value[:1]),
        ("rotation_signs", lambda value: value.to(torch.float64)),
        ("rotation_signs", lambda value: torch.full_like(value, 2.0)),
        ("rotation_small", lambda value: value[:1]),
        ("rotation_small", lambda value: value.to(torch.float64)),
        ("rotation_small", lambda value: torch.full_like(value, 2.0)),
        ("tail", lambda value: value[:1]),
        ("tail", lambda value: value.to(torch.float64)),
        ("tail", lambda value: torch.full_like(value, float("nan"))),
    ],
)
def test_tetra_pack_rejects_invalid_payload_without_mutating_buffers(
    tetra_fixture, field, mutate
):
    linear, result = tetra_fixture
    module = _tetra_module(linear)
    module.pack(linear=linear, tetra_result=result)
    before = _snapshot(module)
    bad = replace(result, **{field: mutate(getattr(result, field))})

    with pytest.raises(ValueError):
        module.pack(linear=linear, tetra_result=bad)

    _assert_unchanged(module, before)


def test_tetra_pack_accepts_valid_payload_after_rejected_pack(tetra_fixture):
    linear, result = tetra_fixture
    module = _tetra_module(linear)
    module.pack(linear=linear, tetra_result=result)
    before = _snapshot(module)
    bad = replace(result, codes=result.codes[:1])
    with pytest.raises(ValueError):
        module.pack(linear=linear, tetra_result=bad)
    _assert_unchanged(module, before)

    module.pack(linear=linear, tetra_result=result)
    assert torch.equal(module.codes, result.codes)
    assert torch.equal(module.row_scales, result.row_scales)
    assert torch.equal(module.gain_centroids, result.gain_centroids)
    assert torch.equal(module.rotation_signs, result.rotation_signs)
    assert torch.equal(module.rotation_small, result.rotation_small)
    assert torch.equal(module.tail, result.tail)


def test_tetra_pack_rejects_invalid_payload_before_allocating_buffers(tetra_fixture):
    linear, result = tetra_fixture
    module = _tetra_module(linear)
    assert not hasattr(module, "codes")
    bad = replace(result, codes=result.codes[:1])

    with pytest.raises(ValueError):
        module.pack(linear=linear, tetra_result=bad)

    assert not hasattr(module, "codes")


def test_tetra_pack_rejects_truncated_bias_without_mutating_buffers(tetra_fixture):
    linear, result = tetra_fixture
    module = _tetra_module(linear)
    module.pack(linear=linear, tetra_result=result)
    before = _snapshot(module)
    truncated = SimpleNamespace(bias=linear.bias[:1])

    with pytest.raises(ValueError, match="bias must have shape"):
        module.pack(linear=truncated, tetra_result=result)

    _assert_unchanged(module, before)


@pytest.mark.parametrize(
    "field,mutate",
    [
        ("streams", lambda value: value[:1]),
        ("streams", lambda value: value.reshape(-1)),
        ("streams", lambda value: value.to(torch.int64)),
        ("s_row", lambda value: value[:1].reshape(1)),
        ("s_row", lambda value: value.to(torch.float32)),
        ("s_row", lambda value: torch.full_like(value, float("nan"))),
        ("s_row", lambda value: torch.full_like(value, -1.0)),
        ("sign_in", lambda value: value[:0]),
        ("sign_in", lambda value: value.to(torch.int64)),
        ("sign_out", lambda value: value[:0]),
        ("sign_out", lambda value: value.to(torch.int64)),
        ("unit", lambda value: float("nan")),
        ("unit", lambda value: 0.0),
        ("rot_in", lambda value: 3),
        ("rot_out", lambda value: 3),
    ],
)
def test_fitq_pack_rejects_invalid_payload_without_mutating_buffers(
    fitq_fixture, field, mutate
):
    linear, result = fitq_fixture
    module = _fitq_module(linear)
    module.pack(linear=linear, fitq_result=result)
    before = _snapshot(module)
    bad = replace(result, **{field: mutate(getattr(result, field))})

    with pytest.raises(ValueError):
        module.pack(linear=linear, fitq_result=bad)

    _assert_unchanged(module, before)


def test_fitq_pack_accepts_valid_payload_after_rejected_pack(fitq_fixture):
    linear, result = fitq_fixture
    module = _fitq_module(linear)
    module.pack(linear=linear, fitq_result=result)
    before = _snapshot(module)
    bad = replace(result, streams=result.streams[:1])
    with pytest.raises(ValueError):
        module.pack(linear=linear, fitq_result=bad)
    _assert_unchanged(module, before)

    module.pack(linear=linear, fitq_result=result)
    assert torch.equal(module.fitq_streams, result.streams)
    assert torch.equal(module.s_row_f16().cpu(), result.s_row)
    assert torch.equal(module.fitq_sign_in.cpu(), result.sign_in)
    assert torch.equal(module.fitq_sign_out.cpu(), result.sign_out)


def test_fitq_pack_rejects_invalid_payload_before_allocating_buffers(fitq_fixture):
    linear, result = fitq_fixture
    module = _fitq_module(linear)
    assert not hasattr(module, "fitq_streams")
    bad = replace(result, streams=result.streams[:1])

    with pytest.raises(ValueError):
        module.pack(linear=linear, fitq_result=bad)

    assert not hasattr(module, "fitq_streams")


def test_fitq_pack_rejects_truncated_bias_without_mutating_buffers(fitq_fixture):
    linear, result = fitq_fixture
    module = _fitq_module(linear)
    module.pack(linear=linear, fitq_result=result)
    before = _snapshot(module)
    truncated = SimpleNamespace(bias=linear.bias[:1])

    with pytest.raises(ValueError, match="bias must have shape"):
        module.pack(linear=truncated, fitq_result=result)

    _assert_unchanged(module, before)


@pytest.mark.parametrize("packed", [False, True], ids=["deferred", "packed"])
def test_tetra_pack_rejects_missing_required_tail(tetra_fixture, packed):
    linear, result = tetra_fixture
    module = _tetra_module(linear)
    if packed:
        module.pack(linear, tetra_result=result)
    before = _snapshot(module)

    with pytest.raises(ValueError, match="buffer `tail`"):
        module.pack(linear, tetra_result=replace(result, tail=None))

    _assert_unchanged(module, before)


@pytest.mark.parametrize("packed", [False, True], ids=["deferred", "packed"])
@pytest.mark.parametrize("unit", [2.0**-150, 2.0**128], ids=["underflow", "overflow"])
def test_fitq_pack_validates_stored_unit(fitq_fixture, packed, unit):
    linear, result = fitq_fixture
    module = _fitq_module(linear)
    if packed:
        module.pack(linear, fitq_result=result)
    before = _snapshot(module)

    with pytest.raises(ValueError, match="unit must be positive and finite"):
        module.pack(linear, fitq_result=replace(result, unit=unit))

    _assert_unchanged(module, before)
    smallest = 2.0**-149
    module.pack(linear, fitq_result=replace(result, unit=smallest))
    module.post_init()
    assert module.unit == smallest


def test_fitq_pack_rejects_meta_streams_before_allocating_buffers(fitq_fixture):
    linear, result = fitq_fixture
    module = _fitq_module(linear)
    invalid = replace(result, streams=torch.empty_like(result.streams, device="meta"))

    with pytest.raises(ValueError, match="buffer `fitq_streams`"):
        module.pack(linear, fitq_result=invalid)

    _assert_unchanged(module, {})


def test_llvq_pack_rejects_invalid_indices_before_writing(tetra_fixture):
    from gptqmodel.nn_modules.qlinear.llvq_torch import LLVQLinear
    from gptqmodel.quantization.llvq_codec import SHAPE_COUNT

    linear, result = tetra_fixture
    module = LLVQLinear(bits=2, in_features=26, out_features=8, bias=True)
    before = _snapshot(module)
    assert module.nblocks == 1
    codes = torch.zeros_like(result.codes)
    codes[0, 0] = torch.tensor(list(SHAPE_COUNT.to_bytes(6, "little")), dtype=torch.uint8)

    with pytest.raises(ValueError, match="invalid shell index"):
        module.pack(linear, tetra_result=replace(result, codes=codes))

    _assert_unchanged(module, before)
    codes.zero_()
    module.pack(linear, tetra_result=replace(result, codes=codes))
    module.post_init()
    assert torch.equal(module.shell_codes, codes)


@pytest.mark.parametrize("kind", ["complex", "meta", "integer"])
@pytest.mark.parametrize("codec", ["tetra", "fitq"])
def test_pack_rejects_invalid_bias_before_allocation(request, codec, kind):
    linear, result = request.getfixturevalue(f"{codec}_fixture")
    module = (_tetra_module if codec == "tetra" else _fitq_module)(linear)
    if kind == "complex":
        bias = linear.bias.detach() + 1j
    elif kind == "meta":
        bias = linear.bias.detach().to("meta")
    else:
        bias = torch.full_like(linear.bias, 2**54 + 1, dtype=torch.int64)
    before = _snapshot(module)
    with pytest.raises(ValueError, match="bias"):
        module.pack(SimpleNamespace(bias=bias), **{f"{codec}_result": result})
    _assert_unchanged(module, before)
