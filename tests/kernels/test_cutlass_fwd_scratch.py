# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded forward scratch for the Machete and Swordfish Python wrappers.

Native Machete (SM90) and Swordfish (SM100) kernels do not run on the Ada or
Blackwell consumer GPUs used for this repository's tests.  These regressions
therefore mock the native entry point with a call-local stand-in that allocates
the same output and weight tensors, and pin the wrapper's allocation contract
on CPU (in-place epilogue) and CUDA (peak transient memory).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from gptqmodel.nn_modules.qlinear import machete as machete_module
from gptqmodel.nn_modules.qlinear import machete_awq as machete_awq_module
from gptqmodel.nn_modules.qlinear import swordfish as swordfish_module
from gptqmodel.nn_modules.qlinear._numerics import linear_wide_bias


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for peak-memory checks")

MACHETE_CASES = (
    (machete_module, machete_module.MacheteLinear),
    (machete_awq_module, machete_awq_module.AwqMacheteLinear),
)


def _bare_machete(module_module, cls, *, in_features=128, out_features=128, bias=None):
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    module.group_size = module.in_features = in_features
    module.out_features = out_features
    module.scales = torch.full((1, out_features), 0.01, dtype=torch.float16)
    module.qzeros = torch.full((1, out_features), 0.0, dtype=torch.float16)
    module.qweight = torch.empty(16, out_features, dtype=torch.int32)
    module.weight_type = 0
    module.has_zero_points = False
    module.input_perm = torch.empty(0, dtype=torch.int32)
    module.bias = bias
    module.adapter = None
    return module


@pytest.mark.parametrize(("module_module", "cls"), MACHETE_CASES)
@pytest.mark.parametrize("activation_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_machete_bias_folds_into_the_call_owned_fp32_image(module_module, cls, activation_dtype, bias_dtype):
    out_features = 32
    module = _bare_machete(
        module_module,
        cls,
        in_features=32,
        out_features=out_features,
        bias=torch.linspace(-0.5, 0.5, out_features, dtype=bias_dtype),
    )
    x = torch.ones((2, 32), dtype=activation_dtype)
    native_output = torch.full((2, out_features), 0.25, dtype=torch.float32)
    original = native_output.clone()

    with mock.patch.object(module_module, "machete_mm", return_value=native_output):
        actual = module(x)

    promoted = torch.promote_types(original.dtype, module.bias.dtype)
    if promoted == original.dtype:
        expected = (original + module.bias).to(activation_dtype)
    else:
        expected = (original.to(torch.float64) + module.bias.to(torch.float64)).to(activation_dtype)
    assert actual.dtype is activation_dtype
    assert torch.equal(actual, expected)

    if promoted == original.dtype:
        # The wrapper owns the native FP32 image and folds the bias into it.
        # A second output-sized FP32 tensor would be needed otherwise.
        assert torch.equal(native_output, (original + module.bias).to(torch.float32))
    else:
        # FP64 bias keeps the wide promotion, so the caller-owned image is not
        # mutated in place.
        assert torch.equal(native_output, original)


def _activation_module(kind, in_features, out_features, perm):
    if kind == "machete":
        module = _bare_machete(
            machete_module,
            machete_module.MacheteLinear,
            in_features=in_features,
            out_features=out_features,
        )
        module.group_size = 128
        module.scales = torch.empty((in_features // 128, out_features), dtype=torch.float16).fill_(0.01)
        module.input_perm = perm
        return module, machete_module, "machete_mm"

    module = swordfish_module.SwordfishLinear.__new__(swordfish_module.SwordfishLinear)
    torch.nn.Module.__init__(module)
    module.group_size = 128
    module.requested_group_size = 128
    module.in_features = in_features
    module.out_features = out_features
    module.bits = 4
    module.weight_type = 0
    module.scales = torch.empty((in_features // 128, out_features), dtype=torch.float16).fill_(0.01)
    module.qzeros = torch.empty(0, dtype=torch.int32)
    module.qweight = torch.empty((1,), dtype=torch.int32)
    module.has_zero_points = False
    module.input_perm = perm
    module.bias = None
    module.adapter = None
    module.kernel = SimpleNamespace(swordfish_dense_m=None, swordfish_deterministic=None)
    return module, swordfish_module, "swordfish_mm"


@pytest.mark.parametrize("kind", ["machete", "swordfish"])
def test_permuted_activation_is_packed_once_and_matches_the_flattened_reference(kind):
    rows, in_features, out_features = 8, 64, 16
    perm = torch.arange(in_features - 1, -1, -1, dtype=torch.int32)
    base = torch.randn((rows, 3, in_features), dtype=torch.float16)
    x = base[:, -1:, :]
    assert not x.is_contiguous()
    module, mod, op_name = _activation_module(kind, in_features, out_features, perm)
    seen = {}

    def fake_mm(*, a, **kwargs):
        seen["a"] = a
        return torch.empty((a.shape[0], out_features), dtype=a.dtype)

    with mock.patch.object(mod, op_name, side_effect=fake_mm):
        out = module(x)

    reference = x.reshape(-1, in_features).contiguous()[:, perm.long()]
    assert seen["a"].is_contiguous()
    assert torch.equal(seen["a"], reference)
    assert out.shape == (rows, 1, out_features)


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize(("module_module", "cls"), MACHETE_CASES)
def test_machete_bias_prefill_peak_memory_is_bounded(module_module, cls):
    rows, in_features, out_features = 1024, 4096, 4096
    module = _bare_machete(
        module_module,
        cls,
        in_features=in_features,
        out_features=out_features,
        bias=torch.zeros(out_features, dtype=torch.float32, device="cuda"),
    )
    module.scales = torch.empty((in_features // 128, out_features), dtype=torch.float16, device="cuda").fill_(0.01)
    module.qzeros = torch.empty(0, dtype=torch.int32, device="cuda")
    module.qweight = torch.empty((1,), dtype=torch.int32, device="cuda")
    x = torch.randn((rows, in_features), dtype=torch.float16, device="cuda")

    def fake_mm(*, a, **kwargs):
        return torch.empty((a.shape[0], out_features), dtype=torch.float32, device="cuda")

    with mock.patch.object(module_module, "machete_mm", side_effect=fake_mm):
        module(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline

    # Old path: fp32 image (16 MiB) + fp32 bias sum (16 MiB) + fp16 cast (8 MiB).
    # Fixed path: fp32 image + fp16 cast = 24 MiB.
    assert peak < 32 * 1024 * 1024, f"peak {peak / 1048576:.2f} MiB exceeds 32 MiB"


@requires_cuda
@pytest.mark.cuda
def test_swordfish_bias_prefill_peak_memory_is_bounded():
    rows, in_features, out_features = 4096, 4096, 4096
    x = torch.randn((rows, in_features), dtype=torch.float16, device="cuda")
    bias = torch.full((out_features,), 0.25, dtype=torch.float32, device="cuda")
    packed = torch.empty((1,), dtype=torch.int32, device="cuda")
    scales = torch.empty((in_features // 128, out_features), dtype=torch.float16, device="cuda").fill_(0.01)

    def fake_dequant(**kwargs):
        weight = torch.empty((in_features, out_features), dtype=torch.float16, device="cuda")
        weight.fill_(0.01)
        return weight

    def run():
        with mock.patch.object(swordfish_module, "swordfish_dequant_dense", side_effect=fake_dequant):
            return swordfish_module._wide_bias_linear(
                x,
                packed,
                scales,
                None,
                bias,
                bits=4,
                group_size=128,
                in_features=in_features,
                out_features=out_features,
            )

    run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline

    # Old path: 32 MiB weight + 64 MiB fp32 output + 64 MiB fp32 bias sum.
    # Fixed path: 32 MiB weight + 64 MiB fp32 output, weight released before
    # the in-place bias add and fp16 cast.
    assert peak < 128 * 1024 * 1024, f"peak {peak / 1048576:.2f} MiB exceeds 128 MiB"


@requires_cuda
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["machete", "swordfish"])
def test_permuted_strided_activation_peak_memory_is_bounded(kind):
    rows, in_features, out_features = 2048, 4096, 64
    perm = torch.arange(in_features - 1, -1, -1, dtype=torch.int32, device="cuda")
    base = torch.randn((rows, 7, in_features), dtype=torch.float16, device="cuda")
    x = base[:, -1:, :]
    assert not x.is_contiguous()
    module, mod, op_name = _activation_module(kind, in_features, out_features, perm)

    def fake_mm(*, a, **kwargs):
        return torch.empty((a.shape[0], out_features), dtype=a.dtype, device="cuda")

    with mock.patch.object(mod, op_name, side_effect=fake_mm):
        module(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline

    # Old path: contiguous copy (16 MiB) + permuted copy (16 MiB).
    # Fixed path: one permuted contiguous copy (16 MiB).
    assert peak < 24 * 1024 * 1024, f"peak {peak / 1048576:.2f} MiB exceeds 24 MiB"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.float32, torch.float64])
def test_swordfish_wide_bias_matches_the_linear_wide_bias_oracle(dtype, bias_dtype):
    """The in-place fast path keeps the exact linear_wide_bias output."""

    torch.manual_seed(0)
    in_features, out_features, rows = 256, 384, 8
    x = torch.randn((rows, in_features), dtype=dtype)
    weight = torch.randn((in_features, out_features), dtype=dtype) * 0.05
    bias = torch.randn((out_features,), dtype=bias_dtype) * 10.0

    with mock.patch.object(swordfish_module, "swordfish_dequant_dense", return_value=weight):
        actual = swordfish_module._wide_bias_linear(
            x,
            None,
            None,
            None,
            bias,
            bits=4,
            group_size=128,
            in_features=in_features,
            out_features=out_features,
        )
    expected = linear_wide_bias(x, weight.t(), bias)
    assert actual.dtype is dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("cls", "module_name", "prepack_name", "g_idx"),
    [
        (
            machete_module.MacheteLinear,
            "gptqmodel.nn_modules.qlinear.machete",
            "machete_prepack_B",
            "identity",
        ),
        (
            swordfish_module.SwordfishLinear,
            "gptqmodel.nn_modules.qlinear.swordfish",
            "swordfish_prepack_B",
            "identity",
        ),
        (
            machete_module.MacheteLinear,
            "gptqmodel.nn_modules.qlinear.machete",
            "machete_prepack_B",
            "swapped",
        ),
        (
            swordfish_module.SwordfishLinear,
            "gptqmodel.nn_modules.qlinear.swordfish",
            "swordfish_prepack_B",
            "swapped",
        ),
    ],
)
def test_identity_desc_act_permutation_is_not_kept_for_forward(cls, module_name, prepack_name, g_idx):
    import importlib

    module = importlib.import_module(module_name)
    with mock.patch.object(cls, "validate", classmethod(lambda klass, **kw: (True, None))):
        layer = cls(
            bits=4,
            group_size=128,
            desc_act=True,
            sym=True,
            in_features=256,
            out_features=128,
            bias=False,
        )
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(0.1)
    order = torch.arange(256, dtype=torch.int32)
    if g_idx == "swapped":
        order[0], order[1] = 1, 0
    layer.g_idx.copy_(order)
    with mock.patch.object(module, prepack_name, side_effect=lambda *args, **kwargs: args[0].clone()):
        layer.post_init()

    expected = 0 if g_idx == "identity" else 256
    assert layer.input_perm.numel() == expected
