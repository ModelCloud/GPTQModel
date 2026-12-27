# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TorchLinear dispatch cache: no redundant gates, no stale verdicts (#9817)."""

import math

import pytest
import torch

from gptqmodel.nn_modules.qlinear import torch as torch_linear_mod
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.utils import arch


IN_FEATURES = 64
OUT_FEATURES = 64
GROUP_SIZE = 32

CUDA_IN_FEATURES = 128
CUDA_OUT_FEATURES = 64


class _FakeBuffer:
    """Device-tagged packed buffer stand-in for CPU-only dispatch tests."""

    def __init__(
        self,
        shape,
        *,
        dtype=torch.int32,
        device=torch.device("cuda:0"),
        contiguous=True,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        return math.prod(self.shape)

    def is_inference(self) -> bool:
        return False


class _FakeActivation:
    """Activation stand-in exposing only the attributes dispatch reads."""

    def __init__(
        self,
        rows,
        cols=IN_FEATURES,
        *,
        dtype=torch.float16,
        device=torch.device("cuda:0"),
        contiguous=True,
        requires_grad=False,
    ):
        self.shape = (rows, cols)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous
        self.requires_grad = requires_grad

    def is_contiguous(self) -> bool:
        return self._contiguous


def _build_cpu_layer(cls=TorchLinear):
    is_sinq = cls is SinqLinear
    module = (
        cls(
            bits=4,
            group_size=GROUP_SIZE,
            sym=not is_sinq,
            desc_act=False,
            in_features=IN_FEATURES,
            out_features=OUT_FEATURES,
            pack_dtype=torch.int32,
            register_buffers=True,
            format=FORMAT.SINQ if is_sinq else FORMAT.GPTQ_V2,
            compile=False,
        )
        .to(device="cpu", dtype=torch.float16)
        .eval()
    )
    with torch.no_grad():
        module.qweight.copy_(torch.randint(-(2**31), 2**31, module.qweight.shape, dtype=torch.int32))
        module.qzeros.copy_(torch.randint(-(2**31), 2**31, module.qzeros.shape, dtype=torch.int32))
        module.scales.fill_(0.01)
        module.g_idx.copy_(torch.arange(IN_FEATURES, dtype=torch.int32) // GROUP_SIZE)
    module.qzero_format(format=2)
    module.post_init()
    return module


def _install_fake_dispatch_buffers(module):
    # Fake CUDA-tagged packed buffers let the fused dispatch gates run on a
    # CPU-only host. ``scales`` stays a real tensor because the range guard
    # reduces its values.
    module._rocm_arch_is_fused = lambda x: True
    module._gptq_gemm_uniform_group_for_current_g_idx = lambda: False
    module._init_wf_unsqueeze_buffers = lambda *args, **kwargs: None
    module._buffers["qweight"] = _FakeBuffer((8, OUT_FEATURES))
    module._buffers["qzeros"] = _FakeBuffer((2, 8))
    module._buffers["g_idx"] = _FakeBuffer((IN_FEATURES,))
    return module


@pytest.fixture(autouse=True)
def _clear_arch_cache():
    arch.clear_arch_cache()
    yield
    arch.clear_arch_cache()


@pytest.fixture
def fake_layer_factory(monkeypatch):
    # Pin the architecture answers so these tests behave the same on CUDA,
    # ROCm and CPU-only hosts.
    monkeypatch.setattr(torch_linear_mod, "IS_ROCM", True)
    monkeypatch.setattr(torch_linear_mod, "_TRITON_DEQUANT_AVAILABLE", True)
    monkeypatch.setattr(torch_linear_mod, "validate_g_idx_bounds", lambda *a, **k: None)
    monkeypatch.setattr(torch_linear_mod, "_fused_arch_key", lambda device: "sm_89")
    monkeypatch.setattr(torch_linear_mod, "_ROCM_GEMM_GATE_LIMITS", lambda arch: (64, 0))
    monkeypatch.setattr(
        torch_linear_mod,
        "_arch_gemm_fused_dtypes",
        lambda arch: frozenset({"float16", "bfloat16"}),
    )
    monkeypatch.setattr(torch_linear_mod, "_arch_gemm_max_out_features", lambda arch: 0)

    def make(cls=TorchLinear):
        module = _build_cpu_layer(cls)
        return _install_fake_dispatch_buffers(module)

    return make


def _spy(monkeypatch_obj, module, name):
    original = getattr(module, name)
    calls = []

    def wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch_obj.setattr(module, name, wrapped)
    return calls


def _assert_decisions(module, *, gemv, gemm):
    assert module._can_use_rocm_gemv(_FakeActivation(1)) is gemv
    assert module._can_use_rocm_gemm(_FakeActivation(8)) is gemm


def _assert_both(module, value):
    _assert_decisions(module, gemv=value, gemm=value)


def test_dispatch_predicates_are_not_recomputed(fake_layer_factory, monkeypatch):
    x1 = _FakeActivation(1)
    x8 = _FakeActivation(8)

    module = fake_layer_factory()
    decoded = _spy(monkeypatch, module, "_decoded_weight_fits")
    triton = _spy(monkeypatch, module, "_can_use_triton_dequant")
    assert module._can_use_rocm_fused(x1) is True
    assert module._can_use_rocm_fused(x1) is True
    assert len(decoded) == 1
    assert len(triton) == 1

    module = fake_layer_factory()
    decoded = _spy(monkeypatch, module, "_decoded_weight_fits")
    triton = _spy(monkeypatch, module, "_can_use_triton_dequant")
    assert module._can_use_rocm_gemv(x1) is True
    assert module._can_use_rocm_gemv(x1) is True
    assert len(decoded) == 1
    assert len(triton) == 1

    module = fake_layer_factory()
    decoded = _spy(monkeypatch, module, "_decoded_weight_fits")
    triton = _spy(monkeypatch, module, "_can_use_triton_dequant")
    gate = _spy(monkeypatch, module, "_rocm_gemm_gate")
    assert module._can_use_rocm_gemm(x8) is True
    assert module._can_use_rocm_gemm(x8) is True
    assert len(gate) == 1
    assert len(decoded) == 1
    assert len(triton) == 1


def test_dispatch_flags_and_config_invalidate(fake_layer_factory):
    module = fake_layer_factory()
    _assert_both(module, True)

    module._rocm_gemv_enabled = False
    _assert_decisions(module, gemv=False, gemm=True)
    module._rocm_gemv_enabled = True
    _assert_both(module, True)

    module._rocm_gemm_enabled = False
    _assert_decisions(module, gemv=True, gemm=False)
    module._rocm_gemm_enabled = True
    _assert_both(module, True)

    module._triton_dequant_enabled = False
    _assert_both(module, False)
    module._triton_dequant_enabled = True
    _assert_both(module, True)

    module.train()
    _assert_both(module, False)
    module.eval()
    _assert_both(module, True)

    for attr, bad, good in (
        ("bits", 3, 4),
        ("planar", True, False),
        ("pack_dtype", torch.int16, torch.int32),
    ):
        setattr(module, attr, bad)
        _assert_both(module, False)
        setattr(module, attr, good)
        _assert_both(module, True)

    module.qzero_format(format=1)
    _assert_both(module, False)
    module.qzero_format(format=2)
    _assert_both(module, True)


def test_dispatch_tensor_mutations_invalidate(fake_layer_factory):
    module = fake_layer_factory()
    _assert_both(module, True)

    # In-place value change bumps the scale tensor version.
    module.scales.fill_(1e4)
    _assert_both(module, False)
    module.scales.fill_(0.01)
    _assert_both(module, True)

    # Replacing the scale buffer must invalidate by identity/pointer.
    module.scales = torch.full_like(module.scales, 1e4)
    _assert_both(module, False)
    module.scales = torch.full_like(module.scales, 0.01)
    _assert_both(module, True)

    # Non-contiguous scales cannot feed the Triton dequant path.
    contiguous = module.scales
    strided = torch.empty((2, OUT_FEATURES * 2), dtype=contiguous.dtype)
    strided[:, ::2] = 0.01
    module.scales = strided[:, ::2]
    assert not module.scales.is_contiguous()
    _assert_both(module, False)
    module.scales = contiguous.clone()
    _assert_both(module, True)

    # g_idx geometry and device changes.
    module._buffers["g_idx"] = _FakeBuffer((IN_FEATURES // 2,))
    _assert_both(module, False)
    module._buffers["g_idx"] = _FakeBuffer((IN_FEATURES,))
    _assert_both(module, True)

    module._buffers["g_idx"] = _FakeBuffer((IN_FEATURES,), device=torch.device("cpu"))
    _assert_both(module, False)
    module._buffers["g_idx"] = _FakeBuffer((IN_FEATURES,))
    _assert_both(module, True)

    # qweight contiguity, device and direct replacement.
    module._buffers["qweight"]._contiguous = False
    _assert_both(module, False)
    module._buffers["qweight"]._contiguous = True
    _assert_both(module, True)

    module._buffers["qweight"].device = torch.device("cpu")
    _assert_both(module, False)
    module._buffers["qweight"].device = torch.device("cuda:0")
    _assert_both(module, True)

    module._buffers["qweight"] = _FakeBuffer((8, OUT_FEATURES), device=torch.device("cpu"))
    _assert_both(module, False)
    module._buffers["qweight"] = _FakeBuffer((8, OUT_FEATURES))
    _assert_both(module, True)

    module._buffers["qzeros"]._contiguous = False
    _assert_both(module, False)
    module._buffers["qzeros"]._contiguous = True
    _assert_both(module, True)

    # A .data write bumps no version counter; an explicit clear or post_init
    # must still discard the dispatch verdict.
    module.scales.data.fill_(1e4)
    module.clear_weight_cache()
    _assert_both(module, False)
    module.scales.data.fill_(0.01)
    module.clear_weight_cache()
    _assert_both(module, True)
    module.scales.data.fill_(1e4)
    module.post_init()
    _assert_both(module, False)
    module.scales.data.fill_(0.01)
    module.post_init()
    _assert_both(module, True)


def test_sinq_dispatch_tracks_scale_mutations(fake_layer_factory):
    module = fake_layer_factory(SinqLinear)
    _assert_both(module, True)

    # The Sinkhorn column scale changes the folded weight range without
    # touching the affine scales.
    module.sinq_scale.fill_(1e6)
    assert module._can_use_rocm_gemv(_FakeActivation(1)) is True
    assert module._can_use_rocm_gemm(_FakeActivation(8)) is False
    module.sinq_scale = torch.ones_like(module.sinq_scale)
    _assert_both(module, True)

    module.scales.fill_(1e4)
    assert module._can_use_rocm_gemv(_FakeActivation(1)) is True
    assert module._can_use_rocm_gemm(_FakeActivation(8)) is False
    module.scales.fill_(0.01)
    _assert_both(module, True)

    module.codebook = "nf4"
    _assert_both(module, False)
    module.codebook = "uniform"
    _assert_both(module, True)


def test_dispatch_cache_tracks_grad_requirements(fake_layer_factory):
    for cls in (TorchLinear, SinqLinear):
        module = fake_layer_factory(cls)
        _assert_both(module, True)
        assert module._can_use_triton_dequant() is True

        # Grad-enabled fast paths must not drop a scale gradient.
        module.scales.requires_grad_(True)
        _assert_both(module, False)
        assert module._can_use_triton_dequant() is False

        # No-grad execution can still use the fast paths, and the cached
        # verdicts must flip back when grad mode is re-enabled.
        with torch.no_grad():
            _assert_both(module, True)
            assert module._can_use_triton_dequant() is True
        _assert_both(module, False)
        assert module._can_use_triton_dequant() is False

        module.scales.requires_grad_(False)
        _assert_both(module, True)
        assert module._can_use_triton_dequant() is True

        if cls is SinqLinear:
            # The fused kernel consumes sinq_scale; the Triton weight decode
            # does not, so only the fused verdict changes.
            module.sinq_scale.requires_grad_(True)
            _assert_both(module, False)
            assert module._can_use_triton_dequant() is True
            with torch.no_grad():
                _assert_both(module, True)
            module.sinq_scale.requires_grad_(False)
            _assert_both(module, True)


def test_dispatch_gemm_profile_follows_arch_cache_clear(fake_layer_factory, monkeypatch):
    arch_name = ["sm_89"]
    monkeypatch.setattr(torch_linear_mod, "_fused_arch_key", lambda device: arch_name[0])
    monkeypatch.setattr(
        torch_linear_mod,
        "_ROCM_GEMM_GATE_LIMITS",
        lambda arch: (64, 0) if arch == "sm_89" else (0, 0),
    )
    module = fake_layer_factory()
    x8 = _FakeActivation(8)
    assert module._can_use_rocm_gemm(x8) is True

    arch_name[0] = "sm_90"
    # The profile is cached until the shared architecture cache is cleared.
    assert module._can_use_rocm_gemm(x8) is True
    arch.clear_arch_cache()
    assert module._can_use_rocm_gemm(x8) is False

    arch_name[0] = "sm_89"
    arch.clear_arch_cache()
    assert module._can_use_rocm_gemm(x8) is True


def _require_fused_cuda():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("Ada/Blackwell CUDA GPU required")
    if not torch_linear_mod._TRITON_DEQUANT_AVAILABLE:
        pytest.skip("Triton dequant is unavailable")
    if not arch.is_cuda_fused(0):
        pytest.skip("fused GPTQ kernels require Ada/Blackwell CUDA")


def _build_cuda_layer():
    module = (
        TorchLinear(
            bits=4,
            group_size=GROUP_SIZE,
            sym=True,
            desc_act=False,
            in_features=CUDA_IN_FEATURES,
            out_features=CUDA_OUT_FEATURES,
            pack_dtype=torch.int32,
            register_buffers=True,
            compile=False,
        )
        .to(device="cuda:0", dtype=torch.float16)
        .eval()
    )
    with torch.no_grad():
        module.qweight.copy_(
            torch.randint(
                -(2**31),
                2**31,
                module.qweight.shape,
                device="cuda",
                dtype=torch.int32,
            )
        )
        module.qzeros.copy_(
            torch.randint(
                -(2**31),
                2**31,
                module.qzeros.shape,
                device="cuda",
                dtype=torch.int32,
            )
        )
        module.scales.fill_(0.01)
        module.g_idx.copy_(torch.arange(CUDA_IN_FEATURES, device="cuda", dtype=torch.int32) // GROUP_SIZE)
    module.qzero_format(format=2)
    module.post_init()
    return module


@pytest.mark.cuda
def test_cuda_forward_reuses_dispatch_predicates(monkeypatch):
    _require_fused_cuda()
    x1 = torch.randn(1, CUDA_IN_FEATURES, device="cuda", dtype=torch.float16)
    x8 = torch.randn(8, CUDA_IN_FEATURES, device="cuda", dtype=torch.float16)

    module = _build_cuda_layer()
    decoded = _spy(monkeypatch, module, "_decoded_weight_fits")
    triton = _spy(monkeypatch, module, "_can_use_triton_dequant")
    gate = _spy(monkeypatch, module, "_rocm_gemm_gate")
    with torch.inference_mode():
        module(x1)
        module(x1)
    assert len(decoded) == 1
    assert len(triton) == 1
    assert len(gate) == 0

    module = _build_cuda_layer()
    decoded = _spy(monkeypatch, module, "_decoded_weight_fits")
    triton = _spy(monkeypatch, module, "_can_use_triton_dequant")
    gate = _spy(monkeypatch, module, "_rocm_gemm_gate")
    with torch.inference_mode():
        module(x8)
        module(x8)
    assert len(decoded) == 1
    assert len(triton) == 1
    assert len(gate) == 1


@pytest.mark.cuda
def test_cuda_dispatch_updates_on_mutations():
    _require_fused_cuda()
    module = _build_cuda_layer()
    x1 = torch.randn(1, CUDA_IN_FEATURES, device="cuda", dtype=torch.float16)
    x8 = torch.randn(8, CUDA_IN_FEATURES, device="cuda", dtype=torch.float16)

    def decisions():
        return (
            module._can_use_rocm_gemv(x1),
            module._can_use_rocm_gemm(x8),
        )

    assert decisions() == (True, True)

    module._rocm_gemv_enabled = False
    assert decisions() == (False, True)
    module._rocm_gemv_enabled = True
    assert decisions() == (True, True)

    module._rocm_gemm_enabled = False
    assert decisions() == (True, False)
    module._rocm_gemm_enabled = True
    assert decisions() == (True, True)

    module._triton_dequant_enabled = False
    assert decisions() == (False, False)
    module._triton_dequant_enabled = True
    assert decisions() == (True, True)

    module.train()
    assert decisions() == (False, False)
    module.eval()
    assert decisions() == (True, True)

    module.qzero_format(format=1)
    assert decisions() == (False, False)
    module.qzero_format(format=2)
    assert decisions() == (True, True)

    module.scales.fill_(1e4)
    assert decisions() == (False, False)
    module.scales.fill_(0.01)
    assert decisions() == (True, True)

    original_scales = module.scales
    module._buffers["scales"] = torch.full_like(original_scales, 1e4)
    assert decisions() == (False, False)
    module._buffers["scales"] = original_scales
    assert decisions() == (True, True)

    qweight = module.qweight
    module._buffers["qweight"] = qweight.t()
    assert decisions() == (False, False)
    module._buffers["qweight"] = qweight
    assert decisions() == (True, True)

    g_idx = module.g_idx
    module._buffers["g_idx"] = g_idx[: CUDA_IN_FEATURES // 2]
    assert decisions() == (False, False)
    module._buffers["g_idx"] = g_idx.to("cpu")
    assert decisions() == (False, False)
    module._buffers["g_idx"] = g_idx
    assert decisions() == (True, True)

    module.scales.data.fill_(1e4)
    module.clear_weight_cache()
    assert decisions() == (False, False)
    module.scales.data.fill_(0.01)
    module.clear_weight_cache()
    assert decisions() == (True, True)

    module.scales.data.fill_(1e4)
    module.post_init()
    assert decisions() == (False, False)
    module.scales.data.fill_(0.01)
    module.post_init()
    assert decisions() == (True, True)

    module.to("cpu")
    x1_cpu = torch.randn(1, CUDA_IN_FEATURES, dtype=torch.float16)
    x8_cpu = torch.randn(8, CUDA_IN_FEATURES, dtype=torch.float16)
    assert module._can_use_rocm_gemv(x1_cpu) is False
    assert module._can_use_rocm_gemm(x8_cpu) is False
    module.to("cuda:0")
    assert decisions() == (True, True)

    module.to(torch.float32)
    assert decisions() == (False, False)
    module.to(torch.float16)
    assert decisions() == (True, True)
