# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from tests.accelerator_gates import requires_nvidia_cuda


def _build_module() -> qqq_module.QQQLinear:
    return qqq_module.QQQLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=128,
        out_features=128,
        bias=False,
        register_buffers=True,
    )


def _build_cpu_torch_module(
    *,
    dtype: torch.dtype = torch.float16,
    group_size: int = 128,
) -> qqq_module.QQQTorchLinear:
    in_features = 256
    out_features = 128
    groups = in_features // group_size

    torch.manual_seed(900 + group_size)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    linear.weight.data.normal_(0, 0.08)
    scales = torch.rand((out_features, groups), dtype=torch.float16) * 0.04 + 0.01
    s_channel = torch.rand(out_features, dtype=torch.float32) * 0.001 + 0.002

    module = qqq_module.QQQTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    module.pack(linear, scales, s_channel)
    module.post_init()
    module.eval()
    return module.to(dtype=dtype)


def test_qqq_torch_cpu_int_mm_matches_fp32_fallback(monkeypatch):
    if not hasattr(torch, "_int_mm"):
        pytest.skip("torch._int_mm is unavailable")

    module = _build_cpu_torch_module()
    monkeypatch.setattr(qqq_module, "_qqq_cpu_kernel", lambda: None)
    x = torch.randn(17, module.in_features, dtype=torch.float16)

    quant_a, _ = module.dynamic_quant(x)
    weight, _ = module._dequantize_weight_for_torch()
    weight = weight.to(torch.int8).contiguous()
    if module._int8_matmul(quant_a, weight) is None:
        pytest.skip("torch._int_mm has no CPU kernel for this shape")

    with torch.inference_mode():
        optimized = module(x)

    original_int_mm = module._int8_matmul
    calls = []

    def recorded_int_mm(quant_a, weight):
        calls.append((tuple(quant_a.shape), tuple(weight.shape)))
        return original_int_mm(quant_a, weight)

    monkeypatch.setattr(module, "_int8_matmul", recorded_int_mm)
    with torch.inference_mode():
        recorded = module(x)
    assert calls == [(tuple(quant_a.shape), tuple(weight.shape))]
    torch.testing.assert_close(recorded, optimized, rtol=1e-5, atol=1e-5)

    monkeypatch.setattr(module, "_int8_matmul", lambda *_args: None)
    with torch.inference_mode():
        fallback = module(x)
    torch.testing.assert_close(fallback, optimized, rtol=1e-5, atol=1e-5)


def test_qqq_torch_cpu_int_mm_failure_is_shape_scoped(monkeypatch):
    if not hasattr(torch, "_int_mm"):
        pytest.skip("torch._int_mm is unavailable")

    module = _build_cpu_torch_module()
    x = torch.randn(11, module.in_features, dtype=torch.float16)
    quant_a, _ = module.dynamic_quant(x)
    weight, _ = module._dequantize_weight_for_torch()
    weight = weight.to(torch.int8).contiguous()
    monkeypatch.setattr(qqq_module, "_qqq_cpu_kernel", lambda: None)

    def unsupported(*_args):
        raise RuntimeError("no integer GEMM kernel for this shape")

    monkeypatch.setattr(torch, "_int_mm", unsupported)
    assert module._int8_matmul(quant_a, weight) is None
    assert (
        torch.device("cpu"),
        int(quant_a.shape[0]),
        int(quant_a.shape[1]),
        int(weight.shape[1]),
    ) in module._torch_int_mm_failed_shapes

    with torch.inference_mode():
        output = module(x)
    assert output.dtype == x.dtype
    assert output.shape == (x.shape[0], module.out_features)


_LARGE_K_IN_FEATURES = 262144
_LARGE_K_OUT_FEATURES = 64
_LARGE_K_CHANNEL_SCALE = 1.0 / 65536.0


def _build_large_k_cpu_module(*, mixed_signs: bool) -> qqq_module.QQQTorchLinear:
    """Build a real channelwise QQQ module whose contraction crosses INT32.

    ``in_features`` is 262144, twice the INT32 INT8-GEMM reduction limit, and
    the packed words are ``0x88888888``: every signed INT4 code is -8, which
    the Torch kernel expands to the INT8 value -128.  With an all-ones FP16
    activation the exact integer accumulator is 262144 * 127 * (-128), far
    outside the INT32 range, so a single-accumulator GEMM wraps silently.
    """

    in_features = _LARGE_K_IN_FEATURES
    out_features = _LARGE_K_OUT_FEATURES
    # Channelwise codes are signed INT4 scaled by 16: code -8 is the INT8 value
    # -128, code 7 is +112.  Both products are exact in FP16 at this scale.
    code_scale = 16.0 * _LARGE_K_CHANNEL_SCALE
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    if mixed_signs:
        negative = 7 * in_features // 8
        linear.weight.data[:, :negative] = -8.0 * code_scale
        linear.weight.data[:, negative:] = 7.0 * code_scale
    else:
        linear.weight.data.fill_(-8.0 * code_scale)
    scales = torch.full((out_features, 1), code_scale, dtype=torch.float16)
    module = qqq_module.QQQTorchLinear(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    module.pack(linear, scales)
    module.post_init()
    return module.eval()


def test_qqq_torch_cpu_int_mm_large_k_does_not_wrap():
    """K=262144 with the most negative code must not wrap a 32-bit accumulator."""

    if not hasattr(torch, "_int_mm"):
        pytest.skip("torch._int_mm is unavailable")

    module = _build_large_k_cpu_module(mixed_signs=False)
    activation = torch.ones(1, module.in_features, dtype=torch.float16)
    quant_a, _ = module.dynamic_quant(activation)
    weight = module._int8_weight_for_forward()
    assert torch.equal(weight, torch.full_like(weight, -128))
    assert torch.equal(quant_a, torch.full_like(quant_a, 127))

    exact = torch.matmul(quant_a.to(torch.int64), weight.to(torch.int64))
    exact_value = exact[0, 0].item()
    assert exact_value == -4261412864
    assert exact_value < torch.iinfo(torch.int32).min

    # The packed CPU kernel already declines this contraction; the Torch INT8
    # path must handle it instead of handing it to a single-accumulator GEMM.
    assert module._packed_cpu_matmul(quant_a) is None

    accum = module._int8_matmul(quant_a, weight)
    assert accum is not None
    torch.testing.assert_close(accum, exact.to(torch.float32), rtol=0, atol=0)
    # The pre-fix accumulator wrapped to +33554432, i.e. 2**32 away.
    assert accum[0, 0].item() != float(2**32 + exact_value)
    assert module._torch_int_mm_failed_shapes == set()

    with torch.inference_mode():
        output = module(activation)
    assert output.dtype == torch.float16
    # 262144 * 127 * (-128) / (127 * 65536) = -512, exactly representable.
    torch.testing.assert_close(output, torch.full_like(output, -512.0), rtol=0, atol=0)


def test_qqq_torch_cpu_int_mm_large_k_mixed_signs():
    """A long contraction with both signs must still use the exact accumulator."""

    if not hasattr(torch, "_int_mm"):
        pytest.skip("torch._int_mm is unavailable")

    module = _build_large_k_cpu_module(mixed_signs=True)
    activation = torch.ones(1, module.in_features, dtype=torch.float16)
    quant_a, s1 = module.dynamic_quant(activation)
    weight = module._int8_weight_for_forward()
    assert set(torch.unique(weight).tolist()) == {-128, 112}

    exact = torch.matmul(quant_a.to(torch.int64), weight.to(torch.int64))
    # 7/8 of the terms are -16256 and 1/8 are +14224; the sum is still outside
    # the INT32 range, so a wrapped partial would not be cancelled by the
    # opposing terms.
    assert exact[0, 0].item() == -3262644224
    assert exact[0, 0].item() < torch.iinfo(torch.int32).min

    accum = module._int8_matmul(quant_a, weight)
    assert accum is not None
    torch.testing.assert_close(accum, exact.to(torch.float32), rtol=0, atol=0)

    with torch.inference_mode():
        portable_accum = module._int8_chunked_matmul(quant_a)
    torch.testing.assert_close(portable_accum, exact.to(torch.float32), rtol=0, atol=0)

    expected = (
        exact.to(torch.float64)
        * s1.to(torch.float64)
        * module.s_channel.to(torch.float64)
    ).to(torch.float16)
    with torch.inference_mode():
        output = module(activation)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "reduction",
    [131071, 131072],
)
def test_qqq_torch_cpu_int_mm_reduction_boundary(reduction):
    """The last in-range contraction and the first one that needs chunking."""

    if not hasattr(torch, "_int_mm"):
        pytest.skip("torch._int_mm is unavailable")

    module = _build_cpu_torch_module()
    quant_a = torch.full((2, reduction), -128, dtype=torch.int8)
    weight = torch.full((reduction, 8), -128, dtype=torch.int8)
    exact = torch.matmul(quant_a.to(torch.int64), weight.to(torch.int64))

    accum = module._int8_matmul(quant_a, weight)
    assert accum is not None
    torch.testing.assert_close(accum, exact.to(torch.float32), rtol=0, atol=0)


def test_qqq_torch_cpu_cache_invalidates_on_mutation_load_and_move():
    module = _build_cpu_torch_module()
    first_weight, _, first_channel = module._packed_weight_for_cpu()
    assert module._packed_weight_for_cpu()[0] is first_weight
    assert first_weight.dtype == torch.uint8
    assert first_weight.numel() == module.in_features * module.out_features // 2
    assert first_weight.untyped_storage().nbytes() == first_weight.numel()

    # The packed cache replaced the checkpoint buffers (#4805).
    assert module._materialize_dropped_checkpoint()
    module.s_channel.add_(1.0)
    second_weight, _, second_channel = module._packed_weight_for_cpu()
    assert second_weight is not first_weight
    assert second_channel is not first_channel

    module.load_state_dict(module.state_dict())
    assert module._torch_packed_cache is None
    assert module._torch_packed_cache_key is None

    moved_weight, _, _ = module._packed_weight_for_cpu()
    assert moved_weight is not None
    module.to(dtype=torch.bfloat16)
    assert module._torch_packed_cache is None

    x = torch.randn(3, module.in_features, dtype=torch.bfloat16)
    with torch.inference_mode():
        output = module(x)
    assert output.dtype == torch.bfloat16
    assert output.shape == (3, module.out_features)


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="QQQ (BACKEND.QQQ) has no ROCm kernel"
)
def test_qqq_forward_uses_jit_kernel(monkeypatch):
    module = _build_module()
    calls = {}

    monkeypatch.setattr(qqq_module, "qqq_runtime_available", lambda: True)

    def fake_gemm(
        A, B, C, D, s1, s2, s3, workspace, thread_k, thread_n, sms, max_par,
        bias=None,
    ):
        calls["gemm"] = {
            "A_shape": tuple(A.shape),
            "A_dtype": A.dtype,
            "B_shape": tuple(B.shape),
            "D_shape": tuple(D.shape),
            "s1_shape": tuple(s1.shape),
            "s2_shape": tuple(s2.shape),
            "s3_shape": tuple(s3.shape),
            "workspace_shape": tuple(workspace.shape),
            "thread_k": thread_k,
            "thread_n": thread_n,
            "sms": sms,
            "max_par": max_par,
            "bias": bias,
        }
        D.copy_(torch.full_like(D, 3.0))

    monkeypatch.setattr(qqq_module, "qqq_gemm", fake_gemm)

    x = torch.randn((2, module.in_features), dtype=torch.float16)
    out = module(x)

    assert calls["gemm"] == {
        "A_shape": (2, module.in_features),
        "A_dtype": torch.int8,
        "B_shape": tuple(module.B.shape),
        "D_shape": (2, module.out_features),
        "s1_shape": (2, 1),
        "s2_shape": tuple(module.s_channel.shape),
        "s3_shape": tuple(module.s_group.shape),
        "workspace_shape": tuple(module.workspace.shape),
        "thread_k": -1,
        "thread_n": -1,
        "sms": -1,
        "max_par": module.max_par,
        "bias": None,
    }
    assert out.shape == (2, module.out_features)
    assert out.dtype == torch.float16
    assert torch.allclose(out, torch.full_like(out, 3.0))


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="QQQ (BACKEND.QQQ) has no ROCm kernel"
)
def test_qqq_forward_raises_runtime_error_when_jit_ops_missing(monkeypatch):
    module = _build_module()

    monkeypatch.setattr(qqq_module, "qqq_runtime_available", lambda: False)
    monkeypatch.setattr(qqq_module, "qqq_runtime_error", lambda: "missing qqq jit ops")

    with pytest.raises(ModuleNotFoundError, match="missing qqq jit ops"):
        module(torch.randn((1, module.in_features), dtype=torch.float16))


def _build_grouped_parity_modules(
    cases: list[tuple[int, float, int]],
) -> tuple[qqq_module.QQQLinear, qqq_module.QQQTorchLinear]:
    in_features = 256
    out_features = 128
    group_size = 128
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    linear.weight.data.zero_()
    scales = torch.ones((out_features, in_features // group_size), dtype=torch.float16)

    for output_index, (code, scale, _) in enumerate(cases):
        scales[output_index, 0] = scale
        linear.weight.data[output_index, 0] = (code - 8) * scale

    s_channel = torch.ones(out_features, dtype=torch.float32)
    modules = []
    for module_cls in (qqq_module.QQQLinear, qqq_module.QQQTorchLinear):
        module = module_cls(
            bits=4,
            group_size=group_size,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=True,
        )
        module.pack(linear, scales, s_channel)
        module.post_init()
        modules.append(module.eval())

    return modules[0].cuda(), modules[1]


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA required")
def test_qqq_grouped_cuda_matches_torch_rounding_and_saturation():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_module.qqq_runtime_available():
        pytest.skip(qqq_module.qqq_runtime_error())

    cases = [
        (15, 22.0, 127),
        (0, 20.0, -128),
        (15, 18.0, 126),
        (9, 0.5, 0),
        (11, 0.5, 2),
        (13, 0.5, 2),
        (7, 0.5, 0),
        (5, 0.5, -2),
        (3, 0.5, -2),
    ]
    cuda_module, torch_module = _build_grouped_parity_modules(cases)
    x = torch.zeros((1, cuda_module.in_features), dtype=torch.float16)
    x[0, 0] = 1.0

    expected = torch.tensor([case[2] for case in cases], dtype=torch.float16)
    cuda_output = cuda_module(x.cuda()).cpu()[0, : len(cases)]
    torch_output = torch_module(x)[0, : len(cases)]

    torch.testing.assert_close(torch_output, expected, rtol=0, atol=0)
    torch.testing.assert_close(cuda_output, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA required")
def test_qqq_grouped_cuda_matches_torch_for_regular_values(tokens, dtype):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_module.qqq_runtime_available():
        pytest.skip(qqq_module.qqq_runtime_error())

    torch.manual_seed(42)
    in_features = 256
    out_features = 128
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    linear.weight.data.normal_(0, 0.08)
    scales = torch.rand((out_features, 2), dtype=torch.float16) * 0.02 + 0.01
    s_channel = torch.rand(out_features, dtype=torch.float32) * 0.5 + 0.75

    modules = []
    for module_cls in (qqq_module.QQQLinear, qqq_module.QQQTorchLinear):
        module = module_cls(
            bits=4,
            group_size=128,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=True,
        )
        module.pack(linear, scales, s_channel)
        module.post_init()
        modules.append(module.eval())

    x = torch.randn((tokens, in_features), dtype=dtype)
    cuda_output = modules[0].cuda()(x.cuda()).cpu()
    torch_output = modules[1](x)

    assert cuda_output.dtype == dtype
    torch.testing.assert_close(cuda_output, torch_output, rtol=0.02, atol=0.02)


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA required")
def test_qqq_grouped_cuda_rejects_float32():
    """Only the FP16 and BF16 output epilogues exist; FP32 has no native path."""

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_module.qqq_runtime_available():
        pytest.skip(qqq_module.qqq_runtime_error())

    module = _build_module()
    with pytest.raises(NotImplementedError, match="FP16 and BF16"):
        module(torch.randn(2, module.in_features, dtype=torch.float32).cuda())


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA required")
def test_qqq_cuda_kernel_uses_tensor_device_context():
    """A module on a non-current device must run in that device's context.

    A device_map-sharded model calls modules whose tensors live on ``cuda:1``
    while the calling thread's current device is still ``cuda:0``. The QQQ
    binding launches on ``A``'s stream, so it must install a device guard;
    without one the kernel runs in the wrong context and writes NaNs (or
    raises an illegal memory access) for the sharded layers.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_module.qqq_runtime_available():
        pytest.skip(qqq_module.qqq_runtime_error())

    torch.manual_seed(42)
    # A 1024-wide projection with a single row matches the decode/warmup shape
    # where the missing device guard first surfaced as NaNs.
    in_features = 4096
    out_features = 1024
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    linear.weight.data.normal_(0, 0.08)
    scales = torch.rand((out_features, in_features // 128), dtype=torch.float16) * 0.04 + 0.01
    # Keep the dequantized weights inside the INT8 range the Torch reference
    # uses, so the oracle output is nonzero and the comparison is meaningful.
    s_channel = torch.rand(out_features, dtype=torch.float32) * 0.001 + 0.002

    modules = []
    for module_cls in (qqq_module.QQQLinear, qqq_module.QQQTorchLinear):
        module = module_cls(
            bits=4,
            group_size=128,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=True,
        )
        module.pack(linear, scales, s_channel)
        module.post_init()
        modules.append(module.eval())

    x = torch.randn((1, in_features), dtype=torch.float16)
    torch_output = modules[1](x)

    previous_device = torch.cuda.current_device()
    try:
        cuda_module = modules[0].cuda()
        expected = cuda_module(x.cuda())
        # Move the module to cuda:1 but leave the thread on cuda:0. Without a
        # device guard the kernel launches into cuda:0's context while reading
        # cuda:1 pointers, so the launch fails and the output stays
        # uninitialized (NaN) or zero.
        cuda_module = cuda_module.to("cuda:1")
        torch.cuda.set_device(previous_device)
        actual = cuda_module(x.to("cuda:1")).cpu()
    finally:
        torch.cuda.set_device(previous_device)

    assert torch.isfinite(actual).all()
    # Guard against a vacuous pass: the reference output must be nonzero.
    assert expected.abs().max() > 1.0
    # Same kernel, weights and input: only the device context changed.
    torch.testing.assert_close(actual, expected.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(actual, torch_output, rtol=2e-3, atol=2e-3)


def _build_large_batch_parity_modules(
    *,
    group_size: int,
    in_features: int = 512,
    out_features: int = 1024,
) -> tuple[qqq_module.QQQLinear, qqq_module.QQQTorchLinear]:
    """Build native and Torch QQQ modules from one packed weight.

    The per-group scales span a wide range so that a tile which consumes
    another group's scale produces a large error instead of drifting inside
    the FP16 rounding floor.
    """

    torch.manual_seed(4662 + group_size)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    linear.weight.data.normal_(0, 0.02)
    groups = 1 if group_size == -1 else in_features // group_size
    scales = torch.rand((out_features, groups), dtype=torch.float16) * 0.5 + 0.05
    s_channel = torch.rand(out_features, dtype=torch.float32) * 0.001 + 0.002

    modules = []
    for module_cls in (qqq_module.QQQLinear, qqq_module.QQQTorchLinear):
        module = module_cls(
            bits=4,
            group_size=group_size,
            sym=True,
            desc_act=False,
            in_features=in_features,
            out_features=out_features,
            bias=False,
            register_buffers=True,
        )
        module.pack(linear, scales, s_channel)
        module.post_init()
        modules.append(module.eval())

    return modules[0].cuda(), modules[1]


def _relative_error(output: torch.Tensor, expected: torch.Tensor) -> float:
    return ((output - expected).norm() / expected.norm()).item()


@pytest.mark.cuda
@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("tokens", [17, 32, 64, 128])
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA required")
def test_qqq_large_batch_cuda_matches_torch_on_every_repeat(group_size, tokens):
    """`prob_m > 16` selects the 64x256 tile; every repeat must be exact.

    That tile is 64 k values wide while a group is 128 wide, so the per-group
    scale has to stay resident for two consecutive tiles. Reusing its shared
    memory stage for the next group before the second tile has consumed it
    corrupted a timing-dependent subset of k tiles, so a single call can look
    correct while the next one drifts by several percent.
    """

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_module.qqq_runtime_available():
        pytest.skip(qqq_module.qqq_runtime_error())

    native, oracle = _build_large_batch_parity_modules(group_size=group_size)
    torch.manual_seed(4662 + tokens)
    x = torch.randn((tokens, native.in_features), dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        expected = oracle(x.cpu()).float().cuda()
        # `tokens > 16` takes `large_batch_thread_configs`, whose default tile
        # is `thread_k=64, thread_n=256`.
        outputs = [native(x).float() for _ in range(10)]

    assert expected.norm() > 0
    for repeat, output in enumerate(outputs):
        relative = _relative_error(output, expected)
        assert relative < 1e-3, f"repeat {repeat}: relative error {relative:.6f}"
    assert all(torch.equal(outputs[0], output) for output in outputs[1:])


@pytest.mark.cuda
@pytest.mark.skipif(not requires_nvidia_cuda(), reason="CUDA required")
def test_qqq_gemm_64x256_tile_matches_torch_on_every_repeat():
    """Pin the exact tile that `prob_m > 16` selects.

    `qqq_gemm` is called with the explicit {64, 256} thread tile so the check
    does not depend on the auto heuristic. Ten back-to-back calls on the same
    input must all match the Torch oracle and each other.
    """

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("QQQ CUDA requires compute capability >= 8.0")
    if not qqq_module.qqq_runtime_available():
        pytest.skip(qqq_module.qqq_runtime_error())

    from gptqmodel.utils.qqq import qqq_gemm

    native, oracle = _build_large_batch_parity_modules(group_size=128)
    tokens = 64
    torch.manual_seed(4662 + tokens)
    x = torch.randn((tokens, native.in_features), dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        expected = oracle(x.cpu()).float().cuda()
        quant_a, s1 = native.dynamic_quant(x)
        outputs = []
        for _ in range(10):
            output = torch.empty(
                tokens, native.out_features, dtype=torch.float16, device="cuda"
            )
            reduce = torch.empty(
                16 * 64, native.out_features, dtype=torch.int32, device="cuda"
            )
            qqq_gemm(
                quant_a,
                native.B,
                reduce,
                output,
                s1,
                native.s_channel,
                native.s_group,
                native.workspace,
                64,
                256,
                -1,
                16,
            )
            outputs.append(output.float())

    assert expected.norm() > 0
    for repeat, output in enumerate(outputs):
        relative = _relative_error(output, expected)
        assert relative < 1e-3, f"repeat {repeat}: relative error {relative:.6f}"
    assert all(torch.equal(outputs[0], output) for output in outputs[1:])
