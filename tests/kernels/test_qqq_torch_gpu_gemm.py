# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The portable QQQ kernel must fuse decode and GEMM on the GPU.

``QQQTorchLinear`` is the AUTO kernel on ROCm and for BF16.  Before the fused
path it expanded the packed INT4 codes into an FP32/INT8 weight plane on every
forward, which made a 4096x4096 projection roughly 50-100x slower than dense
FP16.  These tests drive the real module forward on the target device and
compare it with an independent integer oracle; they also pin the packed
storage and the cache invalidation rules.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

import gptqmodel.nn_modules.qlinear.qqq as qqq_module
from gptqmodel.backend import KernelConfig
from gptqmodel.nn_modules.qlinear.qqq_gemm_tiles import _TILES
from gptqmodel.quantization.qqq_activation import qqq_activation_quantize
from gptqmodel.utils.arch import tuning_family
from tests.test_qqq_kernel_memory_4387 import _gemm_library_transient_bytes


pytestmark = pytest.mark.cuda

IN_FEATURES = 512
OUT_FEATURES = 256
GROUP_SIZE = 128
FUSED_FAMILIES = ("ada", "blackwell", "rdna4")


def _require_fused_family(*, require_triton: bool = True) -> None:
    if not torch.cuda.is_available():
        pytest.skip("GPU runtime is unavailable")
    family = tuning_family(torch.device("cuda"))
    if family not in FUSED_FAMILIES:
        pytest.skip(f"fused QQQ GEMM is not enabled on the {family!r} family")
    if require_triton and qqq_module._qqq_gpu_gemm() is None:
        pytest.skip("fused QQQ GEMM requires Triton")


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack logical ``[K, N]`` codes into the kernel's ``[K // 8, N]`` words."""

    packed = torch.zeros(
        (codes.shape[0] // 8, codes.shape[1]),
        dtype=torch.int32,
        device=codes.device,
    )
    for lane in range(8):
        packed.bitwise_or_(codes[lane::8].to(torch.int32) << (4 * lane))
    return packed


def _build(
    group_size: int,
    dtype: torch.dtype,
    *,
    bias: bool = False,
    in_features: int = IN_FEATURES,
    out_features: int = OUT_FEATURES,
    seed: int = 20261126,
    kernel: KernelConfig | None = None,
):
    """Build a packed module plus the independent codes/scales behind it."""

    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
        if bias:
            linear.bias.normal_(0, 0.02)
    weight = linear.weight.data.float()

    if group_size == -1:
        scale = (weight.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-8)
        scale = scale.to(torch.float32)
        codes = torch.round(weight / scale).clamp(-8, 7).to(torch.int32)
        quantized = (codes.float() * scale).to(dtype)
        s_extra = scale.reshape(-1)
        raw_group_scales = None
        passed_scales = scale
    else:
        groups = in_features // group_size
        passed_scales = torch.rand((out_features, groups), dtype=torch.float16) * 0.02 + 0.005
        s_extra = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
        raw_group_scales = passed_scales.t().float()
        codes = torch.empty(out_features, in_features, dtype=torch.int32)
        for k in range(in_features):
            codes[:, k] = (
                torch.round(weight[:, k] / raw_group_scales[k // group_size]).add(8).clamp(0, 15).to(torch.int32)
            )
        quantized = ((codes.float() - 8) * passed_scales.repeat_interleave(group_size, dim=1)).to(dtype)

    source = nn.Linear(in_features, out_features, bias=bias, dtype=dtype)
    source.weight.data.copy_(quantized)
    if bias:
        source.bias.data.copy_(linear.bias.data)
    module = qqq_module.QQQTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=False,
        kernel=kernel,
    )
    module.pack(source, passed_scales, s_extra=s_extra)
    module.post_init()
    module = module.to(device="cuda").eval()
    return module, codes.t().contiguous(), raw_group_scales, s_extra


def _oracle(
    module: qqq_module.QQQTorchLinear,
    codes: torch.Tensor,
    raw_group_scales: torch.Tensor | None,
    s_extra: torch.Tensor,
    x: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Independent INT64 GEMM over the documented QQQ weight grid."""

    activation, activation_scale = qqq_activation_quantize(x.reshape(-1, x.shape[-1]).float())
    if raw_group_scales is None:
        weights = codes.long() * 16
        channel_scale = s_extra.double() / 16.0
    else:
        group_size = module.group_size
        # ``pack`` stores the group scale normalised by the channel scale.
        normalised = (raw_group_scales / s_extra.double()[None, :]).to(torch.float16)
        centred = (codes.double() - 8.0).reshape(-1, group_size, module.out_features)
        weights = torch.round(centred * normalised.double()[:, None, :]).reshape_as(centred)
        weights = weights.clamp(-128, 127).reshape(module.in_features, module.out_features).long()
        channel_scale = s_extra.double()
    accum = torch.matmul(activation.cpu().long(), weights.cpu()).double()
    scaled = (accum * activation_scale.cpu().double()) * channel_scale.cpu()
    alternate = (accum * channel_scale.cpu()) * activation_scale.cpu().double()
    result = torch.where(torch.isfinite(scaled), scaled, alternate)
    if module.bias is not None:
        result = result + module.bias.cpu().double()
    return result.to(device=x.device, dtype=dtype)


def _fp32_epilogue_oracle(
    module: qqq_module.QQQTorchLinear,
    codes: torch.Tensor,
    raw_group_scales: torch.Tensor | None,
    s_extra: torch.Tensor,
    x: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Independent integer GEMM followed by the documented FP32 epilogue."""

    activation, activation_scale = qqq_activation_quantize(x.reshape(-1, x.shape[-1]).float())
    if raw_group_scales is None:
        weights = codes.long() * 16
        channel_scale = s_extra.float() / 16.0
    else:
        group_size = module.group_size
        normalised = (raw_group_scales / s_extra.double()[None, :]).to(torch.float16)
        centred = (codes.double() - 8.0).reshape(-1, group_size, module.out_features)
        weights = (
            torch.round(centred * normalised.double()[:, None, :])
            .reshape_as(centred)
            .clamp(-128, 127)
            .reshape(module.in_features, module.out_features)
            .long()
        )
        channel_scale = s_extra.float()
    accum = torch.matmul(activation.cpu().long(), weights.cpu()).float()
    s1 = activation_scale.cpu().float()
    scaled = (accum * s1) * channel_scale.cpu()
    alternate = (accum * channel_scale.cpu()) * s1
    result = torch.where(torch.isfinite(scaled), scaled, alternate)
    if module.bias is not None:
        result = result + module.bias.cpu().float()
    return result.to(device=x.device, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [GROUP_SIZE, -1])
@pytest.mark.parametrize("rows", [1, 16, 17])
def test_fused_forward_matches_the_integer_oracle(group_size, dtype, rows):
    _require_fused_family()
    module, codes, raw_scales, s_extra = _build(group_size, dtype)
    x = torch.randn(rows, IN_FEATURES, device="cuda", dtype=dtype)

    with torch.inference_mode():
        actual = module(x)
    expected = _oracle(module, codes, raw_scales, s_extra, x, dtype)

    assert module._torch_gpu_packed_cache is not None
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_fused_forward_is_the_selected_kernel(monkeypatch):
    _require_fused_family()
    module, _, _, _ = _build(GROUP_SIZE, torch.float16)
    x = torch.randn(2, IN_FEATURES, device="cuda", dtype=torch.float16)
    real = qqq_module._qqq_gpu_gemm()
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args[0].dtype, args[0].shape, kwargs["group_size"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(qqq_module, "_qqq_gpu_gemm", lambda: recorded)
    with torch.inference_mode():
        module(x)

    assert calls == [(torch.int8, (2, IN_FEATURES), GROUP_SIZE)]


def test_fused_forward_keeps_packed_weight_storage():
    _require_fused_family()
    module, _, _, _ = _build(GROUP_SIZE, torch.float16)
    x = torch.randn(1, IN_FEATURES, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module(x)

    packed, s_group, s_channel = module._torch_gpu_packed_cache.tensors
    assert packed.dtype is torch.int32
    assert packed.shape == (IN_FEATURES // 8, OUT_FEATURES)
    # Four bits per weight: the packed layout is not an expanded copy.
    assert packed.numel() * 4 == IN_FEATURES * OUT_FEATURES // 2
    assert s_group.dtype is torch.float16
    assert s_group.shape == (IN_FEATURES // GROUP_SIZE, OUT_FEATURES)
    assert s_channel.dtype is torch.float32
    assert s_channel.shape == (OUT_FEATURES,)
    assert module._torch_packed_cache is None
    assert module._torch_dropped_checkpoint is None
    assert any(tensor is packed for tensor in module.iter_runtime_weight_tensors())

    for name, tensor in module.named_buffers():
        assert not (
            tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and tensor.numel() >= IN_FEATURES * OUT_FEATURES
        ), f"{name} retains an expanded weight plane"


@pytest.mark.parametrize("layout", ["permuted", "transposed"])
def test_noncontiguous_nd_activation_avoids_full_input_copy(layout):
    """A strided N-D prefill must not materialize an input-sized copy."""

    _require_fused_family()
    in_features, out_features = 4096, 64
    module, _, _, _ = _build(
        GROUP_SIZE, torch.bfloat16, in_features=in_features, out_features=out_features
    )
    if layout == "permuted":
        base = torch.randn(2048, 2, in_features, dtype=torch.bfloat16, device="cuda")
        x = base.permute(1, 0, 2)
    else:
        base = torch.randn(2, 2048, in_features, dtype=torch.bfloat16, device="cuda")
        x = base.transpose(0, 1)
    assert not x.is_contiguous()

    with torch.inference_mode():
        module(x)  # warm the packed operands
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        actual = module(x)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline

    expected = module(x.contiguous())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # The old flattening copied 32 MiB of BF16 input before quantizing; only
    # the 16 MiB INT8 codes, small output and scales should remain transient.
    assert peak < 24 * 1024 * 1024, f"peak {peak / 1024 / 1024:.1f} MiB"


@pytest.mark.parametrize(
    ("group_size", "in_features", "out_features"),
    [(-1, 64, 128), (GROUP_SIZE, 256, 64), (GROUP_SIZE, 256, 192)],
)
def test_fused_repack_matches_logical_words_at_tile_boundaries(group_size, in_features, out_features):
    _require_fused_family()
    module, codes, _, _ = _build(
        group_size, torch.float16, in_features=in_features, out_features=out_features
    )
    # A non-contiguous checkpoint view still holds the same words.
    module.B = module.B.t().contiguous().t()
    x = torch.randn(1, in_features, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module(x)

    logical = codes if group_size != -1 else codes & 0xF
    packed, _, _ = module._torch_gpu_packed_cache.tensors
    torch.testing.assert_close(packed, _pack_codes(logical.to(packed.device)), rtol=0, atol=0)


@pytest.mark.parametrize("group_size", [-1, GROUP_SIZE])
def test_cuda_repack_without_triton(group_size):
    _require_fused_family(require_triton=False)
    from gptqmodel.nn_modules.qlinear import qqq_cuda

    if torch.version.hip is not None or qqq_cuda.driver is None:
        pytest.skip("native repacking requires NVIDIA CUDA bindings")
    module, codes, _, _ = _build(group_size, torch.float16, in_features=256, out_features=192)
    # Nonzero storage offset and non-unit strides on both dimensions.
    checkpoint = module.B.new_empty((module.B.size(0), 2 * module.B.size(1)))[:, 1::2]
    checkpoint.copy_(module.B)
    expected = _pack_codes((codes & 15).to(checkpoint.device))
    compiled = torch.compile(module._build_gpu_packed_weight, backend="eager", fullgraph=True)
    module.B = checkpoint
    torch.testing.assert_close(compiled()[0], expected, rtol=0, atol=0)
    for repack in (qqq_cuda.repack_weight, qqq_module._compiled_repack):
        actual = repack(checkpoint, group_size != -1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="complete INT32 checkpoint tiles"):
        qqq_cuda.repack_weight(checkpoint[:, :-1], group_size != -1)


def test_fused_repack_rejects_partial_checkpoint_permutation():
    _require_fused_family()
    from gptqmodel.nn_modules.qlinear.qqq_gemm_triton import _repack_qqq_weight

    module, _, _, _ = _build(GROUP_SIZE, torch.float16)
    with pytest.raises(ValueError, match="complete INT32 checkpoint tiles"):
        _repack_qqq_weight(module.B[:, :-1], module._perm_i)


def test_fused_forward_does_not_build_the_expanded_weight(monkeypatch):
    """The old path's FP32/INT8 expansion must not run behind the fused call."""

    _require_fused_family()
    module, codes, raw_scales, s_extra = _build(GROUP_SIZE, torch.float16)
    x = torch.randn(2, IN_FEATURES, device="cuda", dtype=torch.float16)

    def fail():
        raise AssertionError("QQQTorchLinear materialised the expanded INT8 weight plane")

    monkeypatch.setattr(module, "_int8_weight_for_forward", fail)
    with torch.inference_mode():
        actual = module(x)
    expected = _oracle(module, codes, raw_scales, s_extra, x, torch.float16)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_fused_cache_follows_weight_and_state_changes():
    _require_fused_family()
    module, _, _, _ = _build(GROUP_SIZE, torch.float16)
    x = torch.randn(3, IN_FEATURES, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        module(x)
    first_key = module._torch_gpu_packed_cache.key
    assert first_key is not None

    with torch.no_grad():
        module.B.add_(1)
    with torch.inference_mode():
        module(x)
    assert module._torch_gpu_packed_cache.key != first_key
    rebuilt = _pack_codes(module._unpack_weight_codes())
    assert torch.equal(module._torch_gpu_packed_cache.tensors[0], rebuilt)

    state = module.state_dict()
    module.clear_weight_cache()
    assert module._torch_gpu_packed_cache is None

    with torch.no_grad():
        module.B.zero_()
    module.load_state_dict(state)
    assert module._torch_gpu_packed_cache is None
    with torch.inference_mode():
        module(x)
    assert module._torch_gpu_packed_cache is not None

    module.cpu()
    assert module._torch_gpu_packed_cache is None


def test_fused_cache_build_orders_against_another_stream():
    _require_fused_family()
    module, codes, raw_scales, s_extra = _build(GROUP_SIZE, torch.float16)
    x = torch.randn(4, IN_FEATURES, device="cuda", dtype=torch.float16)

    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        first = module(x)
    # The cache was published on ``side``; this forward runs on the default
    # stream and must wait for the build instead of reading unwritten words.
    second = module(x)
    torch.cuda.synchronize()

    expected = _oracle(module, codes, raw_scales, s_extra, x, torch.float16)
    torch.testing.assert_close(first, expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(second, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("group_size", [GROUP_SIZE, -1])
def test_compiled_forward_waits_for_packed_cache_on_another_stream(group_size):
    _require_fused_family()
    module, _, _, _ = _build(group_size, torch.float16)
    x = torch.randn(4, IN_FEATURES, device="cuda", dtype=torch.float16)
    side = torch.cuda.Stream()
    torch.cuda.synchronize()

    # Build and trace once, then delay the producer while keeping the same
    # packed operands and readiness event. This measures execution ordering
    # independently of the time spent compiling the graph.
    with torch.inference_mode():
        expected = module(x)
        module.clear_weight_cache()
        with torch.cuda.stream(side):
            module._gpu_packed_weight()
        cache = module._torch_gpu_packed_cache
        ready = cache.event
        packed = cache.tensors[0]
        torch.cuda.synchronize()
        compiled = torch.compile(module.forward, fullgraph=True, backend="inductor")
        torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)

        original = packed.clone()
        packed.zero_()
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            torch.cuda._sleep(300_000_000)
            packed.copy_(original)
            ready.record()
        assert not ready.query()
        actual = compiled(x)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fused_forward_keeps_a_wide_bias_once():
    _require_fused_family()
    module, _, _, _ = _build(GROUP_SIZE, torch.bfloat16, bias=True)
    with torch.no_grad():
        module.bias.fill_(65536.0)
        module.B.zero_()
    module.clear_weight_cache()
    x = torch.zeros(1, IN_FEATURES, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        actual = module(x)
    assert torch.isfinite(actual).all()
    assert actual[0, 0].item() == 65536.0


def test_portable_torch_path_remains_the_control(monkeypatch):
    _require_fused_family(require_triton=False)
    module, codes, raw_scales, s_extra = _build(GROUP_SIZE, torch.float16)
    x = torch.randn(5, IN_FEATURES, device="cuda", dtype=torch.float16)
    monkeypatch.setattr(qqq_module, "_qqq_gpu_gemm", lambda: None)

    with torch.inference_mode():
        actual = module(x)
    expected = _oracle(module, codes, raw_scales, s_extra, x, torch.float16)

    assert module._torch_gpu_packed_cache is None
    assert actual.dtype is torch.float16
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("group_size", [GROUP_SIZE, -1])
def test_portable_gpu_fallback_bounds_its_transient_weight(monkeypatch, group_size):
    """An unsupported GPU family must not materialize the full FP32 weight.

    Before the chunked fallback, the 2048 x 2048 grouped path allocated an
    INT8 plane plus a full FP32 copy on every forward (about 28 MiB measured),
    even though the full FP32 weight alone is 16 MiB.
    """

    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP runtime is unavailable")

    # FP16 and BF16 are both two-byte activations, so the transient weight
    # accounting is identical; FP16 keeps the independent FP64 oracle within
    # the 2e-3 output tolerance without a one-ULP BF16 rounding artifact.
    dtype = torch.float16
    size = 2048
    module, codes, raw_scales, s_extra = _build(
        group_size, dtype, in_features=size, out_features=size,
        kernel=KernelConfig(qqq_chunked_fallback=True),
    )
    x = torch.randn(8, size, device="cuda", dtype=dtype)
    monkeypatch.setattr(
        qqq_module, "tuning_family", lambda device: "unsupported_test_family"
    )

    chunk_rows = module._fallback_gemm_chunk_rows()
    gemm_workspace = _gemm_library_transient_bytes(8, chunk_rows, size)
    with torch.inference_mode():
        module(x)  # warm
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize()
    transient = max(0, torch.cuda.max_memory_allocated() - base - gemm_workspace)

    expected = _oracle(module, codes, raw_scales, s_extra, x, dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert module._torch_gpu_packed_cache is None
    assert not hasattr(module, "_torch_weight_cache")
    for name, tensor in module.named_buffers():
        assert not (
            tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and tensor.numel() >= size * size
        ), f"{name} retains an expanded weight plane"
    full_fp32_bytes = size * size * torch.tensor([], dtype=torch.float32).element_size()
    assert transient < full_fp32_bytes, (
        f"portable fallback allocated {transient / 2**20:.2f} MiB "
        f"after excluding {gemm_workspace / 2**20:.2f} MiB GEMM workspace "
        f"(full FP32 weight is {full_fp32_bytes / 2**20:.2f} MiB)"
    )


@pytest.mark.parametrize(
    ("group_size", "warm", "bias"),
    [
        pytest.param(GROUP_SIZE, True, False, id="grouped-warm"),
        pytest.param(GROUP_SIZE, False, False, id="grouped-cold"),
        pytest.param(-1, False, True, id="per-channel-cold-bias"),
    ],
)
def test_compiled_forward_keeps_the_fused_packed_path(group_size, warm, bias, monkeypatch):
    """``torch.compile`` must not expand the full INT8 weight plane.

    Before the compiled dispatch fix, ``dynamo_is_compiling`` disabled the
    fused W4A8 GEMM and the fallback materialised an INT8 plane plus an FP32
    intermediate on every call.  At 2048 x 2048 the expanded plane is 4 MiB
    and the grouped FP32 intermediate is 16 MiB. The cold fused path needs
    only a 2 MiB INT4 layout plus smaller scale, activation and output tensors.
    """

    _require_fused_family()
    dtype = torch.bfloat16
    size = 2048
    module, codes, raw_scales, s_extra = _build(
        group_size, dtype, bias=bias, in_features=size, out_features=size
    )
    x = torch.randn(16, size, device="cuda", dtype=dtype)
    expected = _fp32_epilogue_oracle(module, codes, raw_scales, s_extra, x, dtype)

    def fail():
        raise AssertionError("QQQTorchLinear materialised the expanded INT8 weight plane")

    monkeypatch.setattr(module, "_int8_weight_for_forward", fail)
    with torch.inference_mode():
        if warm:
            module(x)
        compiled = torch.compile(module.forward, fullgraph=True, backend="inductor")
        # Exclude Inductor's compilation and kernel tuning allocations.
        compiled(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        actual = compiled(x)
        torch.cuda.synchronize()
        transient_peak = torch.cuda.max_memory_allocated() - base
        if not warm:
            # The graph owns the operands of a cold forward. A later eager
            # forward must build and publish its own stream-ordered cache.
            assert module._torch_gpu_packed_cache is None
        eager = module(x)
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)

    assert transient_peak < 4 * 1024 * 1024, (
        f"compiled forward allocated {transient_peak} transient bytes"
    )
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(("group_size", "rows"), [(GROUP_SIZE, 33), (-1, 9)])
def test_tile_shape_is_a_performance_knob_only(monkeypatch, group_size, rows):
    """The launch tiles must produce bitwise-equal outputs across partial tiles."""

    _require_fused_family()
    from gptqmodel.nn_modules.qlinear import qqq_gemm_triton

    # A width of 192 also exercises the column mask on the 128-wide tile.
    dtype = torch.float16
    module, codes, raw_scales, s_extra = _build(group_size, dtype, out_features=192)
    x = torch.randn(rows, IN_FEATURES, device="cuda", dtype=dtype)
    oracle = _oracle(module, codes, raw_scales, s_extra, x, dtype)
    tiles = {tile for _, small, large in _TILES.values() for tile in (small, large)}

    with torch.inference_mode():
        expected = module(x)
        assert module._torch_gpu_packed_cache is not None
        torch.testing.assert_close(expected, oracle, rtol=2e-3, atol=2e-3)
        for tile in sorted(tiles):
            monkeypatch.setattr(qqq_gemm_triton, "qqq_gemm_tile", lambda *_args, tile=tile: tile)
            assert torch.equal(module(x), expected), tile


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required")
def test_qqq_torch_fp32_cuda_fallback_protects_integer_dot_from_autocast():
    k = n = 128
    source = torch.nn.Linear(k, n, bias=True, dtype=torch.float32)
    with torch.no_grad():
        source.weight.fill_(1)
        source.bias.fill_(-127)
    layer = qqq_module.QQQTorchLinear(
        bits=4, group_size=-1, sym=True, desc_act=False,
        in_features=k, out_features=n, bias=True,
    )
    layer.pack(source, torch.ones((n, 1)))
    assert layer.B.eq(0x11111111).all()
    assert layer.s_channel.eq(1 / 16).all()
    layer = layer.cuda().eval()
    layer.post_init()
    x = torch.ones((2, k), dtype=torch.float32, device="cuda")
    expected = (x.double().sum(dim=1, keepdim=True) - 127).to(x.dtype).expand(-1, n)

    with torch.inference_mode():
        ordinary = layer(x)
        with torch.autocast("cuda", dtype=torch.float16):
            actual = layer(x)
    torch.testing.assert_close(ordinary, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
