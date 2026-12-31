# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device coverage for the portable SINQ kernel and quantizer."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.torch import _rocm_arch_name
from gptqmodel.quantization import FORMAT, METHOD, SINQConfig
from gptqmodel.quantization.sinq import SINQ
from gptqmodel.utils.arch import is_rocm_fused_arch
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear
from gptqmodel.utils.packing import hf_pack_layer


pytestmark = [pytest.mark.gpu]

if not torch.cuda.is_available():
    pytest.skip("SINQ device tests require an accelerator", allow_module_level=True)


def _device() -> torch.device:
    return torch.device("cuda")


def _make_linear(
    dtype: torch.dtype,
    in_features: int = 64,
    out_features: int = 32,
) -> nn.Linear:
    torch.manual_seed(1234)
    linear = nn.Linear(
        in_features, out_features, bias=False, dtype=dtype, device=_device()
    )
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn(
                out_features, in_features, dtype=dtype, device=_device()
            ) * 0.02
        )
    return linear


def _quantize_and_pack(
    dtype: torch.dtype,
    tiling_mode: str = "1d",
    *,
    bits: int = 4,
    codebook: str = "uniform",
    in_features: int = 64,
    out_features: int = 32,
    group_size: int = 32,
    awq_scale: torch.Tensor | None = None,
):
    source = _make_linear(dtype, in_features, out_features)
    task = SINQ(
        source,
        SINQConfig(
            bits=bits,
            group_size=group_size,
            codebook=codebook,
            tiling_mode=tiling_mode,
            offload=OffloadConfig(enabled=False),
        ),
        awq_scale=awq_scale,
    )
    replay, scales, zeros, g_idx, *_ = task.quantize()

    pack_source = nn.Linear(
        in_features,
        out_features,
        bias=False,
        dtype=torch.float32 if codebook != "uniform" else dtype,
        device=_device(),
    )
    with torch.no_grad():
        pack_source.weight.copy_(getattr(task, "pack_weight", replay))

    module = SinqLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
        dtype=dtype,
        compile=False,
        codebook=codebook,
        tiling_mode=tiling_mode,
    )
    module.pack(pack_source, scales, zeros, g_idx, s_extra=task.sinq_scale)
    module.to(_device())
    module.post_init()
    return source, task, module


def _effective_reference(module, dtype):
    """Recompose the decoded weight and column scale without the kernel helper."""

    effective = module.dequantize_weight(dtype=torch.float32).double()
    scale = module.sinq_scale.double()
    if scale.ndim == 1:
        effective *= scale.unsqueeze(-1)
    else:
        tile = module.sinq_tile_rows
        for row_tile in range(scale.shape[0]):
            start = row_tile * tile
            stop = min(start + tile, module.out_features)
            effective[:, start:stop] *= scale[row_tile].unsqueeze(-1)
    return effective


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_quantize_pack_and_forward(dtype, tiling_mode):
    source, task, module = _quantize_and_pack(dtype, tiling_mode)

    assert source.weight.device.type == "cuda"
    assert task.sinq_scale.device.type == "cuda"
    assert torch.isfinite(task.sinq_scale).all()
    assert (task.sinq_scale > 0).all()
    if tiling_mode == "2d":
        assert task.sinq_scale.ndim == 2
        assert module.sinq_scale.shape == task.sinq_scale.shape
    else:
        assert task.sinq_scale.ndim == 1

    x = torch.randn(3, 64, dtype=dtype, device=_device())
    expected = F.linear(x.double(), _effective_reference(module, dtype).T).to(dtype)
    actual = module(x)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(module(x), actual, rtol=0, atol=0)

    state = module.state_dict()
    assert "weight" not in state
    assert state["sinq_scale"].dtype == torch.float32


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_quantizer_matches_cpu(dtype, tiling_mode):
    torch.manual_seed(1234)
    weight = torch.randn(32, 64, dtype=dtype) * 0.02
    cpu_source = nn.Linear(64, 32, bias=False, dtype=dtype)
    device_source = nn.Linear(64, 32, bias=False, dtype=dtype, device=_device())
    with torch.no_grad():
        cpu_source.weight.copy_(weight)
        device_source.weight.copy_(weight.to(_device()))

    cpu_task = SINQ(
        cpu_source,
        SINQConfig(
            bits=4, group_size=32, tiling_mode=tiling_mode, offload=OffloadConfig(enabled=False)
        ),
    )
    cpu_replay, cpu_scales, cpu_zeros, *_ = cpu_task.quantize()
    device_task = SINQ(
        device_source,
        SINQConfig(
            bits=4, group_size=32, tiling_mode=tiling_mode, offload=OffloadConfig(enabled=False)
        ),
    )
    device_replay, device_scales, device_zeros, *_ = device_task.quantize()

    torch.testing.assert_close(
        device_task.sinq_scale.cpu().float(),
        cpu_task.sinq_scale.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_scales.cpu().float(),
        cpu_scales.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_zeros.cpu().float(),
        cpu_zeros.float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        device_replay.cpu().float(),
        cpu_replay.float(),
        rtol=2e-3,
        atol=2e-3,
    )


def test_sinq_device_group_gate_matches_uniform_paths():
    weight = torch.zeros(8, 16)
    weight[:, :8] = torch.linspace(-0.1, 0.1, 64).reshape(8, 8)
    weight[0, 8] = 10.0
    device_source = nn.Linear(16, 8, bias=False, device=_device())
    with torch.no_grad():
        device_source.weight.copy_(weight.to(_device()))

    group_task = SINQ(
        device_source,
        SINQConfig(
            bits=4,
            group_size=8,
            kurtosis_threshold=5.0,
            gate_scope="group",
            offload=OffloadConfig(enabled=False),
        ),
    )
    group_replay, group_scales, group_zeros, *_ = group_task.quantize()
    assert group_task.sinkhorn_stats["applied_tiles"] == 1
    assert group_task.sinkhorn_stats["tiles"] == 2

    # The heavy-tailed second tile is gated and must be bit-identical to the
    # all-identity path, including the unit column scale.
    rtn_task = SINQ(
        device_source,
        SINQConfig(
            bits=4,
            group_size=8,
            kurtosis_threshold=1e-6,
            gate_scope="module",
            offload=OffloadConfig(enabled=False),
        ),
    )
    rtn_replay, rtn_scales, rtn_zeros, *_ = rtn_task.quantize()
    assert torch.equal(group_replay[:, 8:], rtn_replay[:, 8:])
    assert torch.equal(group_scales[:, 1:], rtn_scales[:, 1:])
    assert torch.equal(group_zeros[:, 1:], rtn_zeros[:, 1:])
    assert torch.equal(
        group_task.sinq_scale[8:],
        torch.ones_like(group_task.sinq_scale[8:]),
    )

    # The low-kurtosis first tile follows the fully normalized path.
    all_task = SINQ(
        device_source,
        SINQConfig(
            bits=4,
            group_size=8,
            kurtosis_threshold=None,
            gate_scope="module",
            offload=OffloadConfig(enabled=False),
        ),
    )
    all_replay, all_scales, all_zeros, *_ = all_task.quantize()
    assert torch.equal(group_replay[:, :8], all_replay[:, :8])
    assert torch.equal(group_scales[:, :1], all_scales[:, :1])
    assert torch.equal(group_zeros[:, :1], all_zeros[:, :1])
    assert torch.equal(
        group_task.sinq_scale[:8],
        all_task.sinq_scale[:8],
    )
@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_awq_scale_quantize_pack_and_forward(dtype, tiling_mode):
    scale = torch.linspace(0.5, 2.0, 64, dtype=torch.float32, device=_device())
    source, task, module = _quantize_and_pack(dtype, tiling_mode, awq_scale=scale)

    assert task.sinkhorn_stats["awq"] is True
    assert task.sinkhorn_stats["tiling_mode"] == tiling_mode
    assert torch.isfinite(task.sinq_scale).all()
    assert (task.sinq_scale > 0).all()

    x = torch.randn(3, 64, dtype=dtype, device=_device())
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    sinq_scale = module.sinq_scale.to(torch.float64)
    if sinq_scale.ndim == 1:
        expected = F.linear(x.double() * sinq_scale, raw_weight.T.double())
    else:
        effective = raw_weight.double().clone()
        tile = module.sinq_tile_rows
        for row_tile in range(sinq_scale.shape[0]):
            start = row_tile * tile
            stop = min(start + tile, module.out_features)
            effective[:, start:stop] *= sinq_scale[row_tile].unsqueeze(-1)
        expected = F.linear(x.double(), effective.T)
    expected = expected.to(dtype)
    actual = module(x)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(module(x), actual, rtol=0, atol=0)


def test_sinq_device_hf_pack_stages_partial_words_and_bias_on_cpu():
    device = _device()
    source = nn.Linear(33, 9, bias=True, dtype=torch.float16, device=device)
    with torch.no_grad():
        source.weight.zero_()
        source.weight[:, -1] = 0.5
        source.bias.fill_(-0.5)
    scales = torch.full((9, 2), 0.125, device=device)
    zeros = torch.full_like(scales, 8)
    g_idx = torch.arange(33, dtype=torch.int32, device=device) // 32
    column_scale = torch.ones(33, device=device)
    column_scale[-1] = 2.0
    module = SinqLinear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        in_features=33,
        out_features=9,
        bias=True,
        register_buffers=False,
        dtype=torch.float16,
        compile=False,
    )
    hf_pack_layer(
        module, source, scales=scales, zeros=zeros, g_idx=g_idx, scales_extra=column_scale,
    )
    assert all(value.device.type == "cpu" for value in module.state_dict().values())
    assert source.weight.device == source.bias.device == scales.device

    module.to(device).eval()
    module.post_init()
    x = torch.zeros(2, 33, dtype=torch.float16, device=device)
    x[:, -1] = 2
    expected = torch.full((2, 9), 1.5, dtype=torch.float16, device=device)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
def test_sinq_device_forward_dtype_contract(tiling_mode):
    _, _, module = _quantize_and_pack(torch.bfloat16, tiling_mode)
    x = torch.randn(2, 64, dtype=torch.bfloat16, device=_device())

    module(x)
    with pytest.raises(RuntimeError, match="forward received"):
        module(x.to(torch.float16))


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_nf_codebook_forward_and_cpu_parity(dtype, codebook, bits):
    _, _, module = _quantize_and_pack(dtype, bits=bits, codebook=codebook)

    assert module.codebook == codebook
    assert module.sinq_zero.device.type == "cuda"
    assert torch.isfinite(module.sinq_zero).all()

    torch.manual_seed(1234)
    weight = torch.randn(32, 64, dtype=dtype) * 0.02
    cpu_source = nn.Linear(64, 32, bias=False, dtype=dtype)
    device_source = nn.Linear(64, 32, bias=False, dtype=dtype, device=_device())
    with torch.no_grad():
        cpu_source.weight.copy_(weight)
        device_source.weight.copy_(weight.to(_device()))
    cpu_task = SINQ(
        cpu_source,
        SINQConfig(
            bits=bits,
            group_size=32,
            codebook=codebook,
            offload=OffloadConfig(enabled=False),
        ),
    )
    device_task = SINQ(
        device_source,
        SINQConfig(
            bits=bits,
            group_size=32,
            codebook=codebook,
            offload=OffloadConfig(enabled=False),
        ),
    )
    cpu_replay, cpu_scales, cpu_zeros, *_ = cpu_task.quantize()
    device_replay, device_scales, device_zeros, *_ = device_task.quantize()

    torch.testing.assert_close(
        device_task.sinq_scale.cpu().float(),
        cpu_task.sinq_scale.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_scales.cpu().float(),
        cpu_scales.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_zeros.cpu().float(),
        cpu_zeros.float(),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        device_replay.cpu().float(),
        cpu_replay.float(),
        rtol=2e-3,
        atol=2e-3,
    )

    x = torch.randn(3, 64, dtype=dtype, device=_device())
    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(
        x.double() * module.sinq_scale.double(),
        raw_weight.T.double(),
    ).to(dtype)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == dtype


@pytest.mark.parametrize(("codebook", "bits"), [("nf4", 4), ("nf3", 3)])
@pytest.mark.parametrize("layout", ["constant", "alternating"])
def test_sinq_device_nf_extreme_tiles_stay_finite(codebook, bits, layout):
    source = _make_linear(torch.float32, in_features=64, out_features=1)
    task = SINQ(
        source,
        SINQConfig(
            bits=bits,
            group_size=64,
            codebook=codebook,
            offload=OffloadConfig(enabled=False),
        ),
    )
    blocks = torch.empty((1, 1, 64), dtype=torch.float32, device=_device())
    if layout == "constant":
        blocks.fill_(3.0e38)
    else:
        blocks[0, 0, 0::2] = 3.0e38
        blocks[0, 0, 1::2] = -3.0e38

    dequant, stored_scale, zero, col_scale = task._fit_tiles(
        blocks,
        apply=False,
        iters=0,
        weight_dtype=torch.float32,
    )

    for name, value in (
        ("dequant", dequant),
        ("stored_scale", stored_scale),
        ("zero", zero),
        ("col_scale", col_scale),
    ):
        assert torch.isfinite(value).all(), name

    if layout == "constant":
        torch.testing.assert_close(
            dequant, torch.full_like(dequant, 3.0e38), rtol=1e-6, atol=0
        )
    else:
        assert bool((dequant > 0).any())
        assert bool((dequant < 0).any())
        torch.testing.assert_close(
            dequant.abs().amax(), torch.tensor(3.0e38, device=_device()), rtol=1e-6, atol=0
        )


def test_sinq_device_kernel_selection():
    kernel = select_quant_linear(
        bits=4,
        group_size=32,
        desc_act=False,
        sym=False,
        device="cuda",
        backend=BACKEND.GPTQ_TORCH,
        format=FORMAT.SINQ,
        quant_method=METHOD.SINQ,
        pack=True,
        pack_dtype=torch.int32,
    )

    assert kernel is SinqLinear


def _require_rocm_fused() -> None:
    if not torch.cuda.is_available() or torch.version.hip is None:
        pytest.skip("ROCm fused SINQ kernel required")
    arch = _rocm_arch_name(_device())
    if not is_rocm_fused_arch(arch):
        pytest.skip(
            f"registered ROCm fused architecture required (found {arch or 'none'})"
        )


def _dense_weight_candidates(module: SinqLinear) -> list[str]:
    """Names of floating tensors large enough to be a full dense weight."""

    shape = (module.in_features, module.out_features)
    found = []
    for name, value in vars(module).items():
        if not torch.is_tensor(value) or not value.is_floating_point():
            continue
        if value.dim() == 2 and tuple(value.shape) in (shape, (shape[1], shape[0])):
            found.append(f"{name}{tuple(value.shape)}")
    for name, value in module.named_buffers():
        if (
            value.is_floating_point()
            and value.dim() == 2
            and tuple(value.shape) in (shape, (shape[1], shape[0]))
        ):
            found.append(f"buffer:{name}{tuple(value.shape)}")
    return found


def _visible_atol(dtype: torch.dtype, expected: torch.Tensor) -> float:
    """Allow the one mandatory output rounding plus reduction-order noise."""

    ulp = 2 * torch.finfo(dtype).eps * max(1.0, expected.abs().max().item())
    return max(2e-3, ulp)


def _assert_wide_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    drift = (actual.double() - expected).abs().max().item()
    reference = max(expected.abs().max().item(), 1.0)
    assert drift <= 2e-3 * reference, (
        f"FP32 accumulation drift {drift:.3e} exceeds {2e-3 * reference:.3e} "
        f"(reference max |out|={reference:.3e})"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_rocm_decode_uses_fused_gemv(dtype):
    from gptqmodel.nn_modules.triton_utils.gptq_gemv import gptq_gemv

    _require_rocm_fused()
    _, _, module = _quantize_and_pack(
        dtype, in_features=512, out_features=256, group_size=128
    )
    x = torch.randn(1, 512, dtype=dtype, device=_device())
    assert module._can_use_rocm_gemv(x), "SINQ decode did not select the fused GEMV"

    raw_weight = module.dequantize_weight(dtype=torch.float32)
    expected = F.linear(
        x.double() * module.sinq_scale.double(), raw_weight.T.double()
    )
    with torch.inference_mode():
        wide = gptq_gemv(
            x,
            module.qweight,
            module.scales,
            module.qzeros,
            module.g_idx,
            out_dtype=torch.float32,
            bits=module.bits,
            input_scale=module.sinq_scale,
        )
        actual = module(x)
    torch.cuda.synchronize()

    _assert_wide_close(wide, expected)
    # The visible output is one rounding of the fused FP32 epilogue.
    torch.testing.assert_close(actual, wide.to(dtype), rtol=0, atol=0)
    assert _dense_weight_candidates(module) == [], "forward retained a dense weight"

    with torch.inference_mode():
        again = module(x)
    torch.testing.assert_close(again, actual, rtol=0, atol=0)
    assert _dense_weight_candidates(module) == [], "repeated forward retained a dense weight"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_rocm_small_m_gemm_and_streaming(dtype):
    from gptqmodel.nn_modules.triton_utils.gptq_gemm import gptq_gemm

    _require_rocm_fused()
    _, _, module = _quantize_and_pack(
        dtype, in_features=512, out_features=256, group_size=128
    )
    raw_weight = module.dequantize_weight(dtype=torch.float32)

    x = torch.randn(4, 512, dtype=dtype, device=_device())
    expected = F.linear(
        x.double() * module.sinq_scale.double(), raw_weight.T.double()
    )
    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize()
    # The existing dtype gate keeps some BF16 configurations on the split
    # path; every combination the gate admits must select the fused GEMM.
    if module._rocm_gemm_dtype_supported(x):
        assert module._can_use_rocm_gemm(x), "small-M forward did not select the fused GEMM"
    if module._can_use_rocm_gemm(x):
        with torch.inference_mode():
            wide = gptq_gemm(
                x,
                module.qweight,
                module.scales,
                module.qzeros,
                module.g_idx,
                out_dtype=torch.float32,
                bits=module.bits,
                uniform_group=module._gptq_gemm_uniform_group,
                input_scale=module.sinq_scale,
            )
        _assert_wide_close(wide, expected)
        torch.testing.assert_close(actual, wide.to(dtype), rtol=0, atol=0)
    else:
        torch.testing.assert_close(
            actual,
            expected.to(dtype),
            rtol=2e-3,
            atol=_visible_atol(dtype, expected),
        )

    x1 = torch.randn(1, 512, dtype=dtype, device=_device())
    module.enable_streaming(True, tile_cols=128)
    # Keep the following check on the streaming decoder.
    module._triton_dequant_enabled = False
    assert module._should_use_streaming(x1), "streaming decoder was not selected"
    expected1 = F.linear(
        x1.double() * module.sinq_scale.double(), raw_weight.T.double()
    )
    with torch.inference_mode():
        streamed = module(x1)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        streamed,
        expected1.to(dtype),
        rtol=2e-3,
        atol=_visible_atol(dtype, expected1),
    )
    assert _dense_weight_candidates(module) == [], "streaming retained a dense weight"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_2d_tiling_keeps_dense_wide_path(dtype):
    _, _, module = _quantize_and_pack(
        dtype, tiling_mode="2d", in_features=512, out_features=256, group_size=128
    )
    assert module.sinq_scale.ndim == 2
    x = torch.randn(1, 512, dtype=dtype, device=_device())

    # The fused kernels take one column scale per input channel; the 2D
    # per-output-block scale keeps the dense wide reduction instead.
    assert not module._can_use_rocm_gemv(x)
    assert not module._can_use_rocm_gemm(x)
    module.enable_streaming(True, tile_cols=128)
    assert not module._should_use_streaming(x)

    expected = F.linear(x.double(), _effective_reference(module, dtype).T)
    with torch.inference_mode():
        actual = module(x)
    torch.cuda.synchronize()
    torch.testing.assert_close(
        actual, expected.to(dtype), rtol=2e-3, atol=_visible_atol(dtype, expected)
    )
    assert _dense_weight_candidates(module) == []


@pytest.mark.parametrize(
    ("dtype", "stored_scale", "factor", "activation", "fits_fp32"),
    [
        (torch.float16, 2.0**-24, 0.25, 512, True),
        (torch.float16, 2.0**-24, 0.5, 512, True),
        (torch.float16, 2.0**-24, 0.5 + 2.0**-24, 512, True),
        (torch.float16, 2.0**-24, 1.0, 512, True),
        (torch.bfloat16, 16.0, 2.0**126, 2.0**-20, False),
    ],
)
def test_sinq_device_batch_path_keeps_folded_weight_wide(
    dtype, stored_scale, factor, activation, fits_fp32
):
    """Use the same packed weight and finite reference for each batch size."""

    device = _device()
    in_features = out_features = 2048
    group_size = 128
    source = nn.Linear(in_features, out_features, bias=False, dtype=torch.float32)
    with torch.no_grad():
        source.weight.fill_(stored_scale)
    scales = torch.full(
        (out_features, in_features // group_size), stored_scale
    )
    zeros = torch.full(
        (out_features, in_features // group_size), 8, dtype=torch.int32
    )
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size
    column_scale = torch.full((in_features,), factor)
    module = SinqLinear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        register_buffers=False,
        dtype=dtype,
        compile=False,
    )
    hf_pack_layer(
        module,
        source,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        scales_extra=column_scale,
    )
    module.to(device).eval()
    module.post_init()

    assert not module._decoded_weight_fits(dtype)
    assert module._decoded_weight_fits(torch.float32) is fits_fp32

    row = torch.full((1, in_features), activation, dtype=dtype, device=device)
    expected_value = (source.weight[0, :].double() * factor).sum() * activation
    expected = torch.full(
        (1, out_features), expected_value.item(), dtype=dtype, device=device
    )
    if torch.version.hip is not None and is_rocm_fused_arch(_rocm_arch_name(device)):
        assert module._can_use_rocm_gemv(row) is fits_fp32

    for batch in (1, 2, 8, 64):
        x = row.repeat(batch, 1)
        with torch.inference_mode():
            actual = module(x)
        _, gemm = module._fused_dispatch(x)
        torch.cuda.synchronize(device)
        assert not gemm, "fused GEMM admitted an out-of-range folded weight"
        torch.testing.assert_close(
            actual, expected.expand(batch, out_features), rtol=0, atol=0
        )


def _force_dense_fallback(monkeypatch, module):
    """Disable the fused GEMV/GEMM and streaming paths for one module."""

    monkeypatch.setattr(module, "_can_use_rocm_gemv", lambda x: False)
    monkeypatch.setattr(module, "_can_use_rocm_gemm", lambda x: False)
    module.enable_streaming(False)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sinq_device_dense_fallback_casts_folded_weight_to_activation_dtype(monkeypatch, dtype):
    _, _, module = _quantize_and_pack(dtype)
    module.eval()
    _force_dense_fallback(monkeypatch, module)
    x = torch.randn(2, module.in_features, dtype=dtype, device=_device())
    folded = _effective_reference(module, dtype).to(dtype)
    expected = F.linear(x.double(), folded.double().T).to(dtype)
    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    actual = module(x)

    assert module._decoded_weight_fits(dtype)
    assert calls == [torch.float32]
    torch.testing.assert_close(
        actual, expected, rtol=2e-3, atol=_visible_atol(dtype, expected)
    )


def test_sinq_device_dense_fallback_keeps_wide_decode_on_scaled_overflow(monkeypatch):
    device = _device()
    source = nn.Linear(64, 32, bias=True, dtype=torch.float16, device=device)
    with torch.no_grad():
        source.weight.zero_()
        source.weight[:, 0] = 28000.0
        source.bias.fill_(-28000.0)
    module = SinqLinear(
        bits=4,
        group_size=8,
        desc_act=False,
        sym=False,
        in_features=64,
        out_features=32,
        bias=True,
        register_buffers=False,
        dtype=torch.float16,
        compile=False,
    )
    column_scale = torch.ones(64, dtype=torch.float32)
    column_scale[0] = 3.0
    module.pack(
        source,
        torch.full((32, 1), 4000.0, dtype=torch.float16),
        torch.full((32, 1), 8.0),
        torch.zeros(64, dtype=torch.int32),
        s_extra=column_scale,
    )
    module.to(device).eval()
    module.post_init()
    _force_dense_fallback(monkeypatch, module)

    x = torch.zeros(1, 1, 64, dtype=torch.float16, device=device)
    x[0, 0, 0] = 1.0
    with torch.inference_mode():
        folded = module.effective_weight(dtype=torch.float16)
        assert torch.isinf(folded).any()
        expected = F.linear(
            x.double() * module.sinq_scale.double(),
            module.dequantize_weight(dtype=torch.float32).double().T,
            module.bias.double(),
        ).to(x.dtype)
    calls = []
    original = module.dequantize_weight

    def wrapped(num_itr=1, dtype=None):
        calls.append(dtype)
        return original(num_itr=num_itr, dtype=dtype)

    monkeypatch.setattr(module, "dequantize_weight", wrapped)
    with torch.inference_mode():
        actual = module(x)

    assert calls == [torch.float32]
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")], ids=("nan", "inf", "-inf"))
@pytest.mark.parametrize("tiling_mode", ["1d", "2d"])
def test_sinq_device_rejects_non_finite_source_weight(value, tiling_mode):
    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32, device=_device())
    with torch.no_grad():
        linear.weight.fill_(value)
    task = SINQ(
        linear,
        SINQConfig(
            bits=4,
            group_size=32,
            tiling_mode=tiling_mode,
            kurtosis_threshold=None,
        ),
    )

    with pytest.raises(
        ValueError, match=r"^SINQ: source weight contains non-finite values$"
    ):
        task.quantize()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")], ids=("nan", "inf", "-inf"))
def test_rtn_device_rejects_non_finite_source_weight(value):
    from gptqmodel.quantization import RTNConfig
    from gptqmodel.quantization.rtn import RTN

    linear = nn.Linear(64, 32, bias=False, dtype=torch.float32, device=_device())
    with torch.no_grad():
        linear.weight.fill_(value)
    task = RTN(linear, RTNConfig(bits=4, group_size=32))

    with pytest.raises(
        ValueError, match=r"^RTN: source weight contains non-finite values$"
    ):
        task.quantize()
