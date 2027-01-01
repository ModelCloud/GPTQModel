# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10892: FP16 LoRA projection and base cancellation must stay wide until rounding."""

import pytest
import torch
import torch.nn as nn

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
LINEAR_PATHS = [("cpu", "dequantized", 1)]
if "cuda" in DEVICES:
    LINEAR_PATHS += [
        ("cuda", "dequantized", 128),
        ("cuda", "streaming", 128),
        ("cuda", "gemv", 1),
        ("cuda", "gemm", 2),
    ]
INPUT_WIDTH = 32
OUTPUT_WIDTH = 96
INPUT_VALUE = 2048.0
LORA_B_VALUE = 0.5


def _torchlinear(
    weight: float, device: str, *, dtype=torch.float16, inputs=INPUT_WIDTH, outputs=OUTPUT_WIDTH
) -> TorchLinear:
    source = nn.Linear(inputs, outputs, bias=False, dtype=dtype)
    with torch.no_grad():
        source.weight.fill_(weight)

    module = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=inputs,
        out_features=outputs,
        bias=False,
        format=FORMAT.GPTQ_V2,
        compile=False,
    ).eval()
    module.pack_block(
        source,
        torch.full((outputs, inputs // 32), 1.0 / 15.0, dtype=dtype),
        torch.zeros((outputs, inputs // 32), dtype=dtype),
        torch.arange(inputs, dtype=torch.int32) // 32,
        workers=1,
    )
    if hasattr(module, "_init_wf_unsqueeze_buffers"):
        module._init_wf_unsqueeze_buffers()
    return module.to(device=device).eval()


def _lora(device: str, b_value: float, *, output_width: int = 1) -> Lora:
    return Lora(
        rank=1,
        lora_A=torch.ones((INPUT_WIDTH, 1), dtype=torch.float16, device=device),
        lora_B=torch.full(
            (1, output_width), b_value, dtype=torch.float16, device=device
        ),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
@pytest.mark.parametrize(
    ("b_value", "expected"),
    [
        (LORA_B_VALUE, 32768.0),
        (-LORA_B_VALUE, -32768.0),
    ],
)
def test_fp16_lora_zero_base_does_not_overflow_first_projection(
    device, rows, b_value, expected
):
    """The first projection reaches 65536, which overflows FP16 before B scales it."""

    adapter = _lora(device, b_value)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)
    base = torch.zeros((rows, 1), dtype=torch.float16, device=device)

    result = adapter.apply(x, base)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result, torch.full_like(result, expected), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
def test_fp16_lora_delta_cancels_a_finite_base(device, rows):
    """A finite 32768 base cancels a -32768 delta without an intermediate overflow."""

    adapter = _lora(device, -LORA_B_VALUE)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)
    base = torch.full((rows, 1), 32768.0, dtype=torch.float16, device=device)

    result = adapter.apply(x, base)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
def test_fp16_torchlinear_lora_delta_cancels_overflowing_base(device, rows):
    """TorchLinear must keep the base wide until the LoRA delta cancels it.

    The base projection is 2048 * 32 * 1 = 65536, outside FP16, while the
    LoRA delta is -32768 and the exact final output is 32768.
    """

    module = _torchlinear(1.0, device)
    module.adapter = _lora(device, -LORA_B_VALUE)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)

    with torch.inference_mode():
        result = module(x)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result, torch.full_like(result, 32768.0), rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [1, 128])
def test_fp16_torchlinear_lora_zero_base_does_not_overflow(device, rows):
    """The base is zero; the LoRA delta itself must round once to +/-32768."""

    module = _torchlinear(0.0, device)
    module.adapter = _lora(device, LORA_B_VALUE)
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)

    with torch.inference_mode():
        result = module(x)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result, torch.full_like(result, 32768.0), rtol=0, atol=0
    )


@pytest.mark.parametrize(("device", "path", "rows"), LINEAR_PATHS)
@pytest.mark.parametrize(
    ("bias_dtype", "bias_value", "b_value", "expected"),
    [
        (torch.float32, -32767.0, -0.5, 1.0),
        (torch.float64, 1.0 - 2**25, 511.0, 1.0),
    ],
)
def test_torchlinear_keeps_base_and_bias_wide_through_lora(
    device, path, rows, bias_dtype, bias_value, b_value, expected
):
    module = _torchlinear(1.0, device)
    module.bias = torch.full((OUTPUT_WIDTH,), bias_value, dtype=bias_dtype, device=device)
    module.adapter = _lora(device, b_value, output_width=OUTPUT_WIDTH)
    module.enable_streaming(path == "streaming", tile_cols=64)
    module._rocm_gemv_enabled = path == "gemv"
    module._rocm_gemm_enabled = path == "gemm"
    x = torch.full((rows, INPUT_WIDTH), INPUT_VALUE, dtype=torch.float16, device=device)

    with torch.inference_mode():
        if path == "gemv" and not module._can_use_rocm_gemv(x):
            pytest.skip("Fused GPTQ GEMV is unavailable on this device")
        if path == "gemm" and not module._can_use_rocm_gemm(x):
            pytest.skip("Fused GPTQ GEMM is unavailable on this device")
        assert module._should_use_streaming(x) == (path == "streaming")
        result = module(x)

    # The base contributes 65536. For the FP64 bias case, the adapter
    # contributes 65536 * 511 and all terms cancel except the bias's last bit.
    assert result.dtype == x.dtype
    torch.testing.assert_close(result, torch.full_like(result, expected), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMM")
@pytest.mark.parametrize("rows", [512, 2048])
@pytest.mark.parametrize("rank", [1, 16])
def test_eager_lora_prefill_preserves_row_order_and_cancellation(rows, rank):
    width = 4096
    module = _torchlinear(1.0, "cuda", inputs=width, outputs=width)
    module.enable_streaming(False)
    module.adapter = Lora(
        rank=rank,
        lora_A=torch.ones((rank, width), dtype=torch.float16, device="cuda").t(),
        lora_B=torch.full((rank, width), -0.5 / rank, dtype=torch.float16, device="cuda"),
    )
    # Distinct rows and columns expose accidental transposition. Each row
    # sums to 65536 + 2*i before cancellation, beyond the FP16 range.
    x = torch.full((rows, width), 16.0, dtype=torch.float16, device="cuda")
    offsets = torch.arange(rows, device="cuda", dtype=torch.float32)
    x[:, :2] = offsets[:, None]
    x[:, 2] = 48
    with torch.inference_mode():
        result = module(x)

    expected = (32768 + offsets).half()[:, None].expand_as(result)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMM")
@pytest.mark.parametrize("tile", [512, 1024, 2048])
def test_streamed_lora_prefill_finishes_partial_tile_once(tile, monkeypatch):
    rows, inputs, outputs = 2048, 128, 2112
    module = _torchlinear(1.0, "cuda", inputs=inputs, outputs=outputs)
    from gptqmodel.nn_modules.qlinear import _packed_cuda
    from gptqmodel.nn_modules.qlinear import torch as backend

    native = not torch.version.hip and _packed_cuda.driver is not None and torch.cuda.get_device_capability()[0] >= 8
    if native:
        # Exercise the Ada policy on available CUDA hardware without Triton.
        monkeypatch.setattr(backend, "_fused_arch_key", lambda device: "sm_89")
        monkeypatch.setattr(backend, "triton_dequant", None)
        module._triton_dequant_enabled = False
    elif backend._fused_arch_key(torch.device("cuda")) not in ("gfx1201", "sm_89", "sm_120"):
        pytest.skip("Requires a tuned LoRA prefill target")
    module.scales[:, -64:].mul_(0.5)
    module.post_init()
    module.enable_streaming(True, tile_cols=tile)
    # Each column has its own cancellation factor. The final 64 columns
    # start on a packed-word boundary and must use their own B slice.
    factors = torch.arange(outputs, device="cuda").remainder(4).half().add_(1).div_(-4)
    module.adapter = Lora(
        rank=16,
        lora_A=torch.ones((inputs, 16), dtype=torch.float16, device="cuda"),
        lora_B=(factors / 16).expand(16, -1).contiguous(),
    )
    x = torch.full((rows, inputs), 512.0, dtype=torch.float16, device="cuda")
    if not native and not (module._triton_dequant_enabled and module._can_use_triton_dequant()):
        pytest.skip("Requires Triton dequantization")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        assert module._should_use_streaming(x)
        assert module._lora_prefill_tile(x, True) == tile
        result = module(x.view(2, -1, inputs))
        base = torch.full((outputs,), 65536.0, device="cuda")
        base[-64:] = 32768.0
        expected = (base + 65536 * factors.float()).half()
        torch.testing.assert_close(result, expected.expand(2, rows // 2, outputs), rtol=0, atol=0)

        # A partial packed word must fall back without losing the final columns.
        module.enable_streaming(True, tile_cols=tile - 1)
        assert module._lora_prefill_tile(x, True) == 0
        torch.testing.assert_close(module(x), expected.expand(rows, outputs), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMM")
def test_lora16_pitched_epilogue_matches_fp64_and_rejects_partial_blocks():
    from gptqmodel.nn_modules.qlinear.lora_cuda import lora16_into

    with torch.inference_mode():
        # Dyadic operands make the entire FP64 oracle exact in FP32, but
        # narrowing the first projection to FP16 would lose its low bits.
        p = torch.arange(32 * 16, device="cuda").view(32, 16).float() + 2048
        b = torch.arange(16 * 192, device="cuda").view(16, 192).remainder(13).half() / 16
        base = torch.full((32, 64), -12288.0, device="cuda")
        out = torch.zeros((32, 192), device="cuda", dtype=torch.float16)
        lora16_into(base, p, b[:, 64:128], out[:, 64:128])
        expected = torch.zeros_like(out)
        expected[:, 64:128] = (base.double() + p.double() @ b[:, 64:128].double()).half()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        with pytest.raises(ValueError, match="tile"):
            lora16_into(base[:-1], p[:-1], b[:, :64], out[:-1, :64])
        with pytest.raises(ValueError, match="tile"):
            lora16_into(base[:, :-1].contiguous(), p, b[:, :63], out[:, :63])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMV")
@pytest.mark.parametrize("transposed", [True, False])
def test_lora16_decode_preserves_cancellation_and_rank_order(transposed):
    from gptqmodel.nn_modules.qlinear.lora_cuda import lora16_decode

    x = torch.full((1, 4096), 16.0, device="cuda", dtype=torch.float16)
    ranks = torch.arange(1, 17, device="cuda", dtype=torch.float16)
    a = ranks[:, None].expand(16, 4096).contiguous().t()
    b = torch.zeros((16, 4096), device="cuda", dtype=torch.float16)
    cols = torch.arange(4096, device="cuda")
    b[cols % 16, cols] = -1 / 16
    adapter = Lora(rank=16, lora_A=a if transposed else a.contiguous(), lora_B=b)
    base = torch.full((1, 1, 4096), 65536.0, device="cuda")
    with torch.inference_mode():
        result = lora16_decode(x, base, adapter)
        expected = (65536 - 4096 * ranks.float()).half().repeat(256).view_as(base)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        assert lora16_decode(x[:, :-1], base, adapter) is None
        assert lora16_decode(x, base[..., :-1], adapter) is None
        assert torch.all(base == 65536)
    assert lora16_decode(x, base, adapter) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMM")
def test_lora_prefill_preserves_wide_first_projection_weights():
    module = _torchlinear(1.0, "cuda", inputs=128, outputs=1024)
    module.post_init()
    module.enable_streaming(True, tile_cols=512)
    a = torch.zeros((128, 16), device="cuda", dtype=torch.float32)
    a[0, 0] = 131072
    module.adapter = Lora(
        rank=16,
        lora_A=a,
        lora_B=torch.full((16, 1024), -1 / 1024, device="cuda", dtype=torch.float16),
    )
    x = torch.ones((2048, 128), device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        assert module._lora_prefill_tile(x, True) == 0
        result = module(x)
    assert module.adapter.lora_A.dtype == torch.float32
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


@pytest.mark.parametrize("transposed", [False, True])
def test_lora16_native_decode_matches_wide_reference(transposed, monkeypatch):
    from gptqmodel.nn_modules.qlinear import lora_cuda
    from gptqmodel.utils.arch import rocm_arch

    if not torch.cuda.is_available():
        pytest.skip("Requires an accelerator")
    if torch.version.hip is not None:
        if rocm_arch(torch.device("cuda")) != "gfx1201" or lora_cuda._hip_tools() is None:
            pytest.skip("Requires HIPRTC on gfx1201")
    elif lora_cuda.driver is None:
        pytest.skip("Requires CUDA Python bindings on NVIDIA")
    monkeypatch.setattr(
        lora_cuda, "_decode_fallback",
        lambda *args: pytest.fail("native decode unexpectedly used the Torch fallback"),
    )
    generator = torch.Generator(device="cuda").manual_seed(22)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((1, 4096), device="cuda", dtype=torch.float16, generator=generator)
        a = torch.randn((16, 4096), device="cuda", dtype=torch.float16, generator=generator).t()
        b = torch.randn((16, 4096), device="cuda", dtype=torch.float16, generator=generator)
        base = torch.randn((1, 4096), device="cuda", generator=generator)
        adapter = Lora(rank=16, lora_A=a if transposed else a.contiguous(), lora_B=b)
        # Convert FP64 directly to FP16. CUDA Tensor.half() can round via FP32.
        wide = base.double() + x.double() @ a.double() @ b.double()
        expected = torch.from_numpy(wide.cpu().numpy().astype("float16")).to(x.device)
        actual = lora_cuda.lora16_decode(x, base, adapter)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator GEMM")
@pytest.mark.parametrize("width,offset", [(64, 1), (256, 1), (512, 0), (4096, 0)])
@pytest.mark.parametrize("portable", [True, False])
def test_lora_pitched_prefill_tiles(width, offset, portable, monkeypatch):
    from gptqmodel.nn_modules.qlinear import lora_cuda

    if portable:
        monkeypatch.setattr(lora_cuda, "driver", None)
        monkeypatch.setattr(lora_cuda, "_hip_tools", lambda: None)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        pitch = width + 64
        projection = torch.arange(64 * 16, device="cuda").reshape(64, 16).float() % 31
        b = (torch.arange(16 * pitch, device="cuda").reshape(16, pitch) % 17).half() / 8
        base = torch.full((64, width), -127., device="cuda")
        out = torch.full((64, pitch), -1., device="cuda", dtype=torch.float16)
        cols = slice(offset, offset + width)
        expected = out.clone()
        expected[:, cols] = (base.double() + projection.double() @ b[:, cols].double()).half()
        lora_cuda.lora16_into(base, projection, b[:, cols], out[:, cols])
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_rank16_prefill_replays_wide_reference_across_tile_boundaries(device):
    """Untuned devices must finish every column through the generic path."""
    from gptqmodel.nn_modules.qlinear.torch import _fused_arch_key

    rows, inputs, outputs = 2048, 128, 1088
    module = _torchlinear(1.0, device, inputs=inputs, outputs=outputs)
    module.scales[:, -64:].mul_(0.5)
    module.post_init()
    # Each projection exceeds FP16 range. Distinct input rows, tile-specific
    # corrections and a half-scale tail distinguish dropped or reused slices.
    x = torch.full((rows, inputs), 512., device=device, dtype=torch.float16)
    x[:, 0] += torch.arange(rows, device=device).remainder(23)
    factors = (torch.arange(outputs, device=device) % 7 + 1).float() / -8
    module.adapter = Lora(
        rank=16,
        lora_A=torch.ones((inputs, 16), device=device, dtype=x.dtype),
        lora_B=(factors.half() / 16).expand(16, -1).contiguous(),
    )
    # All base weights and A entries equal one except for the final tile.
    # A closed form avoids sharing any packing, decoder or GEMM code.
    base = torch.ones(outputs, device=device, dtype=torch.float64)
    base[-64:] = 0.5
    expected = (x.double().sum(-1, keepdim=True) * (base + factors.double())).half()
    with torch.inference_mode():
        for tile in (512, 511):
            module.enable_streaming(True, tile_cols=tile)
            streaming = module._should_use_streaming(x)
            assert streaming == x.is_cuda
            if tile == 511 or not x.is_cuda or _fused_arch_key(x.device) not in (
                "sm_89", "sm_120", "gfx1201",
            ):
                assert module._lora_prefill_tile(x, streaming) == 0
            actual = module(x.view(2, rows // 2, inputs))
            torch.testing.assert_close(actual, expected.view(2, rows // 2, outputs), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an accelerator")
def test_lora16_prefill_uses_native_backend(monkeypatch):
    from gptqmodel.nn_modules.qlinear import lora_cuda
    from gptqmodel.utils.arch import rocm_arch

    if torch.version.hip is not None:
        if rocm_arch(torch.device("cuda")) != "gfx1201" or lora_cuda._hip_tools() is None:
            pytest.skip("Requires HIPRTC on gfx1201")
    elif lora_cuda.driver is None:
        pytest.skip("Requires CUDA Python bindings on NVIDIA")
    monkeypatch.setattr(
        lora_cuda, "_lora16_into_torch",
        lambda *args: pytest.fail("native prefill unexpectedly used the Torch fallback"),
    )
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        projection = torch.arange(64 * 16, device="cuda").reshape(64, 16).float() % 31
        b = (torch.arange(16 * 128, device="cuda").reshape(16, 128) % 17).half() / 8
        base = torch.full((64, 64), -127., device="cuda")
        out = torch.empty((64, 128), device="cuda", dtype=torch.float16)
        lora_cuda.lora16_into(base, projection, b[:, :64], out[:, :64])
        expected = (base.double() + projection.double() @ b[:, :64].double()).half()
        torch.testing.assert_close(out[:, :64], expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("negative", range(4))
@torch.no_grad()
def test_lora16_logical_signs(negative):
    from gptqmodel.nn_modules.qlinear.lora_cuda import lora16_decode, lora16_into

    def operand(index, shape, dtype, value=1):
        tensor = torch.full(shape, value, device="cuda", dtype=dtype)
        return torch._neg_view(tensor) if index == negative else tensor

    x = operand(0, (1, 4096), torch.float16)
    a = operand(1, (4096, 16), torch.float16, 1 / 4096)
    b = operand(2, (16, 4096), torch.float16)
    base = operand(3, (1, 4096), torch.float32)
    result = lora16_decode(x, base, Lora(rank=16, lora_A=a, lora_B=b))
    expected = base.double() + x.double() @ a.double() @ b.double()
    torch.testing.assert_close(result, expected.half(), atol=0, rtol=0)

    out = operand(0, (32, 4096), torch.float16)
    projection = operand(1, (32, 16), torch.float32)
    base = operand(3, out.shape, torch.float32)
    lora16_into(base, projection, b, out)
    torch.testing.assert_close(out, (base.double() + projection.double() @ b.double()).half(), atol=0, rtol=0)
