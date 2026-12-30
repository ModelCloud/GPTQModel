# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-scratch regressions for the EXL3 prefill forward paths.

The native GEMM used to allocate the rotated input and FP32 accumulation
buffer for the whole batch, so Q4NX prefill peak memory grew with ``rows``.
The reconstruct path kept the full FP16 weight and rotated input alive while
casting the FP32 result to the output dtype.  Both paths now release or tile
that scratch, without changing the result.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.exllamav3.ext import prewarm_exllamav3_extension
from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
from gptqmodel.utils.kernel import KernelConfig
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda(),
    reason="EXL3 native scratch regression requires an NVIDIA CUDA device",
)

_DIM = 4096


@pytest.fixture(scope="module", autouse=True)
def _native_extension():
    if not prewarm_exllamav3_extension():
        pytest.skip("the EXL3 torch.ops extension is not available in this build")


def _projection(*, q4nx: bool, seed: int = 17) -> LinearEXL3:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (_DIM // 16, _DIM // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = ((2 * torch.randint(0, 2, (_DIM,), device=device, generator=generator) - 1) * 0.5).half()
    svh = (torch.randn(_DIM, device=device, generator=generator) * 0.03).half()
    bias = (torch.randn(_DIM, device=device, generator=generator) * 0.01).half()
    marker = torch.ones(1, dtype=torch.int16, device=device) if q4nx else None
    return LinearEXL3(
        config=None,
        in_features=_DIM,
        out_features=_DIM,
        suh=suh,
        svh=svh,
        trellis=trellis,
        bias=bias,
        out_dtype=torch.float16,
        transformers_fix=True,
        key="scratch_test",
        kernel=None,
        q4nx=marker,
    )


def _guarded_projection(*, bias: bool = False, seed: int = 17) -> ExllamaV3Linear:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (_DIM // 16, _DIM // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = ((2 * torch.randint(0, 2, (_DIM,), device=device, generator=generator) - 1) * 0.5).half()
    svh = (torch.randn(_DIM, device=device, generator=generator) * 0.03).half()
    q4nx = torch.ones((), dtype=torch.int32, device=device)
    tensors = {"trellis": trellis, "suh": suh, "svh": svh, "q4nx": q4nx}
    if bias:
        tensors["bias"] = torch.randn(_DIM, device=device, generator=generator)
    return ExllamaV3Linear.from_tensors(
        in_features=_DIM,
        out_features=_DIM,
        name="guard_scratch",
        tensors=tensors,
        kernel=KernelConfig(exl3_fused_gemm=True),
    ).eval()


def _peak_mib(fn) -> tuple[float, torch.Tensor]:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20, out


def test_native_q4nx_row_tiles_bound_prefill_scratch():
    """Q4NX prefill must not allocate full-batch FP32 accum and rotated input."""
    layer = _projection(q4nx=True)
    x = (torch.randn(2048, _DIM, device="cuda") * 0.1).half()

    peak_mib, out = _peak_mib(lambda: layer.forward(x, {}))
    # Untiled: 16 (output) + 32 (FP32 accum) + 16 (rotated input) = 64 MiB.
    # 1024-row tiles: 16 + 16 + 8 = 40 MiB.
    assert peak_mib < 48.0, f"Q4NX prefill retained full-batch scratch: {peak_mib:.1f} MiB"

    # The first rows are independent of the row tile; compare them against the
    # portable torch reconstruct + HGEMM path.
    reference = layer.forward(x[:16], {"reconstruct": True})
    torch.testing.assert_close(out[:16], reference, rtol=2e-3, atol=1e-3)

    # The tiled loop is graph-capture safe: replaying with a changed input
    # matches eager bitwise.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            layer.forward(x, {})
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = layer.forward(x, {})
    changed = (torch.randn(2048, _DIM, device="cuda") * 0.1).half()
    x.copy_(changed)
    graph.replay()
    torch.cuda.synchronize()
    expected = layer.forward(changed, {})
    assert torch.equal(captured, expected), "tiled EXL3 GEMM changed under CUDA Graph replay"


def test_torch_mode_releases_reconstruct_scratch_before_output_cast():
    """Reconstruct path drops weight/rotated input before allocating the cast."""
    layer = _projection(q4nx=False)
    x = (torch.randn(4096, _DIM, device="cuda") * 0.1).half()

    peak_mib, out = _peak_mib(lambda: layer.forward(x, {}))
    # Before release, the output cast overlapped weight + rotated input + FP32
    # result + cast output = 160 MiB. After release the GEMM peak is 132 MiB.
    assert peak_mib < 145.0, f"torch_mode retained reconstruct scratch during output cast: {peak_mib:.1f} MiB"

    reference = layer.forward(x[:16], {"reconstruct": False})
    torch.testing.assert_close(out[:16], reference, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_native_guarded_q4nx_row_tiles_bound_prefill_scratch(dtype, bias):
    """The folded guard tiles its rotated input and FP32 accumulation too."""
    layer = _guarded_projection(bias=bias)
    x = (torch.randn(2048, _DIM, device="cuda") * 0.1).to(dtype)

    with torch.inference_mode():
        peak_mib, out = _peak_mib(lambda: layer(x))
        # Untiled: 16 (output) + 16 (rotated input) + 32 (FP32 accum) = 64 MiB.
        # 1024-row tiles: 16 + 8 + 16 = 40 MiB.
        assert peak_mib < 48.0, f"guarded prefill retained full-batch scratch: {peak_mib:.1f} MiB"

        # One row tile is the single-call kernel shape; compare bitwise.
        untiled = torch.cat([layer(x[:1024]), layer(x[1024:])], dim=0)
        assert torch.equal(out.view(torch.int16), untiled.view(torch.int16))

        # The row-tile loop stays CUDA Graph capture and replay safe.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                layer(x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(x)
        changed = (torch.randn(2048, _DIM, device="cuda") * 0.1).to(dtype)
        x.copy_(changed)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, layer(x)), "tiled guarded EXL3 GEMM changed under CUDA Graph replay"
