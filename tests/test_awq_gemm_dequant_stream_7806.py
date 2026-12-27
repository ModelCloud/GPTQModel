# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ GEMM dense dequantization must run on the caller's CUDA stream (#7806).

The forward/backward path dequantizes the packed weight and immediately feeds
it to a matmul on the current stream. The native dequantizer used the implicit
default stream, which is not ordered against a nonblocking PyTorch side stream.
This test captures the dequantizer in a CUDA graph: a kernel launched on the
default stream is not recorded, so replaying the graph after changing the
packed weight leaves the captured output stale.
"""

import pytest
import torch

from gptqmodel.utils.awq import awq_dequantize_weights
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda(),
    reason="the native AWQ dequantizer is CUDA-only",
)

_IN_FEATURES = 128
_OUT_FEATURES = 128


def _packed(dtype):
    torch.manual_seed(0)
    # qweight is [in_features, out_features / 8]; qzeros is [groups, out/8].
    qweight = torch.randint(
        0, 2**31 - 1, (_IN_FEATURES, _OUT_FEATURES // 8),
        dtype=torch.int32, device="cuda",
    )
    scales = torch.rand((1, _OUT_FEATURES), dtype=dtype, device="cuda") + 0.5
    qzeros = torch.zeros((1, _OUT_FEATURES // 8), dtype=torch.int32, device="cuda")
    return qweight, scales, qzeros


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dequantize_is_captured_on_the_current_stream(dtype):
    qweight, scales, qzeros = _packed(dtype)

    # Warm the JIT extension and the CUDA graph allocator before capture.
    for _ in range(2):
        awq_dequantize_weights(qweight, scales, qzeros, 0, 0, 0, False)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decoded = awq_dequantize_weights(qweight, scales, qzeros, 0, 0, 0, False)
        snapshot = decoded.clone()
    graph.replay()
    torch.cuda.synchronize()

    before = snapshot.clone()
    qweight.zero_()
    torch.cuda.synchronize()
    expected = awq_dequantize_weights(qweight, scales, qzeros, 0, 0, 0, False).clone()
    torch.cuda.synchronize()

    graph.replay()
    torch.cuda.synchronize()

    # If the dequantizer was not captured it still ran on the default stream,
    # so replay only refreshed the clone and the snapshot stayed at the old
    # weight.
    assert not torch.equal(before, snapshot)
    assert torch.equal(snapshot, expected)
