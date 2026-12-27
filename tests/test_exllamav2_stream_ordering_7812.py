# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ExLlamaV2 GPTQ act-order handle setup must stay on one CUDA stream (#7812).

``QMatrix::make_sequential`` uploaded the permutations and copied the final
packed weight on the implicit default stream while the row-reorder kernel ran
on the current stream. On a nonblocking side stream the final copy could read
``cuda_new_qweight`` before the kernel produced it, and the trailing
``cudaDeviceSynchronize`` stalled unrelated work without ordering the two
operations.
"""

from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]
_SOURCE = _ROOT / "gptqmodel_ext" / "exllamav2" / "cuda" / "q_matrix.cu"


def _make_sequential_body():
    source = _SOURCE.read_text()
    start = source.index("bool QMatrix::make_sequential(")
    end = source.index("\n}\n", start) + 3
    return source[start:end]


def test_make_sequential_uses_one_current_stream():
    body = _make_sequential_body()

    assert "const cudaStream_t stream = at::cuda::getCurrentCUDAStream();" in body
    assert (
        "cudaMemcpyAsync(cuda_q_perm, cpu_x_map16, perm_bytes, "
        "cudaMemcpyHostToDevice, stream)" in body
    )
    assert (
        "cudaMemcpyAsync(cuda_q_invperm, cpu_x_map_inv16, perm_bytes, "
        "cudaMemcpyHostToDevice, stream)" in body
    )
    assert "make_sequential_kernel<<<gridDim, blockDim, 0, stream>>>" in body
    assert (
        "cudaMemcpyAsync(cuda_q_weight, cuda_new_qweight, qweight_bytes, "
        "cudaMemcpyDeviceToDevice, stream)" in body
    )


def test_make_sequential_synchronizes_only_its_stream():
    body = _make_sequential_body()

    assert "cudaStreamSynchronize(stream)" in body
    assert "cudaDeviceSynchronize()" not in body
