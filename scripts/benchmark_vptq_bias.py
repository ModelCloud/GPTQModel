# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare VPTQ CUDA bias epilogues in separate processes on the same source."""

import argparse
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from gptqmodel.utils.vptq_cuda import _vptq_extra_cflags, _vptq_extra_cuda_cflags, _vptq_root, _vptq_sources


def _verify_kernels(directory: Path, specialize: bool):
    # NVCC emits Itanium boolean literals Lb0E and Lb1E for MayHaveBias.
    # Inspect the generated variants, since a discarded branch can still
    # instantiate device code in a host dispatch lambda.
    lines = (directory / "resources.txt").read_text().splitlines()
    kernels = {line.split()[-1]: lines[i + 1].strip() for i, line in enumerate(lines)
               if "Function " in line and "cutlass_vptq_linear" in line}
    for family in ("cutlass_vptq_linear_kernel", "cutlass_vptq_linear_vec4_kernel"):
        names = [name for name in kernels if family in name]
        optional = sum("Lb1E" in name for name in names)
        absent = sum("Lb0E" in name for name in names)
        if not optional or absent != (optional if specialize else 0):
            raise RuntimeError(f"Unexpected {family} variants: {optional=} {absent=}")
        for name in names:
            if "4Half" in name:
                print(f"{family} FP16 MayHaveBias={'Lb1E' in name} {kernels[name]}")


def _build(directory: Path, specialize: bool):
    directory.mkdir(parents=True, exist_ok=True)
    flags = _vptq_extra_cuda_cflags()
    if specialize:
        flags = [*flags, "-DGPTQMODEL_VPTQ_SPECIALIZE_BIAS"]
    start = time.perf_counter()
    load(
        name="gptqmodel_vptq_ops", sources=_vptq_sources(), extra_include_paths=[str(_vptq_root())],
        extra_cflags=_vptq_extra_cflags(), extra_cuda_cflags=flags,
        build_directory=str(directory), is_python_module=False,
    )
    library = directory / "gptqmodel_vptq_ops.so"
    print(f"build/load seconds={time.perf_counter() - start:.3f} bytes={library.stat().st_size}")
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump:
        for flag, filename in (("--dump-sass", "sass.txt"), ("--dump-resource-usage", "resources.txt")):
            with (directory / filename).open("w") as stream:
                subprocess.run([cuobjdump, flag, str(library)], stdout=stream, check=True)
        _verify_kernels(directory, specialize)
    else:
        print("cuobjdump not found. Device code checks skipped.")


def _measure(vector, rows, biased):
    # Each packed byte is an independent 8-bit code. Use integer-valued
    # operands for an exact oracle without cancellation tolerance.
    codes = torch.randint(256, (8, 1024 // vector, 128), dtype=torch.uint8, device="cuda")
    indices = codes.view(torch.int32)
    centers = torch.randint(-3, 4, (8, 256, vector), device="cuda", dtype=torch.float16)
    bias = torch.randn(1024, device="cuda") if biased else None
    x = torch.randint(-3, 4, (rows, 1024), device="cuda", dtype=torch.float16)

    def run():
        return torch.ops.gptqmodel_vptq.vptq_linear(
            x, indices, centers, None, None, None, None, None, None, bias,
            128, 1024, 1024, vector, 0, 1, 256, 0, 8, 0, 0, False,
        )

    group = torch.arange(8, device="cuda")[:, None, None]
    dense = centers[group, codes.long()].permute(1, 3, 0, 2).reshape(1024, 1024)
    expected = (x.double() @ dense.double().T).float()
    if biased:
        expected += bias
    torch.testing.assert_close(run(), expected.half(), rtol=0, atol=0)
    del dense, expected
    for _ in range(5):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(10):
            run()
    samples = []
    for _ in range(31):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 100)
    print(f"vector={vector} rows={rows} bias={biased} median_us={statistics.median(samples):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-directory", required=True, type=Path)
    parser.add_argument("--specialize-bias", action="store_true")
    args = parser.parse_args()
    _build(args.build_directory.resolve() / ("split" if args.specialize_bias else "default"), args.specialize_bias)
    print(torch.cuda.get_device_name(), torch.__version__)
    torch.manual_seed(124)
    for vector in (4, 8):
        for rows in (1, 4, 128):
            for biased in (False, True):
                _measure(vector, rows, biased)


if __name__ == "__main__":
    main()
