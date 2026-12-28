# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from scripts.prefix_kernels import entries, migrate


def test_cuda_launch_bounds_templates_and_host_bindings():
    path = Path("extension.cu")
    text = """
#include "tile.cuh"
// __global__ void example();
template<int N> __global__ __launch_bounds__((N + 1) * 32)
void tile(float* x) {}
template __global__ void tile<16>(float*);
__global__ void __launch_bounds__(64) finish() {}
void run() { tile<16><<<1, 64>>>(x); finish<<<1, 64>>>(); }
m.def("tile", &run);
"""
    names = entries(path, text)
    assert names == {"tile", "finish"}
    result = migrate(text, names, path)
    assert entries(path, result) == {"cutlass_tile", "cutlass_finish"}
    assert "cutlass_tile<16><<<1, 64>>>" in result
    assert "cutlass_finish<<<1, 64>>>" in result
    assert '#include "tile.cuh"' in result
    assert 'm.def("tile", &run)' in result
    assert migrate(result, names, path) == result


def test_embedded_cuda_renames_the_driver_lookup():
    path = Path("driver.py")
    text = """source = '__global__ void run() {}'
symbol = b'run'
"""
    result = migrate(text, entries(path, text), path)
    assert "void cutlass_run()" in result
    assert "b'cutlass_run'" in result


@pytest.mark.parametrize("decorator", ["triton.jit", "gluon.jit", "_gluon_jit", "_jit"])
def test_standalone_kernel_decorators(decorator):
    path = Path("standalone.py")
    text = f"@{decorator}(do_not_specialize=['n'])\ndef _add(n): pass\n_add[grid](n)\n"
    result = migrate(text, entries(path, text), path)
    assert entries(path, result) == {"cutlass_add"}
    assert "cutlass_add[grid](n)" in result
