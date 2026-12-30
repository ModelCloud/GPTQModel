# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVRTC compilation for package-owned CUDA kernels."""

from cuda.bindings import driver, nvrtc


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA failure {status!r}")
    return values[0] if values else None


def compile_cuda(source, symbol, flags):
    program = _check(nvrtc.nvrtcCreateProgram(source.read_bytes(), source.name.encode(), 0, [], []))
    try:
        status, = nvrtc.nvrtcCompileProgram(program, len(flags), [flag.encode() for flag in flags])
        if int(status):
            log = bytearray(_check(nvrtc.nvrtcGetProgramLogSize(program)))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace"))
        binary = bytearray(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))
    module = _check(driver.cuModuleLoadData(bytes(binary)))
    return module, _check(driver.cuModuleGetFunction(module, symbol))
