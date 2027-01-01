# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA and HIP rank-16 LoRA inference. See docs/torch-streaming-decode-dtype.md."""

import ctypes
import functools
from pathlib import Path

import torch

from ...utils.arch import rocm_arch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/lora/rank16.cu"
_HIP_SOURCE = _SOURCE.with_name("rank16_hip.hip")
_HIP_PREFILL_SOURCE = _SOURCE.with_name("prefill_hip.hip")
_PROJECT = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
_ADD = (ctypes.c_void_p,) * 4


def _load_hip_library(names):
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    roots = []
    try:
        import _rocm_sdk_core

        roots.append(Path(_rocm_sdk_core.__file__).resolve().parent / "lib")
    except ImportError:
        pass
    try:
        from torch.utils.cpp_extension import ROCM_HOME

        if ROCM_HOME:
            roots.append(Path(ROCM_HOME) / "lib")
    except ImportError:
        pass
    roots.extend((Path("/opt/rocm/lib"), Path("/opt/rocm/core/lib")))
    for root in roots:
        for name in names:
            candidate = root / name
            if candidate.exists():
                try:
                    return ctypes.CDLL(str(candidate))
                except OSError:
                    pass
    return None


@functools.cache
def _hip_tools():
    if torch.version.hip is None:
        return None
    hiprtc = _load_hip_library(("libhiprtc.so.7", "libhiprtc.so"))
    hip = _load_hip_library(("libamdhip64.so.7", "libamdhip64.so"))
    if hiprtc is None or hip is None:
        return None
    candidates = []
    try:
        import _rocm_sdk_core

        candidates.append(Path(_rocm_sdk_core.__file__).resolve().parent / "include")
    except ImportError:
        pass
    try:
        from torch.utils.cpp_extension import ROCM_HOME

        if ROCM_HOME:
            candidates.append(Path(ROCM_HOME) / "include")
    except ImportError:
        pass
    candidates.extend((Path("/opt/rocm/include"), Path("/opt/rocm/core/include")))
    for include in candidates:
        if (include / "hip/hip_fp16.h").is_file():
            hiprtc.hiprtcCreateProgram.restype = ctypes.c_int
            return hiprtc, hip, include
    return None


def _hip_compile(source, symbol, device, defines):
    tools = _hip_tools()
    if tools is None:
        return None
    hiprtc, hip, include = tools
    program = ctypes.c_void_p()
    result = hiprtc.hiprtcCreateProgram(
        ctypes.byref(program), source.read_bytes(), source.name.encode(), 0, None, None
    )
    if result != 0:
        raise RuntimeError(f"hiprtcCreateProgram failed: {result}")
    try:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        options = [
            f"--gpu-architecture={arch}".encode(),
            b"-ffp-contract=off",
            f"-I{include}".encode(),
            *(f"-D{define}".encode() for define in defines),
        ]
        option_array = (ctypes.c_char_p * len(options))(*options)
        result = hiprtc.hiprtcCompileProgram(program, len(options), option_array)
        if result != 0:
            size = ctypes.c_size_t()
            hiprtc.hiprtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(max(size.value, 1))
            hiprtc.hiprtcGetProgramLog(program, log)
            raise RuntimeError(log.raw.decode(errors="replace").strip())
        size = ctypes.c_size_t()
        if hiprtc.hiprtcGetCodeSize(program, ctypes.byref(size)) != 0 or not size.value:
            raise RuntimeError("hiprtcGetCodeSize failed")
        image = ctypes.create_string_buffer(size.value)
        if hiprtc.hiprtcGetCode(program, image) != 0:
            raise RuntimeError("hiprtcGetCode failed")
    finally:
        hiprtc.hiprtcDestroyProgram(ctypes.byref(program))
    module = ctypes.c_void_p()
    result = hip.hipModuleLoadData(ctypes.byref(module), image)
    if result != 0:
        raise RuntimeError(f"hipModuleLoadData failed: {result}")
    function = ctypes.c_void_p()
    result = hip.hipModuleGetFunction(
        ctypes.byref(function), module, symbol.encode()
    )
    if result != 0:
        raise RuntimeError(f"hipModuleGetFunction({symbol!r}) failed: {result}")
    return hip, module, function


def _hip_launch(hip, function, stream, grid, block, args):
    boxes = [
        ctypes.c_void_p(value.data_ptr()) if isinstance(value, torch.Tensor)
        else ctypes.c_int(value)
        for value in args
    ]
    pointers = (ctypes.c_void_p * len(boxes))(
        *[ctypes.cast(ctypes.pointer(box), ctypes.c_void_p) for box in boxes]
    )
    result = hip.hipModuleLaunchKernel(
        function, grid[0], grid[1], 1, block, 1, 1, 0,
        ctypes.c_void_p(stream), pointers, None,
    )
    if result != 0:
        raise RuntimeError(f"LoRA HIP kernel launch failed: {result}")


@functools.cache
def _kernel(device, project):
    major, minor = torch.cuda.get_device_capability(device)
    symbol = b"cutlass_lora_project" if project else b"cutlass_lora_add"
    return compile_cuda(_SOURCE, symbol, [f"-arch=sm_{major}{minor}", f"-DPROJECT={int(project)}"])


@functools.cache
def _hip_kernel(device, project):
    symbol = "cutlass_lora_project" if project else "cutlass_lora_add"
    return _hip_compile(_HIP_SOURCE, symbol, device, (f"PROJECT={int(project)}",))


def _decode_fallback(x, base, adapter):
    with torch.autocast("cuda", enabled=False):
        return (base + (x.float() @ adapter.lora_A.float()) @ adapter.lora_B.float()).view_as(base).half()


def lora16_decode(x, base, adapter):
    """Return None unless the whole vector fits the tuned decode launch."""
    a, b = adapter.lora_A, adapter.lora_B
    if not (
        x.is_cuda and a is not None and b is not None
        and x.shape == (1, 4096) and base.numel() == 4096 and base.shape[-1] == 4096
        and a.shape == (4096, 16) and b.shape == (16, 4096)
        and x.dtype == a.dtype == b.dtype == torch.float16 and base.dtype == torch.float32
        and x.device == base.device == a.device == b.device
        and x.is_contiguous() and base.is_contiguous() and b.is_contiguous()
        and a.stride() in ((16, 1), (1, 4096))
        and adapter._lora_scale_folded and not torch.is_grad_enabled()
    ):
        return None
    adapter._align_forward_dtype(x)
    # Raw device pointers expose storage without PyTorch’s logical sign.
    x, base = x.resolve_neg(), base.resolve_neg()
    a, b = a.resolve_neg(), b.resolve_neg()
    if torch.version.hip is not None:
        if rocm_arch(x.device) != "gfx1201" or _hip_tools() is None:
            return _decode_fallback(x, base, adapter)
        with torch.cuda.device(x.device):
            projection = base.new_empty(16, dtype=torch.float64)
            out = x.new_empty(base.shape)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            hip, _, project = _hip_kernel(x.device, True)
            _hip_launch(
                hip, project, stream, (16, 1), 256,
                (x, a, projection, a.stride(0)),
            )
            _, _, add = _hip_kernel(x.device, False)
            _hip_launch(
                hip, add, stream, (64, 1), 64,
                (base, projection, b, out),
            )
            return out
    if driver is None:
        return _decode_fallback(x, base, adapter)
    with torch.cuda.device(x.device):
        projection = base.new_empty(16, dtype=torch.float64)
        out = x.new_empty(base.shape)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        _, kernel = _kernel(x.device, True)
        args = (x.data_ptr(), a.data_ptr(), projection.data_ptr(), a.stride(0))
        _check(driver.cuLaunchKernel(kernel, 16, 1, 1, 256, 1, 1, 0, stream, (args, _PROJECT), 0))
        _, kernel = _kernel(x.device, False)
        args = (base.data_ptr(), projection.data_ptr(), b.data_ptr(), out.data_ptr())
        _check(driver.cuLaunchKernel(kernel, 64, 1, 1, 64, 1, 1, 0, stream, (args, _ADD), 0))
        return out

_TILE = _ADD + (ctypes.c_int, ctypes.c_int)


@functools.cache
def _tile_kernel(device, height, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE.with_name("prefill.cu"), b"cutlass_lora_tile", [
        f"-arch=sm_{major}{minor}", f"-DROWS={height}", f"-DVEC={vec}",
    ])


@functools.cache
def _hip_tile_kernel(device, height, vec):
    return _hip_compile(
        _HIP_PREFILL_SOURCE,
        "cutlass_lora_tile",
        device,
        (f"ROWS={height}", f"VEC={vec}"),
    )


def _lora16_into_torch(base, projection, b, out):
    # Keep fallback scratch bounded even for inputs beyond CUDA grid.y.
    with torch.autocast("cuda", enabled=False):
        weights = b.float()
        step = max(1, (1 << 20) // b.shape[-1])
        for start in range(0, base.shape[0], step):
            block = slice(start, start + step)
            out[block].copy_(torch.addmm(base[block], projection[block], weights))


def lora16_into(base, projection, b, out):
    """Finish one whole tile, using the parent column pitch for B and output."""
    rows, cols = base.shape
    if not (
        rows and cols and rows % 32 == cols % 64 == 0
        and base.is_cuda and base.device == projection.device == b.device == out.device
        and base.dtype == projection.dtype == torch.float32
        and out.dtype == b.dtype == torch.float16
        and base.is_contiguous() and projection.is_contiguous()
        and projection.shape == (rows, 16) and b.shape == (16, cols)
        and out.shape == base.shape and b.stride() == out.stride()
        and out.stride(1) == 1 and out.stride(0) >= cols
        and rows * out.stride(0) < 2**31
        and not torch.is_grad_enabled()
    ):
        raise ValueError("Invalid rank-16 LoRA inference tile")
    height = 2 if cols > 2048 else 8
    if rows // height > 65535 or base.is_neg() or projection.is_neg() or b.is_neg() or out.is_neg():
        _lora16_into_torch(base, projection, b, out)
        return
    pitch = out.stride(0)
    aligned = not (
        base.data_ptr() % 16 or b.data_ptr() % 8 or out.data_ptr() % 8 or pitch % 4
    )
    vec = 4 if aligned and cols % 256 == 0 else 1
    if torch.version.hip is not None:
        if rocm_arch(base.device) != "gfx1201" or _hip_tools() is None:
            _lora16_into_torch(base, projection, b, out)
            return
        with torch.cuda.device(base.device):
            hip, _, kernel = _hip_tile_kernel(base.device, height, vec)
            stream = torch.cuda.current_stream(base.device).cuda_stream
            _hip_launch(
                hip, kernel, stream,
                (cols // (64 * vec), rows // height), 64,
                (base, projection, b, out, cols, pitch),
            )
        return
    if driver is None:
        _lora16_into_torch(base, projection, b, out)
        return
    args = (base.data_ptr(), projection.data_ptr(), b.data_ptr(), out.data_ptr(), cols, pitch)
    with torch.cuda.device(base.device):
        _, kernel = _tile_kernel(base.device, height, vec)
        stream = torch.cuda.current_stream(base.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, cols // (64 * vec), rows // height, 1,
                                     64, 1, 1, 0, stream, (args, _TILE), 0))
