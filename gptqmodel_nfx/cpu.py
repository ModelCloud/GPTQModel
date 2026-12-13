# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) inference on x86-64 CPUs.

The kernels live in ``gptqmodel_ext/nfx/nfx_cpu.cpp`` and are JIT-compiled with
``torch.utils.cpp_extension.load``.  AVX-512 is selected at runtime with
``__builtin_cpu_supports``; hosts without it (or with ``force_scalar=True``) run the portable scalar path.  The build itself always succeeds without
AVX-512 because the intrinsic bodies carry explicit target attributes.

NF28 decodes to exact float32 and runs an fp32 FMA linear; NF57 decodes to its
exact 64-bit patterns and runs a native double-precision linear.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import sys
import sysconfig
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch

from ._ext import _ExtensionLoader
from .device import NativeLinear, pack_native_weight


_DEFAULT_MTILE = 16
_loader = _ExtensionLoader()


def source_root() -> Path:
    """Directory holding ``nfx_cpu.cpp`` and ``nfx_format.h``."""

    package = Path(__file__).resolve().parent
    for root in (package / "csrc", package.parent / "gptqmodel_ext" / "nfx"):
        if (root / "nfx_cpu.cpp").is_file() and (root / "nfx_format.h").is_file():
            return root
    raise ImportError(
        "gptqmodel_nfx: CPU kernel sources are missing; reinstall GPTQModel "
        "or use a source checkout"
    )


def _toolchain_reason() -> str | None:
    """Return why a CPU build cannot run here, or ``None`` when it can."""

    # A published binary needs no compiler or build tool. Keep warm-cache
    # loading working on hosts that only have the runtime dependencies.
    if _published_artifact() is not None:
        return None

    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        return "no C++ compiler is on PATH"
    if _find_ninja() is None:
        return "Ninja is not on PATH and no installed ninja executable was found"
    return None


def available() -> bool:
    """Whether the CPU extension can be built and loaded on this host."""

    return _toolchain_reason() is None


def last_error() -> str | None:
    return _loader.error


def _find_ninja() -> str | None:
    """Locate a Ninja executable, including one installed beside this Python.

    PyTorch invokes ``ninja`` through ``PATH``. A worker started with a bare
    interpreter path often has the virtual environment's ``bin`` directory
    absent from ``PATH`` even though the declared Ninja package is installed
    there (#7826). Resolve that executable explicitly instead of advertising a
    toolchain the build cannot use.
    """

    found = shutil.which("ninja")
    if found is not None:
        return found

    executable = "ninja.exe" if os.name == "nt" else "ninja"
    candidates: list[Path] = []
    scripts = sysconfig.get_path("scripts")
    if scripts:
        candidates.append(Path(scripts) / executable)
    candidates.append(Path(sys.executable).resolve().parent / executable)
    try:
        import ninja

        bin_dir = getattr(ninja, "BIN_DIR", None)
        if bin_dir:
            candidates.append(Path(bin_dir) / executable)
    except Exception:
        pass
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def _published_artifact() -> Path | None:
    """Return an already-built CPU extension, if this host has one."""

    suffix = ".pyd" if os.name == "nt" else ".so"
    try:
        directory = _published_directory()
    except Exception:
        return None
    for name in ("gptqmodel_nfx_cpu", "gptqmodel_nfx_cpu_noomp"):
        artifact = directory / (name + suffix)
        if artifact.is_file():
            return artifact
    return None


def _cache_root() -> Path:
    from torch._appdirs import user_cache_dir

    cache = os.environ.get("TORCH_EXTENSIONS_DIR") or user_cache_dir(appname="torch_extensions")
    return Path(cache).expanduser().resolve() / "gptqmodel_nfx_cpu"


def _source_digest():
    root = source_root()
    digest = hashlib.sha256()
    for path in (Path(__file__), root / "nfx_cpu.cpp", root / "nfx_format.h"):
        digest.update(path.read_bytes())
    return digest


def _runtime_configuration() -> tuple:
    """Identity of the interpreter/Torch runtime a published binary must match.

    The compiler is deliberately absent: it determines how a binary is built,
    not whether an already-built one can be imported. Keeping it out lets a
    warm-cache worker find a binary published by a worker that still had a
    toolchain (#7885).
    """

    return (
        sysconfig.get_config_var("SOABI"), sysconfig.get_platform(),
        torch.__version__, torch.version.git_version, torch._C.__file__,
        Path(torch._C.__file__).stat().st_mtime_ns, torch._C._GLIBCXX_USE_CXX11_ABI,
    )


def _published_directory() -> Path:
    """Compiler-independent location for a successfully built CPU extension."""

    digest = _source_digest()
    digest.update(repr(_runtime_configuration()).encode())
    return _cache_root() / "published" / digest.hexdigest()


def _cache_directory() -> Path:
    # CPU inference need not initialize torch's accelerator toolchain discovery
    # on a cache hit. Include the native sources and build ABI in its identity.
    digest = _source_digest()
    compiler = os.environ.get("CXX") or "c++"
    compiler_path = shutil.which(compiler.split()[0])
    configuration = (
        *_runtime_configuration(),
        compiler, compiler_path, Path(compiler_path).stat().st_mtime_ns if compiler_path else None,
        *(os.environ.get(key) for key in ("CC", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS",
                                          "CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH")),
    )
    digest.update(repr(configuration).encode())
    return _cache_root() / "build" / digest.hexdigest()


def _build(name: str, openmp: bool, directory: Path):
    from torch.utils.cpp_extension import load as _load

    root = source_root()
    cflags = ["-O3"]
    ldflags: list[str] = []
    if openmp:
        cflags.append("-fopenmp")
        ldflags.append("-fopenmp")

    # PyTorch runs ``ninja`` from PATH. Make a Ninja installed in this Python's
    # environment discoverable for the cold build (#7826), but restore PATH
    # afterwards: a process-wide change also redirects unrelated ``python``
    # subprocesses launched by the host application later (#7896).
    ninja = _find_ninja()
    original_path = os.environ.get("PATH")
    prepend = None
    if ninja is not None and shutil.which("ninja") is None:
        prepend = str(Path(ninja).parent)
        os.environ["PATH"] = prepend + os.pathsep + (original_path or "")
    try:
        directory.mkdir(parents=True, exist_ok=True)
        return _load(
            name=name,
            build_directory=str(directory),
            sources=[str(root / "nfx_cpu.cpp")],
            extra_include_paths=[str(root)],
            extra_cflags=cflags,
            extra_ldflags=ldflags,
            verbose=False,
        )
    finally:
        if prepend is not None:
            if original_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = original_path


def _build_module():
    build_directory = _cache_directory()
    published_directory = _published_directory()
    suffix = ".pyd" if os.name == "nt" else ".so"
    names = ("gptqmodel_nfx_cpu", "gptqmodel_nfx_cpu_noomp")
    for directory in (published_directory, build_directory):
        for name in names:
            artifact = directory / (name + suffix)
            if artifact.is_file():
                try:
                    spec = importlib.util.spec_from_file_location(name, artifact)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
                except (ImportError, OSError):
                    # Use the normal builder to recover a damaged published copy.
                    pass

    # PyTorch and Ninja serialize compilation in the variant's build directory.
    # Publish only a completely linked and successfully imported binary.
    try:
        module = _build(names[0], True, build_directory / names[0])
    except Exception:
        module = _build(names[1], False, build_directory / names[1])
    published_directory.mkdir(parents=True, exist_ok=True)
    artifact = published_directory / (module.__name__ + suffix)
    with tempfile.NamedTemporaryFile(dir=published_directory, delete=False) as output:
        temp = Path(output.name)
    try:
        shutil.copyfile(module.__file__, temp)
        os.replace(temp, artifact)
    finally:
        temp.unlink(missing_ok=True)
    return module


def load():
    """Build once and return the compiled extension module."""
    return _loader.load(_toolchain_reason, _build_module, "gptqmodel_nfx: CPU kernels unavailable")


class NfxCpuLinear(NativeLinear):
    """Linear layer backed by an NF28 or NF57 packed weight on the CPU."""

    def __init__(
        self,
        packed: torch.Tensor,
        escapes: torch.Tensor,
        exp_base: int,
        in_features: int,
        out_features: int,
        dtype: torch.dtype,
        bias: torch.Tensor | None = None,
        mtile: int = _DEFAULT_MTILE,
        *,
        force_scalar: bool = False,
    ) -> None:
        super().__init__(packed, escapes, exp_base, in_features, out_features, dtype, bias, mtile)
        if packed.device.type != "cpu":
            raise ValueError("CPU layers require CPU packed buffers")
        self.force_scalar = force_scalar
        # The native entry point always takes a bias vector. A bias-free layer
        # reuses one zero operand instead of materializing a fresh vector on
        # every call (#8813). Non-persistent: it is derived state.
        self.register_buffer(
            "_zero_bias",
            None if bias is not None else torch.zeros(out_features, dtype=dtype, device=packed.device),
            persistent=False,
        )

    @classmethod
    def from_state_dict(
        cls, state: Mapping[str, torch.Tensor], *, prefix: str = "",
        mtile: int = _DEFAULT_MTILE, force_scalar: bool = False,
    ) -> "NfxCpuLinear":
        """Adopt canonical CPU checkpoint tensors directly, including their storage."""
        packed = state[prefix + "packed"]
        escapes = state[prefix + "escapes"]
        if packed.ndim != 2 or escapes.dtype not in (torch.int32, torch.int64):
            raise ValueError("expected a canonical NF28 or NF57 packed checkpoint")
        dtype, group_bytes = (torch.float32, 28) if escapes.dtype == torch.int32 else (torch.float64, 57)
        if packed.shape[1] % group_bytes:
            raise ValueError("incomplete packed checkpoint group")
        return cls(
            packed, escapes, int(state[prefix + "_extra_state"]),
            packed.shape[1] // group_bytes * 8, packed.shape[0], dtype,
            state.get(prefix + "bias"), mtile, force_scalar=force_scalar,
        )

    @classmethod
    def from_weight(
        cls, weight: torch.Tensor, bias: torch.Tensor | None = None, *,
        mtile: int = _DEFAULT_MTILE, force_scalar: bool = False,
    ) -> "NfxCpuLinear":
        """Encode a dense 2-D weight on the CPU."""

        if weight.dim() != 2:
            raise ValueError(f"NfxCpuLinear expects a 2-D weight, got {tuple(weight.shape)}")
        if weight.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"NFX covers float32 and float64, got {weight.dtype}")
        packed, escapes, exp_base = pack_native_weight(weight, "cpu")
        return cls(
            packed,
            escapes,
            exp_base,
            weight.shape[1],
            weight.shape[0],
            weight.dtype,
            None if bias is None else bias.detach().cpu().contiguous(),
            mtile,
            force_scalar=force_scalar,
        )

    def decode(self) -> torch.Tensor:
        """Reconstruct the exact dense weight on the CPU."""

        mod = load()
        args = (self.packed, self.escapes, self.exp_base, self.out_features, self.in_features, self.force_scalar)
        if self.dtype == torch.float32:
            return mod.decode28(*args)
        return mod.decode57_bits(*args).view(torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mod = load()
        if x.dtype != self.dtype:
            raise TypeError(f"expected {self.dtype} activations, got {x.dtype}")
        if x.device.type != "cpu" or x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("expected CPU activations with final dimension equal to in_features")
        shape = (*x.shape[:-1], self.out_features)
        x = x.reshape(-1, self.in_features).contiguous()
        full_precision = self.dtype == torch.float64 or torch.get_float32_matmul_precision() == "highest"
        rows = x.shape[0]
        bias = self.bias
        needs_grad = torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad))
        prefill_shape = rows >= 64
        if 16 <= rows < 64:
            # Short NF28 prefill also amortizes panel decoding on rectangular
            # projections. Keep the previous NF57 admission rule.
            if self.dtype == torch.float32:
                prefill_shape = (
                    min(self.in_features, self.out_features) >= 1024
                    and self.in_features * self.out_features >= 2048 ** 2
                )
            else:
                prefill_shape = self.in_features in (4096, 8192) and self.out_features in (4096, 8192)
        prefill_eligible = full_precision and not self.force_scalar and prefill_shape
        prefill = prefill_eligible and not needs_grad and mod.has_vbmi()
        if needs_grad or (prefill_eligible and rows >= 64 and not prefill):
            with torch.autocast("cpu", enabled=False):
                return torch.nn.functional.linear(x, self.decode(), bias).reshape(shape)
        if bias is None:
            bias = getattr(self, "_zero_bias", None)
            if bias is None:
                bias = x.new_zeros(self.out_features)
        else:
            bias = bias.contiguous()
        kernel = mod.linear28 if self.dtype == torch.float32 else mod.linear57
        result = kernel(x, self.packed, self.escapes, self.exp_base, bias, self.mtile, self.force_scalar, prefill)
        return result.reshape(shape)


__all__ = ["NfxCpuLinear", "available", "last_error", "load", "source_root"]
