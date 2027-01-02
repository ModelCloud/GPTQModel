# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# BitBLAS reference: Microsoft Research contributors, Apache-2.0, https://github.com/microsoft/BitBLAS

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pcre
import torch
from packaging import version

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import BaseQuantLinear, GroupedQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils import BACKEND
from ...utils.host import requires_pinned_d2h, to_cpu
from ...utils.kernel import get_kernel_config
from ...utils.logger import setup_logger
from ...utils.rocm import IS_ROCM
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL


log = setup_logger()

MINIMUM_BITBLAS_VERSION = "0.1.0.post1"
BITBLAS_OPTIMIZE_FEATURES: List[int] = [1, 16, 32, 64, 128, 256, 512, 1024]
BITBLAS_SUPPORTED_GROUP_SIZES: List[int] = [-1, 32, 64, 128]
BITBLAS_SUPPORTED_BITS: List[int] = [2, 4, 8]
BITBLAS_SUPPORTED_SYM: List[bool] = [False, True]
# bf16 stays an interface dtype, but BitBLAS 0.1.0.post1 cannot compile bf16 low-bit dequant
# kernels: nvcc rejects the generated `bfloat16_t` cast in the bundled cutlass 3.2.2, and
# `Matmul()` then returns with `lib = None` and `torch_func` unset without raising. This is a
# host-side build failure, independent of the GPU and unrelated to runtime crashes (handled by
# `_invoke_bitblas_matmul`). bf16 modules therefore run the operator in fp16 and cast at the
# module boundary; accumulation stays fp32.
BITBLAS_BF16_COMPUTE_DTYPE = torch.float16
BITBLAS_DEFAULT_ZEROS_MODE = "quantized"
BITBLAS_PROPAGATE_WEIGHTS = False
BITBLAS_MAX_SUPPORTED_SM = 90
BITBLAS_FALLBACK_TARGET = f"cuda -arch=sm_{BITBLAS_MAX_SUPPORTED_SM}"
BITBLAS_PACK_CHUNK_BYTES = 1 << 20
BITBLAS_UNPACK_CHUNK_BYTES = 1 << 18
# Per-call repack scratch budget for decoded AWQ rows.  An 8 MiB code plane
# bounds the transient copy while leaving enough rows per launch to keep large
# weights vectorized.
BITBLAS_REPACK_CHUNK_BYTES = 8 << 20
# FP32 code-plane tile used while rounding AWQ weights into INT8 codes.
BITBLAS_AWQ_CODE_TILE_BYTES = 8 << 20

BITBLAS_TARGET = None
BITBLAS_DATABASE_PATH = None
# Why the last availability probe failed, when it did. Reported to a caller
# that force-selects a BitBLAS backend so the message names the real failure
# instead of telling the user to install a version that is already installed.
_BITBLAS_PROBE_REASON: Optional[str] = None


# TODO FIXME. ugly hack to bypass nv lib loadig for bitlbas
def _load_cuda_libraries() -> bool:
    loaded_any = False
    candidate_dirs = []

    env_dirs = []
    for var in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        paths = os.environ.get(var, "")
        if paths:
            env_dirs.extend(Path(p) for p in paths.split(":") if p)
    candidate_dirs.extend(env_dirs)

    candidate_dirs.extend(
        [
            Path("/usr/local/cuda/lib64"),
            Path("/usr/local/cuda/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
        ]
    )

    try:
        import nvidia  # noqa: F401
    except Exception:  # pragma: no cover - optional dependency
        nvidia_paths = []
    else:
        nvidia_paths = [Path(p) for p in getattr(nvidia, "__path__", [])]

    for base in nvidia_paths:
        candidate_dirs.extend(
            [
                base / "cuda_runtime" / "lib",
                base / "cuda_nvrtc" / "lib",
            ]
        )
        candidate_dirs.extend(path for path in base.glob("cu*/lib"))

    site_packages = (
        Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    )
    candidate_dirs.append(site_packages)

    seen_dirs = set()
    for directory in candidate_dirs:
        if not directory or not directory.is_dir():
            continue
        resolved = directory.resolve()
        if resolved in seen_dirs:
            continue
        seen_dirs.add(resolved)

        for pattern in ("libcudart.so*", "libnvrtc.so*"):
            for candidate in sorted(directory.glob(pattern)):
                if not candidate.is_file():
                    continue
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    loaded_any = True
                except OSError:
                    continue

    return loaded_any


def _is_bitblas_available() -> bool:
    global _BITBLAS_PROBE_REASON
    _BITBLAS_PROBE_REASON = None

    # Allow disabling BitBLAS probing in environments where TVM import is unstable.
    if get_kernel_config().disable_bitblas:
        _BITBLAS_PROBE_REASON = "BitBLAS probing is disabled by the kernel config (`disable_bitblas`)."
        return False

    try:
        import bitblas
    except Exception as exc:
        error_text = str(exc)
        if "libcu" not in error_text:
            _BITBLAS_PROBE_REASON = f"`import bitblas` failed: {exc}"
            log.debug("BitBLAS import failed: %s", exc)
            return False
        if not _load_cuda_libraries():
            _BITBLAS_PROBE_REASON = f"`import bitblas` failed because the CUDA libraries are missing: {exc}"
            log.debug("CUDA libraries missing, BitBLAS import failed: %s", exc)
            return False
        try:
            import bitblas
        except Exception as retry_exc:
            _BITBLAS_PROBE_REASON = f"`import bitblas` failed: {retry_exc}"
            log.debug("BitBLAS import retry failed: %s", retry_exc)
            return False
    # Capture the attribute once. Reading ``bitblas.__version__`` inside the
    # handler below would raise again for a module that has no ``__version__``
    # at all, escaping ``validate_once``'s ``(bool, exception)`` contract.
    raw_version = getattr(bitblas, "__version__", None)
    try:
        parsed_version = version.parse(raw_version)
        minimum_version = version.parse(MINIMUM_BITBLAS_VERSION)
    except Exception as exc:
        # An unparsable or missing ``__version__`` means the build is unusable.
        _BITBLAS_PROBE_REASON = f"BitBLAS version {raw_version!r} could not be parsed: {exc}"
        log.debug("BitBLAS version %r could not be parsed: %s", raw_version, exc)
        return False
    if parsed_version < minimum_version:
        _BITBLAS_PROBE_REASON = f"installed BitBLAS {raw_version} is older than the required {MINIMUM_BITBLAS_VERSION}"
        log.debug(
            "BitBLAS version %s below minimum required %s",
            raw_version,
            MINIMUM_BITBLAS_VERSION,
        )
        return False
    return True


@lru_cache(maxsize=1)
def _probe_bitblas_available() -> bool:
    """Probe BitBLAS once, on first real use.

    Importing BitBLAS is expensive and must not happen while the kernel
    registry is merely being discovered. The probe is cached so repeated
    ``validate_once`` calls stay cheap.
    """

    return _is_bitblas_available()


_probe_cache_clear = _probe_bitblas_available.cache_clear


def bitblas_available() -> bool:
    """Return whether a supported BitBLAS is usable.

    The legacy ``BITBLAS_AVAILABLE`` name is materialized from the probe on first
    attribute access, so this accessor reads the same attribute when present
    and otherwise probes.
    """

    namespace = sys.modules[__name__].__dict__
    if "BITBLAS_AVAILABLE" in namespace:
        return bool(namespace["BITBLAS_AVAILABLE"])
    return _probe_bitblas_available()


def _clear_availability_state() -> None:
    """Drop the materialized value, the probe result and validation caches.

    This is the escape hatch for tests and for long-lived processes where the
    environment changes after the first probe (a package installed later, a
    toolchain that becomes available). It also removes a value restored by
    ``monkeypatch.undo()``, which is indistinguishable from an explicit
    override once materialized.

    The kernel's ``cached_validate_once()`` result is invalidated as well, or a
    kernel that failed before the backend appeared stays unselectable until the
    process ends.
    """

    global _BITBLAS_PROBE_REASON
    _BITBLAS_PROBE_REASON = None
    sys.modules[__name__].__dict__.pop("BITBLAS_AVAILABLE", None)
    _probe_cache_clear()
    cls = globals().get("BitblasLinear")
    if cls is not None:
        cls.cached_validate_once.cache_clear()
    # ``validate_quant_linear()`` keeps its own bounded cache of
    # ``(bool, error)`` results. Clearing only the kernel-level cache leaves a
    # stale "unavailable" answer there, and that cache short-circuits before
    # ``validate()`` is ever called again. Import lazily: ``importer`` imports
    # the kernel package, so a module-level import here would be circular.
    from ...utils.importer import clear_validation_cache

    clear_validation_cache()


# ``cache_clear`` is the documented knob; keep it on the probe, extended with
# the materialized attribute so clearing really re-arms everything.
_probe_bitblas_available.cache_clear = _clear_availability_state


def __getattr__(name: str):
    if name == "BITBLAS_AVAILABLE":
        # Materialize the probe as a normal module attribute. A plain attribute
        # keeps ``del`` and ``monkeypatch`` semantics working: pytest reads the
        # old value from ``__dict__`` and restores it on ``undo()``, so two
        # consecutive patch contexts behave like they did before the lazy
        # change.
        value = _probe_bitblas_available()
        sys.modules[__name__].__dict__[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # ``__getattr__`` names are invisible to ``dir()``/star-import unless
    # advertised. Keep the pre-lazy surface.
    return sorted(set(globals()) | {"BITBLAS_AVAILABLE"})


_BITBLAS_TARGET_ARCH_RE = pcre.compile(r"\bsm_(\d+)[a-z]*\b")
_BITBLAS_TARGET_SM_RE = pcre.compile(r"sm_(\d+)")


# No BitBLAS release supports the CUDA 13 runtime that Torch >= 2.15 CUDA
# builds ship: 0.1.0.post1 bundles a TVM that links `libnvrtc.so.12`, so
# `import bitblas` fails on a CUDA 13-only host. The `bitblas` extra is
# therefore withdrawn (issue #6380); the kernel code stays so a future CUDA 13
# release can enable it again. The name is kept as ``BITBLAS_INSTALL_HINT``
# because that is the symbol downstream code (and our kernel tests) imports;
# the text is no longer an install instruction.
BITBLAS_INSTALL_HINT = (
    "BitBLAS is unavailable: no BitBLAS release supports the CUDA 13 runtime "
    "that Torch >= 2.15 CUDA builds ship (the newest release, "
    f"{MINIMUM_BITBLAS_VERSION}, links `libnvrtc.so.12`), so the "
    "`gptqmodel[bitblas]` extra is withdrawn. Use BACKEND.GPTQ_TORCH or "
    "BACKEND.MARLIN instead."
)


def bitblas_unavailable_reason() -> str:
    """Return why BitBLAS is unusable, including the probe's import failure."""

    if _BITBLAS_PROBE_REASON:
        return f"{BITBLAS_INSTALL_HINT} Probe detail: {_BITBLAS_PROBE_REASON}"
    return BITBLAS_INSTALL_HINT


BITBLAS_ROCM_UNSUPPORTED = (
    "BitBLAS (BACKEND.GPTQ_BITBLAS / AWQ_BITBLAS) is CUDA-only: it emits "
    "NVIDIA TensorCore code and has no ROCm backend. Use BACKEND.GPTQ_TORCH / "
    "AWQ_GEMM_TRITON (or AUTO) on ROCm."
)


def import_bitblas():
    global BITBLAS_DATABASE_PATH, BITBLAS_TARGET

    import bitblas

    # ``getattr`` + ``try`` keep a build with a missing or unparsable
    # ``__version__`` on the documented ``ImportError`` path instead of letting
    # ``AttributeError`` escape the kernel constructor.
    try:
        parsed_version = version.parse(getattr(bitblas, "__version__", ""))
        minimum_version = version.parse(MINIMUM_BITBLAS_VERSION)
    except Exception as exc:
        raise ImportError(bitblas_unavailable_reason()) from exc
    if parsed_version < minimum_version:
        raise ImportError(bitblas_unavailable_reason())

    bitblas.set_log_level("INFO")

    if BITBLAS_TARGET is None:
        from .bitblas_target_detector import patched_auto_detect_nvidia_target

        # device_smi resolves ``cuda:N`` against CUDA_VISIBLE_DEVICES, so N is a
        # logical index. The env entry itself may be a physical id, UUID or MIG
        # name and must not be parsed as one.
        device_index = torch.cuda.current_device()
        BITBLAS_TARGET = _normalize_bitblas_target(patched_auto_detect_nvidia_target(device_index))
        os.environ["TVM_TARGET"] = f"{BITBLAS_TARGET}"
        log.debug("BITBLAS_TARGET %s", BITBLAS_TARGET)

    if BITBLAS_DATABASE_PATH is None:
        from bitblas.cache import get_database_path

        BITBLAS_DATABASE_PATH = f"{get_database_path()}_{bitblas.__version__}"
        log.debug("BITBLAS_DATABASE_PATH %s", BITBLAS_DATABASE_PATH)


def _bitblas_target_arch(target) -> Optional[str]:
    if target is None:
        return None

    target_text = str(target)

    try:
        from bitblas import tvm

        return str(tvm.target.Target(target_text).arch)
    except Exception:
        match = _BITBLAS_TARGET_ARCH_RE.search(target_text)
        if match:
            return f"sm_{match.group(1)}"
        return None


def _bitblas_target_sm(target) -> Optional[int]:
    arch = _bitblas_target_arch(target)
    if arch is None:
        return None

    match = _BITBLAS_TARGET_SM_RE.search(arch)
    if match:
        return int(match.group(1))
    return None


def _current_cuda_sm() -> Optional[int]:
    if not torch.cuda.is_available():
        return None

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return props.major * 10 + props.minor


def _bitblas_fallback_target() -> str:
    current_sm = _current_cuda_sm()
    if current_sm is None:
        return BITBLAS_FALLBACK_TARGET

    fallback_sm = min(current_sm, BITBLAS_MAX_SUPPORTED_SM)
    return f"cuda -arch=sm_{fallback_sm}"


def _normalize_bitblas_target(target):
    if target is None:
        return None

    arch = _bitblas_target_arch(target)
    sm_version = _bitblas_target_sm(target)
    if sm_version is None:
        return target

    canonical_target = f"cuda -arch=sm_{sm_version}"

    if sm_version > BITBLAS_MAX_SUPPORTED_SM:
        fallback_target = _bitblas_fallback_target()
        log.warning(
            "BitBLAS target %s resolves to unsupported CUDA arch %s; falling back to %s.",
            target,
            arch,
            fallback_target,
        )
        return fallback_target

    if arch != f"sm_{sm_version}":
        log.info(
            "Canonicalizing BitBLAS target %s (%s) to %s.",
            target,
            arch,
            canonical_target,
        )
        return canonical_target

    return target


def unpack_gptq_qzeros(qzeros: torch.Tensor, bits: int, is_gptq_v2: bool = False) -> torch.Tensor:
    qzeros = qzeros.view(torch.int32)
    elems_per_int32 = 32 // bits
    # int8 holds 0..15 with room to spare but cannot represent an 8-bit zero
    # point above 127: 200 wraps to -56, and the caller then subtracts one and
    # hands it to BitBLAS as a negative offset.
    unpacked_dtype = torch.int16 if bits > 7 else torch.int8
    rows, words = qzeros.shape
    out_cols = words * elems_per_int32
    unpacked_zeros = torch.empty(
        (rows, out_cols),
        dtype=unpacked_dtype,
        device=qzeros.device,
        requires_grad=False,
    )

    if bits == 8 and sys.byteorder == "little":
        # Each zero is one byte. Keep both word strides and widen directly
        # into the final INT16 table before applying the v1 offset.
        unpacked_zeros.view(rows, words, 4).copy_(qzeros.unsqueeze(-1).view(torch.uint8))
    else:
        # Mask with the full field width. A hardcoded 0xF is only correct at
        # bits == 4: at 8 bits it drops the high nibble (127 unpacks as 15), and at
        # 2 bits it keeps two bits of the neighbouring field (0,1,2,3 unpacks as
        # 4,9,14,3). Both are silent - the result is still a small integer.
        mask = (1 << bits) - 1
        shifts = torch.arange(elems_per_int32, device=qzeros.device, dtype=torch.int32) * bits
        # Unpack whole group rows in bounded chunks instead of one GPU op per
        # output column, so the transient INT32 scratch stays near the budget.
        chunk_rows = max(1, min(rows, BITBLAS_UNPACK_CHUNK_BYTES // max(1, out_cols * 4)))
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            chunk = (qzeros[start:stop].unsqueeze(-1) >> shifts).bitwise_and_(mask)
            unpacked_zeros[start:stop].copy_(chunk.reshape(stop - start, out_cols))
            del chunk

    if not is_gptq_v2:
        unpacked_zeros.add_(1)
    return unpacked_zeros


def unpack_gptq_qweight(qweight: torch.Tensor, bits: int) -> torch.Tensor:
    rows, words = qweight.shape
    packed_cols = words * qweight.element_size()
    elems_per_int8 = 8 // bits
    if elems_per_int8 == 1:
        # A symmetric remap may mutate the result, even for singleton inputs.
        return qweight.clone(memory_format=torch.contiguous_format).view(torch.int8)
    unpacked_weight = torch.empty(
        (rows, packed_cols * elems_per_int8),
        dtype=torch.int8,
        device=qweight.device,
        requires_grad=False,
    )
    if rows == 0 or packed_cols == 0:
        return unpacked_weight

    # Keep both checkpoint strides. A new unit-stride axis exposes the
    # bytes within each word without copying a transposed checkpoint tile.
    source = qweight.unsqueeze(-1).view(torch.uint8)
    target = unpacked_weight.view(torch.uint8).view(rows, words, qweight.element_size(), elems_per_int8)
    mask = (1 << bits) - 1
    for lane in range(elems_per_int8):
        dest = target[..., lane]
        torch.bitwise_right_shift(source, bits * lane, out=dest)
        dest.bitwise_and_(mask)
    return unpacked_weight


def _gptq_transform_codes(words: torch.Tensor, bits: int, remap: bool) -> torch.Tensor:
    """Stream output rows into the contiguous CPU plane consumed by weight_transform."""
    rows, packed_cols = words.shape
    cols = packed_cols * words.element_size() * (8 // bits)
    max_rows = max(1, BITBLAS_REPACK_CHUNK_BYTES // max(1, cols))
    if not words.is_cuda or rows <= max_rows:
        codes = unpack_gptq_qweight(words, bits)
        if remap:
            _remap_gptq_symmetric_codes_inplace(codes, bits)
        return to_cpu(codes)

    # Spread rows over the same number of transfers so a short final
    # block does not force larger decoded buffers on earlier copies.
    transfers = (rows + max_rows - 1) // max_rows
    tile_rows = (rows + transfers - 1) // transfers
    host = torch.empty((rows, cols), dtype=torch.int8, device="cpu")
    pinned_staging = requires_pinned_d2h(words.device)
    for start in range(0, rows, tile_rows):
        codes = unpack_gptq_qweight(words[start:start + tile_rows], bits)
        if remap:
            _remap_gptq_symmetric_codes_inplace(codes, bits)
        host[start:start + tile_rows].copy_(to_cpu(codes) if pinned_staging else codes)
        del codes
    return host


def _pack_bitblas_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack integer codes into BitBLAS's storage bytes without a CPU round-trip.

    The byte layout matches ``bitblas.quantization.utils.general_compress``,
    but rows are packed in bounded chunks on the code device, so no full CPU
    or widened scratch copy is materialized.
    """
    if bits not in BITBLAS_SUPPORTED_BITS:
        raise ValueError(f"BitBLAS does not support weight_bits = {bits}. Supported values: {BITBLAS_SUPPORTED_BITS}.")
    if codes.dim() != 2:
        raise ValueError(f"BitBLAS packing expects a 2D code tensor, got shape={tuple(codes.shape)}")
    elems_per_byte = 8 // bits
    rows, cols = codes.shape
    if cols % elems_per_byte != 0:
        raise ValueError(f"BitBLAS packing requires the column count to be divisible by {elems_per_byte}, got {cols}")
    if elems_per_byte == 1:
        if codes.dtype == torch.int8:
            return codes.contiguous()
        return codes.to(torch.uint8).view(torch.int8).contiguous()

    if codes.dtype == torch.int8:
        raw = codes.view(torch.uint8)
    elif codes.dtype == torch.uint8:
        raw = codes
    else:
        raw = codes.to(torch.uint8)

    out_cols = cols // elems_per_byte
    packed = torch.empty((rows, out_cols), dtype=torch.uint8, device=codes.device)
    if rows == 0 or out_cols == 0:
        return packed.view(torch.int8)

    chunk_rows = max(1, min(rows, BITBLAS_PACK_CHUNK_BYTES // out_cols))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        chunk = raw[start:stop]
        target = packed[start:stop]
        target.copy_(chunk[:, 0::elems_per_byte])
        for lane in range(1, elems_per_byte):
            target.bitwise_or_(chunk[:, lane::elems_per_byte] << (bits * lane))
    return packed.view(torch.int8)


def _remap_gptq_symmetric_codes_inplace(qweight_codes: torch.Tensor, bits: int) -> torch.Tensor:
    sign_bit = 1 << (bits - 1)
    qweight_codes.view(torch.uint8).bitwise_xor_(sign_bit)
    return qweight_codes


def remap_gptq_symmetric_codes_to_bitblas(qweight_codes: torch.Tensor, bits: int) -> torch.Tensor:
    # Some in-memory TorchLinear symmetric pack paths still encode qweight as GPTQ-style
    # two's-complement nibbles while leaving qzeros packed as all zeros. BitBLAS' signed intN path
    # expects the corresponding biased code range instead, so flip the sign bit for that narrow
    # producer case before loading the quant state.
    remapped = qweight_codes.clone(memory_format=torch.contiguous_format)
    return _remap_gptq_symmetric_codes_inplace(remapped, bits)


def _gptq_qweight_to_bitblas(qweight: torch.Tensor, bits: int, remap_symmetric: bool) -> torch.Tensor:
    """Convert packed GPTQ weight words directly into BitBLAS storage bytes."""
    packed = qweight.detach().T.clone(memory_format=torch.contiguous_format)
    if remap_symmetric:
        sign_mask = sum(1 << (bits * lane + bits - 1) for lane in range(32 // bits))
        packed.bitwise_xor_(sign_mask)
    rows, words = packed.shape
    return packed.reshape(-1).view(torch.int8).view(rows, words * 4)


def _should_remap_symmetric_gptq_codes(gptq_module: BaseQuantLinear) -> bool:
    qzeros = getattr(gptq_module, "qzeros", None)
    if qzeros is None or qzeros.numel() == 0:
        return False

    qzero_format = getattr(gptq_module, "qzero_format", None)
    if callable(qzero_format):
        format_id = qzero_format()
        if format_id == 2:
            return False
        if format_id != 1:
            return False

    # The remap is only needed for the pre-v2 TorchLinear symmetric pack path. That producer
    # keeps qzeros packed as all zeros while storing qweight in GPTQ's two's-complement nibble
    # layout. GPT-QModel converts external checkpoints to qzero_format=2 before BitBLAS repacking,
    # and those tensors must be left untouched.
    return qzeros.count_nonzero().item() == 0


def _num_groups(group_size: int, in_features: int) -> int:
    if group_size in (-1, in_features):
        return 1
    return in_features // group_size


@dataclass
class BitblasQuantizationConfig:
    weight_bits: int
    group_size: int
    desc_act: bool
    is_sym: bool
    torch_dtype: torch.dtype = torch.float16
    zeros_mode: str = BITBLAS_DEFAULT_ZEROS_MODE
    storage_dtype: str = "int8"
    quant_method: str = "gptq"

    def __post_init__(self) -> None:
        if self.desc_act and self.group_size == -1:
            self.desc_act = False
        if self.weight_bits not in BITBLAS_SUPPORTED_BITS:
            raise ValueError(
                f"BitBLAS does not support weight_bits = {self.weight_bits}. "
                f"Supported values: {BITBLAS_SUPPORTED_BITS}."
            )
        if self.is_sym not in BITBLAS_SUPPORTED_SYM:
            raise ValueError(
                f"BitBLAS does not support sym = {self.is_sym}. Supported values: {BITBLAS_SUPPORTED_SYM}."
            )
        if 32 % self.weight_bits != 0:
            raise ValueError("weight_bits must divide 32 for GPTQ packing")
        if self.torch_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("BitBLAS only supports torch.float16 and torch.bfloat16 compute dtypes")
        self.pack_factor = 32 // self.weight_bits
        self.torch_storage_dtype = getattr(torch, self.storage_dtype)

    @property
    def with_zeros(self) -> bool:
        return not self.is_sym and self.zeros_mode == "quantized"


class BitblasBaseQuantLinear(GroupedQuantLinear):
    # BitBLAS stores its packed weight, scales and (asymmetric) zero points in
    # the checkpoint. A symmetric layer registers an empty ``qzeros``, so that
    # suffix is only required when the live buffer holds data.
    CHECKPOINT_REQUIRED_BUFFERS = ("qweight", "scales", "qzeros")
    CHECKPOINT_OPTIONAL_EMPTY_BUFFERS = ("qzeros",)

    OPT_FEATURES = BITBLAS_OPTIMIZE_FEATURES
    TORCH_DTYPE = torch.float16

    @property
    def compute_dtype(self) -> torch.dtype:
        """Dtype the BitBLAS operator is built with (see `_resolve_compute_dtype`)."""
        return getattr(self, "_compute_dtype", self.TORCH_DTYPE)

    @classmethod
    def _resolve_compute_dtype(cls, dtype: torch.dtype) -> torch.dtype:
        # The installed BitBLAS build cannot compile bf16 low-bit dequant kernels, so bf16
        # modules run the operator in fp16 and cast at the module boundary. See the module header.
        if dtype == torch.bfloat16:
            return BITBLAS_BF16_COMPUTE_DTYPE
        return dtype

    def _build_quant_config(
        self,
        *,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        dtype: torch.dtype,
    ) -> BitblasQuantizationConfig:
        return BitblasQuantizationConfig(
            weight_bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            is_sym=sym,
            torch_dtype=dtype,
        )

    def __init__(
        self,
        bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        dtype: torch.dtype = torch.float16,
        adapter: Adapter = None,
        enable_tuning: bool = False,
        fast_decoding: bool = True,  # kept for API compatibility
        propagate_b: bool = BITBLAS_PROPAGATE_WEIGHTS,
        opt_features: Union[int, List[int]] = OPT_FEATURES,
        layout: str = "nt",
        register_buffers: bool = False,
        **kwargs,
    ) -> None:
        if dtype not in self.CONSTRAINTS.dtypes:
            raise ValueError(
                f"{self.__class__.__name__} only supports dtypes {self.CONSTRAINTS.dtypes}: actual dtype = {dtype}"
            )

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.GPTQ_BITBLAS),
            adapter=adapter,
            register_buffers=False,
            **kwargs,
        )

        del fast_decoding  # unused, kept for signature compatibility

        if not bitblas_available():
            raise ImportError(bitblas_unavailable_reason())

        self.TORCH_DTYPE = dtype
        self._compute_dtype = self._resolve_compute_dtype(dtype)
        if self._compute_dtype != dtype:
            log.warn.once(
                f"BitBLAS: the installed BitBLAS build cannot compile `{dtype}` low-bit dequant "
                f"kernels; running `{self.__class__.__name__}` in `{self._compute_dtype}` and "
                "casting activations/outputs back to the requested dtype."
            )
        self.quant_config = self._build_quant_config(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            dtype=self._compute_dtype,
        )
        self.enable_tuning = enable_tuning
        self.layout = layout
        self.opt_features = list(opt_features) if isinstance(opt_features, list) else [opt_features]
        self.propagate_b = propagate_b

        import_bitblas()

        self._validate_parameters(in_features, out_features)
        self._configure_bitblas_matmul(
            in_features,
            out_features,
            self.compute_dtype,
            enable_tuning,
            False,
            layout,
            bits,
        )
        self._initialize_buffers(in_features, out_features, bias)

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # BitBLAS compiles TensorCore IR for NVIDIA targets; there is no ROCm
        # backend, so report that instead of a misleading "not installed" hint.
        if IS_ROCM:
            return False, NotImplementedError(BITBLAS_ROCM_UNSUPPORTED)
        if not bitblas_available():
            return False, ValueError(bitblas_unavailable_reason())

        try:
            import_bitblas()
        except Exception as exc:  # pragma: no cover - import errors handled above
            return False, exc
        return True, None

    def _validate_parameters(self, in_features: int, out_features: int) -> None:
        # This wrapper keeps a conservative 16-wide gate because the current GPTQ/AWQ BitBLAS
        # integration is built around TensorCore-oriented 16x16 micro-kernel paths. BitBLAS itself
        # is looser in some cases: local probes showed odd N/out_features can still build, while
        # the hard upstream packing constraint we confirmed is K/in_features divisible by 8 / bits
        # for quant-compressed weights. We keep the stricter gate here until the relaxed shapes are
        # regression-tested across the full load/repack/forward path.
        if any(in_features % divisor != 0 for divisor in self.CONSTRAINTS.in_features_divisible_by):
            raise ValueError(
                f"`in_features` must be divisible by {self.CONSTRAINTS.in_features_divisible_by} for BitBLAS"
            )
        if any(out_features % divisor != 0 for divisor in self.CONSTRAINTS.out_features_divisible_by):
            raise ValueError(
                f"`out_features` must be divisible by {self.CONSTRAINTS.out_features_divisible_by} for BitBLAS"
            )
        if self.group_size not in (-1, in_features) and in_features % self.group_size != 0:
            raise ValueError("`in_features` must be divisible by `group_size`.")

    def _buffer_device(self) -> torch.device:
        for tensor in self.list_buffers():
            if isinstance(tensor, torch.Tensor) and not tensor.is_meta:
                return tensor.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _initialize_buffers(self, in_features: int, out_features: int, bias: bool) -> None:
        num_groups = _num_groups(self.group_size, in_features)
        storage_dtype = self.quant_config.torch_storage_dtype
        compute_dtype = self.compute_dtype

        weight_shape = self.bitblas_matmul.retrieve_weight_shape()
        self.register_buffer(
            "qweight",
            torch.empty(weight_shape, dtype=storage_dtype),
        )
        self.register_buffer(
            "scales",
            torch.empty((out_features, num_groups), dtype=compute_dtype),
        )

        if self.quant_config.with_zeros:
            # BitBLAS stores compressed zeros in storage_dtype (usually int8),
            # not the int32 words described by GPTQ's pack_factor.
            storage_bits = torch.iinfo(storage_dtype).bits
            zeros_shape = (num_groups, out_features * self.bits // storage_bits)
            self.register_buffer(
                "qzeros",
                torch.empty(zeros_shape, dtype=storage_dtype),
            )
        else:
            self.register_buffer("qzeros", torch.empty(0, dtype=storage_dtype))

        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=compute_dtype))
        else:
            self.bias = None

        # Backward compatibility with older code paths expecting `zeros`.
        self.zeros = self.qzeros

    def list_buffers(self) -> List:
        buf = super().list_buffers()
        if hasattr(self, "qzeros") and self.qzeros is not None:
            buf.append(self.qzeros)
        return buf

    def _configure_bitblas_matmul(
        self,
        infeatures: int,
        outfeatures: int,
        params_dtype: torch.dtype,
        enable_tuning: bool,
        bias: bool,
        layout: str,
        bits: int,
    ) -> None:
        from bitblas import MatmulConfig

        bitblas_dtype = "float16" if params_dtype == torch.float16 else "bfloat16"
        # FP16/BF16 accumulation drifted enough to derail autoregressive decoding.
        accum_dtype = "float32"
        W_dtype = f"uint{bits}" if self.quant_config.is_sym is False else f"int{bits}"
        matmul_config = MatmulConfig(
            M=self.opt_features,
            N=outfeatures,
            K=infeatures,
            A_dtype=bitblas_dtype,
            W_dtype=W_dtype,
            out_dtype=bitblas_dtype,
            accum_dtype="int32" if bitblas_dtype == "int8" else accum_dtype,
            storage_dtype=self.quant_config.storage_dtype,
            with_scaling=True,
            with_zeros=self.quant_config.with_zeros,
            group_size=self.group_size,
            with_bias=bias,
            layout=layout,
            zeros_mode=self.quant_config.zeros_mode,
        )
        self.bitblas_matmul = self._get_or_create_bitblas_operator(matmul_config, enable_tuning)
        self._ensure_runnable_bitblas_operator(self.bitblas_matmul, matmul_config)

    def _ensure_runnable_bitblas_operator(self, bitblas_matmul, config) -> None:
        if getattr(bitblas_matmul, "lib", None) is not None:
            return
        if callable(getattr(bitblas_matmul, "torch_func", None)):
            return
        raise NotImplementedError(
            "BitBLAS could not build a runnable matmul for "
            f"A_dtype={config.A_dtype}, W_dtype={config.W_dtype}, out_dtype={config.out_dtype}, "
            f"accum_dtype={config.accum_dtype}, group_size={config.group_size}."
        )

    def _get_or_create_bitblas_operator(self, config, enable_tuning):
        from bitblas import Matmul
        from bitblas.cache import global_operator_cache

        target = _normalize_bitblas_target(BITBLAS_TARGET)

        if global_operator_cache.size() == 0:
            global_operator_cache.load_from_database(BITBLAS_DATABASE_PATH, target)

        bitblas_matmul = global_operator_cache.get(config)
        if bitblas_matmul is None:
            bitblas_matmul = Matmul(config, target=target, enable_tuning=enable_tuning)
            if enable_tuning:
                bitblas_matmul.hardware_aware_finetune(topk=20)
                global_operator_cache.add(config, bitblas_matmul)
                global_operator_cache.save_into_database(BITBLAS_DATABASE_PATH, target)
                log.info("BitBLAS operator tuned and added to cache for %s", config)
        else:
            log.debug("BitBLAS operator cache hit for %s", config)
        return bitblas_matmul

    def reset_parameters(self) -> None:
        if hasattr(self, "qweight") and isinstance(self.qweight, torch.Tensor) and not self.qweight.is_meta:
            self.qweight.zero_()
        if hasattr(self, "scales") and isinstance(self.scales, torch.Tensor) and not self.scales.is_meta:
            self.scales.zero_()
        if hasattr(self, "qzeros") and isinstance(self.qzeros, torch.Tensor) and not self.qzeros.is_meta:
            self.qzeros.zero_()
        if self.bias is not None and not self.bias.is_meta:
            self.bias.zero_()

    def post_init(self) -> None:
        super().post_init()

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if getattr(self, "_native_shuffled", False):
            from ...utils.checkpoint_state import is_checkpoint_serialization

            if is_checkpoint_serialization():
                raise RuntimeError(
                    f"{self.__class__.__name__} rewrites packed tensors into a "
                    "kernel-private BitBLAS runtime layout; the original checkpoint "
                    "tensors cannot be reconstructed. Use `model.save()` for a loadable checkpoint, or reload the "
                    "original checkpoint."
                )
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def _transform_bitblas_weight(self, intweight_out_in: torch.Tensor, device: torch.device) -> torch.Tensor:
        if self.bitblas_matmul.weight_transform is not None:
            qweight = self.bitblas_matmul.weight_transform(to_cpu(intweight_out_in)).to(device)
        else:
            qweight = _pack_bitblas_codes(intweight_out_in, self.bits)
            if qweight.device != device:
                qweight = qweight.to(device=device)
            qweight = qweight.to(dtype=self.quant_config.torch_storage_dtype)
        return qweight.contiguous()

    def _compress_bitblas_zeros(
        self,
        intzeros_group_out: Optional[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if not self.quant_config.with_zeros or intzeros_group_out is None:
            return torch.empty(0, dtype=self.quant_config.torch_storage_dtype, device=device)

        compressed = _pack_bitblas_codes(intzeros_group_out, self.bits)
        return compressed.to(
            device=device,
            dtype=self.quant_config.torch_storage_dtype,
        ).contiguous()

    def _load_bitblas_quant_state(
        self,
        intweight_out_in: Optional[torch.Tensor] = None,
        scales_out_group: Optional[torch.Tensor] = None,
        intzeros_group_out: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        *,
        qweight_out_in: Optional[torch.Tensor] = None,
    ) -> None:
        if (intweight_out_in is None) == (qweight_out_in is None):
            raise ValueError("BitBLAS quant state requires exactly one of intweight_out_in or qweight_out_in")
        if scales_out_group is None:
            raise ValueError("BitBLAS quant state requires scales_out_group")

        device = self._buffer_device()

        if qweight_out_in is not None:
            self._buffers["qweight"] = qweight_out_in.to(
                device=device,
                dtype=self.quant_config.torch_storage_dtype,
            ).contiguous()
        else:
            self._buffers["qweight"] = self._transform_bitblas_weight(intweight_out_in, device)
        # Materialize the transposed scales directly in their final contiguous
        # layout instead of allocating a transposed copy and then a second
        # contiguous copy when the source dtype differs.
        self._buffers["scales"] = scales_out_group.to(
            device=device,
            dtype=self.compute_dtype,
            memory_format=torch.contiguous_format,
        )
        self._buffers["qzeros"] = self._compress_bitblas_zeros(intzeros_group_out, device)

        if self.bias is not None and bias is not None:
            self._buffers["bias"] = bias.detach().to(device=device, dtype=self.compute_dtype)

        self.zeros = self.qzeros

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        # Adapters see the module dtype; without an adapter the matmul can
        # consume a direct contiguous cast in one allocation.
        if self.adapter is not None and input_dtype != self.TORCH_DTYPE:
            x = x.to(self.TORCH_DTYPE)

        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.dtype != self.compute_dtype:
            # The operator runs in fp16 when bf16 compute is unavailable (see module header);
            x_2d = x_2d.to(self.compute_dtype, memory_format=torch.contiguous_format)
        else:
            # `_invoke_bitblas_matmul` hands BitBLAS a raw `data_ptr()`, so the
            # operand must be densely packed. `reshape` returns a view for a
            # non-contiguous input such as `hidden_states[:, -1:, :]` (every
            # batched decode step), and BitBLAS would then read the wrong rows.
            x_2d = x_2d.contiguous()

        args = [x_2d, self.qweight, self.scales]
        if self.quant_config.with_zeros:
            args.append(self.qzeros)
        out_2d = self._invoke_bitblas_matmul(args)
        del args
        del x_2d

        if self.bias is not None:
            out_2d.add_(self.bias)

        out = out_2d.view(*orig_shape, self.out_features)
        del out_2d

        return finish_adapter(x, out, self.adapter, output_dtype=input_dtype if input_dtype in self.CONSTRAINTS.dtypes else None)

    def _invoke_bitblas_matmul(self, args: List[torch.Tensor]) -> torch.Tensor:
        # BitBLAS launches its prebuilt CUDA library through ctypes, so the kernel executes in the
        # CUDA context that is current for this thread. GPT-QModel's default layer-wise device map
        # spreads the model over every visible GPU; without entering the module's device context,
        # layers on `cuda:1+` would launch in GPU 0's context while holding pointers to another
        # GPU's buffers and raise `CUDA error: an illegal memory access was encountered`.
        device = self.scales.device
        if device.type == "cuda" and torch.cuda.current_device() != device.index:
            with torch.cuda.device(device):
                return self.bitblas_matmul(*args)
        return self.bitblas_matmul(*args)


# BitBLAS repacks incoming GPTQ/AWQ tensors into its own operator layout, so the
# destination module only needs grouped quantization state, not GPTQ qzero-format state.
class BitblasLinear(BitblasBaseQuantLinear):
    # BitBLAS' public matmul API does not expose GPTQ activation-order metadata (`g_idx` /
    # permutation tensors). Keep desc_act disabled until upstream adds a supported act-order path.



    # bitblas is not installed on this host. The forward hands raw pointers to
    # a ctypes CUDA library and enters a device context, so dynamo breaks:
    # conservative EAGER, no capture measured.

    QUANT_TYPE = "gptq_bitblas"
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.GPTQ_BITBLAS,),
        formats={FORMAT.BITBLAS: 30, FORMAT.GPTQ: 30, FORMAT.GPTQ_V2: 30},
        bits=BITBLAS_SUPPORTED_BITS,
        group_sizes=BITBLAS_SUPPORTED_GROUP_SIZES,
        desc_act=(False,),
        sym=BITBLAS_SUPPORTED_SYM,
        in_features_divisible_by=(16,),
        out_features_divisible_by=(16,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX, PLATFORM.WIN32),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
        compile_level=COMPILE_LEVEL.EAGER,
        methods=(METHOD.GPTQ,),
    )

    def repack_from_gptq(self, gptq_module: BaseQuantLinear) -> None:
        bits = self.bits
        remap_symmetric = self.quant_config.is_sym and _should_remap_symmetric_gptq_codes(gptq_module)
        qweight = None
        intweight = None
        if getattr(self.bitblas_matmul, "weight_transform", None) is None:
            # GPTQ words already store codes in little-endian lane order. Viewing
            # the transposed words as bytes yields the exact BitBLAS layout
            # without materializing the full unpacked INT8 weight.
            qweight = _gptq_qweight_to_bitblas(gptq_module.qweight.detach(), bits, remap_symmetric)
        else:
            intweight = _gptq_transform_codes(gptq_module.qweight.detach().T, bits, remap_symmetric)

        intzeros = None
        if self.quant_config.with_zeros and hasattr(gptq_module, "qzeros") and gptq_module.qzeros is not None:
            intzeros = unpack_gptq_qzeros(gptq_module.qzeros.detach(), bits)
            zero_mask = (1 << bits) - 1
            # A v2-requiring source in the v1 checkpoint domain stores zp-1
            # fields; shift them back to logical zero points first. Non-v2
            # sources already carry logical values regardless of the flag.
            if (
                (KERNEL_TRAIT.REQUIRES_FORMAT_V2 in getattr(type(gptq_module), "TRAITS", ()))
                and getattr(gptq_module, "qzero_format", lambda: 2)() == 1
            ):
                intzeros.add_(1).bitwise_and_(zero_mask)
            # Remove the unpacker's +1 and keep each code in its unsigned
            # field. The v1 correction above wraps a maximum zero point to
            # zero; subtracting one then leaves -1, whose sign bits would
            # overwrite neighboring fields in BitBLAS's OR-based compressor.
            intzeros.sub_(1).bitwise_and_(zero_mask)

        bias = (
            gptq_module.bias.detach()
            if self.bias is not None and getattr(gptq_module, "bias", None) is not None
            else None
        )
        self._load_bitblas_quant_state(
            intweight_out_in=intweight,
            qweight_out_in=qweight,
            scales_out_group=gptq_module.scales.detach().T,
            intzeros_group_out=intzeros,
            bias=bias,
        )
        # The checkpoint tensors were replaced by BitBLAS-compressed runtime
        # words; they cannot be inverted back to the source GPTQ payload.
        self._native_shuffled = True


BitBLASLinear = BitblasLinear

__all__ = ["BitblasLinear", "BitBLASLinear"]
