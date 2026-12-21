# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Device architecture classification shared by ROCm kernels and quantizers.

The repository used to gate the fused GPTQ ROCm kernels on a hard-coded
``gfx950`` string check.  RDNA4 (``gfx1200``/``gfx1201``/``gfx1250``) is wave32
rather than wave64, and its tuned launch constants differ from CDNA, so the
architecture decision is centralised here instead of being spelled out at each
call site.

Everything in this module is pure metadata lookup.  ``rocm_arch`` caches the
``gcnArchName`` string per device index because
``torch.cuda.get_device_properties`` is comparatively expensive and is called
from the forward hot path.

Never use ``torch.cuda.get_device_capability`` to classify AMD hardware: on
ROCm it returns an unrelated (and meaningless) numeric pair.
"""

from __future__ import annotations

import torch


__all__ = [
    "arch_cache_generation",
    "arch_class",
    "clear_arch_cache",
    "cuda_arch",
    "cuda_capability",
    "gate_limits",
    "gemm_fused_dtypes",
    "gemm_fused_max_out_features",
    "is_ada",
    "is_cuda_fused",
    "is_gfx950",
    "is_rdna4",
    "is_rocm_fused_arch",
    "normalize_arch",
    "rocm_arch",
    "tuning_family",
    "wave_size",
]


# Fused small-M GPTQ kernel gates, measured per architecture.  ``cdna4`` keeps
# the values that were measured on gfx950; ``rdna4`` has its own measured bound
# below (see ``gate_limits``).  ``cdna4`` values are a compatibility contract
# pinned by tests -- do not retune them.
_CDNA4_GATE = (16, 5120)
# RDNA4 crossover measured on an AMD Radeon AI PRO R9700 (gfx1201, HIP
# 7.16.26385) with the (32, 32) tile: the fused small-M GEMM beat
# dequantize+matmul for every M in 2..16 across K in {896, 2048, 4096, 5120,
# 6144, 7168, 8192, 11008, 12288, 13824, 14336, 17408} (1.33x-3.06x).  CDNA's
# 5120 bound comes from a K-loop regression that does not reproduce on wave32,
# so RDNA4 keeps the full measured range.  The M band extends to 32 because the
# (32, 32) tile still executes one block row at M=17..32: measured FP16 module
# replay at M=17/32 beat the split path by 1.5x-2.9x across the tested
# projections (2.6x at K=4096 N=11008), while M=512 reversed to ~0.3x on wide
# shapes.
_RDNA4_GATE = (32, 17408)
# Ada (RTX 4090, SM 8.9) shape gate for the fused small-M GEMM.  The packed-load
# rewrite (BLOCK_K=128, BLOCK_N=32/64) removed the serial K-loop and grid-width
# losses that the old (16, 16, 256) tile hit above K/N=2048, so the gate now
# covers every measured projection at M in 2..64: 2.4x-5.8x over the previous
# "best today" path (fused inside the old rectangle, dequantize+matmul outside)
# across 2048^2 .. 14336x4096.  There is no K or N cap.
#
# Blackwell (SM 10.x) shares the tile and gate.  It is enabled from the issue's
# indicative sm_120 report (1.3x-5.9x) because this host has no Blackwell GPU to
# re-measure; the entry is intentionally the same packed-load kernel, not a
# separate implementation.
_ADA_GATE = (64, 0)
_BLACKWELL_GATE = (64, 0)
_ADA_MAX_OUT_FEATURES = 0
_DISABLED_GATE = (0, 0)

# Activation dtypes the fused small-M GEMM is *measurably* faster in.  CDNA has
# only been tuned/measured in FP16, and RDNA4 was measured in both:
#
#   gfx1201 (R9700, 4-bit gs=128, module forward, speedup = split / fused,
#   M in 2..16, shipped (32, 32) launch tile):
#     FP16    K=2048/4096/5120/8192: 1.11x-2.53x (median 1.64x)
#     BF16    same K:                0.43x-1.42x (median 0.85x, no uniform win)
#
# BF16 is therefore left on the dequantize+matmul path on RDNA4: the fused
# kernel is not a uniform win there, and it must never be slower than the
# fallback.  A per-tile sweep hints BF16 could be recovered by retuning the tile
# on RDNA4, but that sweep crashed the GPU and was not re-run.  FP16 and the
# CUDA/MPS Triton path (which does not use this gate) are unaffected.
# GEMV (M == 1) is a different kernel and *is* faster in both dtypes on RDNA4
# (FP16 1.64x-3.67x, BF16 1.40x-2.84x measured), so it is not gated here.
_CDNA4_GEMM_DTYPES = frozenset({"float16", "bfloat16"})
_RDNA4_GEMM_DTYPES = frozenset({"float16"})
# Ada was measured in *both* activation dtypes inside the gate above (same
# shapes as FP16): FP16 1.10x-1.82x, BF16 1.11x-1.82x against
# dequantize+matmul, so BF16 is a measured win there rather than an inherited
# claim.  Outside the gate the fused kernel is disabled for both dtypes.
_ADA_GEMM_DTYPES = frozenset({"float16", "bfloat16"})
_BLACKWELL_GEMM_DTYPES = frozenset({"float16", "bfloat16"})

_FUSED_ARCH_PREFIXES = ("gfx950", "gfx120", "gfx125")

_ARCH_CACHE: dict[tuple[int, bool], str | None] = {}
# CUDA compute capability is cached per device index for the same reason as
# ``_ARCH_CACHE``: dispatch asks for it from the forward hot path.
_CAPABILITY_CACHE: dict[int, tuple[int, int] | None] = {}
# Bumped by ``clear_arch_cache`` so downstream dispatch caches can notice a
# device/hot-plug/test metadata change without re-probing the architecture.
_ARCH_GENERATION = 0

# NVIDIA tuning families.  ``ada`` is the RTX 4090 / SM 8.9 class: it has
# fourth-generation tensor cores and FP8 ``mma`` but predates Hopper's TMA and
# warp-specialization, so it must never inherit an SM90+ launch table.
_ADA_CAPABILITY = (8, 9)


def clear_arch_cache() -> None:
    """Drop the cached architecture strings (used by tests and device hot-plug)."""
    global _ARCH_GENERATION
    _ARCH_GENERATION += 1
    _ARCH_CACHE.clear()
    _CAPABILITY_CACHE.clear()


def arch_cache_generation() -> int:
    """Monotonic generation for the cached architecture classification."""

    return _ARCH_GENERATION


def normalize_arch(name) -> str:
    """Return a lower-case architecture id with feature suffixes removed.

    ``gcnArchName`` commonly carries target features, for example
    ``gfx1201:sramecc+:xnack-``.  Only the leading architecture token is
    meaningful for dispatch.
    """

    if name is None:
        return ""
    text = str(name).strip().lower()
    if not text:
        return ""
    return text.split(":", 1)[0].strip()


def _device_index(device: torch.device | str | int | None) -> int | None:
    """Resolve the accelerator index for ``device`` (``None`` for non-CUDA types).

    ``torch.cuda`` reuses the ``cuda`` namespace for HIP, so an int, a bare
    ``cuda``/``cuda:N`` device, and ``None`` (the current device) all name a GPU.
    A ``cpu``, ``xpu``, or ``meta`` device must *not* fall through to
    ``torch.cuda.current_device()``: that would initialize the HIP context and
    report the current GPU's architecture for an unrelated device.
    """

    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        return None
    if device.index is not None:
        return device.index
    return torch.cuda.current_device()


def _read_raw_arch(index: int) -> str:
    props = torch.cuda.get_device_properties(index)
    return getattr(props, "gcnArchName", "") or ""


def rocm_arch(device: torch.device | str | int | None = None) -> str | None:
    """Return the normalized ROCm architecture for ``device`` (``gfx1201``).

    Returns ``None`` on non-ROCm hosts, when the device properties do not carry
    a ``gcnArchName``, or when the runtime cannot be queried.  Results are
    cached per ``(index, is_rocm)``.
    """

    is_rocm = torch.version.hip is not None
    if not is_rocm:
        return None

    try:
        index = _device_index(device)
    except Exception:
        return None
    if index is None:
        # Not a GPU device (``cpu``/``xpu``/``meta``): no ROCm architecture.
        return None

    key = (index, is_rocm)
    if key in _ARCH_CACHE:
        return _ARCH_CACHE[key]

    try:
        arch = normalize_arch(_read_raw_arch(index)) or None
    except Exception:
        # A device that cannot report properties is not a usable ROCm device;
        # cache the negative result so the forward path does not retry.
        arch = None
    _ARCH_CACHE[key] = arch
    return arch


def _resolve_arch(device_or_arch) -> str | None:
    """Accept either a device-like object or an architecture string."""

    if isinstance(device_or_arch, str) and device_or_arch.lower().startswith("gfx"):
        return normalize_arch(device_or_arch) or None
    return rocm_arch(device_or_arch)


def arch_class(device_or_arch=None) -> str:
    """Classify an architecture as ``cdna4``, ``rdna4``, ``rdna3``, or ``other``."""

    arch = _resolve_arch(device_or_arch)
    if not arch:
        return "other"
    if arch.startswith("gfx95"):
        return "cdna4"
    if arch.startswith("gfx120") or arch.startswith("gfx125"):
        return "rdna4"
    if arch.startswith("gfx11"):
        return "rdna3"
    return "other"


def is_gfx950(device_or_arch=None) -> bool:
    """True when the target is the tuned gfx950 (MI350X/MI355X) architecture."""

    arch = _resolve_arch(device_or_arch)
    return bool(arch) and arch.startswith("gfx950")


def is_rdna4(device_or_arch=None) -> bool:
    """True for the RDNA4 family: gfx1200, gfx1201, and gfx1250."""

    return arch_class(device_or_arch) == "rdna4"


def is_rocm_fused_arch(device_or_arch=None) -> bool:
    """True for architectures allowed to use the fused GPTQ ROCm kernels.

    Only tuned/registered families are enabled: gfx950 and the gfx120*/gfx125*
    RDNA4 family.  Unregistered architectures return ``False`` so callers keep
    their existing dequantize + matmul fallback.
    """

    arch = _resolve_arch(device_or_arch)
    if not arch:
        return False
    return arch.startswith(_FUSED_ARCH_PREFIXES)


def wave_size(device_or_arch=None) -> int:
    """Return the wavefront/warp width: 32 on RDNA, 64 on CDNA."""

    cls = arch_class(device_or_arch)
    if cls in ("rdna4", "rdna3"):
        return 32
    if cls == "cdna4":
        return 64

    # Registered families miss gfx9x targets that are not cdna4 (gfx90a, gfx942).
    # They are wave64, and an architecture *string* has no device to query, so
    # classify them from the string instead of falling back to device 0.
    arch = _resolve_arch(device_or_arch)
    if arch:
        if arch.startswith("gfx9"):
            return 64
        if arch.startswith("gfx1"):
            return 32

    if torch.version.hip is None:
        # NVIDIA warps are 32 lanes wide; MPS/CPU have no wavefront concept.
        return 32

    # Unregistered ROCm target: prefer the runtime's own value when available.
    try:
        index = _device_index(device_or_arch)
        if index is None:
            return 32
        return int(torch.cuda.get_device_properties(index).warp_size)
    except Exception:
        return 32


def gemm_fused_dtypes(device_or_arch=None) -> frozenset[str]:
    """Return the activation dtype names the fused small-M GEMM is enabled for.

    Values are the ``torch.dtype`` string names (``"float16"``/``"bfloat16"``)
    so this module needs no torch dtype table.  An empty set means the fused
    GEMM is disabled for that architecture (see :func:`gate_limits`).
    """

    family = tuning_family(device_or_arch)
    if family == "cdna4":
        return _CDNA4_GEMM_DTYPES
    if family == "rdna4":
        return _RDNA4_GEMM_DTYPES
    if family == "ada":
        return _ADA_GEMM_DTYPES
    if family == "blackwell":
        return _BLACKWELL_GEMM_DTYPES
    return frozenset()


def gate_limits(device_or_arch=None) -> tuple[int, int]:
    """Return ``(small_m_max, max_in_features)`` for the fused GPTQ kernels.

    ``cdna4`` keeps the measured gfx950 values (16, 5120).  ``rdna4`` uses the
    crossover measured on gfx1201 (32, 17408) -- see ``_RDNA4_GATE``.
    Unregistered architectures return ``(0, 0)``, which disables the shape gate.
    """

    family = tuning_family(device_or_arch)
    if family == "cdna4":
        return _CDNA4_GATE
    if family == "rdna4":
        return _RDNA4_GATE
    if family == "ada":
        return _ADA_GATE
    if family == "blackwell":
        return _BLACKWELL_GATE
    return _DISABLED_GATE


def gemm_fused_max_out_features(device_or_arch=None) -> int:
    """Return the fused small-M GEMM output-width cap (``0`` disables the cap).

    ``cdna4``/``rdna4`` measured uniform wins out to the widest projection they
    tested, so their cap stays disabled.  Ada's fused tile wins only while the
    grid stays narrow; see ``_ADA_GATE``.
    """

    if tuning_family(device_or_arch) == "ada":
        return _ADA_MAX_OUT_FEATURES
    return 0


def cuda_capability(device: torch.device | str | int | None = None) -> tuple[int, int] | None:
    """Return the NVIDIA compute capability for ``device``, or ``None`` off CUDA.

    On ROCm this returns ``None``: HIP reuses the ``cuda`` device namespace but
    reports a numeric pair that has nothing to do with the GPU generation, so
    AMD dispatch must go through :func:`rocm_arch` instead.
    """

    if torch.version.hip is not None:
        return None
    try:
        index = _device_index(device)
    except Exception:
        return None
    if index is None:
        return None
    if index in _CAPABILITY_CACHE:
        return _CAPABILITY_CACHE[index]
    try:
        capability = tuple(int(part) for part in torch.cuda.get_device_capability(index))
    except Exception:
        capability = None
    _CAPABILITY_CACHE[index] = capability
    return capability


def cuda_arch(device: torch.device | str | int | None = None) -> str | None:
    """Return ``sm_89``/``sm_90``-style name for ``device``, or ``None`` off CUDA."""

    capability = cuda_capability(device)
    if capability is None:
        return None
    return "sm_" + str(capability[0]) + str(capability[1])


def is_ada(device_or_arch=None) -> bool:
    """True for the Ada / RTX 4090 class (SM 8.9), the CUDA tuning baseline.

    Accepts a device, an ``sm_89`` string, or a raw ``(8, 9)`` capability.
    """

    if isinstance(device_or_arch, tuple):
        return tuple(device_or_arch[:2]) == _ADA_CAPABILITY
    if isinstance(device_or_arch, str):
        return normalize_arch(device_or_arch) in ("sm_89", "sm89")
    return cuda_capability(device_or_arch) == _ADA_CAPABILITY


def is_cuda_fused(device_or_arch=None) -> bool:
    """True for CUDA families that ship a measured fused GPTQ kernel entry.

    ``ada`` (SM 8.9) and ``blackwell`` (SM 10.x+) both use the packed-load
    small-M GEMM.  Hopper and older CUDA families keep the portable
    dequantize+matmul path.
    """

    return tuning_family(device_or_arch) in ("ada", "blackwell")


def tuning_family(device_or_arch=None) -> str:
    """Return the dispatch/tuning family used by every launch-constant table.

    The vocabulary is shared by the ROCm tables (``cdna4``/``rdna4``/``rdna3``)
    and the NVIDIA tables (``ada`` = RTX 4090 / SM 8.9, ``hopper`` = SM 9.x,
    ``blackwell`` = SM 10.x+).  A pipeline that ships a tuned table must have an
    entry for **both** ``ada`` and ``rdna4``; unregistered targets return
    ``other`` and keep their portable fallback.

    ``device_or_arch`` may be a device, a ``gfx*``/``sm_*`` string, or a
    ``(major, minor)`` capability tuple.
    """

    # An explicit NVIDIA shape -- an ``sm_XX`` string or a ``(major, minor)``
    # capability tuple -- is portable metadata and must classify the same way
    # on a CUDA host and on a ROCm host.  Only a ``gfx*`` string or a real
    # device is resolved through :func:`arch_class`, because that is where the
    # host's own runtime decides what the target is.
    if isinstance(device_or_arch, tuple):
        return _cuda_family(tuple(device_or_arch[:2]))
    if isinstance(device_or_arch, str):
        lowered = device_or_arch.strip().lower()
        if lowered.startswith("gfx"):
            return arch_class(device_or_arch)
        if lowered.startswith("sm_"):
            return _tuning_family_from_sm(device_or_arch)
    if torch.version.hip is not None:
        return arch_class(device_or_arch)

    capability = cuda_capability(device_or_arch)
    if capability is None:
        return "other"
    return _cuda_family(capability)


def _tuning_family_from_sm(name: str) -> str:
    """Map an ``sm_89``/``sm_90a``/``sm_103a`` style string to a CUDA family."""

    arch = normalize_arch(name)
    # ``sm_103a`` and friends carry an architecture-suffix letter.
    digits = arch.split("sm_", 1)[-1].rstrip("abcdefghijklmnopqrstuvwxyz")
    if len(digits) < 2 or not digits.isdigit():
        return "other"
    return _cuda_family((int(digits[:-1]), int(digits[-1])))


def _cuda_family(capability: tuple[int, int]) -> str:
    major, minor = int(capability[0]), int(capability[1])
    if (major, minor) == _ADA_CAPABILITY:
        return "ada"
    if major == 9:
        return "hopper"
    if major >= 10:
        return "blackwell"
    return "other"
