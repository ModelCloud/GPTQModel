# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# AWQ reference: MIT Han Lab, MIT License, https://github.com/mit-han-lab/llm-awq
import copy
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, wraps
from typing import Any, Dict, List, Optional, Tuple

import torch as t  # conflict with torch.py
import torch.nn as nn
from torch.nn.modules.conv import _ConvNd

from gptqmodel_torch.layout import is_transformers_conv1d

from ...adapter.adapter import LORA_MERGED_WEIGHT_PATHS, Adapter
from ...models._const import DEVICE, PLATFORM, normalize_device
from ...quantization import FORMAT, METHOD
from ...quantization.config import GPTQ_EXPORT_FORMATS
from ...quantization.quantizer import finite_grid_steps
from ...utils.backend import BACKEND
from ...utils.backend_config import resolve_backend_config
from ...utils.checkpoint_state import is_checkpoint_serialization
from ...utils.host import to_cpu
from ...utils.kernel import snapshot_kernel_config
from ...utils.logger import setup_logger
from ...utils.planar_packing import (
    PLANAR_BITS,
    PLANAR_FORMAT_BITS,
    planar_pack_cols,
    planar_pack_rows,
    planar_unpack_cols,
    planar_unpack_rows,
)
from ...utils.safe import threadpool_limits
from ...utils.torch import (
    _torch_left_shift,
    _torch_right_shift,
    dynamo_is_compiling,
)
from ..compiled_state import compiled_module_getstate
from ..forward_dtype_lock import (  # noqa: F401 - re-exported
    FORWARD_DTYPE_CONTRACT,
    ForwardDtypeLockMixin,
    _check_forward_dtype,
    require_no_forward,
)
from ._compile_support import COMPILE_LEVEL
from ._decode_dtype import decode_dtype_for_scales
from ._fused_train_state import QZEROS_FORMAT_BUFFER, _materialize_snapshot_entry
from ._g_idx import canonical_g_idx
from ._numerics import preserve_checkpoint_buffers
from ._runtime_cache import tensor_cache_key


log = setup_logger()


def new_validation_error(error_type, message):
    """Rebuild a validation error from cached ``(type, message)`` metadata.

    Validation caches must not hold exception objects: a raised exception's
    ``__traceback__``, ``__cause__`` and ``__context__`` keep the frames that
    were live at the failure, and through ``f_back`` every caller frame,
    including a model being loaded. Each caller gets a fresh exception instead.
    """

    if error_type is None:
        return None
    try:
        return error_type(message)
    except Exception:
        return ValueError(message)


def _cache_validation_status(validate_once):
    """``lru_cache`` a ``validate_once`` result as immutable status metadata.

    The cache stores ``(ok, error_type, message)`` and each call returns a new
    exception, so a failed probe never pins the frames it failed in and a
    caller that raises the returned error cannot attach a traceback to the
    cached entry. ``cache_clear`` and ``cache_info`` stay on the wrapper.
    """

    @lru_cache(maxsize=1024)
    def status(cls):
        ok, error = validate_once(cls)
        if not ok and error is not None:
            message = str(error)
            error_type = type(error) if isinstance(error, BaseException) else ValueError
            return False, error_type, message
        return True, None, None

    @wraps(validate_once)
    def cached(cls):
        ok, error_type, message = status(cls)
        return ok, new_validation_error(error_type, message)

    cached.cache_clear = status.cache_clear
    cached.cache_info = status.cache_info
    return cached


#: Element budget for one ``pack_gpu`` input block. The packer keeps several
#: ``[out_features, block_in]`` tensors live (fp32 rounding, int32 transpose,
#: int64 shifts), about 32 bytes per element, so a whole-matrix block peaks at
#: ~15x the fp16 weight. Capping the block keeps the transient bounded without
#: changing the packed output: blocks only partition the input axis into
#: disjoint output rows.
PACK_GPU_MAX_BLOCK_ELEMS = 4 << 20


#: Element budget for one ``pack_block`` input block. The CPU packer keeps the
#: fp32 block, its int32 codes, and the int64 pack view live at once, so a
#: whole-matrix block on a 4096x4096 layer peaks at several times the weight.
#: The block only partitions the input axis, so capping it bounds the transient
#: without changing the packed words.
PACK_BLOCK_MAX_BLOCK_ELEMS = 1 << 20


def _pack_block_block_in(out_features: int, block_in: int, word_bits: int) -> int:
    """Cap ``pack_block``'s input block by :data:`PACK_BLOCK_MAX_BLOCK_ELEMS`.

    Rounded down to a whole packing word so every block ends on a word
    boundary, and never below one word.
    """

    max_block_in = (
        PACK_BLOCK_MAX_BLOCK_ELEMS // max(out_features, 1) // word_bits * word_bits
    )
    block_in = min(block_in, max_block_in)
    return max(word_bits, (block_in // word_bits) * word_bits)


#: Element budget for one ``pack_original`` input block. The quant math keeps an
#: FP32 block, the two gathered affine operands and the int32 codes live at
#: once, so a whole-matrix block peaks at roughly six times the BF16 weight
#: (#5728). The block only partitions the input axis, so capping it bounds the
#: transient without changing a single packed word.
PACK_ORIGINAL_MAX_BLOCK_ELEMS = 1 << 20


def _pack_original_block_rows(out_features: int, unit: int) -> int:
    """Cap ``pack_original``'s input block by :data:`PACK_ORIGINAL_MAX_BLOCK_ELEMS`.

    Rounded down to a whole packing unit so every block ends on a storage word
    (2/4/8-bit) or a 32-input group (3-bit and planar), and never below one
    unit.
    """

    max_rows = PACK_ORIGINAL_MAX_BLOCK_ELEMS // max(out_features, 1)
    return max(unit, (max_rows // unit) * unit)


def _pack_gpu_block_in(out_features: int, block_in: int, word_bits: int) -> int:
    """Cap ``pack_gpu``'s input block by :data:`PACK_GPU_MAX_BLOCK_ELEMS`.

    The per-block transient is roughly ``out_features * block_in`` elements
    times the number of live dtype views, so bounding the element count bounds
    peak memory independently of the matrix width. Rounded down to a whole
    packing word so every block ends on a word boundary.
    """

    max_block_in = (
        PACK_GPU_MAX_BLOCK_ELEMS // max(out_features, 1) // word_bits * word_bits
    )
    block_in = min(block_in, max_block_in)
    return max(word_bits, (block_in // word_bits) * word_bits)


def _device_family(device: DEVICE | t.device | str):
    """Map a device selector onto its declared support family.

    DEVICE declarations describe families, so both a ``torch.device("cuda:1")``
    and explicit ``DEVICE.CUDA`` / ``"cuda"`` selectors are checked through
    ``normalize_device`` (HIP's ``cuda`` namespace maps to ``DEVICE.ROCM``).
    Unknown device types fall back to their raw string so the caller reports a
    mismatch instead of raising.
    """
    if isinstance(device, (str, t.device)):
        try:
            return normalize_device(device)
        except ValueError:
            return device.type if isinstance(device, t.device) else device
    return device


def _is_rocm_target(device) -> bool:
    """True when ``device`` names a ROCm (HIP) target on a ROCm host.

    ``DEVICE.ROCM`` is always a ROCm request.  A ``cuda``/``cuda:N`` device is
    ROCm when the active torch build is a HIP build, because HIP reuses the CUDA
    device namespace.  This is used only to make a rejection message actionable;
    it never widens a kernel's device support.
    """

    if t.version.hip is None:
        return False
    if device == DEVICE.ROCM:
        return True
    return isinstance(device, t.device) and device.type == "cuda"


def input_rows(x: t.Tensor) -> int:
    """Return the number of logical Linear rows in an arbitrary-rank input.

    Linear treats every dimension before the final feature dimension as a
    batch dimension, so a 4D input has ``B * S * T`` matrix rows.
    """

    shape = x.shape
    rank = len(shape)
    if rank == 0:
        raise ValueError("Linear input must have at least one dimension")
    if rank == 1:
        return 1
    if rank == 2:
        return shape[0]
    if rank == 3:
        return shape[0] * shape[1]
    return math.prod(shape[:-1])


def _named_tensor(module: nn.Module, name: str):
    """Resolve a checkpoint tensor name (possibly dotted) without raising.

    ``CHECKPOINT_REQUIRED_BUFFERS`` may name a tensor owned by a submodule
    (VPTQ's ``centroids.weight``). A suffix whose live tensor is absent is
    skipped by the checkpoint validator, so this probe skips it too.
    """

    owner_name, _, leaf = name.rpartition(".")
    try:
        owner = module.get_submodule(owner_name) if owner_name else module
    except AttributeError:
        return None
    return getattr(owner, leaf, None)


def empty_linear_output(x: t.Tensor, out_features: int) -> t.Tensor:
    """Allocate an empty Linear output while preserving rank, dtype, device."""

    shape = x.shape[:-1] + (out_features,)
    if x.requires_grad and out_features != 0:
        # Keep an empty batch connected to the input with a shaped zero grad.
        return x.sum(dim=-1, keepdim=True).expand(shape) * 0
    out = t.empty(shape, dtype=x.dtype, device=x.device)
    if x.requires_grad:
        # Connect a zero-width result without reducing across the activation
        # or having the output share the input's storage.
        empty_input, _ = x.split((0, x.shape[-1]), dim=-1)
        out = out + empty_input
    return out


def detach_cpu_operand(tensor):
    """Return ``tensor`` as a private allocation instead of a checkpoint view.

    A CPU load keeps quantized tensors as zero-copy views of the shard's
    ``safetensors`` mapping. The CPU int4 repack replaces ``qweight`` and
    ``qzeros`` with private tensors, but keeps small per-column metadata
    (``g_idx``, and ``scales`` on the ATen path) as views of that mapping. A
    single surviving view pins the whole shard: every page the loader touched
    stays resident even though the packed weights were replaced, so the model
    counts its quantized weights twice (#4785).

    These operands are per-column metadata, so one copy at repack time is cheap
    next to the shard pages it releases. ``None`` and non-tensors pass through
    unchanged.

    Only a tensor that actually aliases the checkpoint is copied. A storage
    backed by a mapped file is non-resizable (that is how ``safetensors`` and
    ``torch.frombuffer`` on an ``mmap`` create it); an ordinary allocation is
    resizable and is returned unchanged so its object identity survives
    (``scales`` must stay the loader's tensor, #4395).
    """

    if tensor is None or not isinstance(tensor, t.Tensor):
        return tensor
    if tensor.device.type != "cpu":
        return tensor
    try:
        aliases_checkpoint = not tensor.untyped_storage().resizable()
    except Exception:
        return tensor
    if not aliases_checkpoint:
        return tensor
    return tensor.clone()


def _pack_shifts(bits: int, pack_factor: int) -> t.Tensor:
    """Broadcastable bit offsets for the 2/4/8-bit packing views."""
    return (t.arange(pack_factor, dtype=t.int32) * bits).view(1, pack_factor, 1)


def unpack_qzero_lanes(
        qzeros: t.Tensor,
        shifts: t.Tensor,
        *,
        pack_factor: int,
        maxq: int,
        dtype: t.dtype,
        out_features: int,
) -> t.Tensor:
    """Decode continuous 2/4/8-bit GPTQ zero words to ``[groups, out_features]``.

    Each 32-bit word packs ``pack_factor`` output lanes, so the decoded width is
    ``ceil(out_features / pack_factor) * pack_factor``. The lanes past the
    logical width are padding: reshaping the decoded lanes straight to the
    scale shape fails for e.g. ``out_features=5`` (8 lanes). Cropping here is
    what keeps the logical width for every caller.
    """
    lanes = _torch_right_shift(
        t.unsqueeze(qzeros, 2).expand(-1, -1, pack_factor),
        shifts,
    ).to(dtype)
    lanes = t.bitwise_and(lanes, maxq).reshape(qzeros.shape[0], -1)
    return lanes[:, :out_features]


@t.no_grad()
@t.inference_mode(False)
def _pack_codes_to_words(
        codes: t.Tensor,
        pack_factor: int,
        word_bits: int,
        shifts: t.Tensor,
) -> t.Tensor:
    """Pack ``pack_factor`` codes per ``word_bits``-wide word along dim 0.

    ``codes`` is ``[rows * pack_factor, N]`` and the result is ``[rows, N]``.
    Output row ``r`` holds codes ``r*pack_factor + j`` at shift ``bits * j``.
    The fields are disjoint, so the shifted sum equals OR-ing them one at a
    time. Arithmetic stays at 32 bits (matching the old ``uint32`` path) and is
    masked to ``word_bits`` only for narrower storage dtypes.
    """
    rows = codes.shape[0] // pack_factor
    # int32 arithmetic is exact here: a signed left shift and an int32 sum both
    # wrap at 32 bits, which is precisely the uint32 behaviour this replaces.
    # Keeping the intermediate at 32 bits avoids an int64 copy of the weights.
    viewed = codes.reshape(rows, pack_factor, -1).to(t.int32)
    packed = (viewed << shifts).sum(dim=1, dtype=t.int32)
    if word_bits < 32:
        packed = packed & ((1 << word_bits) - 1)
    return packed


@t.no_grad()
@t.inference_mode(False)
def _pack_rows_3(codes: t.Tensor) -> t.Tensor:
    """Pack every 32-input group of ``codes`` with the 10 | 1 | 10 | 1 | 10 scheme.

    ``codes`` is ``[rows, N]`` with ``rows`` a multiple of 32; the result is
    ``[rows // 32 * 3, N]``. One vectorized shift/reduce covers every 32-row
    group instead of one small dispatch chain per group, and the result is
    bit-identical to packing the groups one at a time.

    int32 arithmetic wraps exactly like the old uint32 path, so the shifts and
    sums below need no explicit 32-bit mask.
    """
    rows, cols = codes.shape
    if rows % 32 != 0:
        raise ValueError(f"3-bit packing expects 32-aligned rows, got shape {tuple(codes.shape)}")
    groups = rows // 32
    x = codes.to(t.int32).view(groups, 32, cols)
    offsets = t.arange(10, dtype=t.int32, device=codes.device).view(1, -1, 1) * 3
    # A: first 10 values at bit offsets {0,3,6,...,27} plus low 2 bits of the 11th at bit 30
    A = (x[:, 0:10] << offsets).sum(dim=1, dtype=t.int32)
    A = A | (x[:, 10] << 30)
    # B: carry bit 2 of the 11th into bit 0, then 10 values at offsets {1,4,7,...,28}, then bit 31 from the 22nd
    B = (x[:, 10] >> 2) & 1
    B = B | (x[:, 11:21] << (offsets + 1)).sum(dim=1, dtype=t.int32)
    B = B | (x[:, 21] << 31)
    # C: carry bits 1..0 of the 22nd into bits 0..1, then 10 values at offsets {2,5,8,...,29}
    C = (x[:, 21] >> 1) & 0x3
    C = C | (x[:, 22:32] << (offsets + 2)).sum(dim=1, dtype=t.int32)
    return t.stack((A, B, C), dim=1).reshape(groups * 3, cols)


@t.no_grad()
@t.inference_mode(False)
def _pack_gpu_block_3_or_planar(codes: t.Tensor, *, bits: int, planar: bool) -> t.Tensor:
    """Pack one whole ``pack_gpu`` input block for the 3-bit or planar layouts.

    Both layouts pack whole 32-input groups, so one vectorized shift/reduce
    covers every group in the block. ``pack_gpu`` previously dispatched a
    per-32-row-group helper here, which issued roughly 25 tiny kernels per
    group on the accelerator (#5733). The result is bit-identical.
    """

    if bits == 3 and not planar:
        return _pack_rows_3(codes)
    if planar:
        return planar_pack_rows(codes, bits)
    raise NotImplementedError(f"Unsupported bits={bits}")


@t.no_grad()
@t.inference_mode(False)
def _pack_code_cols_2_4_8(values: t.Tensor, bits: int, pack_factor: int) -> t.Tensor:
    """Pack codes stored along the last dimension into 2/4/8-bit words.

    ``values`` is ``[rows, count]`` with one code per entry; the result is
    ``[rows, count // pack_factor]``. The packed fields are disjoint, so summing
    the shifted views equals OR-ing them one field at a time.
    """
    rows, count = values.shape
    viewed = values.reshape(rows, count // pack_factor, pack_factor).to(t.int32)
    shifts = t.arange(pack_factor, dtype=t.int32) * bits
    return (viewed << shifts).sum(dim=2, dtype=t.int32)


@t.no_grad()
@t.inference_mode(False)
def _pack_code_cols_3(values: t.Tensor) -> t.Tensor:
    """Pack 3-bit codes stored along the last dimension (10 | 1 | 10 | 1 | 10)."""
    rows, count = values.shape
    if count % 32 != 0:
        raise ValueError(
            f"3-bit packing expects a 32-aligned code count, got shape {tuple(values.shape)}"
        )
    transposed = values.T.contiguous()  # [count, rows]: codes become the 32-row axis
    return _pack_rows_3(transposed).T.contiguous()


def checkpoint_qzeros_layout(format_code) -> int | None:
    """Checkpoint qzero word layout for a GPTQ-family checkpoint format.

    ``gptq`` (and its ``gemm`` alias) store the v1 ``zero_point - 1``
    convention. ``gptq_v2``, planar ``gptq_p``, and native ``sinq`` store logical
    zero points on disk. Other formats have no GPTQ qzero layout, so callers
    keep their runtime or unknown-layout behavior.
    """

    if format_code in (FORMAT.GPTQ, "gptq", FORMAT.GEMM, "gemm"):
        return 1
    if format_code in (FORMAT.GPTQ_V2, FORMAT.GPTQ_P, FORMAT.SINQ):
        return 2
    return None


def legacy_qzeros_columns(out_features: int, bits: int) -> int:
    """Packed ``qzeros`` width written before PR #2983.

    The legacy writer sized ``qzeros`` as ``out_features // 32 * bits``: whole
    32-bit words only, rounding down to the last complete word. PR #2983
    changed the width to ``ceil(out_features * bits / 32)``, which adds the
    partial tail word(s) whenever ``out_features % 32 != 0``. The two widths
    are identical for every projection whose width is 32-aligned.
    """

    return out_features // 32 * bits


def qzeros_standard_shape(
    in_features: int,
    out_features: int,
    group_size: int,
    bits: int,
    pack_dtype_bits: int,
) -> tuple[int, int]:
    """Shape of the packed ``qzeros`` buffer in the current GPTQ layout.

    Kernels with a private runtime layout (the int4pack affine offsets of
    ``TorchAtenLinear``/``TorchFusedLinear``, for example) rebind ``qzeros`` to
    that layout, so the packed width only describes a module that still holds
    checkpoint words.
    """

    return (
        math.ceil(in_features / group_size),
        math.ceil(out_features * bits / pack_dtype_bits),
    )


def qzeros_symmetric_word(bits: int, pack_dtype_bits: int, *, stored: bool) -> int:
    """Packed word holding the symmetric zero point in every lane.

    ``stored=True`` is the v1 checkpoint convention (``zero_point - 1``);
    ``stored=False`` is the v2/logical convention. Only the continuous
    2/4/8-bit layouts have one word per ``pack_dtype_bits // bits`` lanes, so
    other widths have no single constant word to pad with.
    """

    if bits not in (2, 4, 8):
        raise ValueError(
            f"legacy GPTQ qzeros padding is only defined for 2/4/8-bit continuous packing, got bits={bits}"
        )
    if pack_dtype_bits % bits != 0:
        raise ValueError(
            f"legacy GPTQ qzeros padding needs a pack word divisible by bits, got "
            f"pack_dtype_bits={pack_dtype_bits}, bits={bits}"
        )
    pack_factor = pack_dtype_bits // bits
    zero = 1 << (bits - 1)
    if stored:
        zero -= 1
    maxq = (1 << bits) - 1
    return sum(((zero & maxq) << (bits * lane)) for lane in range(pack_factor))


def qzeros_word_for_dtype(word: int, dtype: t.dtype) -> int:
    """Return ``word`` as the signed value ``torch.full`` accepts for ``dtype``."""

    width = {
        t.int8: 8,
        t.int16: 16,
        t.int32: 32,
        t.int64: 64,
    }.get(dtype)
    if width is None:
        return word
    word &= (1 << width) - 1
    if word >= (1 << (width - 1)):
        word -= 1 << width
    return word


def qzeros_bytes_already_v2_under_a_v1_label(module) -> Optional[int]:
    """Return the observed word when a v1 label contradicts v2 ``qzeros`` bytes.

    ``checkpoint_format`` / the ``qzeros_format`` marker is a *trusted* label:
    nothing compares it with the tensors it describes. A checkpoint that
    declares the v1 convention (``zero_point - 1``) while its ``qzeros``
    already hold the v2/logical words is therefore converted a second time on
    load, so every zero point lands one step high. The shift is small enough
    to read as ordinary quantization error, which is why it goes unnoticed.

    The evidence is unambiguous only when all of these hold:

    * the module is symmetric, so the only correct uniform zero point is the
      midpoint ``1 << (bits - 1)``;
    * the width is a continuous 2/4/8-bit layout -- the only ones where a
      single packed word covers ``pack_dtype_bits // bits`` lanes;
    * ``qzeros`` is a packed integer buffer; a float buffer holds a kernel's
      private affine offsets, never checkpoint words;
    * the whole tensor is one uniform word, and that word is exactly the v2
      midpoint. A uniform *v1* word is the correct input to the conversion,
      and a uniform non-midpoint word is the corrupt-artifact case
      ``_normalize_sym_qzeros_to_midpoint`` already repairs.

    Returns the observed word masked to 32 bits, or ``None`` when the label
    cannot be shown to be wrong.
    """

    if not getattr(module, "sym", False):
        return None
    bits = getattr(module, "bits", None)
    if bits not in (2, 4, 8):
        return None
    # Planar (``gptq_p``) words are logical for every kernel and are spread
    # across bit planes, so there is no single midpoint word to compare with.
    if getattr(module, "format", None) == FORMAT.GPTQ_P:
        return None
    qzeros = getattr(module, "qzeros", None)
    if not isinstance(qzeros, t.Tensor) or qzeros.numel() == 0:
        return None
    if qzeros.device.type == "meta":
        return None
    if qzeros.dtype.is_floating_point or qzeros.dtype.is_complex or qzeros.dtype == t.bool:
        return None
    pack_dtype_bits = getattr(module, "pack_dtype_bits", None)
    if not isinstance(pack_dtype_bits, int) or pack_dtype_bits <= 0:
        return None
    try:
        logical = qzeros_symmetric_word(bits, pack_dtype_bits, stored=False)
    except ValueError:
        return None
    flat = qzeros.detach().reshape(-1)
    # A data-dependent table has more than one distinct word, so only a
    # uniform tensor carries a verdict about the *label*.
    if int(flat.min()) != int(flat.max()):
        return None
    # Compare the *stored* signed value. An int8/int16 buffer holds the packed
    # word sign-extended (``0x8888`` is stored as ``-30584``), so widening a
    # copy to int64 and masking it to 32 bits yields ``0xFFFF8888`` and can
    # never equal the expected ``0x8888``. Casting the expected word to the
    # buffer's dtype makes the comparison width-correct for every pack dtype
    # the portable kernels accept (int8/int16/int32, plus uint8).
    observed = int(flat[0].item())
    if observed != qzeros_word_for_dtype(logical, qzeros.dtype):
        return None
    return logical & 0xFFFFFFFF


class BaseQuantLinear(ForwardDtypeLockMixin, nn.Module):
    # CPU int4pack kernels rewrite checkpoint buffers into their runtime layout
    # on the first forward. Serialize that cold check-and-transform so a
    # concurrent first forward cannot observe half-converted tensors or repack
    # already-packed words (issue #4565). One process-wide lock is enough: the
    # transform runs once per module and avoids per-instance lock pickling.
    _cpu_transform_lock = threading.RLock()

    SUPPORTS_BACKENDS: List[BACKEND] = None
    # False for role-specific modules that are instantiated explicitly and
    # must never participate in general backend discovery.
    SUPPORTS_BACKEND_SELECTION: bool = True
    SUPPORTS_METHODS: List[METHOD] = None
    SUPPORTS_FORMATS: Dict[FORMAT, int] = None
    SUPPORTS_BITS: List[int] = None
    SUPPORTS_SHARDS: bool = None
    SUPPORTS_SHARDED_LOAD: bool = True
    SUPPORTS_TRAINING: bool = None

    # IPEX kernel will use Torch for training only and switches back to IPEX for eval/inference
    SUPPORTS_TRAINING_USE_TORCH_KERNEL: bool = False

    # Whether a compiled generation path (transformers' static-cache
    # auto-compile, a CUDA-graph decode loop) beats this kernel's eager
    # forward. The bar is *trace-clean*: ``torch.compile(fullgraph=True)`` must
    # trace the forward with zero graph breaks **and** a compiled decode must
    # measure faster on the hardware the declaration claims. Either half alone
    # is not enough: a graph-breaking kernel pays for dozens of graph fragments
    # and guard checks per decode step (#4669), and a clean trace of a forward
    # whose eager path is already fast is a wash. A single timing on one
    # architecture does not qualify a kernel (#4739). The default is False: no
    # measurement, no opt-in.
    SUPPORTS_COMPILE: bool = False

    # Why a kernel that declares ``SUPPORTS_COMPILE_LEVEL >= INDUCTOR`` still
    # keeps ``SUPPORTS_COMPILE = False``: the measured loss that makes the
    # static-cache auto-compile a pessimization for this kernel (#4984). A
    # compile-capable level and an opted-out policy are two declarations that
    # drift apart silently otherwise, so an opt-out from a level at or above
    # ``INDUCTOR`` must record its reason here.
    # `tests/kernels/test_kernel_compile_protocol.py` enforces the pairing and
    # `docs/kernel-compile-matrix.md` publishes it. The empty string means "no
    # reason recorded" and is the right value for a kernel that opts in
    # (`SUPPORTS_COMPILE = True`) or declares a level below `INDUCTOR`; it is
    # not `None` because `verify_supports_params()` treats a `None` default as
    # a declaration every concrete kernel has to repeat.
    SUPPORTS_COMPILE_EAGER_REASON: str = ""

    # Highest `torch.compile` level this kernel's `forward` reaches, measured
    # with the probes in `_compile_support.LEVEL_PROBES`. Every concrete kernel
    # must declare it explicitly (no silent inheritance), because the answer
    # differs per kernel and a wrong `CUDAGRAPH` claim turns a decode loop into
    # a capture failure. See docs/kernel-compile-matrix.md.
    SUPPORTS_COMPILE_LEVEL: COMPILE_LEVEL = COMPILE_LEVEL.EAGER

    # Whether the eager `forward` may run inside `torch.cuda.graph(...)`:
    # no host sync, no tensor->host transfer, no Python allocation or device
    # decision, no data-dependent branch. Independent of dynamo tracing: a
    # custom op without a fake implementation can be capture-safe and still
    # fail to trace. Every concrete kernel declares it explicitly.
    SUPPORTS_GRAPH_CAPTURE: bool = False

    # Checkpoint tensor suffixes this kernel cannot rebuild without them.
    # ``validate_checkpoint_qweights`` fails a load when one is missing, so a
    # truncated checkpoint raises instead of leaving uninitialized buffers
    # (#5010). Empty means this kernel does not publish a payload of its own.
    CHECKPOINT_REQUIRED_BUFFERS: Tuple[str, ...] = ()

    # Required suffixes whose checkpoint entry may be absent when the live
    # module's buffer is legitimately empty. A per-channel QQQ layer keeps
    # ``s_group = torch.empty(0)`` because the kernel derives it from
    # ``s_channel``; checkpoints written before the save de-dup fix (#5126)
    # omitted that key. Non-empty buffers stay required.
    CHECKPOINT_OPTIONAL_EMPTY_BUFFERS: Tuple[str, ...] = ()

    # Buffers whose shape only the checkpoint knows. The loader resizes them to
    # the stored header shape before the checkpoint loader assigns them directly.
    VARIABLE_SHAPE_BUFFERS: Tuple[str, ...] = ()

    SUPPORTS_AUTO_PADDING: bool = None
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY: List[int] = None
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY: List[int] = None

    SUPPORTS_PACK_DTYPES: List[t.dtype] = None
    SUPPORTS_ADAPTERS: List[Adapter] = None
    SUPPORTS_DEVICES: List[DEVICE] = None
    SUPPORTS_PLATFORM: List[PLATFORM] = None

    # Whether `post_init()` can run while the layer is CPU-offloaded.
    # The offload hook moves a CPU-mapped layer to the execution device only for
    # `forward`, so a kernel that needs CUDA during `post_init` must stay
    # False. Kernels that declare DEVICE.CPU are implicitly safe; a CUDA-only
    # kernel with a CPU-safe `post_init` sets this explicitly.
    SUPPORTS_CPU_OFFLOAD: bool = False

    # `post_init(scratch_space=...)` takes the model-wide ExLlamaV2
    # `ScratchSpace` that `gptqmodel_post_init` sizes from `scratch_space_fixed`.
    POST_INIT_SCRATCH_SPACE: bool = False
    # `post_init` repacks the checkpoint tensors, so a CPU-offload
    # snapshot is refreshed with the repacked layout (#5022).
    POST_INIT_REFRESHES_OFFLOAD_SNAPSHOT: bool = False
    # How to reinterpret an offloaded layer whose `post_init` cannot run there
    # with an offload-safe kernel reading the same buffers (#5194): `(method,
    # live buffer format, accepted module.format values, CPU backend, accepted
    # kernels)`. A non-CPU execution device selects AUTO. None: never reselected.
    OFFLOAD_REPLACEMENT: Optional[Tuple[METHOD, FORMAT, tuple, BACKEND, tuple]] = None
    # Tensors `pack_module` passes to this kernel's own `pack(linear, ...)`.
    # Empty: pack through the `pack_impl` choice (pack_gpu/pack_block/pack_original).
    PACK_ARGS: Tuple[str, ...] = ()

    SUPPORTS_DTYPES: List[t.dtype] = None

    REQUIRES_FORMAT_V2: bool = False
    AUTOTUNE: bool = False

    # Floating buffers whose dtype follows the model dtype at load time:
    # activation-side operands the forward consumes at the activation dtype.
    # Every other persistent floating buffer is quantization state (scales,
    # zero points, codebook scales, sign vectors, ...) and loads at the dtype
    # the checkpoint stores, because the kernel computes with that precision.
    # See docs/checkpoint-and-runtime-contracts.md section 4.
    MODEL_DTYPE_BUFFERS: Tuple[str, ...] = ("bias",)

    def __init__(self,
                 bits: int,
                 in_features: int,
                 out_features: int,
                 bias: bool,
                 backend: BACKEND,
                 adapter: Adapter,
                 name: str = None,
                 register_buffers: bool = False,
                 register_buffers_in_features: int = None,
                 register_buffers_out_features: int = None,
                 dtype: Optional[t.dtype] = None,
                 bias_dtype: Optional[t.dtype] = None,
                 validate_kwargs: Optional[Dict[str, Any]] = None,
                 **kwargs):
        super().__init__()
        # Forward dtype contract: set by the first eager forward.
        self._forward_dtype_lock = None
        if name is None:
            name = f"{self.__class__.__module__}.{self.__class__.__qualname__}"
        self.name = name # full path module name in model weights
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.backend, kernel = resolve_backend_config(backend, kwargs.get("kernel"))
        self.kernel = snapshot_kernel_config(kernel)
        # Quantized checkpoints keep their non-quantized biases at the model
        # dtype. ``dtype`` is the activation dtype used for kernel validation
        # and may be unsupported for a storage-only rebuild (FP32), so a
        # caller that only rebuilds storage passes the buffer width separately.
        self.bias_dtype = bias_dtype if bias_dtype is not None else t.float16
        # we need to clone the adapter since passed in adapter may be shared
        # adapter tensors are lodaed inside adapter so they must be unique per module
        self.adapter =  copy.deepcopy(adapter)

        self.optimized = False
        self.autotune_enabled = self.AUTOTUNE
        self._autotune_complete = False
        self._autotune_result: Any = None

        # Rotation/online-Hadamard state for SpinQuant/QuaRot inference.
        self.online_full_had = False
        self.online_partial_had = False
        self.had_dim = -1
        self.K = 1
        # Not a registered buffer while None: the offload hooks cannot
        # handle None-valued buffers. `set_had_K` promotes it to a real buffer
        # when rotation assigns a tensor.
        self.had_K = None

        validate_args = {
            "bits": bits,
            "in_features": in_features,
            "out_features": out_features,
            "dtype": dtype,
            "adapter": adapter,
        }
        if validate_kwargs:
            validate_args.update(validate_kwargs)

        _, err = self.validate(
            **validate_args,
        )
        if err:
            raise err

        # The root base only owns fields shared across all quantization methods.
        if register_buffers and bias:
            bias_shape = self.out_features if register_buffers_out_features is None else register_buffers_out_features
            self.register_buffer("bias", t.zeros(bias_shape, dtype=self.bias_dtype))

        # load adapter if any
        if adapter is not None:
            if adapter.path in LORA_MERGED_WEIGHT_PATHS:
                print(f"Adapter (merged weights) lazy init: {self.adapter.name()}: {self.adapter}, module: {self.name}")

                # pre allocate buffers so the checkpoint loader can auto-bind merged weights in same tensor file as model
                self.register_buffer(
                    "lora_A",
                    t.zeros((in_features, adapter.rank), dtype=t.float16),
                )

                self.register_buffer(
                    "lora_B",
                    t.zeros((adapter.rank, out_features), dtype=t.float16),
                )
            else:
                pass
                # print(f"Adapter lazy init: {self.adapter.name()}: {self.adapter}, module: {self.name}")

            # TDOO: allow merged lora weights exist in gptq model safetensor file for direct loading
            # EoRA need to preallocate buffers for Lora_A and B weights so HF can load
            # self.register_buffer(
            #     "lora_A",
            #     torch.zeros((in_features, 128), dtype=torch.float16), # <-- EoRA lora_A shape needs to be calculated using pass in_features/out_features or other eora_test math
            # )
            #
            # # EoRA need to preallocate buffers for Lora_A and B weights so HF can load
            # self.register_buffer(
            #     "lora_B",
            #     torch.zeros((128, out_features), dtype=torch.float16), # <-- EoRA lora_A shape needs to be calculated using pass in_features/out_features or other eora_test math
            # )

    def checkpoint_required_buffers(self) -> Tuple[str, ...]:
        """Checkpoint tensor suffixes this module instance cannot rebuild.

        The class declaration is the default. A kernel whose required payload
        depends on its configuration overrides this (GPTQ activation order
        needs ``g_idx`` only when ``desc_act`` is set).
        """

        return self.CHECKPOINT_REQUIRED_BUFFERS

    @classmethod
    def checkpoint_tensor_rules(cls, module_config):
        """Declare the packed tensor layouts this kernel can restore.

        Return ``key -> TensorRule`` for the persistent tensors the kernel
        owns, or ``None`` when the kernel has not opted into the descriptor
        contract yet. The checkpoint adapter validates a committed descriptor
        against these rules before installing the module.
        """

        return None

    MODEL_FRAME_WEIGHT_SUPPORTED: bool = False
    MODEL_FRAME_WEIGHT_LAYOUT: Optional[str] = None
    MODEL_FRAME_WEIGHT_DTYPE: Optional[t.dtype] = None

    def supports_model_frame_weight(self) -> bool:
        """Return whether this class declares an explicit model-frame weight contract."""
        return bool(self.MODEL_FRAME_WEIGHT_SUPPORTED) and self.MODEL_FRAME_WEIGHT_LAYOUT in (
            "in_out",
            "out_in",
        )

    def model_frame_weight_dtype(self) -> Optional[t.dtype]:
        """Return the default dtype produced by ``model_frame_weight()``, or ``None`` if runtime-dependent."""
        return self.MODEL_FRAME_WEIGHT_DTYPE

    def _decode_model_frame_source(self, *, dtype: Optional[t.dtype] = None) -> t.Tensor:
        """Decode the module's dense weight in its declared ``MODEL_FRAME_WEIGHT_LAYOUT``."""
        if dtype is None:
            return self.effective_weight()
        return self.effective_weight(dtype=dtype)

    def model_frame_weight(self, *, dtype: Optional[t.dtype] = None) -> t.Tensor:
        """Return a caller-owned dense ``[out_features, in_features]`` weight in model frame.

        Unlike ``dequantize_weight()`` and ``effective_weight()``, whose layouts
        vary per kernel, this contract always returns ``[out_features, in_features]``
        with inference-side input/column transforms already folded in.
        """
        if not self.supports_model_frame_weight():
            raise NotImplementedError(
                f"{type(self).__name__} does not declare a model_frame_weight() contract."
            )
        weight = self._decode_model_frame_source(dtype=dtype)
        if self.MODEL_FRAME_WEIGHT_LAYOUT == "in_out":
            weight = weight.T
        expected_shape = (int(self.out_features), int(self.in_features))
        if tuple(weight.shape) != expected_shape:
            raise ValueError(
                f"{type(self).__name__}.model_frame_weight() returned shape "
                f"{tuple(weight.shape)}, expected {expected_shape}."
            )
        return weight

    def effective_weight(self, *args, **kwargs):
        """Return the dense weight this module actually multiplies by.

        Most kernels have no inference-side scaling outside their packed
        operands, so the raw decode is already the effective weight. Kernels
        that apply an activation or column transform (SINQ) override this.
        Export and dequantization paths use this method instead of
        ``dequantize_weight`` so they cannot silently drop that transform.
        """

        return self.dequantize_weight(*args, **kwargs)

    def list_buffers(self) -> List:
        tensors = []
        seen = set()
        for state in (self._parameters, self._buffers):
            for tensor in state.values():
                if tensor is None or not isinstance(tensor, t.Tensor):
                    continue
                tensor_id = id(tensor)
                if tensor_id in seen:
                    continue
                seen.add(tensor_id)
                tensors.append(tensor)
        return tensors

    def checkpoint_payload_tensors(self) -> Tuple[t.Tensor, ...]:
        """Persistent tensors that carry this module's checkpoint payload.

        ``post_init`` reads the payload, so a loader that has replaced it with
        meta placeholders (disk offload) must materialize the layer first.
        Every kernel family declares its payload in
        ``CHECKPOINT_REQUIRED_BUFFERS`` -- the names the checkpoint validator
        already requires -- so this probe follows that declaration instead of
        assuming the GPTQ name ``qweight``. A kernel that declares nothing, or
        whose declared tensors are all absent (a QQQ layer whose derived
        cache replaced them), falls back to every tensor the module
        registers.
        """

        tensors = []
        for name in self.checkpoint_required_buffers():
            tensor = _named_tensor(self, name)
            if isinstance(tensor, t.Tensor):
                tensors.append(tensor)
        if not tensors:
            tensors = self.list_buffers()
        return tuple(tensors)

    def checkpoint_payload_is_meta(self) -> bool:
        """Whether this module's checkpoint payload is an offloaded placeholder.

        A disk-offloaded layer owns no resident checkpoint tensors: the offload hook
        replaces them with meta placeholders and replays the real values from
        its weights map. ``gptqmodel_post_init`` uses this to route such a
        layer through ``_post_init_offloaded`` instead of running
        ``post_init`` on meta. A module with no payload tensors is resident by
        definition.
        """

        return any(tensor.is_meta for tensor in self.checkpoint_payload_tensors())

    def runtime_device(self) -> Optional[t.device]:
        # Prefer the real quantized storage tensor over adapter scratch buffers.
        for name in ("qweight", "weight", "B", "qzeros", "scales", "g_idx", "bias"):
            tensor = getattr(self, name, None)
            if isinstance(tensor, t.Tensor):
                return tensor.device

        buffers = self.list_buffers()
        return buffers[0].device if buffers else None

    def input_rows(self, x: t.Tensor) -> int:
        return input_rows(x)

    def empty_linear_output(
        self,
        x: t.Tensor,
        operands: Tuple[Optional[t.Tensor], ...] = (),
    ) -> Optional[t.Tensor]:
        """Return the empty Linear output, or ``None`` for normal dispatch.

        A Linear input with zero leading rows, or a projection with zero output
        width, has no values to compute, so decoding the dense weight or
        launching an M=0 kernel is wasted work (#7834, #10260). Only an empty
        output (zero leading rows or zero output width) with the declared input
        width takes this path. An empty output with another input width is a
        shape error and raises here before any backend decodes or launches a
        kernel (the empty ``[N, 0]`` case otherwise reaches a zero-iteration
        decode and divides by zero). A zero-width input with rows and a nonzero
        output width also raises. Scalar inputs and nonempty inputs with a
        nonempty output return ``None`` for ordinary validation and dispatch.

        ``operands`` lists the weight-side tensors that the ordinary forward
        differentiates (for example trainable scales and bias). Each trainable
        operand receives a shaped zero gradient even when the activation is
        frozen (#10267, #10287). The adapter is applied exactly once, keeping
        its trainable projections connected (#7886).
        """

        if x.ndim == 0 or (x.numel() != 0 and self.out_features != 0):
            return None
        if x.shape[-1] != self.in_features:
            raise RuntimeError(
                f"{type(self).__name__} expected input width {self.in_features}, "
                f"got {x.shape[-1]} for an empty-output input with shape {tuple(x.shape)}"
            )
        if x.shape[-1] == 0 and self.out_features != 0 and input_rows(x) != 0:
            raise RuntimeError(f"{type(self).__name__} requires positive input width when rows are present")

        out = empty_linear_output(x, self.out_features)
        if t.is_grad_enabled():
            for operand in operands:
                if operand is None or not operand.requires_grad:
                    continue
                zero = operand.reshape(-1)[:0].to(
                    device=out.device, dtype=out.dtype
                ).sum()
                out = out + zero
        if self.adapter is not None:
            flat = x.reshape(input_rows(x), self.in_features)
            out_shape = out.shape
            out = self.adapter.apply(
                x=flat,
                out=out.reshape(flat.shape[0], self.out_features),
            ).reshape(out_shape)
        return out

    def smooth_block_size(self) -> int:
        return -1

    def validate_decode_range(self) -> None:
        """Validate that materialized packed buffers decode within finite range.

        Formats with packed-value decode-range invariants override this hook.
        ``BaseQuantLinear.post_init()`` invokes it before kernel/adapter setup
        when checkpoint tensors are materialized (skipping meta templates, and
        running inside ``_post_init_offloaded()``'s materialization scope).
        """
        return None

    # override me, to perform post-weight load to device init
    def post_init(self):
        if not self.checkpoint_payload_is_meta():
            self.validate_decode_range()
        self.clear_autotune()
        if self.adapter is not None:
            device = self.runtime_device()
            if device is None:
                raise RuntimeError(f"{self.__class__.__name__} cannot initialize adapters without any tensors.")
            self.adapter.post_init(
                weight_key=self.name,
                device=device,
                lora_A=getattr(self, "lora_A", None),
                lora_B=getattr(self, "lora_B", None))

    def _clear_runtime_weight_cache(self) -> None:
        clear = getattr(self, "clear_weight_cache", None)
        if callable(clear):
            clear()

    def iter_runtime_weight_tensors(self):
        """Yield weight tensors kept outside the parameter/buffer registry.

        A kernel may replace its checkpoint buffers with a derived packed
        cache (QQQ does, #4856). Those tensors own real weight storage that
        ``parameters()``/``buffers()`` cannot see, so resource reporting would
        undercount the module (#5810). Backends that keep such a cache
        override this; the default owns nothing extra.
        """

        return ()

    def iter_runtime_device_allocations(self):
        """Yield accelerator weight storage kept outside Torch's registry.

        A native runtime can hold packed weights in its own allocator: TTNN
        keeps them as device tensors on the mesh, where neither ``parameters()``
        nor ``iter_runtime_weight_tensors`` can see them (#5810). Each entry is
        a :class:`~gptqmodel.utils.resource_budget.DeviceAllocation` naming its
        backend and that backend's device ordinal. Backends that own such
        storage override this; the default owns nothing extra.
        """

        return ()

    def materialize_checkpoint_layout_for_export(self) -> bool:
        """Restore checkpoint buffers a derived cache replaced; True if restored.

        A kernel may drop its checkpoint buffers once the first forward has
        built a packed cache (QQQ does, #4856). ``named_buffers`` skips a
        ``None`` buffer, so a save that walks the module tree instead of
        calling ``state_dict()`` would silently omit the quantized weights
        (#5010). The export path calls this first.
        """

        return False

    def _load_from_state_dict(self, *args, **kwargs):
        """Restore checkpoint layout, then load, then invalidate derived caches.

        A CPU inference forward rewrites ``qweight``/``qzeros``/``scales`` into
        the kernel's int4pack layout *in place*; the checkpoint shapes are only
        kept in the ``_fused_train_state`` snapshot. A state dict that matches
        that snapshot is a checkpoint, so the snapshot must be restored **before**
        the copy or strict loading reports a size mismatch (and ``save()`` would
        serialize runtime shapes). A state dict that instead matches the live
        int4pack operands is the model's own ``state_dict()``; restoring would
        make that previously valid self round-trip fail.

        The two layouts are told apart by the operands whose shape the
        transform actually changes (``qweight``/``qzeros``); see
        :func:`state_dict_matches_checkpoint_layout`. A runtime-layout load
        keeps the live tensors and the checkpoint snapshot. Its post-copy cache
        clear must not restore that snapshot. A changed runtime state cannot
        always be converted back to checkpoint format, so export rejects it.

        ``load_state_dict`` may also copy into an existing buffer, which does
        not replace the Python object. Cache keys catch versioned tensors, but
        an inference tensor has no version counter, so clear after a local load.
        """

        layout = None
        if getattr(self, "_fused_train_state", None) is not None:
            from ._fused_train_state import classify_fused_state_layout

            state_dict = args[0] if args else kwargs.get("state_dict")
            prefix = args[1] if len(args) > 1 else kwargs.get("prefix", "")
            if state_dict is not None:
                layout = classify_fused_state_layout(self, state_dict, prefix)
            if layout == "invalid":
                raise RuntimeError(
                    f"{self.__class__.__name__} cannot load mixed or invalid CPU int4pack "
                    "operand shapes; supply one checkpoint or runtime layout."
                )
            from ._fused_train_state import (
                materialize_fused_runtime_state,
                runtime_state_matches_live,
            )

            if layout == "checkpoint":
                # Only a checkpoint load restores the snapshot. The cache clear
                # hook keeps the live packed buffers authoritative for moves and
                # explicit clears, so restore explicitly before the copy.
                from ._fused_train_state import restore_fused_train_state

                self._fused_train_state_exportable = True
                if restore_fused_train_state(self):
                    # ``restore_fused_train_state`` resets the runtime-layout
                    # flags; clear the remaining derived caches (``ret_idx``).
                    self._clear_runtime_weight_cache()
            elif layout == "runtime":
                # The snapshot describes an older checkpoint layout the caller
                # is deliberately replacing. Keep the live transformed tensors
                # the load is about to write, and let the clear below rebuild
                # derived metadata from them.
                #
                # Keep the checkpoint snapshot for a true self round-trip.
                # A modified runtime layout has no guaranteed inverse back to
                # checkpoint zero codes, so export must fail explicitly.
                self._fused_train_state_exportable = (
                    getattr(self, "_fused_train_state_exportable", True)
                    and runtime_state_matches_live(self, state_dict, prefix)
                )

            local_metadata = args[2] if len(args) > 2 else kwargs.get("local_metadata", {})
            assign = isinstance(local_metadata, dict) and bool(
                local_metadata.get("assign_to_params_buffers", False)
            )
            if not assign:
                # A forward ran the transform inside ``inference_mode``;
                # copying into inference tensors outside it is rejected.
                # ``g_idx`` is not part of the snapshot, so this applies to
                # checkpoint loads as well as runtime ones.
                materialize_fused_runtime_state(self, state_dict, prefix)
        super()._load_from_state_dict(*args, **kwargs)
        # A state-dict load owns the packed buffers now; the deferred decode
        # ranges may be reduced from the incoming scales.
        self.__dict__.pop("_decode_range_pending", None)
        if layout == "runtime":
            # Invalidate derived metadata without restoring the snapshot that
            # a later checkpoint export still needs.
            was_suspended = getattr(self, "_suspend_fused_train_restore", False)
            self._suspend_fused_train_restore = True
            try:
                self._clear_runtime_weight_cache()
            finally:
                if not was_suspended:
                    self.__dict__.pop("_suspend_fused_train_restore", None)
        elif layout != "empty":
            self._clear_runtime_weight_cache()

    def _apply(self, fn, recurse=True):
        result = super()._apply(
            preserve_checkpoint_buffers(self, fn), recurse=recurse
        )
        self._clear_runtime_weight_cache()
        return result

    # public/stable api exposed to external integrations (optimum, auto-round, ...)
    def hf_pack(
            self,
            linear: nn.Module,
            scales: t.Tensor,
            zeros: Optional[t.Tensor] = None,
            g_idx: Optional[t.Tensor] = None,
            **kwargs,
    ):
        """Stable (`hf_`-prefixed) layer packing entry point.

        Wraps :func:`gptqmodel.utils.packing.hf_pack_layer` so external
        integrators never need to call the internal
        ``pack``/``pack_block``/``pack_original`` implementations directly.
        See that function for the full argument contract (``pack_impl``,
        ``device``, ``post_init``, ...).
        """
        from ...utils.packing import hf_pack_layer

        return hf_pack_layer(self, linear, scales, zeros, g_idx, **kwargs)

    def clear_autotune(self):
        self._autotune_complete = False
        self._autotune_result = None

    def get_autotune_result(self):
        return self._autotune_result

    def _autotune(self, *args, **kwargs):
        raise NotImplementedError(f"{self.__class__.__name__} does not implement `_autotune()`.")

    def maybe_autotune(self, *args, **kwargs):
        if not self.autotune_enabled or self.training:
            return self._autotune_result

        if self._autotune_complete:
            return self._autotune_result

        self._autotune_result = self._autotune(*args, **kwargs)
        self._autotune_complete = True
        return self._autotune_result

    @classmethod
    @_cache_validation_status
    def cached_validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        return cls.validate_once()

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        return True, None

    @classmethod
    # custom quant linear class can override this and add custom checks
    def validate(
            cls,
            bits: int,
            group_size: int = -1,
            desc_act: bool = False,
            sym: bool = True,
            in_features:int=None,
            out_features:int=None,
            pack_dtype:t.dtype=None,
            dtype: Optional[t.dtype]=None,
            dynamic:Optional[dict]=None,
            device:Optional[DEVICE | t.device]=None,
            trainable:Optional[bool]=None,
            adapter:Optional[Adapter]=None,
    ) -> Tuple[
        bool, Optional[Exception]]:
        ok_once, exp_once = cls.cached_validate_once()
        if not ok_once:
            return False, exp_once

        return cls._validate(bits=bits, group_size=group_size, desc_act=desc_act, sym=sym,
                             in_features=in_features, out_features=out_features, pack_dtype=pack_dtype,
                             dtype=dtype, dynamic=dynamic, device=device, trainable=trainable, adapter=adapter)

    @classmethod
    @lru_cache(maxsize=None)
    def verify_supports_params(cls):
        """Raise unless ``cls`` declares every ``SUPPORTS_*`` a template base leaves ``None``.

        The templates are ``BaseQuantLinear`` and, for grouped kernels,
        ``GroupedQuantLinear``; ``None`` there means "every concrete kernel
        must declare this in its own class body". Declarations are class
        constants, so a class that passes is verified once.
        """
        declared = {
            name: value for name, value in vars(cls).items()
            if name.startswith("SUPPORTS") and not callable(value)
        }
        for template, label in ((BaseQuantLinear, "SUPPORTS"), (GroupedQuantLinear, "grouped SUPPORTS")):
            if not issubclass(cls, template):
                continue
            missing = sorted(
                name for name, value in vars(template).items()
                if name.startswith("SUPPORTS") and value is None and name not in declared
            )
            if missing:
                raise ValueError(f"{cls.__name__} these {label} variables are not overridden: {', '.join(missing)}")
            none_declared = sorted(name for name, value in declared.items() if value is None)
            if none_declared:
                raise ValueError(f"{cls.__name__}.{none_declared[0]} cannot be None.")

    @classmethod
    def supports_dtype(cls, dtype: Optional[t.dtype]) -> bool:
        """Whether this kernel serves ``dtype`` activations.

        ``None`` means the caller did not constrain the dtype. This is the
        same ``SUPPORTS_DTYPES`` declaration the loader validates, shared so a
        quantization path cannot build an in-memory module with a kernel the
        reload path would reject for the model dtype.
        """
        if dtype is None:
            return True
        supported = cls.SUPPORTS_DTYPES
        return supported is None or dtype in supported

    @classmethod
    def auto_select_priority(cls, fmt: FORMAT, dtype: Optional[t.dtype] = None) -> int:
        """AUTO-selection rank for one format and activation dtype.

        ``SUPPORTS_FORMATS`` is a dtype-independent rank. A kernel whose
        non-native dtype path is a slow fallback can lower its rank for that
        dtype here without giving up explicit backend selection. ``dtype=None``
        means the caller did not constrain the activation dtype, so the
        declared rank is returned unchanged.
        """
        return cls.SUPPORTS_FORMATS.get(fmt, 0)

    @classmethod
    def supports_gguf_qtype(cls, bits) -> bool:
        """Whether this kernel can construct the concrete GGUF tensor layout.

        ``bits`` is the resolved ``GGUFBits`` spec, not just its integer width:
        width 4 covers Q4_0, Q4_K and IQ4_NL, which have different packed
        layouts. Kernels that implement only a subset of the ggml layouts
        override this so AUTO selection rejects them before construction.
        """

        return True

    @classmethod
    def _validate_shared(
        cls,
        *,
        pack_dtype:t.dtype=None,
        dtype: Optional[t.dtype]=None,
        device:Optional[DEVICE | t.device]=None,
        trainable:Optional[bool]=None,
        adapter:Optional[Adapter]=None,
        check_platform: bool = True,
    ) -> Tuple[bool, Optional[Exception]]:
        cls.verify_supports_params()

        if adapter is not None and adapter.__class__ not in cls.SUPPORTS_ADAPTERS:
            err = f"{cls} does not support adapter: {adapter}"
            return False, NotImplementedError(err)

        if pack_dtype not in cls.SUPPORTS_PACK_DTYPES:
            err = f"{cls} does not support `pack_dtype`: {pack_dtype}"
            return False, NotImplementedError(err)

        if not cls.supports_dtype(dtype):
            err = f"{cls} only supports `{cls.SUPPORTS_DTYPES}` dtype: actual dtype = `{dtype}`"
            return False, NotImplementedError(err)

        # Host-side conversions (for example the pure-numpy MLX repack) can
        # validate a packed layout without owning the runtime's platform gate.
        if (check_platform
                and PLATFORM.ALL not in cls.SUPPORTS_PLATFORM
                and sys.platform not in cls.SUPPORTS_PLATFORM):
            err = f"{cls} does not support platform: {sys.platform}"
            return False, NotImplementedError(err)

        if DEVICE.ALL not in cls.SUPPORTS_DEVICES and device is not None:
            try:
                cls.validate_device(device)
            except NotImplementedError as exc:
                # `validate_device` overrides raise for reasons that are not
                # about the device family - compute capability, missing ROCm,
                # a kernel image that only exists for one SM version. Replacing
                # that with "does not support device" hides the only actionable
                # part, so keep the original text.
                e = f"{cls} does not support device: {device}"
                # A kernel-specific rejection (compute capability, a missing
                # extension, ...) must keep its own text: it is what tells the
                # user which portable backend to select instead.  The base
                # family check only restates the sentence above, so it is
                # dropped.
                reason = str(exc).strip()
                generic = (
                    f"{cls} only supports `{cls.SUPPORTS_DEVICES}`: "
                    f"actual device = `{device}`"
                )
                if reason and reason != generic:
                    e = f"{e} ({reason})"
                elif _is_rocm_target(device):
                    # A CUDA-only kernel rejecting a HIP target is the steady
                    # state on ROCm (Machete, W4A-NVFP4, native AWQ GEMV, ...).
                    # Say so, and point at the portable backend family instead of
                    # leaving a bare "unsupported device" string.
                    if DEVICE.CUDA in cls.SUPPORTS_DEVICES:
                        e = (
                            f"{e} ({cls.__name__} is CUDA-only and does not run on ROCm; "
                            "select a portable `*Torch` or `*Triton` backend for this "
                            "quantization method instead)"
                        )
                    else:
                        # CPU/XPU kernels (e.g. TorchFusedLinear) are not
                        # CUDA-only; name their actual families so the message
                        # does not send a ROCm user looking for a CUDA build.
                        families = ", ".join(
                            sorted(family.value for family in cls.SUPPORTS_DEVICES)
                        )
                        e = (
                            f"{e} ({cls.__name__} only supports `{families}` and does not "
                            "run on ROCm; select a backend that declares ROCm support "
                            "for this quantization method instead)"
                        )
                return False, NotImplementedError(e)

        if trainable and not cls.SUPPORTS_TRAINING:
            err = f"{cls} does not support training."
            return False, NotImplementedError(err)
        return True, None

    @classmethod
    def _validate_dynamic_bits(
        cls,
        *,
        bits: int,
        dynamic: Optional[dict],
    ) -> Tuple[bool, Optional[Exception]]:
        if dynamic is None:
            return True, None

        dynamic_bits = {}
        for pattern, pattern_dict in dynamic.items():
            dynamic_bits[pattern] = pattern_dict.get("bits", bits)
        if len(cls.SUPPORTS_BITS) == 1:
            unsupported_dynamic_bits = {
                layer: dynamic_bits_value
                for layer, dynamic_bits_value in dynamic_bits.items()
                if dynamic_bits_value != bits
            }
            if unsupported_dynamic_bits:
                err = f"{cls} not supported dynamic_bits, only support `{cls.SUPPORTS_BITS}` bits"
                return False, NotImplementedError(err)
        else:
            for layer, dynamic_bits_value in dynamic_bits.items():
                if dynamic_bits_value not in cls.SUPPORTS_BITS:
                    err = f"{cls} only supports `{cls.SUPPORTS_BITS}` bits: actual dynamic_bits = `{dynamic_bits_value}` for layer `{layer}`"
                    return False, NotImplementedError(err)
        return True, None

    @classmethod
    def _validate_shape_constraints(
        cls,
        *,
        in_features:int=None,
        out_features:int=None,
    ) -> Tuple[bool, Optional[Exception]]:
        if in_features is not None:
            validate = all(in_features % in_fea == 0 for in_fea in cls.SUPPORTS_IN_FEATURES_DIVISIBLE_BY)
            if not validate:
                err = f"{cls}: `in_features`: {in_features} must be divisible by {cls.SUPPORTS_IN_FEATURES_DIVISIBLE_BY}."
                return False, NotImplementedError(err)
        if out_features is not None:
            validate = all(out_features % out_fea == 0 for out_fea in cls.SUPPORTS_OUT_FEATURES_DIVISIBLE_BY)
            if not validate:
                err = f"{cls}: `out_features`: {out_features} must be divisible by {cls.SUPPORTS_OUT_FEATURES_DIVISIBLE_BY}."
                return False, NotImplementedError(err)
        return True, None

    @classmethod
    def _validate(cls, bits: int=4, group_size: int=128, desc_act: bool=False, sym: bool=False, pack_dtype:t.dtype=None, dtype: Optional[t.dtype]=None, dynamic:Optional[dict]=None, in_features:int=None,
                  out_features:int=None, device:Optional[DEVICE | t.device]=None, trainable:Optional[bool]=None, adapter:Optional[Adapter]=None,
                  check_platform: bool = True) -> Tuple[bool, Optional[Exception]]:
        ok, err = cls._validate_shared(
            pack_dtype=pack_dtype,
            dtype=dtype,
            device=device,
            trainable=trainable,
            adapter=adapter,
            check_platform=check_platform,
        )
        if not ok:
            return ok, err

        if bits not in cls.SUPPORTS_BITS:
            err = f"{cls} only supports `{cls.SUPPORTS_BITS}` bits: actual bits = `{bits}`"
            return False, NotImplementedError(err)

        ok, err = cls._validate_dynamic_bits(bits=bits, dynamic=dynamic)
        if not ok:
            return ok, err

        return cls._validate_shape_constraints(
            in_features=in_features,
            out_features=out_features,
        )

    @classmethod
    def validate_device(cls, device: DEVICE | t.device | str):
        if _device_family(device) not in cls.SUPPORTS_DEVICES:
            raise NotImplementedError(f"{cls} only supports `{cls.SUPPORTS_DEVICES}`: actual device = `{device}`")

    # use optimize so we don't override native module.compile()
    # override me, to perform any torch.compile logic on the kernel pre forward
    def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
        self.optimized = True
        log.info.once(f"Optimize: `{self.__class__.__name__}` compilation triggered.")
        pass

    def __getstate__(self):
        """Drop compiled callables so a model stays picklable after `optimize()`.

        Kernels that compile a bound method store the `torch.compile` wrapper
        on the instance, and pickle cannot serialize it. The shared helper
        restores the eager class method on unpickle and resets `optimized` so a
        caller can compile again.
        """

        return compiled_module_getstate(self)

    # overrides nn.module.train()
    def train(self, mode=True):
        old_mode = self.training

        if old_mode == mode:
            return self

        # Custom behavior when switching to training mode
        if mode:
            if not self.SUPPORTS_TRAINING:
                err = (
                    f"{self.__class__.__name__}: `{self.name}` is an inference-only kernel "
                    "and cannot switch to training mode. Reload the model with "
                    '`backend="auto_trainable"` (or a trainable backend for this '
                    "quantization method) before fine-tuning."
                )
                log.error(err)
                raise NotImplementedError(err)
            else:
                pass
                # log.info(f"{self.__class__.__name__}: `{self.name}` switching to training mode.")
        else:
            pass
            # log.info(f"{self.__class__.__name__}: `{self.name}` switching to eval mode.")

        self.clear_autotune()
        return super().train(mode)

    def set_had_K(self, had_K: Optional[t.Tensor]) -> None:
        """Assign the rotation Hadamard tensor, registering it as a buffer.

        `had_K` starts life as a plain None attribute (None-valued buffers break
        the offload hooks), so a real tensor must be promoted to a
        registered buffer to follow module device/dtype moves.
        """
        if "had_K" in self._buffers:
            if had_K is None:
                del self._buffers["had_K"]
                self.had_K = None
            else:
                self._buffers["had_K"] = had_K
            return
        if had_K is None:
            self.had_K = None
            return
        if hasattr(self, "had_K"):
            del self.had_K
        self.register_buffer("had_K", had_K, persistent=False)

    def _apply_rotation_to_input(self, x: t.Tensor) -> t.Tensor:
        """Apply online Hadamard transform to the input for SpinQuant/QuaRot inference."""
        from ...quantization.rotation.hadamard_utils import apply_online_hadamard

        return apply_online_hadamard(
            x,
            online_full_had=self.online_full_had,
            online_partial_had=self.online_partial_had,
            had_K=self.had_K,
            K=self.K,
            had_dim=self.had_dim,
        )


class GroupedQuantLinear(BaseQuantLinear):
    SUPPORTS_GROUP_SIZE: List[int] = None
    SUPPORTS_DESC_ACT: List[bool] = None
    SUPPORTS_SYM: List[bool] = None
    # A kernel that stores one group row per ``ceil(in_features / group_size)``
    # may accept a partial final group. GPTQ-style layouts already allocate
    # that row and ``g_idx`` addresses it; kernels that cannot decode the tail
    # leave this False.
    SUPPORTS_PARTIAL_GROUPS: bool = False

    def __init__(self,
                 bits: int,
                 group_size: int,
                 desc_act: bool,
                 sym: bool,
                 in_features: int,
                 out_features: int,
                 bias: bool,
                 pack_dtype: t.dtype,
                 backend: BACKEND,
                 adapter: Adapter,
                 name: str = None,
                 register_buffers: bool = False,
                 register_buffers_in_features: int = None,
                 register_buffers_out_features: int = None,
                 dtype: Optional[t.dtype] = None,
                 **kwargs):
        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            register_buffers_in_features=register_buffers_in_features,
            register_buffers_out_features=register_buffers_out_features,
            dtype=dtype,
            validate_kwargs={
                "group_size": group_size,
                "desc_act": desc_act,
                "sym": sym,
                "pack_dtype": pack_dtype,
            },
            **kwargs,
        )

        self.group_size = group_size if group_size != -1 else in_features
        self.requested_group_size = group_size
        self.desc_act = desc_act
        self.sym = sym

    def smooth_block_size(self) -> int:
        return -1 if self.requested_group_size == -1 else self.group_size

    @classmethod
    def _validate(cls, bits: int=4, group_size: int=128, desc_act: bool=False, sym: bool=False, pack_dtype:t.dtype=None, dtype: Optional[t.dtype]=None, dynamic:Optional[dict]=None, in_features:int=None,
                  out_features:int=None, device:Optional[DEVICE | t.device]=None, trainable:Optional[bool]=None, adapter:Optional[Adapter]=None,
                  check_platform: bool = True) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
            check_platform=check_platform,
        )
        if not ok:
            return ok, err

        if group_size not in cls.SUPPORTS_GROUP_SIZE and group_size != in_features:
            err = f"{cls} only supports `{cls.SUPPORTS_GROUP_SIZE}` group_size: actual group_size = `{group_size}`"
            return False, NotImplementedError(err)

        if sym not in cls.SUPPORTS_SYM:
            err = f"{cls} only supports symmetric `{cls.SUPPORTS_SYM}` quantization: actual sym = `{sym}`"
            return False, NotImplementedError(err)

        if desc_act not in cls.SUPPORTS_DESC_ACT:
            err = f"{cls} only supports desc_act `{cls.SUPPORTS_DESC_ACT}`: actual desc_act = `{desc_act}`"
            return False, NotImplementedError(err)

        if dynamic is not None:
            for field, supported, default in (
                    ("group_size", cls.SUPPORTS_GROUP_SIZE, group_size),
                    ("sym", cls.SUPPORTS_SYM, sym),
                    ("desc_act", cls.SUPPORTS_DESC_ACT, desc_act),
            ):
                for layer, rule in dynamic.items():
                    value = rule.get(field, default)
                    if value not in supported:
                        what = f"`{supported}` {field}" if field == "group_size" else f"{field} `{supported}`"
                        err = f"{cls} only supports {what}: actual {field} = `{value}` for layer `{layer}`"
                        return False, NotImplementedError(err)

        if in_features is not None:
            validate = (
                in_features % group_size == 0
                or cls.SUPPORTS_AUTO_PADDING
                or cls.SUPPORTS_PARTIAL_GROUPS
            )
            if not validate:
                err = f"{cls}: `in_features`: {in_features} must be divisible by `group_size: {group_size}`."
                return False, NotImplementedError(err)

        return True, None


class PackedGroupedQuantLinear(GroupedQuantLinear):
    # GPTQ/AWQ/Marlin/BitBLAS-family checkpoints publish the packed weight as
    # `qweight` plus its per-group `scales`; a checkpoint missing either loads
    # uninitialized buffers (NaN logits). `qzeros` is required whenever the
    # live kernel owns zero-point storage. AllSpark has no `qzeros` buffer at
    # all, so the validator skips that suffix for it instead of refusing every
    # AllSpark load.
    CHECKPOINT_REQUIRED_BUFFERS = ("qweight", "scales", "qzeros")

    def __init__(self, *args, pack_dtype: t.dtype, **kwargs):
        super().__init__(*args, pack_dtype=pack_dtype, **kwargs)

        # Packed GPTQ/AWQ layouts need explicit storage-word metadata.
        self.pack_dtype = pack_dtype
        self.maxq = 2 ** self.bits - 1

        if self.pack_dtype == t.int8:
            self.pack_dtype_bits = 8
        elif self.pack_dtype == t.int16:
            self.pack_dtype_bits = 16
        elif self.pack_dtype == t.int32:
            self.pack_dtype_bits = 32
        elif self.pack_dtype == t.int64:
            self.pack_dtype_bits = 64
        else:
            raise ValueError(f"Unsupported pack_dtype: {self.pack_dtype}")

        # pack_factor is only meaningful for packed low-bit code storage.
        self.pack_factor = self.pack_dtype_bits // self.bits

        # Persistent layout marker. A state dict's ``_metadata`` is not a
        # tensor, so safetensors and plain dict copies drop it; this buffer
        # keeps the v1/v2 (or runtime-layout) code inside the payload.
        # The initial value must be a valid checkpoint code: an export shell is
        # built and then filled by the checkpoint loader, which round-trips the module's
        # own ``state_dict()`` before any save hook runs. ``0`` is reserved for
        # "kernel-private runtime layout", so a placeholder ``0`` would make
        # that internal load look like a corrupt payload.
        self.register_buffer(
            QZEROS_FORMAT_BUFFER,
            t.ones((), dtype=t.int64),
            persistent=True,
        )

    def _prepare_legacy_qzeros_state_dict(self, state_dict, prefix, local_metadata):
        """Translate a legacy checkpoint ``qzeros`` tensor before the copy.

        GPTQ kernels override this; other packed formats (AWQ) have no legacy
        GPTQ floor-width layout to translate.
        """

        return None

    def _emitted_layout_code(self) -> int:
        """Value written to the ``qzeros_format`` buffer for this state dict.

        ``0`` marks a kernel-private runtime layout that has no inverse. The
        code lets a reload fail loudly even when the caller saved the tensors
        without going through a writer that refuses. AWQ has no v1/v2
        convention, so its checkpoint words are always ``2`` (logical).
        """

        if self._is_runtime_layout():
            return 0
        return 2

    def _is_runtime_layout(self) -> bool:
        """Whether the packed buffers hold a kernel-private runtime layout.

        Marlin, Machete, Swordfish, BitBLAS and ExLlamaV2 rewrite `qweight`
        (and often `qzeros`/`g_idx`) in place into a layout that has no inverse.
        Such a module can serve inference and read-only `state_dict()` callers,
        but it is not a checkpoint.
        """

        return any(
            bool(getattr(self, flag, False))
            for flag in ("_marlin_repacked", "_native_shuffled", "_awq_repacked")
        )

    #: CPU int4pack family whose runtime words have a verified inverse:
    #: ``"gptq"``, ``"awq"``, ``"avx512_gptq"`` or ``"avx512_awq"``. ``None``
    #: keeps a full checkpoint snapshot.
    _FUSED_TRAIN_STATE_REBUILD = None

    def _can_rebuild_checkpoint_qweight(self) -> bool:
        """Whether the checkpoint ``qweight`` can be rebuilt on demand.

        Only the CPU int4pack permutations have an inverse: the ATen layout
        (``"gptq"``/``"awq"``) and the AVX512 layouts
        (``"avx512_gptq"``/``"avx512_awq"``, pure-Torch inverses of the two
        AVX512-BF16 packers). The XPU packing uses a different layout, so its
        subclass leaves ``_FUSED_TRAIN_STATE_REBUILD`` as ``None``.

        This is only a cheap pre-filter: the clone is dropped by
        ``finalize_fused_train_state`` only after the rebuilt words match the
        checkpoint bytes this module actually carried.
        """

        kind = self._FUSED_TRAIN_STATE_REBUILD
        if kind is None:
            return False
        weight = getattr(self, "qweight", None)
        if not isinstance(weight, t.Tensor) or weight.device.type != "cpu":
            return False
        if weight.dtype != t.int32:
            # The rebuilt words are int32; any other checkpoint dtype keeps
            # its snapshot. This runs before the transform, so ``qweight`` is
            # still the checkpoint tensor here.
            return False
        if kind in ("avx512_gptq", "avx512_awq"):
            # ``unpack_hf_int4`` is the verified inverse of ``pack_hf_int4`` and
            # the AWQ packer is the same kind of pure nibble permutation, so
            # these paths need no ATen int4pack support and can undo the
            # ``ret_idx`` channel reorder of a ``desc_act`` checkpoint.
            return True
        from ._cpu_int4pack_layout import int4pack_block_size

        if int4pack_block_size() is None:
            return False
        return True

    def _rebuild_checkpoint_qweight(self) -> t.Tensor:
        """Rebuild the checkpoint ``qweight`` from the live runtime layout."""

        kind = self._FUSED_TRAIN_STATE_REBUILD
        if kind is None:
            raise RuntimeError(
                f"{self.__class__.__name__} cannot rebuild its checkpoint qweight"
            )
        from ._cpu_int4pack_layout import (
            rebuild_avx512_awq_qweight,
            rebuild_avx512_qweight,
            rebuild_awq_qweight,
            rebuild_gptq_qweight,
        )

        if kind == "awq":
            return rebuild_awq_qweight(self)
        if kind == "avx512_awq":
            return rebuild_avx512_awq_qweight(self)
        if kind == "avx512_gptq":
            return rebuild_avx512_qweight(self)
        return rebuild_gptq_qweight(self)

    def _write_fused_train_state_snapshot(self, destination, prefix: str, keep_vars: bool) -> None:
        """Emit the checkpoint-layout tensors captured before a CPU transform.

        The CPU int4pack kernels (GPTQ and AWQ alike) replace `qweight` and
        `qzeros` in place with int4pack words and float affine offsets. Those
        runtime operands are not a checkpoint: the integer v1/v2 conversion
        turns float offsets into `inf`/`65536`, and the int4pack `qweight` has a
        different shape. The snapshot taken by `capture_fused_train_state`
        holds the checkpoint tensors (or, for `qweight`, the verified inverse
        rebuilt on demand), so serialization emits those instead of the
        transformed buffers.

        A modified runtime layout has no inverse snapshot; exporting it must
        fail closed rather than write garbage.
        """

        snapshot = getattr(self, "_fused_train_state", None)
        if not snapshot:
            return
        if not getattr(self, "_fused_train_state_exportable", True):
            raise RuntimeError(
                f"{self.__class__.__name__} holds a modified CPU int4pack runtime state "
                "that cannot be converted back to the checkpoint layout. Load "
                "checkpoint-layout weights before saving."
            )
        for name, entry in snapshot.items():
            tensor = _materialize_snapshot_entry(self, entry)
            if isinstance(tensor, t.Tensor):
                destination[prefix + name] = tensor if keep_vars else tensor.detach()

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # The first forward rewrites `_buffers` (register_buffer for the fused
        # snapshot, rebinding `qweight`/`qzeros`, and popping the clone in
        # `finalize_fused_train_state`). Serialize with that transform: without
        # the lock `nn.Module._save_to_state_dict` iterates a dict that is being
        # resized ("dictionary changed size during iteration"), and under
        # free-threading it can also emit the runtime int4pack words under the
        # checkpoint `qweight` key or drop tensors (issue #4788).
        with self._cpu_transform_lock:
            if self._is_runtime_layout():
                from ...utils.checkpoint_state import is_checkpoint_serialization

                if is_checkpoint_serialization():
                    raise RuntimeError(
                        f"{self.__class__.__name__} rewrites packed tensors into a "
                        "kernel-private runtime layout; the original checkpoint tensors "
                        "cannot be reconstructed. Use `model.save()` "
                        "for a loadable checkpoint, or reload the original checkpoint."
                    )
            super()._save_to_state_dict(destination, prefix, keep_vars)
            self._write_fused_train_state_snapshot(destination, prefix, keep_vars)
            self._write_state_dict_layout_marker(destination, prefix, keep_vars)

    def _write_state_dict_layout_marker(self, destination, prefix: str, keep_vars: bool) -> None:
        """Emit the layout code as a tensor so in-process transports keep it.

        A per-module ``_metadata`` entry is free but is not a tensor: a
        safetensors round trip (Trainer/accelerate) or a plain
        ``{k: v for k, v in sd.items()}`` copy drops it, and the receiving
        module then reads v2 words as v1. The buffer is a registered persistent
        buffer, which is what lets ``load_state_dict`` consume it instead of
        reporting an unexpected key.

        A checkpoint write is the one transport that must not carry the marker.
        GPT-QModel's checkpoint writer runs inside ``checkpoint_serialization()``, so
        without this guard the writer persisted an extra ``*.qzeros_format``
        tensor per quantized layer: a key neither ``config.json`` nor the
        GPTQ/AWQ format describes. A reloaded checkpoint takes its layout from
        ``config.json``'s ``checkpoint_format``, so the marker is redundant
        there. Read-only ``state_dict()`` callers stay outside that scope and
        keep the marker, which is what #4125 item 3 requires for safetensors
        and plain-dict copies within a live process.
        """

        if is_checkpoint_serialization():
            # ``nn.Module._save_to_state_dict`` already emitted this persistent
            # buffer (with its placeholder value) before this hook runs, so the
            # key must be removed, not merely left unwritten.
            destination.pop(prefix + QZEROS_FORMAT_BUFFER, None)
            return

        marker = self._buffers.get(QZEROS_FORMAT_BUFFER)
        if not isinstance(marker, t.Tensor):
            return
        value = marker if keep_vars else marker.detach()
        destination[prefix + QZEROS_FORMAT_BUFFER] = value.clone().fill_(
            self._emitted_layout_code()
        )

    def _load_from_state_dict(self, *args, **kwargs):
        # `restore_fused_train_state` rebinds `qweight`/`qzeros` and the fused
        # snapshot buffers, so a concurrent first forward must not interleave
        # with it (issue #4788). The lock is re-entrant, so a nested call from a
        # save path or from `load_state_dict` is safe.
        with self._cpu_transform_lock:
            return self._load_from_state_dict_locked(*args, **kwargs)

    def _load_from_state_dict_locked(self, *args, **kwargs):
        state_dict = args[0] if args else kwargs.get("state_dict")
        prefix = args[1] if len(args) > 1 else kwargs.get("prefix", "")
        local_metadata = args[2] if len(args) > 2 else kwargs.get("local_metadata", {})
        missing_keys = args[4] if len(args) > 4 else kwargs.get("missing_keys")

        translated = self._prepare_legacy_qzeros_state_dict(
            state_dict, prefix, local_metadata,
        )
        if translated is not None:
            state_dict = translated
            if args:
                args = (state_dict, *args[1:])
            else:
                kwargs["state_dict"] = state_dict

        if state_dict is not None:
            marker = state_dict.get(prefix + QZEROS_FORMAT_BUFFER)
            if isinstance(marker, t.Tensor) and marker.numel() == 1:
                if int(marker.reshape(-1)[0].item()) == 0 and not self._is_runtime_layout():
                    # The payload records that it came from a kernel-private
                    # runtime layout while this module holds checkpoint tensors.
                    # Copying it would silently produce a wrong model, so fail
                    # loudly however the tensors got here.
                    #
                    # A module that is itself in a runtime layout keeps its own
                    # round trip: ExLlamaV2 records the shuffle in metadata and
                    # rebinds the words, and that path is how a caller moves a
                    # finalized layer between matching modules.
                    raise RuntimeError(
                        f"{self.__class__.__name__} received a state dict that records a "
                        "kernel-private runtime layout (qzeros_format=0). That payload is not "
                        "a checkpoint and cannot be loaded. Reload the original checkpoint, "
                        "or use `model.save()` to write a loadable one."
                    )

        super()._load_from_state_dict(*args, **kwargs)

        # A plain HF checkpoint has no layout marker. It is optional metadata,
        # so a missing marker must not fail a strict load.
        if missing_keys is not None:
            marker_key = prefix + QZEROS_FORMAT_BUFFER
            missing_keys[:] = [key for key in missing_keys if key != marker_key]


def _scales_for_storage(scales: t.Tensor, *, name: str) -> t.Tensor:
    """Reject scales that become nonfinite or zero in the GPTQ FP16 layout.

    Check the cast result rather than comparing the source to ``finfo.max``:
    a finite FP32 value at the FP16 overflow midpoint also rounds to infinity.
    A nonzero scale that rounds to zero would erase the corresponding weights.
    Ordinary finite FP16 rounding remains part of this checkpoint layout.
    """
    stored = scales.to(dtype=t.float16)
    finite = t.isfinite(scales)
    nonfinite = ~finite
    overflow = finite & ~t.isfinite(stored)
    underflow = finite & (scales != 0) & (stored == 0)
    bad = nonfinite | overflow | underflow
    if bool(bad.any()):
        count = int(bad.sum())
        finite_bad = bad & finite
        worst = float(scales[finite_bad].abs().max()) if bool(finite_bad.any()) else None
        magnitude = f"; largest finite source magnitude is {worst:.3e}" if worst is not None else ""
        raise ValueError(
            f"{name}: {count} scale value(s) cannot be stored as fp16 "
            f"(max {t.finfo(t.float16).max:.0f}; source nonfinite={int(nonfinite.sum())}, "
            f"cast overflow={int(overflow.sum())}, cast underflow={int(underflow.sum())})"
            f"{magnitude}."
        )
    return stored


def _validate_pack_affine(scales: t.Tensor, zeros: t.Tensor, *, maxq: int) -> None:
    """Validate the FP32 affine operands before packing or registering buffers."""

    if not bool((t.isfinite(scales) & (scales > 0)).all()):
        raise ValueError("pack requires finite, strictly positive scales in FP32")

    # The affine calculation and the unsigned packed fields need the same
    # integer zero point. An out-of-range value can spill into adjacent fields.
    valid_zeros = (zeros >= 0) & (zeros <= maxq) & (zeros == zeros.trunc())
    if not bool(valid_zeros.all()):
        raise ValueError(f"pack requires finite zero points that are integers in [0, {maxq}]")


def _own_float_dtype(module: nn.Module) -> Optional[t.dtype]:
    """Return the dtype of ``module``'s own floating parameters/persistent buffers."""

    for tensor in module._parameters.values():
        if isinstance(tensor, t.Tensor) and tensor.is_floating_point():
            return tensor.dtype
    for name, tensor in module._buffers.items():
        if name in module._non_persistent_buffers_set:
            continue
        if isinstance(tensor, t.Tensor) and tensor.is_floating_point():
            return tensor.dtype
    return None


def resolve_dequantize_dtype(
    model: nn.Module,
    module: nn.Module,
    dtype: Optional[t.dtype] = None,
) -> t.dtype:
    """Resolve the dense dtype that ``dequantize_model`` must materialize.

    Quantized checkpoints store their scales in the checkpoint's storage dtype
    (GPTQ always writes FP16 scales), independently of the dtype the model was
    loaded with. Deriving the dense dtype from ``scales.dtype`` therefore
    turned a BF16 model into FP16 dense layers whose forward mixed dtypes.

    Prefer an explicit request, then the quantized embedding's output dtype.
    Otherwise infer from surrounding dense parameters and persistent buffers,
    falling back to the layer's bias/scales storage dtype.
    """
    from .torch import TorchQuantEmbeddings

    if dtype is not None:
        return dtype

    quantized_subtree = {
        id(submodule)
        for quantized in model.modules()
        if isinstance(quantized, BaseQuantLinear)
        for submodule in quantized.modules()
    }
    candidates = []
    for candidate in model.modules():
        if isinstance(candidate, TorchQuantEmbeddings):
            # The lookup supplies activations directly. An earlier auxiliary
            # buffer can have a different storage dtype even in a single-dtype model.
            return candidate.embedding_output_dtype()
        if id(candidate) in quantized_subtree:
            continue
        candidate_dtype = _own_float_dtype(candidate)
        if candidate_dtype is not None:
            candidates.append(candidate_dtype)
    # Prefer a low-precision compute dtype over an incidental FP32 buffer
    # (e.g. a norm kept in FP32) so the dense layers match the activations.
    for candidate_dtype in candidates:
        if candidate_dtype in (t.float16, t.bfloat16):
            return candidate_dtype
    if candidates:
        return candidates[0]

    bias = getattr(module, "bias", None)
    if isinstance(bias, t.Tensor) and bias.is_floating_point():
        return bias.dtype
    scales = getattr(module, "scales", None)
    if isinstance(scales, t.Tensor) and scales.is_floating_point():
        return scales.dtype
    return t.float16


class WeightOnlyQuantLinear(BaseQuantLinear):
    def __init__(self,
                 bits: int,
                 in_features: int,
                 out_features: int,
                 bias: bool,
                 backend: BACKEND,
                 adapter: Adapter,
                 name: str = None,
                 register_buffers: bool = False,
                 register_buffers_in_features: int = None,
                 register_buffers_out_features: int = None,
                 dtype: Optional[t.dtype] = None,
                 pack_dtype: Optional[t.dtype] = None,
                 **kwargs):
        super().__init__(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=register_buffers,
            register_buffers_in_features=register_buffers_in_features,
            register_buffers_out_features=register_buffers_out_features,
            dtype=dtype,
            validate_kwargs={"pack_dtype": pack_dtype},
            **kwargs,
        )


class GPTQQuantLinear(PackedGroupedQuantLinear):
    # The HF bridge may not know the checkpoint's ``qzeros`` width before the
    # model is constructed. These markers let ``hf_select_quant_linear`` choose
    # a legacy-aware subclass; GPT-QModel's own loader uses the checkpoint
    # shapes directly instead.
    _HF_LEGACY_QZEROS = False
    _HF_CHECKPOINT_SYM = None
    _HF_DEFER_SYM_QZEROS = False

    def __init__(self,
                 bits: int,
                 group_size: int,
                 desc_act: bool,
                 sym: bool,
                 in_features: int,
                 out_features: int,
                 bias: bool,
                 pack_dtype: t.dtype,
                 backend: BACKEND,
                 adapter: Adapter,
                 name: str = None,
                 register_buffers: bool = False,
                 register_buffers_in_features: int = None,
                 register_buffers_out_features: int = None,
                 dtype: Optional[t.dtype] = None,
                 format: Optional[FORMAT] = None,
                 **kwargs):
        super().__init__(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=backend,
            adapter=adapter,
            name=name,
            register_buffers=False,
            register_buffers_in_features=register_buffers_in_features,
            register_buffers_out_features=register_buffers_out_features,
            dtype=dtype,
            **kwargs,
        )

        self.format = format
        # Planar (split-plane, gptq_p) routing: 5/6/7-bit only exists planar;
        # 3-bit is planar only under gptq_p. 2/4/8-bit planar words are
        # bit-identical to the continuous layout, so they keep the fast paths.
        if format == FORMAT.GPTQ_P and self.bits not in PLANAR_FORMAT_BITS:
            raise ValueError(
                f"format={FORMAT.GPTQ_P} supports bits {PLANAR_FORMAT_BITS}, got bits={self.bits}"
            )
        self.planar = self.bits in PLANAR_BITS or (format == FORMAT.GPTQ_P and self.bits == 3)

        # Planar packing stores whole 32-code blocks; `_validate` covers the
        # planar-only widths (5/6/7) but is format-blind, so format-dependent
        # planar 3-bit must be checked here where the format is known.
        # NotImplementedError keeps this recoverable for the kernel-selection
        # loop, which treats it as "unsupported by this kernel".
        if self.planar:
            for dim_name, dim in (("in_features", self.in_features), ("out_features", self.out_features)):
                if dim % 32 != 0:
                    raise NotImplementedError(
                        f"planar {self.bits}-bit requires `{dim_name}` divisible by 32, got {dim_name}={dim}."
                    )

        if getattr(self, "_HF_LEGACY_QZEROS", False):
            if self.out_features % 32 == 0:
                # The pre-#2983 writer only dropped the partial 32-wide tail,
                # so a 32-aligned projection's ``qzeros`` has exactly the
                # current width. Deferring it hides the buffer from the core
                # loader and leaves it on the meta device until
                # ``hf_gptqmodel_post_init``, which Optimum runs *after*
                # a multi-device dispatch: a mixed GPU/CPU map then
                # raises "qzeros is on the meta device" (#6396). Keep the
                # checkpoint tensor instead; only a real floor-width mismatch
                # needs the deferral.
                self._HF_DEFER_SYM_QZEROS = False
            elif not bool(getattr(self, "_HF_CHECKPOINT_SYM", True)):
                raise ValueError(
                    f"{self.__class__.__name__}: the checkpoint uses the legacy pre-#2983 GPTQ "
                    f"qzeros layout (out_features={self.out_features} is not 32-aligned). "
                    "Asymmetric (sym=False) checkpoints never stored the truncated tail zero "
                    "points, so they cannot be recovered. Re-quantize with a current GPT-QModel "
                    "release, or load a sym=True checkpoint."
                )

        # GPTQ v1/v2 conversions only apply to GPTQ-style qzero storage.
        self._qzeros_format = 1
        # The line above is only a placeholder: a fresh module owns no words in
        # a known layout yet. ``qzero_format(format=...)`` records a resolved
        # layout (packing, loading, an explicit conversion); the load hook must
        # not mistake the placeholder for a layout that matches an incoming
        # marker (issue #4377).
        self._qzeros_format_established = False

        if register_buffers:
            self._register_gptq_buffers(
                bias=bias,
                register_buffers_in_features=register_buffers_in_features,
                register_buffers_out_features=register_buffers_out_features,
                bias_dtype=self.bias_dtype,
            )

    def checkpoint_required_buffers(self) -> Tuple[str, ...]:
        # Activation-order GPTQ stores the group assignment in `g_idx`; the
        # kernel cannot derive it from the packed weight. Plain contiguous
        # quantization derives the canonical mapping, so it stays optional.
        required = super().checkpoint_required_buffers()
        if getattr(self, "desc_act", False) and "g_idx" not in required:
            required = required + ("g_idx",)
        return required

    @classmethod
    def packed_dimension_error(
        cls,
        *,
        bits: int,
        in_features: Optional[int],
        out_features: Optional[int],
    ) -> Optional[str]:
        """Return why a 3-bit or planar GPTQ layer violates 32-alignment.

        These layouts store whole 32-code blocks along both axes, so both
        dimensions must be 32-aligned regardless of the class-level
        ``SUPPORTS_*_FEATURES_DIVISIBLE_BY`` declarations. ``_validate`` and
        shape-aware kernel selection share this rule.
        """
        if bits not in PLANAR_BITS and bits != 3:
            return None
        for dim_name, dim in (("in_features", in_features), ("out_features", out_features)):
            if dim is not None and dim % 32 != 0:
                if bits in PLANAR_BITS:
                    return (
                        f"planar {bits}-bit requires `{dim_name}` divisible by 32: "
                        f"actual {dim_name} = `{dim}`."
                    )
                return (
                    f"3-bit packing requires `{dim_name}` divisible by 32: "
                    f"actual {dim_name} = `{dim}`."
                )
        return None

    @classmethod
    def _validate(cls, bits: int=4, group_size: int=128, desc_act: bool=False, sym: bool=False, pack_dtype:t.dtype=None, dtype: Optional[t.dtype]=None, dynamic:Optional[dict]=None, in_features:int=None,
                  out_features:int=None, device:Optional[DEVICE | t.device]=None, trainable:Optional[bool]=None, adapter:Optional[Adapter]=None,
                  check_platform: bool = True) -> Tuple[bool, Optional[Exception]]:
        ok, err = super()._validate(
            bits=bits,
            group_size=group_size,
            desc_act=desc_act,
            sym=sym,
            pack_dtype=pack_dtype,
            dtype=dtype,
            dynamic=dynamic,
            in_features=in_features,
            out_features=out_features,
            device=device,
            trainable=trainable,
            adapter=adapter,
            check_platform=check_platform,
        )
        if not ok:
            return ok, err

        # Planar-only widths and 3-bit have no continuous word layout: the
        # packers consume whole 32-code blocks. Reject a misaligned contract
        # here so kernel selection or module skipping happens before
        # calibration; otherwise the packers raise only after the full
        # quantization pass (and the qweight path can index past the last row).
        alignment_error = cls.packed_dimension_error(
            bits=bits,
            in_features=in_features,
            out_features=out_features,
        )
        if alignment_error is not None:
            return False, NotImplementedError(f"{cls}: {alignment_error}")
        return True, None

    def _register_gptq_buffers(
        self,
        *,
        bias: bool,
        register_buffers_in_features: int = None,
        register_buffers_out_features: int = None,
        bias_dtype: Optional[t.dtype] = None,
    ) -> None:
        in_features = self.in_features if register_buffers_in_features is None else register_buffers_in_features
        out_features = self.out_features if register_buffers_out_features is None else register_buffers_out_features

        self.register_buffer(
            "qweight",
            t.zeros((math.ceil(in_features * self.bits / self.pack_dtype_bits), out_features), dtype=self.pack_dtype),
        )
        self.register_buffer(
            "qzeros",
            t.zeros(
                (
                    math.ceil(in_features / self.group_size),
                    math.ceil(out_features * self.bits / self.pack_dtype_bits),
                ),
                dtype=self.pack_dtype,
            ),
        )
        self.register_buffer(
            "scales",
            t.zeros(
                (math.ceil(in_features / self.group_size), out_features),
                dtype=t.float16,
            ),
        )
        self.register_buffer(
            "g_idx",
            canonical_g_idx(in_features, self.group_size),
        )
        if bias:
            self.register_buffer("bias", t.zeros(out_features, dtype=bias_dtype or t.float16))
        else:
            self.bias = None
        # The buffers above are zero placeholders until a checkpoint load or
        # the packer fills them. A range-safe decode answer derived from those
        # zeros is thrown away at `post_init`, so defer the scale reduction
        # until the payload exists (see `TorchLinear._refresh_decode_dtypes`).
        self._decode_range_pending = True

    def _prepare_legacy_qzeros_state_dict(self, state_dict, prefix, local_metadata):
        """Translate a pre-#2983 floor-width ``qzeros`` to the current layout.

        The legacy writer stored ``out_features // 32 * bits`` words, dropping
        the final partial 32-bit group whenever ``out_features % 32 != 0``.
        For symmetric GPTQ that tail is constant (``0x77777777`` in v1,
        ``0x88888888`` in v2 for 4-bit), so the missing words are restored
        exactly. Asymmetric checkpoints never wrote that tail, so they are
        rejected with an explicit error instead of a shape mismatch.
        """

        if state_dict is None:
            return None
        key = prefix + "qzeros"
        incoming = state_dict.get(key)
        live = getattr(self, "qzeros", None)
        if (
            not isinstance(incoming, t.Tensor)
            or incoming.dim() != 2
            or not isinstance(live, t.Tensor)
            or live.dim() != 2
        ):
            return None
        expected_shape = tuple(live.shape)
        if tuple(incoming.shape) == expected_shape:
            return None
        if expected_shape != qzeros_standard_shape(
            self.in_features,
            self.out_features,
            self.group_size,
            self.bits,
            self.pack_dtype_bits,
        ):
            # The live buffer is a kernel-private runtime layout (for example
            # the int4pack affine offsets), not the packed checkpoint words.
            # That kernel's own load path converts the incoming tensor, so the
            # legacy packed-width translation does not apply.
            return None

        legacy_cols = legacy_qzeros_columns(self.out_features, self.bits)
        if legacy_cols == expected_shape[1]:
            # The projection is 32-aligned; the legacy and current widths agree.
            return None
        if tuple(incoming.shape) != (expected_shape[0], legacy_cols):
            # Not the legacy layout. Let the normal strict load report it.
            return None

        if not getattr(self, "sym", False):
            raise ValueError(
                f"{self.__class__.__name__}: checkpoint uses the legacy pre-#2983 GPTQ "
                f"qzeros layout (shape {tuple(incoming.shape)} instead of {expected_shape}). "
                "Asymmetric (sym=False) checkpoints never stored the truncated tail zero "
                "points, so the missing words cannot be recovered. Re-quantize with a "
                "current GPT-QModel release, or load a sym=True checkpoint."
            )
        if self.bits not in (2, 4, 8) or getattr(self, "planar", False):
            raise ValueError(
                f"{self.__class__.__name__}: checkpoint uses the legacy pre-#2983 GPTQ "
                f"qzeros layout (shape {tuple(incoming.shape)} instead of {expected_shape}), "
                f"which cannot be padded for bits={self.bits}, planar={getattr(self, 'planar', False)}. "
                "Re-quantize with a current GPT-QModel release."
            )

        incoming_format = self._incoming_qzeros_format(local_metadata)
        if incoming_format not in (1, 2):
            incoming_format = 1
        word = qzeros_symmetric_word(
            self.bits, self.pack_dtype_bits, stored=incoming_format == 1,
        )
        signed_word = qzeros_word_for_dtype(word, incoming.dtype)
        if incoming.numel() and not bool((incoming == signed_word).all()):
            raise ValueError(
                f"{self.__class__.__name__}: checkpoint uses the legacy pre-#2983 GPTQ "
                f"qzeros layout (shape {tuple(incoming.shape)} instead of {expected_shape}) "
                "but its stored words are not the symmetric zero point. The truncated tail "
                "cannot be reconstructed. Re-quantize with a current GPT-QModel release."
            )

        missing = expected_shape[1] - legacy_cols
        padding = t.full(
            (incoming.shape[0], missing),
            signed_word,
            dtype=incoming.dtype,
            device=incoming.device,
        )
        translated = dict(state_dict)
        translated[key] = t.cat((incoming, padding), dim=1)
        return translated

    def _runtime_qzeros_format(self) -> int:
        """Return the live qzero word layout, defaulting to the v1 convention.

        ``__init__`` records ``_qzeros_format = 1``, but a module built through
        ``__new__`` (packing probes, tests, conversion shells) never runs it.
        ``state_dict()`` reaches the emitted-layout helpers on those modules, so
        every read defaults to the constructor value instead of raising
        ``AttributeError`` from inside serialization.
        """

        return getattr(self, "_qzeros_format", 1)

    def _load_target_qzeros_format(self) -> int:
        """Layout this module's kernel decodes once the load completes.

        ``_qzeros_format`` starts as a constructor placeholder (v1) and only
        records a real layout after :meth:`qzero_format` resolves it (packing,
        loading, or an explicit conversion). A ``REQUIRES_FORMAT_V2`` kernel
        decodes v2 even while that placeholder still says v1, so a copied v1
        marker must be converted instead of being treated as an exact match
        (issue #4377). The planar ``gptq_p`` layout also stores logical words
        for every kernel that supports it. An established v1 layout is left
        alone: the public ``convert_gptq_v2_to_v1_format`` path deliberately
        holds v1 words.
        """

        runtime_format = self._runtime_qzeros_format()
        if (
            runtime_format == 1
            and not getattr(self, "_qzeros_format_established", False)
            and (
                getattr(self, "REQUIRES_FORMAT_V2", False)
                # The planar ``gptq_p`` words are logical for every kernel that
                # supports the format, independent of REQUIRES_FORMAT_V2.
                or getattr(self, "format", None) == FORMAT.GPTQ_P
            )
        ):
            return 2
        return runtime_format

    def qzero_format(self, format: int = None) -> int:
        if format is None:
            return self._runtime_qzeros_format()

        if format not in [1, 2]:
            raise ValueError("Unsupported qzero format. Only 1 and 2 are supported.")

        self._qzeros_format = format
        self._qzeros_format_established = True
        # Keep the persistent marker in sync with the words actually held by the
        # live buffers. a sharded ``load_state_dict`` builds its load dict from
        # these buffers, so a stale placeholder would label v2 words as v1 and make
        # ``_load_from_state_dict`` convert them a second time.
        marker = self._buffers.get(QZEROS_FORMAT_BUFFER)
        if isinstance(marker, t.Tensor) and marker.numel() == 1:
            if marker.is_inference():
                # A module built inside ``torch.inference_mode()`` owns an
                # inference marker. Replace it with a normal tensor so packing
                # can keep the persistent checkpoint marker in sync (#5814).
                with t.inference_mode(False):
                    marker = marker.clone()
                self.register_buffer(QZEROS_FORMAT_BUFFER, marker)
            marker.fill_(format)
        return self._qzeros_format

    def _emitted_qzeros_format(self) -> int:
        """Qzero word layout that :meth:`_save_to_state_dict` writes.

        A checkpoint-layout marker wins over the runtime layout because
        :meth:`_write_checkpoint_layout_qzeros` converts the emitted words to
        the on-disk convention. Without a marker the live words are emitted
        unchanged, so their layout is ``_qzeros_format``.
        """

        checkpoint_format = self._checkpoint_qzeros_format()
        layout = checkpoint_qzeros_layout(checkpoint_format)
        if layout is not None:
            return layout
        return int(self._runtime_qzeros_format())

    def _checkpoint_qzeros_format(self):
        """The qzero convention this module writes to a checkpoint.

        The loader records the layout of the file it read in
        ``_checkpoint_format_on_disk``. A module that was never loaded from disk
        (a freshly quantized layer, or an export shell) has no such record, so
        the format it was constructed for is the convention it writes. Both
        ``checkpoint_layout_qzeros`` and the emitted layout code read this one
        helper, so the words and their label cannot disagree.
        """

        recorded = getattr(self, "_checkpoint_format_on_disk", None)
        if recorded is not None:
            return recorded
        return getattr(self, "format", None)

    def _emitted_layout_code(self) -> int:
        """Value written to the ``qzeros_format`` buffer for this state dict.

        GPTQ additionally distinguishes the v1 and v2 checkpoint conventions.
        """

        if self._is_runtime_layout():
            # A kernel-private layout that has no inverse is not a checkpoint.
            # The code lets a reload fail loudly even when the caller saved the
            # tensors without going through a refusing writer.
            return 0
        return self._emitted_qzeros_format()

    def _write_state_dict_layout_metadata(self, destination, prefix: str) -> None:
        """Record the emitted qzeros layout in the state dict.

        A state dict can be copied between models loaded from different on-disk
        formats (v1 ``gptq`` vs ``gptq_v2``). The receiving module cannot infer
        the source layout from its own ``_checkpoint_format_on_disk``, so the
        words must describe themselves.

        This is the human-readable mirror of the ``qzeros_format`` buffer,
        which is the authoritative carrier because it survives safetensors and
        plain dict copies (see ``_write_state_dict_layout_marker``). Keeping the
        metadata entry lets a state dict written by an earlier release still be
        read correctly.
        """

        code = self._emitted_layout_code()
        metadata = getattr(destination, "_metadata", None)
        qzeros = destination.get(prefix + "qzeros")
        if metadata is None or not isinstance(qzeros, t.Tensor) or qzeros.numel() == 0:
            return
        metadata.setdefault(prefix[:-1], {})["qzeros_format"] = code

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # ``PackedGroupedQuantLinear`` already emitted the fused-train snapshot,
        # which replaces the transformed CPU int4pack operands.
        super()._save_to_state_dict(destination, prefix, keep_vars)
        self._write_checkpoint_layout_qzeros(destination, prefix)
        self._write_state_dict_layout_metadata(destination, prefix)
        if getattr(self, "_HF_DEFER_SYM_QZEROS", False):
            # The HF bridge regenerates a symmetric ``qzeros`` from its
            # constant after loading (the checkpoint tensor is redundant and
            # may use the legacy floor width). Hide it from the expected-key
            # set so Transformers' core loader does not compare shapes.
            from ...utils.checkpoint_state import is_checkpoint_serialization

            if not is_checkpoint_serialization():
                destination.pop(prefix + "qzeros", None)

    def checkpoint_layout_qzeros(self, qzeros=None) -> t.Tensor | None:
        """Return qzeros converted to the checkpoint layout, or ``None``.

        The live buffer is never mutated. A kernel that requires the v2 runtime
        layout keeps its logical zero points in memory, while the checkpoint
        (``_checkpoint_format_on_disk``) stores the v1 ``zero - 1`` convention.
        Serialization surfaces call this and write the returned copy, so the
        in-memory module and the on-disk file can differ without either one
        misreading the other's words.
        """

        if qzeros is None:
            qzeros = getattr(self, "qzeros", None)
        if qzeros is None or qzeros.numel() == 0:
            return None

        checkpoint_format = self._checkpoint_qzeros_format()
        if checkpoint_format is None:
            return None
        runtime_format = self._runtime_qzeros_format()
        checkpoint_layout = checkpoint_qzeros_layout(checkpoint_format)
        planar = bool(getattr(self, "planar", False))
        if runtime_format == 2 and checkpoint_layout == 1:
            from ...utils.model_dequant import _revert_gptq_v1_qzeros_correction

            return _revert_gptq_v1_qzeros_correction(
                qzeros, self.bits, planar=planar,
            )
        if runtime_format == 1 and checkpoint_layout == 2:
            from ...utils.model_dequant import _correct_gptq_v1_qzeros

            return _correct_gptq_v1_qzeros(
                qzeros, self.bits, planar=planar,
            )
        return None

    def _write_checkpoint_layout_qzeros(self, destination, prefix: str) -> None:
        """Emit qzeros in the checkpoint's format, not the kernel's runtime one.

        Kernels that require v2 convert the loaded v1 words in place and keep
        ``_qzeros_format == 2``.  The loader records the on-disk layout in
        ``_checkpoint_format_on_disk``; ``transformers``' ``save_pretrained``
        serializes these live buffers directly, so writing them unchanged would
        mislabel v2 words as v1.
        """

        qzeros = destination.get(prefix + "qzeros")
        converted = self.checkpoint_layout_qzeros(qzeros)
        if converted is not None:
            destination[prefix + "qzeros"] = converted

    def _incoming_layout_code(self, state_dict, prefix: str, local_metadata) -> int | None:
        """Layout code carried by the incoming state dict, if any.

        The ``qzeros_format`` buffer is authoritative because it survives
        safetensors and plain dict copies; the per-module metadata entry is the
        fallback for state dicts produced by earlier releases.
        """

        if state_dict is not None:
            marker = state_dict.get(prefix + QZEROS_FORMAT_BUFFER)
            if isinstance(marker, t.Tensor) and marker.numel() == 1:
                return int(marker.reshape(-1)[0].item())
        if isinstance(local_metadata, dict):
            recorded = local_metadata.get("qzeros_format")
            if isinstance(recorded, int) and recorded in (0, 1, 2):
                return recorded
        return None

    def _incoming_qzeros_format(self, local_metadata) -> int | None:
        """Layout of the incoming qzeros words, or ``None`` when unknown.

        ``state_dict()`` records the layout per module, which is the only
        reliable source when a state dict is copied between models loaded from
        different on-disk formats. Checkpoints loaded from disk carry no such
        metadata, so fall back to the recorded on-disk format and finally to
        the format the module was constructed for.
        """

        if isinstance(local_metadata, dict):
            recorded = local_metadata.get("qzeros_format")
            if isinstance(recorded, int) and recorded in (1, 2):
                return int(recorded)

        layout = checkpoint_qzeros_layout(getattr(self, "_checkpoint_format_on_disk", None))
        if layout is not None:
            return layout
        layout = checkpoint_qzeros_layout(getattr(self, "format", None))
        if layout is not None:
            # An export shell being filled by the checkpoint loader, or a directly
            # constructed module. Keep the historical restore from the format
            # the module was built for; the caller owns any word conversion.
            return layout
        return None

    def _incoming_qzeros_is_live(self, state_dict, prefix: str) -> bool:
        """Whether the incoming words are the module's own live buffer.

        A sharded ``load_state_dict`` (Accelerate's former in-place
        load path) loads a sharded checkpoint by handing the module a dict in which every key missing from the current
        shard has been refilled from the module's own state. Those entries are
        the live tensors (or a view sharing their storage), not checkpoint
        words, so converting them again would shift every zero point once per
        shard (issue #4166). A real checkpoint tensor always has its own
        storage.

        Call this *before* ``super()._load_from_state_dict``. With
        ``assign=True`` the copy rebinds ``self.qzeros`` to the incoming
        tensor, after which every genuine checkpoint load aliases the live
        buffer and would be mistaken for a refill (issue #4304).
        """

        incoming = state_dict.get(prefix + "qzeros") if state_dict is not None else None
        live = getattr(self, "qzeros", None)
        if not isinstance(incoming, t.Tensor) or not isinstance(live, t.Tensor):
            return False
        if incoming is live:
            return True
        if incoming.device.type == "meta" or live.device.type == "meta":
            return False
        try:
            incoming_ptr = incoming.data_ptr()
            live_ptr = live.data_ptr()
            if incoming_ptr == 0 or live_ptr == 0:
                return False
            return (
                incoming_ptr == live_ptr
                and incoming.device == live.device
                and tuple(incoming.shape) == tuple(live.shape)
                and incoming.dtype == live.dtype
            )
        except RuntimeError:
            return False

    def _own_assigned_qzeros(self) -> None:
        """Give an assign-loaded ``qzeros`` buffer its own storage.

        ``load_state_dict(assign=True)`` rebinds ``self.qzeros`` to the caller's
        tensor. Both layout converters rewrite those words in place, so without
        this copy they mutate the caller's payload and a reused checkpoint gets
        converted a second time (#5805).
        """

        qzeros = getattr(self, "qzeros", None)
        if isinstance(qzeros, nn.Parameter):
            self.qzeros = nn.Parameter(
                qzeros.detach().clone(), requires_grad=qzeros.requires_grad,
            )
        elif isinstance(qzeros, t.Tensor):
            self.qzeros = qzeros.clone()

    def _restore_qzeros_format(
        self, incoming_format: int, *, assign: bool = False, module_name: Optional[str] = None,
    ) -> None:
        """Convert the copied qzeros words to this kernel's runtime layout."""

        logical_layout = getattr(self, "REQUIRES_FORMAT_V2", False) or (
            getattr(self, "format", None) == FORMAT.GPTQ_P
        )
        self._qzeros_format_established = True
        if incoming_format == 1:
            if logical_layout:
                # The checkpoint v1 convention stores `zero_point - 1`, but
                # this kernel decodes logical (v2) words. Convert the loaded
                # words in place so a `load_state_dict(state_dict())` round
                # trip keeps the same zero points.
                if assign:
                    self._own_assigned_qzeros()
                from ...utils.model import convert_gptq_v1_to_v2_format_module

                convert_gptq_v1_to_v2_format_module(self, module_name=module_name)
            else:
                self._qzeros_format = 1
            return

        if incoming_format == 2:
            if logical_layout:
                self._qzeros_format = 2
                return
            # A v2 source copied into a kernel that decodes v1 words. Marlin
            # drops qzeros during post_init, so only convert real words.
            if getattr(self, "qzeros", None) is not None and self.qzeros.numel() > 0:
                if assign:
                    self._own_assigned_qzeros()
                from ...utils.model import convert_gptq_v2_to_v1_format_module

                convert_gptq_v2_to_v1_format_module(self)
            self._qzeros_format = 1

    def _load_from_state_dict(self, *args, **kwargs):
        state_dict = args[0] if args else kwargs.get("state_dict")
        prefix = args[1] if len(args) > 1 else kwargs.get("prefix", "")
        local_metadata = args[2] if len(args) > 2 else kwargs.get("local_metadata", {})

        layout_code = self._incoming_layout_code(state_dict, prefix, local_metadata)
        assign = bool(kwargs.get("assign", False))
        if not assign and isinstance(local_metadata, dict):
            # Torch >= 2.5 forwards ``assign`` through ``local_metadata`` rather
            # than as a keyword argument to this hook.
            assign = bool(local_metadata.get("assign_to_params_buffers", False))
        # Decide before the copy whether the incoming words are the module's own
        # live buffer. ``assign=True`` rebinds ``self.qzeros`` to the incoming
        # tensor, so asking afterwards would label every genuine checkpoint
        # load as a loader refill and skip the v1->v2 conversion (#4304).
        incoming_qzeros_is_live = self._incoming_qzeros_is_live(state_dict, prefix)
        # ``PackedGroupedQuantLinear`` rejects a runtime-layout payload and
        # tolerates a missing layout marker before the copy.
        super()._load_from_state_dict(*args, **kwargs)

        if assign and state_dict is not None:
            # The same assignment aliases the layout marker. ``qzero_format()``
            # fills it in place during conversion, so own it before writing.
            marker_key = prefix + QZEROS_FORMAT_BUFFER
            if marker_key in state_dict:
                marker = self._buffers.get(QZEROS_FORMAT_BUFFER)
                if isinstance(marker, t.Tensor):
                    self._buffers[QZEROS_FORMAT_BUFFER] = marker.clone()

        # A partial load (for example a PEFT adapter) carries no qzeros. Leave
        # the runtime layout alone: relabelling the live v2 words as v1 would
        # make the next save emit them under the wrong checkpoint label.
        if state_dict is not None and (prefix + "qzeros") in state_dict:
            if layout_code in (1, 2):
                # The marker travels with the words it labels. When it already
                # matches this kernel's live layout the copy is a no-op, which
                # is what makes a repeated load idempotent. A fresh module only
                # holds the constructor placeholder, so even a matching marker
                # must resolve the label; ``_restore_qzeros_format`` leaves the
                # words untouched when no conversion is required.
                if (
                    layout_code != self._load_target_qzeros_format()
                    or not getattr(self, "_qzeros_format_established", False)
                ):
                    self._restore_qzeros_format(
                        layout_code, assign=assign, module_name=prefix.rstrip("."),
                    )
            elif layout_code == 0:
                # A runtime-layout payload; the receiver is in the same layout
                # or ``PackedGroupedQuantLinear`` already refused it above.
                pass
            elif not incoming_qzeros_is_live:
                incoming_format = self._incoming_qzeros_format(local_metadata)
                if incoming_format is not None:
                    self._restore_qzeros_format(
                        incoming_format, assign=assign, module_name=prefix.rstrip("."),
                    )
        # Derived packed layouts depend on both the loaded words and the
        # checkpoint format. Invalidate only after the format has been restored.
        self._clear_runtime_weight_cache()


class PackableQuantLinear(GPTQQuantLinear):
    def __init__(self, *args, enable_wf_unsqueeze: bool = False, **kwargs):
        self.enable_wf_unsqueeze = enable_wf_unsqueeze
        super().__init__(*args, **kwargs)

    def _ret_idx_is_identity(self) -> bool:
        """Whether the activation-reorder index is the identity permutation.

        ``ret_idx`` is derived from ``g_idx``; when ``g_idx`` is the canonical
        ``arange(total) // group_size`` (``desc_act=False``), the permutation
        is the identity and callers can skip both the gather and its copy.
        The answer is cached under the same key as ``ret_idx`` so repeated
        forwards stay O(1).

        Subclasses that reorder activations must implement ``_build_ret_idx``.

        The verdict is stored as a plain Python ``bool``: every caller uses it
        in an ``if``, and ``bool(tensor)`` would force a host read that a
        traced graph cannot perform. ``tensor_cache_key``
        (``is_inference``/``_version``/``data_ptr``) is a hard dynamo graph
        break as well, so a traced forward reads the verdict the eager warmup
        cached instead of re-keying the buffer.
        """
        cached = getattr(self, "_ret_idx_identity", None)
        if cached is not None:
            if dynamo_is_compiling():
                return cached
            if getattr(self, "_ret_idx_key", None) == tensor_cache_key(self.g_idx):
                return cached
        ret_idx = self._build_ret_idx()
        # ``torch.equal`` already returns a Python ``bool`` (it is not a
        # 0-dim tensor), so this stays host-side without a tensor ``__bool__``.
        identity = bool(
            t.equal(
                ret_idx,
                t.arange(ret_idx.numel(), dtype=ret_idx.dtype, device=ret_idx.device),
            )
        )
        self._ret_idx_identity = identity
        return identity

    def _wf_device(self):
        if hasattr(self, "g_idx") and self.g_idx is not None:
            return self.g_idx.device
        if hasattr(self, "qweight") and self.qweight is not None:
            return self.qweight.device
        raise RuntimeError(f"{self.__class__.__name__} cannot initialize wf buffers without qweight or g_idx.")

    def _has_packed_operands(self) -> bool:
        """Whether ``qweight``/``g_idx`` exist, even as meta offload placeholders."""

        return getattr(self, "qweight", None) is not None or getattr(self, "g_idx", None) is not None

    def _detach_wf_unsqueeze_buffers(self) -> dict:
        """Take the shift tables out of ``_buffers`` before ``_apply`` runs.

        ``_apply`` rewrites every buffer through ``fn``, so a device move, a
        dtype cast, or ``to_empty`` would otherwise decide their storage. They
        are derived metadata, not checkpoint state, so ``_apply`` reattaches or
        rebuilds them from the operands' final state instead.
        """

        detached = {}
        for name in ("wf_unsqueeze_zero", "wf_unsqueeze_neg_one"):
            tensor = self._buffers.pop(name, None)
            if tensor is not None:
                detached[name] = tensor
        return detached

    def _attach_wf_unsqueeze_buffers(self, buffers: dict) -> None:
        for name, tensor in buffers.items():
            self.register_buffer(name, tensor, persistent=False)

    def _init_wf_unsqueeze_buffers(self, force: bool = False):
        if not self.enable_wf_unsqueeze:
            return

        if (
            not force
            and getattr(self, "wf_unsqueeze_zero", None) is not None
            and getattr(self, "wf_unsqueeze_neg_one", None) is not None
        ):
            return

        if self.planar:
            # Planar dequantization unpacks bit planes directly and does not
            # use wf shift buffers.
            return

        device = self._wf_device()

        if device.type == "meta":
            # A disk offload replaces the packed leaves with meta placeholders
            # (#5788). Keep the live tables (or leave them absent) until the
            # operands are materialized; rebuilding them here would put the
            # derived metadata on meta, where the offload hook's detach cannot
            # restore it.
            return

        if self.bits in [2, 4, 8]:
            wf = t.tensor(list(range(0, self.pack_dtype_bits, self.bits)), dtype=t.int32).unsqueeze(0).to(
                device=device)
        elif self.bits == 3:
            wf = t.tensor(
                [
                    [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0],
                    [0, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31],
                    [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0],
                ],
                dtype=t.int32,
            ).reshape(1, 3, 12).to(device=device)
        else:
            raise NotImplementedError(f"{self.__class__.__name__} does not support wf unpack buffers for {self.bits}-bit weights.")

        wf_zero = wf.unsqueeze(0).to(device=device)
        wf_neg_one = wf.unsqueeze(-1).to(device=device)

        if "wf_unsqueeze_zero" not in self._buffers:
            self.register_buffer("wf_unsqueeze_zero", wf_zero, persistent=False)
        else:
            self.wf_unsqueeze_zero = wf_zero

        if "wf_unsqueeze_neg_one" not in self._buffers:
            self.register_buffer("wf_unsqueeze_neg_one", wf_neg_one, persistent=False)
        else:
            self.wf_unsqueeze_neg_one = wf_neg_one

    def _apply(self, fn, recurse=True):
        # ``wf_unsqueeze_*`` are non-persistent shift tables derived from
        # ``bits``/``pack_dtype``. Detach them before ``fn`` runs so a device
        # move cannot relocate them and ``to_empty`` cannot materialize them
        # from uninitialized storage, then rebuild them for the operands
        # ``fn`` just produced.
        detached = self._detach_wf_unsqueeze_buffers() if self.enable_wf_unsqueeze else {}
        try:
            result = super()._apply(fn, recurse=recurse)
        except Exception:
            self._attach_wf_unsqueeze_buffers(detached)
            raise
        if self.enable_wf_unsqueeze and not getattr(self, "planar", False):
            if self._has_packed_operands() and self._wf_device().type != "meta":
                self._init_wf_unsqueeze_buffers()
            else:
                # A disk offload replaces the packed leaves with meta
                # placeholders (#5788). The offload hook records the buffer names
                # when it attaches its hook and looks them up when detaching,
                # so keep the last live tables instead of rebuilding them from
                # the placeholder device; the decode path rebuilds them once
                # the operands are materialized.
                self._attach_wf_unsqueeze_buffers(detached)
        return result

    def post_init(self, **kwargs):
        # The shift tables are derived metadata, not checkpoint state.
        # Transformers can materialize their non-persistent slots with
        # `empty_like` before this runs, so rebuild them from the assigned
        # operands instead of trusting an existing value (issue #5843).
        self._init_wf_unsqueeze_buffers(force=True)
        super().post_init(**kwargs)

    def list_buffers(self):
        buf = super().list_buffers()
        if hasattr(self, "wf_unsqueeze_zero") and self.wf_unsqueeze_zero is not None:
            buf.append(self.wf_unsqueeze_zero)
        if hasattr(self, "wf_unsqueeze_neg_one") and self.wf_unsqueeze_neg_one is not None:
            buf.append(self.wf_unsqueeze_neg_one)
        return buf

    def unpack_zero_points(self) -> t.Tensor:
        """Decode the packed zero points to `[num_groups, out_features]` codes.

        This is the single owner of the zero-point layout for every GPTQ width
        and format, including the continuous 3-bit (10-1-10-1-10) words and the
        split-plane `gptq_p` words. The decoded table is metadata: it is small
        (groups x out features) and may be cached, unlike unpacked weights.
        """
        if self.planar:
            return planar_unpack_cols(self.qzeros, self.bits).reshape(self.scales.shape)

        self._init_wf_unsqueeze_buffers()
        wf_zero = getattr(self, "wf_unsqueeze_zero", None)
        if wf_zero is None:
            raise RuntimeError(
                f"{self.__class__.__name__} requires wf unpack buffers for dequantization. "
                "Enable `enable_wf_unsqueeze` and call post_init()."
            )

        if self.bits in [2, 4, 8]:
            return unpack_qzero_lanes(
                self.qzeros,
                wf_zero,
                pack_factor=self.pack_factor,
                maxq=self.maxq,
                dtype=self.dequant_dtype,
                out_features=self.scales.shape[1],
            )

        if self.bits != 3:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not unpack zero points for {self.bits}-bit weights."
            )

        zeros = self.qzeros.reshape(self.qzeros.shape[0], self.qzeros.shape[1] // 3, 3, 1).expand(
            -1, -1, -1, 12
        )
        zeros = _torch_right_shift(zeros, wf_zero)  # self.wf.unsqueeze(0)
        zeros[:, :, 0, 10] = (zeros[:, :, 0, 10] & 0x3) | (_torch_left_shift(zeros[:, :, 1, 0], 2) & 0x4)
        zeros[:, :, 1, 11] = (zeros[:, :, 1, 11] & 0x1) | (_torch_left_shift(zeros[:, :, 2, 0], 1) & 0x6)
        zeros = zeros & 0x7
        return t.cat(
            [zeros[:, :, 0, :11], zeros[:, :, 1, 1:12], zeros[:, :, 2, 1:11]],
            dim=2,
        ).reshape(self.scales.shape)

    def _unpack_weight_codes(
        self,
        columns: tuple[int, int] | None = None,
    ) -> t.Tensor:
        """Unpack the integer weight codes without applying scales or zeros.

        ``columns`` restricts the unpack to ``qweight[:, start:stop]`` so a
        tiled decoder only materializes the output columns it is about to
        consume. Rows still cover every input feature; the caller slices them
        when a partial final packing word overhangs ``in_features``.
        """

        if self.planar:
            packed = self.qweight if columns is None else self.qweight[:, columns[0]:columns[1]]
            return planar_unpack_rows(packed, self.bits)

        qweight = self.qweight if columns is None else self.qweight[:, columns[0]:columns[1]]
        wf_neg_one = getattr(self, "wf_unsqueeze_neg_one", None)
        if wf_neg_one is None:
            raise RuntimeError(
                f"{self.__class__.__name__} requires wf unpack buffers for dequantization. "
                "Enable `enable_wf_unsqueeze` and call post_init()."
            )

        if self.bits in [2, 4, 8]:
            weight = t.bitwise_and(
                _torch_right_shift(
                    t.unsqueeze(qweight, 1).expand(-1, self.pack_factor, -1),
                    wf_neg_one  # self.wf.unsqueeze(-1)
                ).to(self.dequant_dtype),
                self.maxq
            )
        elif self.bits == 3:
            weight = qweight.reshape(qweight.shape[0] // 3, 3, 1, qweight.shape[1]).expand(
                -1, -1, 12, -1
            )
            weight = _torch_right_shift(weight, wf_neg_one) & 0x7  # self.wf.unsqueeze(-1)
            weight[:, 0, 10] = (weight[:, 0, 10] & 0x3) | (_torch_left_shift(weight[:, 1, 0], 2) & 0x4)
            weight[:, 1, 11] = (weight[:, 1, 11] & 0x1) | (_torch_left_shift(weight[:, 2, 0], 1) & 0x6)
            weight = weight & 0x7
            weight = t.cat([weight[:, 0, :11], weight[:, 1, 1:12], weight[:, 2, 1:11]], dim=1)
        else:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not unpack {self.bits}-bit weights."
            )
        return weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])

    def dequantize_weight(self, num_itr: int = 1, dtype: t.dtype | None = None):
        zeros = self.unpack_zero_points()
        weight = self._unpack_weight_codes()
        return self._dequantize_from_codes(weight, zeros, num_itr=num_itr, dtype=dtype)

    def _dequantize_from_codes(
        self,
        weight: t.Tensor,
        zeros: t.Tensor,
        num_itr: int = 1,
        dtype: t.dtype | None = None,
    ):
        # Packed words may contain zero-filled tail codes when an embedding
        # vocabulary is not divisible by the packing width. The runtime
        # embedding contract remains the original vocabulary size.
        if weight.shape[0] > self.in_features:
            weight = weight[:self.in_features]
        # Decode in a dtype that holds every decoded weight: a half-precision
        # scale can overflow before the caller widens the result (#5577). The
        # narrow path is unchanged when the stored scales already fit.
        if dtype is None:
            dtype = decode_dtype_for_scales(self.scales, self.bits)
        wide = dtype != self.scales.dtype
        scales = self.scales.to(dtype) if wide else self.scales
        if wide:
            zeros = zeros.to(dtype)
        if num_itr == 1:
            idx = self.g_idx.long()
            weight_i = weight.to(dtype) if wide else weight
            weights = scales[idx] * (weight_i - zeros[idx])
        else:
            num_dim = self.g_idx.shape[0] // num_itr
            out_dim = weight.shape[1] // num_itr
            weights = []
            for i in range(num_itr):
                row_start = i * num_dim
                row_end = (i + 1) * num_dim
                col_start = i * out_dim
                col_end = (i + 1) * out_dim if i < (num_itr - 1) else weight.shape[1]

                scale_i = scales[:, col_start:col_end]
                weight_i = weight[row_start:row_end, col_start:col_end]
                if wide:
                    weight_i = weight_i.to(dtype)
                zeros_i = zeros[:, col_start:col_end]
                g_idx_i = self.g_idx[row_start:row_end].long()
                weights.append(scale_i[g_idx_i] * (weight_i - zeros_i[g_idx_i]))
            weights = t.cat(weights, dim=1)

        return weights

    def _affine_scales_for_storage(
        self, scales: t.Tensor, zeros: t.Tensor, *, weight_dtype: t.dtype,
    ) -> t.Tensor:
        """Cast GPTQ scales and repair FP16 overflow introduced by that cast.

        For FP16 replay, preserve every code magnitude that rounded to finite on
        the supplied asymmetric grid. Wider replay can use legitimately wide
        codes, so only repair it when the whole grid originally fit FP16.
        """
        stored = _scales_for_storage(scales, name=f"{self.name}.scales")
        # Other formats can reuse the word layout while applying more scales
        # before the decoded weight is narrowed (e.g. SINQ column scales).
        if self.sym or scales.dtype == t.float16 or (self.format or FORMAT.GPTQ) not in GPTQ_EXPORT_FORMATS:
            return stored

        factor = t.maximum(zeros, self.maxq - zeros)
        if weight_dtype == t.float16:
            # A bounded fit can exclude the nominal endpoint while using an
            # interior code right at the FP16 limit. Bound the factor by the
            # largest code whose reconstruction is finite on the supplied grid,
            # matching the quantizer's code bound.
            first_limit = finite_grid_steps(scales, t.finfo(t.float16).max)
            factor = t.minimum(factor, first_limit)
        fits_before_rounding = t.isfinite((scales * factor).to(t.float16))
        overflows_after_rounding = ~t.isfinite(stored * factor.to(t.float16))
        # The cast rounded up across the bound, so the previous FP16 value is
        # the largest safe scale. These scales are normal. Subtracting half the
        # relative FP16 spacing rounds to the predecessor within a binade and
        # lands exactly on it at a power of two.
        previous = stored - stored * (t.finfo(t.float16).eps / 2)
        return t.where(fits_before_rounding & overflows_after_rounding, previous, stored)

    def _register_pack_g_idx(self, g_idx: t.Tensor) -> None:
        """Register the group map as the first buffer written by a packer."""
        self.register_buffer("g_idx", g_idx)

    def _validate_explicit_codes_inputs(
        self,
        linear: nn.Module,
        *,
        scales: t.Tensor,
        zeros: t.Tensor,
        g_idx: t.Tensor,
        codes: t.Tensor,
    ):
        """Validate explicit GPTQ codes and logical affine metadata.

        The source weight is consulted only for its dtype so the FP16 scale
        storage path matches the normal GPTQ packers. Its values never derive
        or alter the supplied codes.
        """

        if isinstance(linear, nn.Embedding):
            raise ValueError("explicit-codes packing does not support embedding layers")
        weight = getattr(linear, "weight", None)
        if not isinstance(weight, t.Tensor):
            raise ValueError(
                "explicit-codes packing requires a linear layer with a tensor weight "
                "for storage dtype bounds"
            )
        weight_dtype = weight.dtype

        if not isinstance(codes, t.Tensor):
            raise TypeError("codes must be a torch.Tensor")
        if codes.dtype not in (t.int32, t.int64):
            raise ValueError(f"codes must have dtype int32 or int64, got {codes.dtype}")
        expected_codes = (int(self.out_features), int(self.in_features))
        if codes.ndim != 2 or tuple(codes.shape) != expected_codes:
            raise ValueError(
                f"codes must have shape {expected_codes} in [out, in] order, "
                f"got {tuple(codes.shape)}"
            )
        codes_cpu = to_cpu(codes.detach())
        maxq = int(self.maxq)
        if codes_cpu.numel() and (
            bool((codes_cpu < 0).any()) or bool((codes_cpu > maxq).any())
        ):
            raise ValueError(f"codes must be integers in [0, {maxq}]")

        if not isinstance(scales, t.Tensor) or not isinstance(zeros, t.Tensor):
            raise TypeError("scales and zeros must be torch.Tensor instances")
        group_size = int(getattr(self, "group_size", self.in_features) or self.in_features)
        if group_size <= 0:
            group_size = int(self.in_features)
        groups = (int(self.in_features) + group_size - 1) // group_size
        expected_table = (int(self.out_features), groups)
        if scales.ndim != 2 or tuple(scales.shape) != expected_table:
            raise ValueError(
                f"scales must have shape {expected_table} in [out, groups] order, "
                f"got {tuple(scales.shape)}"
            )
        if scales.dtype not in (t.float32, t.float16):
            raise ValueError(
                f"scales must have dtype float32 or float16, got {scales.dtype}"
            )
        if zeros.ndim != 2 or tuple(zeros.shape) != expected_table:
            raise ValueError(
                f"zeros must have shape {expected_table} in [out, groups] order, "
                f"got {tuple(zeros.shape)}"
            )
        zero_dtype = zeros.dtype
        integer_zero_dtypes = (
            t.int8, t.int16, t.int32, t.int64,
            t.uint8, t.uint16, t.uint32, t.uint64,
        )
        if (
            zero_dtype == t.bool
            or zero_dtype.is_complex
            or not (zero_dtype.is_floating_point or zero_dtype in integer_zero_dtypes)
        ):
            raise ValueError(
                f"zeros must have an integer or real floating dtype, got {zero_dtype}"
            )

        if not isinstance(g_idx, t.Tensor):
            raise TypeError("g_idx must be a torch.Tensor")
        if g_idx.ndim != 1 or g_idx.numel() != int(self.in_features):
            raise ValueError(
                f"g_idx must be one-dimensional with length {int(self.in_features)}, "
                f"got shape {tuple(g_idx.shape)}"
            )
        g_dtype = g_idx.dtype
        integer_g_dtypes = (
            t.int8, t.int16, t.int32, t.int64,
            t.uint8, t.uint16, t.uint32, t.uint64,
        )
        if g_dtype == t.bool or g_dtype.is_complex or g_dtype not in integer_g_dtypes:
            raise ValueError(f"g_idx must have an integer dtype, got {g_dtype}")

        g_long = to_cpu(g_idx.detach(), dtype=t.int64)
        # Values above INT64_MAX wrap negative on the uint64-to-int64 cast.
        min_group = 0 if g_dtype == t.uint64 else -groups
        if bool(((g_long < min_group) | (g_long >= groups)).any()):
            raise ValueError(f"g_idx values must be in [{min_group}, {groups - 1}]")
        g_idx_cpu = g_long.to(dtype=t.int32)

        scales_storage = to_cpu(scales.detach()).T.contiguous()
        scales_g = to_cpu(scales.detach(), dtype=t.float32).T.contiguous()
        # Preserve float64 zero points until validation so narrowing cannot
        # turn a fractional input into an integer.
        zero_work_dtype = t.float64 if zero_dtype == t.float64 else t.float32
        zeros_g = to_cpu(zeros.detach(), dtype=zero_work_dtype).T.contiguous()
        _validate_pack_affine(scales_g, zeros_g, maxq=maxq)
        zeros_g = zeros_g.to(dtype=t.float32)

        if self.pack_dtype not in (t.int8, t.int16, t.int32):
            raise NotImplementedError(
                f"explicit-codes packing supports int8/int16/int32 words, got {self.pack_dtype}"
            )
        if self.bits not in (2, 3, 4, 8) and not (
            self.planar and self.bits in (5, 6, 7)
        ):
            raise NotImplementedError(f"explicit-codes packing does not support bits={self.bits}")
        if (self.planar or self.bits == 3) and self.pack_dtype != t.int32:
            raise NotImplementedError(
                f"{'planar ' if self.planar else ''}{self.bits}-bit packing requires "
                "torch.int32 packed words"
            )
        if self.planar or self.bits == 3:
            for dim_name, dim in (
                ("in_features", self.in_features),
                ("out_features", self.out_features),
            ):
                if dim % 32 != 0:
                    raise ValueError(
                        f"{'planar' if self.planar else '3-bit'} packing requires "
                        f"{dim_name} divisible by 32, got {dim_name}={dim}"
                    )

        return scales_storage, zeros_g, g_idx_cpu, codes_cpu, weight_dtype

    @t.no_grad()
    @t.inference_mode(False)
    def pack_with_codes(
        self,
        linear: nn.Module,
        *,
        scales: t.Tensor,
        zeros: t.Tensor,
        g_idx: t.Tensor,
        codes: t.Tensor,
    ) -> None:
        """Pack explicit integer codes without re-encoding the source weight.

        ``codes`` are in logical ``[out_features, in_features]`` order. The
        supplied scales, zero points, and group map are stored exactly as the
        normal GPTQ packers store them, including logical (v2) ``qzeros``.
        """

        if isinstance(linear, nn.Embedding):
            raise ValueError("pack_with_codes does not support embedding layers")
        module_format = getattr(self, "format", None)
        if module_format not in (None, FORMAT.GPTQ, FORMAT.GPTQ_V2, FORMAT.GPTQ_P):
            raise NotImplementedError(
                f"{type(self).__name__} explicit-codes packing requires a GPTQ layout, "
                f"got format={module_format!r}"
            )
        if (
            self.pack_dtype_bits == 32
            and self.in_features % 32 == 0
            and self.out_features % 32 == 0
        ):
            self.pack_block(
                linear,
                scales,
                zeros,
                g_idx,
                codes=codes,
            )
        else:
            self.pack_original(
                linear,
                scales,
                zeros,
                g_idx,
                codes=codes,
            )

    # FIXME, optimum needs call pack(), we need to remove it
    def pack(
            self,
            linear: nn.Module,
            scales: t.Tensor,
            zeros: t.Tensor,
            g_idx: t.Tensor,
            block_in: int = 8192,
            workers: int = 1,
    ):
        self.pack_block(linear, scales, zeros, g_idx, block_in, workers)

    @t.no_grad()
    @t.inference_mode(False)
    def pack_block(
            self,
            linear: nn.Module,
            scales: t.Tensor,
            zeros: t.Tensor,
            g_idx: t.Tensor,
            block_in: int = 8192,
            workers: int = 1,
            codes: Optional[t.Tensor] = None,
    ):
        """
        Parallel qweight pack on CPU (threaded over input blocks).

        - qweight: streamed in 32-aligned blocks; each block packed by a worker into
          non-overlapping rows of the preallocated output tensor (no locks).
        - qzeros: same bit layout as the original NumPy packer, computed with Torch
          int64 words and narrowed once, so no NumPy is required.
        - math done on CPU; no .numpy() round trips.

        Args:
          block_in: number of input channels per task (must be multiple of 32).
          workers:  number of worker threads (1 -> single-thread).
        """

        # Embeddings pack along their vocabulary axis, which is the transpose of
        # this packer's layout. Reject them before touching ``.bias`` so callers
        # take their documented ValueError fallback instead of dying on an
        # nn.Embedding that has no bias attribute (#5381).
        if isinstance(linear, nn.Embedding):
            raise ValueError("pack_block does not support embedding layers")

        # Block packing writes 32-bit storage words only. Reject narrow words
        # before mutating module state so callers take their documented
        # ValueError fallback to ``pack_original`` (#5806).
        word_bits = int(self.pack_dtype_bits)
        if word_bits != 32:
            raise ValueError(
                "pack_block requires 32-bit packing words; "
                f"got {word_bits}-bit words. Use pack_original for narrower words."
            )

        codes_cpu = None
        if codes is not None:
            scales, zeros, g_idx, codes_cpu, weight_dtype = (
                self._validate_explicit_codes_inputs(
                    linear,
                    scales=scales,
                    zeros=zeros,
                    g_idx=g_idx,
                    codes=codes,
                )
            )
            stored_scales = self._affine_scales_for_storage(
                scales, zeros, weight_dtype=weight_dtype
            )
            scale_zeros = None
            out_features = int(self.out_features)
            in_features = int(self.in_features)
        else:
            # Validate the FP32 operands and FP16 storage before publishing either.
            scales = scales.T.to(t.float32).contiguous()  # [G, out]
            zeros = zeros.T.to(t.float32).contiguous()  # [G, out]
            _validate_pack_affine(scales, zeros, maxq=self.maxq)
            # Recover codes from the supplied grid. Only the stored scale is repaired.
            stored_scales = self._affine_scales_for_storage(
                scales, zeros, weight_dtype=linear.weight.dtype
            )
            scale_zeros = zeros * scales

            # ---------- normalize weight to [out, in] (same as your code) ----------
            W = linear.weight.detach()
            if isinstance(linear, _ConvNd):
                W = W.flatten(1)
            if is_transformers_conv1d(linear):
                W = W.T
            W = to_cpu(W)
            try:
                # A loader can hand us a weight whose storage was created under
                # ``inference_mode()`` (so it has no version counter) while the
                # tensor itself is not flagged as an inference tensor. Slicing such
                # a tensor raises "Inference tensors do not track version counter"
                # on recent Torch, so materialize one that follows the active mode.
                W._version
            except RuntimeError:
                W = W.clone()
            out_features, in_features = W.shape

        num_groups = scales.shape[0]

        # ---------- g_idx buffer ----------
        if g_idx.numel() != in_features:
            raise ValueError(f"g_idx length {g_idx.numel()} != in_features {in_features}")
        g_idx = to_cpu(g_idx)
        self._register_pack_g_idx(g_idx)

        # small buffers
        self.register_buffer("scales", stored_scales)
        bias = getattr(linear, "bias", None)
        if bias is not None:
            self.register_buffer("bias", to_cpu(bias.detach()))
        elif not hasattr(self, "bias"):
            self.bias = None

        # ---------- constants ----------
        bits = int(self.bits)  # 2,3,4,8
        if (in_features % word_bits) != 0:
            raise ValueError("in_features must be divisible by 32")
        if (out_features % word_bits) != 0:
            raise ValueError(
                "pack_block extension requires out_features to be divisible by 32"
            )

        planar = self.planar

        # NOTE: pack_factor is only meaningful for {2,4,8}. There is NO integer pack_factor for 3-bit.
        if bits in (2, 4, 8):
            pack_factor = word_bits // bits  # 16, 8, 4 respectively
            # If the instance carries a different pack_factor, ignore it for safety.
        elif bits == 3 and not planar:
            pack_factor = None  # sentinel: use the 10-1-10-1-10 scheme
        elif planar:
            pack_factor = None  # sentinel: use split-plane packing
        else:
            raise NotImplementedError(f"Unsupported bits={bits}")

        # ---------- qweight allocation (storage dtype = int32) ----------
        OUT_DTYPE = self.pack_dtype  # should be torch.int32 per your dtype table
        if OUT_DTYPE != t.int32:
            raise ValueError("pack_block() expects self.pack_dtype == torch.int32 for 32-bit words.")

        # rows = (in // 32) * bits for every supported layout
        rows_per_group = bits
        qweight_rows = (in_features // word_bits) * rows_per_group
        qweight = t.empty((qweight_rows, out_features), dtype=OUT_DTYPE, device="cpu")

        # ---------- precompute shifts for 2/4/8-bit vectorized packing ----------
        if bits in (2, 4, 8):
            shifts_pf64 = _pack_shifts(bits, pack_factor)

        # ---------- thread task: process a single [i0,i1) block ----------
        # Cap the block by an element budget: the quant math transient, the
        # int32 codes and the pack view are all [block_in, out_features], so a
        # wide matrix must not force a whole-matrix block. Blocks partition the
        # input axis only and every block ends on a packing-word boundary, so
        # the packed words do not depend on the block size.
        block_in = _pack_block_block_in(out_features, block_in, word_bits)

        @t.inference_mode()
        def _pack_block_code_rows(i0: int, int_block: t.Tensor):
            """Pack ``int_block`` (``[blk, out]`` codes) into its qweight rows.

            Every supported layout packs whole 32-input groups, so the whole
            block is packed by one vectorized shift/reduce instead of ``bits``
            small dispatch chains per 32-row group.
            """
            dst_rows = (i0 // word_bits) * rows_per_group
            if bits in (2, 4, 8):
                packed = _pack_codes_to_words(int_block, pack_factor, word_bits, shifts_pf64)
            elif bits == 3 and not planar:
                packed = _pack_rows_3(int_block)
            elif planar:
                packed = planar_pack_rows(int_block, bits)
            else:
                raise NotImplementedError(f"Unsupported bits={bits}")
            qweight[dst_rows:dst_rows + packed.shape[0]] = packed

        @t.inference_mode()
        def _process_block(i0: int, i1: int):
            blk = i1 - i0
            if codes_cpu is not None:
                int_block = codes_cpu[:, i0:i1].T.to(dtype=t.int32).contiguous()
                _pack_block_code_rows(i0, int_block)
                del int_block
                return

            # select group rows for these inputs from [G, out] -> [blk, out]
            gsel = g_idx[i0:i1].to(dtype=t.int64, copy=False)  # [blk]
            if gsel.numel() == 0:
                return

            neg_mask = gsel < 0
            if neg_mask.any():
                gsel = gsel.clone()
                gsel[neg_mask] += num_groups

            gsel_max = int(gsel.max().item())
            gsel_min = int(gsel.min().item())
            if gsel_min < 0 or gsel_max >= num_groups:
                raise IndexError(
                    f"pack_block: g_idx values out of range after normalization (min={gsel_min}, max={gsel_max}, groups={num_groups})."
                )

            # int_block = round((W + scale_zeros[g_idx]^T) / scales[g_idx]^T)
            # Quantize directly in the [blk, out] layout the packer consumes:
            # the transpose happens once on the fp16 weight instead of on the
            # larger fp32 intermediate. `copy_` always allocates, so an fp32
            # caller weight is never mutated by the in-place math below.
            int_block = t.empty((blk, out_features), dtype=t.float32)  # [blk, out]
            int_block.copy_(W[:, i0:i1].T)
            int_block += scale_zeros.index_select(0, gsel)
            int_block /= scales.index_select(0, gsel)
            int_block.round_()
            # Values that drift outside the representable range must saturate.
            # Bit-packing an unchecked value wraps it modulo 2**bits and turns
            # a small reconstruction error into a full-range weight error.
            int_block.clamp_(0, self.maxq)
            int_block = int_block.to(t.int32)  # [blk, out]

            _pack_block_code_rows(i0, int_block)

            # free temps
            del gsel, int_block

        # ---------- schedule blocks across a thread pool ----------
        starts = list(range(0, in_features, block_in))
        ranges = [(i0, min(i0 + block_in, in_features)) for i0 in starts]

        total_blocks = len(ranges)
        # Each block writes a disjoint row range of the preallocated qweight and
        # only reads the shared W/scales/zeros tensors, so blocks can run on a
        # thread pool. The pool size is the caller's ``workers`` argument (from
        # the packing config), never an environment variable.
        workers_eff = max(1, min(int(workers or 1), total_blocks))
        if workers_eff == 1:
            for i0, i1 in ranges:
                _process_block(i0, i1)
        else:
            with ThreadPoolExecutor(max_workers=workers_eff, thread_name_prefix="pack qweight") as ex:
                futs = [ex.submit(_process_block, i0, i1) for (i0, i1) in ranges]
                for f in futs:
                    f.result()

        # ---------- qzeros ----------
        # Pack directly in int32 words. A left shift of a signed int32 wraps
        # exactly like the NumPy uint32 path this replaces, so no wider
        # intermediate (and no extra copy) is needed.
        zeros_cpu = to_cpu(zeros.detach(), dtype=t.int32)  # [G, out]

        if bits in [2, 4, 8]:
            pf = (32 // bits)  # compute locally to avoid relying on attribute
            if zeros_cpu.shape[1] % pf == 0:
                qzeros = _pack_code_cols_2_4_8(zeros_cpu, bits, pf)
            else:
                qzeros = t.zeros(
                    (zeros_cpu.shape[0], (zeros_cpu.shape[1] // self.pack_dtype_bits) * bits),
                    dtype=t.int32,
                )
                for col in range(qzeros.shape[1]):
                    base = col * pf
                    for j in range(pf):
                        qzeros[:, col] |= zeros_cpu[:, base + j] << (bits * j)
        elif bits == 3 and not planar:
            if zeros_cpu.shape[1] % 32 == 0:
                qzeros = _pack_code_cols_3(zeros_cpu)
            else:
                qzeros = t.zeros(
                    (zeros_cpu.shape[0], (zeros_cpu.shape[1] // self.pack_dtype_bits) * bits),
                    dtype=t.int32,
                )
                i = 0
                col = 0
                while col < qzeros.shape[1]:
                    for j in range(i, i + 10):
                        qzeros[:, col] |= zeros_cpu[:, j] << (3 * (j - i))
                    i += 10
                    qzeros[:, col] |= zeros_cpu[:, i] << 30
                    col += 1
                    qzeros[:, col] |= (zeros_cpu[:, i] >> 2) & 1
                    i += 1
                    for j in range(i, i + 10):
                        qzeros[:, col] |= zeros_cpu[:, j] << (3 * (j - i) + 1)
                    i += 10
                    qzeros[:, col] |= zeros_cpu[:, i] << 31
                    col += 1
                    qzeros[:, col] |= (zeros_cpu[:, i] >> 1) & 0x3
                    i += 1
                    for j in range(i, i + 10):
                        qzeros[:, col] |= zeros_cpu[:, j] << (3 * (j - i) + 2)
                    i += 10
                    col += 1
        elif planar:
            qzeros = planar_pack_cols(zeros_cpu, bits)
        else:
            raise NotImplementedError(f"Unsupported bits={bits}")

        # ---------- register buffers ----------
        self.register_buffer("qweight", qweight.to(dtype=self.pack_dtype))
        self.register_buffer("qzeros", qzeros.to(dtype=self.pack_dtype))
        # Every raw GPTQ packer writes logical (v2) zero points. Record that
        # layout here so a direct ``pack()`` caller does not serialize the
        # words under the constructor's v1 label (issue #4167).
        self.qzero_format(format=2)

    @t.no_grad()
    @t.inference_mode(False)
    def pack_gpu(
        self,
        linear: nn.Module,
        scales: t.Tensor,
        zeros: t.Tensor,
        g_idx: t.Tensor,
        *,
        block_in: int = 8192,
        device: Optional[t.device] = None,
    ):
        """Pack quantized weights using CUDA kernels."""

        if not t.cuda.is_available():
            raise RuntimeError("pack_gpu requires CUDA availability but none was detected.")

        # Embeddings use a different (non-transposed) packing layout; keep them on
        # the CPU packers so callers can fall back safely.
        if isinstance(linear, nn.Embedding):
            raise ValueError("pack_gpu does not support embedding layers")

        target_device = t.device(device) if device is not None else t.device("cuda")
        if target_device.type != "cuda":
            raise ValueError(f"pack_gpu expected a CUDA device, got `{target_device}`.")

        # Validate the word width before staging the dense weight on the device.
        word_bits = int(self.pack_dtype_bits)
        if word_bits != 32:
            raise ValueError("pack_gpu currently supports 32-bit packing words only.")

        scales_g = scales.T.contiguous()  # [G, out]
        zeros_g = zeros.T.to(t.float32).contiguous()  # [G, out]
        scales_fp32 = scales_g.to(t.float32)
        _validate_pack_affine(scales_fp32, zeros_g, maxq=self.maxq)
        # Recover codes from the supplied grid. Only the stored scale is repaired.
        stored_scales = self._affine_scales_for_storage(scales_g, zeros_g, weight_dtype=linear.weight.dtype)
        scale_zeros_g = zeros_g * scales_fp32
        del scales_fp32

        MASK32 = (1 << 32) - 1
        mask_tensor = t.tensor(MASK32, dtype=t.int64, device=target_device)

        # Reuse a weight already resident on the target device. The packer
        # only reads it, so a full-device duplicate is unnecessary and would
        # double the layer footprint before the bounded block loop starts.
        weight = linear.weight.detach().to(device=target_device)
        if isinstance(linear, _ConvNd):
            weight = weight.flatten(1)
        if is_transformers_conv1d(linear):
            weight = weight.T
        out_features, in_features = weight.shape

        if g_idx is None:
            raise ValueError("pack_gpu requires non-null g_idx")
        if g_idx.numel() != in_features:
            raise ValueError(f"g_idx length {g_idx.numel()} != in_features {in_features}")

        g_idx_cpu = to_cpu(g_idx, dtype=t.long)
        g_idx_dev = g_idx_cpu.to(device=target_device)
        self._register_pack_g_idx(g_idx_cpu.to(dtype=t.int32))

        scales_dev = scales_g.to(device=target_device)
        zeros_dev = zeros_g.to(device=target_device)
        scale_zeros_dev = scale_zeros_g.to(device=target_device)

        self.register_buffer("scales", to_cpu(stored_scales))
        bias = getattr(linear, "bias", None)
        if bias is not None:
            self.register_buffer("bias", to_cpu(bias.detach()))
        else:
            self.bias = None

        bits = int(self.bits)
        if in_features % word_bits != 0:
            raise ValueError("in_features must be divisible by 32 for pack_gpu")

        if bits in (2, 4, 8):
            pack_factor = word_bits // bits
            # 4-D shift grid for the fully batched packer: [1, bits, pack_factor, 1].
            shifts_pf64_batched = (
                t.arange(pack_factor, dtype=t.int64, device=target_device)
                .view(1, 1, pack_factor, 1)
                * bits
            )
        elif bits == 3 or self.planar:
            shifts_pf64_batched = None
        else:
            raise NotImplementedError(f"Unsupported bits={bits}")

        rows_per_group = bits
        qweight_dev = t.empty(
            (in_features // word_bits * rows_per_group, out_features),
            dtype=self.pack_dtype,
            device=target_device,
        )

        # Derive the block from an element budget instead of trusting the
        # caller's 8192 default, which covers a whole 4096-wide matrix and
        # peaks at ~15x the fp16 weight transient. The input-axis split only
        # assigns disjoint output rows, so qweight/qzeros stay bitwise
        # identical.
        block_in = _pack_gpu_block_in(out_features, block_in, word_bits)
        for i0 in range(0, in_features, block_in):
            i1 = min(i0 + block_in, in_features)
            blk = i1 - i0
            Wblk = weight[:, i0:i1]
            gsel = g_idx_dev[i0:i1]
            sz_blk_T = scale_zeros_dev.index_select(0, gsel).T
            s_blk_T = scales_dev.index_select(0, gsel).T

            # float32 math to stay bit-exact with the CPU packer.
            int_block = t.round((Wblk.to(t.float32) + sz_blk_T.to(t.float32)) / s_blk_T.to(t.float32))
            int_block.clamp_(0, self.maxq)
            int_block = int_block.to(t.int32).T.contiguous()

            groups32 = blk // word_bits
            base_group = (i0 // word_bits)
            if bits in (2, 4, 8):
                # Fully batched pack for the common 2/4/8-bit widths: a single
                # reshape/shift/sum/copy for the whole block replaces one tiny
                # launch chain per 32-column group. ``word_bits == bits * pack_factor``,
                # so the 4-D view groups each word's ``bits`` destination rows
                # together exactly like the former per-group loop (bit-exact).
                viewed = int_block.view(groups32, bits, pack_factor, out_features).to(t.int64)
                packed = (viewed << shifts_pf64_batched).sum(dim=2, dtype=t.int64) & mask_tensor
                row_lo = base_group * rows_per_group
                row_hi = row_lo + groups32 * rows_per_group
                qweight_dev[row_lo:row_hi].view(groups32, bits, out_features).copy_(
                    packed.to(self.pack_dtype)
                )
            else:
                # 3-bit and planar layouts pack whole 32-input groups, so one
                # vectorized call covers every group in the block. The former
                # per-group loop issued ~25 tiny launches per 32-row group.
                row_lo = base_group * rows_per_group
                packed = _pack_gpu_block_3_or_planar(int_block, bits=bits, planar=self.planar)
                qweight_dev[row_lo:row_lo + packed.shape[0]] = packed.to(self.pack_dtype)

        zeros_int = zeros_dev.to(dtype=t.int64)
        if bits in (2, 4, 8):
            pack_factor = word_bits // bits
            if zeros_int.shape[1] % pack_factor != 0:
                raise ValueError(
                    f"pack_gpu expected zeros second dimension divisible by pack_factor={pack_factor}, "
                    f"got shape {zeros_int.shape}"
                )
            zeros_view = zeros_int.view(zeros_int.shape[0], zeros_int.shape[1] // pack_factor, pack_factor)
            shifts = (
                t.arange(pack_factor, dtype=t.int64, device=target_device)
                .view(1, 1, pack_factor)
                * bits
            )
            packed = (zeros_view << shifts).sum(dim=-1, dtype=t.int64) & mask_tensor
            qzeros_dev = packed.to(dtype=self.pack_dtype)
        elif bits == 3 and not self.planar:
            if zeros_int.shape[1] % word_bits != 0:
                raise ValueError(
                    "3-bit packing requires out_features to be divisible by 32, "
                    f"got out_features={zeros_int.shape[1]}"
                )
            # Pack every 32-column group in one vectorized call; the former
            # per-group loop concatenated one small chunk per group.
            qzeros_dev = _pack_code_cols_3(zeros_int).to(dtype=self.pack_dtype)
        elif self.planar:
            qzeros_dev = planar_pack_cols(zeros_int, bits).to(dtype=self.pack_dtype)
        else:
            raise NotImplementedError(f"Unsupported bits={bits}")

        # Reuse the GB10 staging buffer for both packed outputs.
        # ``to_cpu`` orders each device-to-host copy on the current stream and
        # synchronizes that stream; a device-wide synchronize would stall
        # unrelated streams sharing the device.
        staging = {}
        self.register_buffer(
            "qweight",
            to_cpu(
                qweight_dev,
                dtype=self.pack_dtype,
                staging=staging,
            ),
        )
        self.register_buffer(
            "qzeros",
            to_cpu(
                qzeros_dev,
                dtype=self.pack_dtype,
                staging=staging,
            ),
        )
        self.qzero_format(format=2)

        del weight, scales_dev, zeros_dev, scale_zeros_dev, qweight_dev, qzeros_dev

    def _pack_original_qweight(
            self,
            W: t.Tensor,
            *,
            is_embedding: bool,
            scale_zeros: t.Tensor,
            scales: t.Tensor,
            codes: Optional[t.Tensor] = None,
    ) -> t.Tensor:
        """Quantize and pack ``qweight`` in input-axis blocks (#5728).

        ``W`` is ``[out, in]`` for a linear and ``[in, out]`` for an embedding;
        both pack along the input axis, so a block is a slice of that axis in
        either case. Each block computes its own codes and writes only its own
        rows of ``qweight``, which bounds the FP32 scratch by the block instead
        of the whole weight. Blocks end on a storage word (2/4/8-bit) or a
        32-input group (3-bit and planar), so the packed words are identical to
        the previous whole-matrix form.
        """

        bits = int(self.bits)
        word_bits = int(self.pack_dtype_bits)
        planar = bool(self.planar)
        g_idx = self.g_idx
        if codes is None:
            in_features = W.shape[0] if is_embedding else W.shape[1]
            out_features = W.shape[1] if is_embedding else W.shape[0]
            codes_cpu = None
        else:
            if is_embedding:
                raise ValueError("explicit-codes packing does not support embedding layers")
            if codes.ndim != 2:
                raise ValueError(
                    f"explicit codes must be two-dimensional, got shape {tuple(codes.shape)}"
                )
            out_features, in_features = codes.shape
            codes_cpu = to_cpu(codes.detach(), dtype=t.int32)
        if g_idx.numel() != in_features:
            raise ValueError(
                f"g_idx length {g_idx.numel()} != in_features {in_features}"
            )

        qweight_rows = math.ceil(in_features * bits / word_bits)
        qweight = t.empty((qweight_rows, out_features), dtype=t.int32)

        if bits in (2, 4, 8):
            pack_factor = max(1, int(self.pack_factor))
            shifts = _pack_shifts(bits, pack_factor)
            unit = pack_factor
            aligned = (in_features // pack_factor) * pack_factor
        elif planar or bits == 3:
            pack_factor = None
            shifts = None
            unit = 32
            aligned = (in_features // 32) * 32
        else:
            raise NotImplementedError(f"Unsupported bits={bits}")

        def _codes(i0: int, i1: int) -> t.Tensor:
            """Codes for inputs ``[i0, i1)`` in the packer's ``[blk, out]`` layout."""
            if codes_cpu is not None:
                return codes_cpu[:, i0:i1].T.contiguous()
            gsel = g_idx[i0:i1].to(dtype=t.int64)
            neg = gsel < 0
            if bool(neg.any()):
                # Match the previous advanced indexing: a negative group id
                # wraps to the end of the group axis.
                gsel = gsel.clone()
                gsel[neg] += int(scale_zeros.shape[0])
            src = W[i0:i1] if is_embedding else W[:, i0:i1].T
            block = t.empty((i1 - i0, out_features), dtype=t.float32, device=W.device)
            # ``copy_`` always allocates, so an FP32 caller weight is never
            # mutated by the in-place math below.
            block.copy_(src)
            block += scale_zeros.index_select(0, gsel)
            block /= scales.index_select(0, gsel)
            block.round_()
            # Values that drift outside the representable range must saturate.
            # Bit-packing an unchecked value wraps it modulo 2**bits and turns
            # a small reconstruction error into a full-range weight error.
            block.clamp_(0, self.maxq)
            return to_cpu(block, dtype=t.int32)

        def _pack_rows(codes: t.Tensor, i0: int):
            """Pack one block's codes; return ``(words, first_dst_row)``."""
            if bits in (2, 4, 8):
                return (
                    _pack_codes_to_words(codes, pack_factor, word_bits, shifts),
                    i0 // pack_factor,
                )
            if planar:
                return (
                    planar_pack_rows(codes, bits, pack_dtype=self.pack_dtype),
                    (i0 // 32) * bits,
                )
            return _pack_rows_3(codes), (i0 // 32) * 3

        block = _pack_original_block_rows(out_features, unit)
        for i0 in range(0, aligned, block):
            i1 = min(i0 + block, aligned)
            packed, dst = _pack_rows(_codes(i0, i1), i0)
            qweight[dst:dst + packed.shape[0]] = packed

        if aligned < in_features:
            if pack_factor is None:
                # 3-bit and planar packing are defined on whole 32-input
                # groups, and both reject a partial group, as before.
                raise ValueError(
                    f"{'planar' if planar else '3-bit'} packing expects a 32-aligned "
                    f"input width, got in_features={in_features}"
                )
            # A non-word-aligned tail (``group_size=-1`` with
            # ``in % pack_factor != 0``) fills only the low lanes of the final
            # word. Start that word from zero and OR the remaining codes, which
            # is what the previous scalar row loop did for every row.
            tail = _codes(aligned, in_features)
            first_row = aligned // pack_factor
            qweight[first_row:qweight_rows] = 0
            for lane in range(in_features - aligned):
                qweight[first_row] |= tail[lane] << (bits * lane)

        return qweight.to(dtype=self.pack_dtype)

    @t.no_grad()
    @t.inference_mode(False)
    def pack_original(
        self,
        linear: nn.Module,
        scales: t.Tensor,
        zeros: t.Tensor,
        g_idx: t.Tensor = None,
        codes: Optional[t.Tensor] = None,
    ):
        with threadpool_limits(limits=1):
            pack_codes = None
            if codes is not None:
                scales, zeros, g_idx, pack_codes, weight_dtype = (
                    self._validate_explicit_codes_inputs(
                        linear,
                        scales=scales,
                        zeros=zeros,
                        g_idx=g_idx,
                        codes=codes,
                    )
                )
                stored_scales = self._affine_scales_for_storage(
                    scales, zeros, weight_dtype=weight_dtype
                )
                scale_zeros = None
                W = None
                is_embedding = False
            else:
                # Widen the affine operands before checking them and multiplying.
                scales = scales.T.to(t.float32).contiguous()
                zeros = zeros.T.to(t.float32).contiguous()
                _validate_pack_affine(scales, zeros, maxq=self.maxq)
                # Recover codes from the supplied grid. Only the stored scale is repaired.
                stored_scales = self._affine_scales_for_storage(
                    scales, zeros, weight_dtype=linear.weight.dtype
                )
                scale_zeros = zeros * scales

                # TODO why did we need to clone? at packing, the original weight is no longer used by other processors?
                # W = linear.weight.data.clone()
                W = linear.weight.data
                is_embedding = isinstance(linear, nn.Embedding)
                if isinstance(linear, _ConvNd):
                    W = W.flatten(1)
                if is_transformers_conv1d(linear):
                    W = W.T

            self._register_pack_g_idx(g_idx if g_idx is not None else self.g_idx)

            # The caller may have staged the affine tables on CPU while the
            # source layer is still on its quantization device.
            if codes is None:
                W = W.to(device=scales.device)

            self.register_buffer("scales", stored_scales)

            if hasattr(linear, "bias") and linear.bias is not None:
                # TODO why clone?
                # self.bias = linear.bias.clone().to(dtype=t.float16)
                self.register_buffer("bias", linear.bias.detach().to(device=scales.device))
            elif not hasattr(self, "bias"):
                self.bias = None

            # Quantize and pack one input block at a time (#5728). The
            # previous whole-matrix form materialized the FP32 weight, two full
            # ``[in, out]`` FP32 gathers (``scale_zeros[g_idx]`` and
            # ``scales[g_idx]``), the FP32 result, its int32 cast and a
            # transposed contiguous copy: about six times the BF16 weight of
            # scratch, while the packed output is only ``bits/16`` of it.
            qweight = self._pack_original_qweight(
                W,
                is_embedding=is_embedding,
                scale_zeros=scale_zeros,
                scales=scales,
                codes=pack_codes,
            )

            self.register_buffer("qweight", qweight.to(dtype=self.pack_dtype))

            zeros = to_cpu(zeros, dtype=t.int32)
            if self.bits in [2, 4, 8]:
                if zeros.shape[1] % self.pack_factor == 0:
                    qzeros = _pack_code_cols_2_4_8(zeros, self.bits, self.pack_factor)
                else:
                    qzeros = t.zeros(
                        (zeros.shape[0], math.ceil(zeros.shape[1] * self.bits / self.pack_dtype_bits)),
                        dtype=t.int32,
                    )
                    for col in range(qzeros.shape[1]):
                        for j in range(min(self.pack_factor, zeros.shape[1] - col * self.pack_factor)):
                            qzeros[:, col] |= zeros[:, col * self.pack_factor + j] << (self.bits * j)
            elif self.bits == 3 and not self.planar:
                if zeros.shape[1] % 32 != 0:
                    raise ValueError(
                        "3-bit packing requires out_features to be divisible by 32, "
                        f"got out_features={zeros.shape[1]}"
                    )
                if self.pack_dtype_bits == 32:
                    qzeros = _pack_code_cols_3(zeros)
                else:
                    qzeros = t.zeros(
                        (zeros.shape[0], math.ceil(zeros.shape[1] * self.bits / self.pack_dtype_bits)),
                        dtype=t.int32,
                    )
                    i = 0
                    col = 0
                    while col < qzeros.shape[1]:
                        for j in range(i, i + 10):
                            qzeros[:, col] |= zeros[:, j] << (3 * (j - i))
                        i += 10
                        qzeros[:, col] |= zeros[:, i] << 30
                        col += 1
                        qzeros[:, col] |= (zeros[:, i] >> 2) & 1
                        i += 1
                        for j in range(i, i + 10):
                            qzeros[:, col] |= zeros[:, j] << (3 * (j - i) + 1)
                        i += 10
                        qzeros[:, col] |= zeros[:, i] << 31
                        col += 1
                        qzeros[:, col] |= (zeros[:, i] >> 1) & 0x3
                        i += 1
                        for j in range(i, i + 10):
                            qzeros[:, col] |= zeros[:, j] << (3 * (j - i) + 2)
                        i += 10
                        col += 1
            elif self.planar:
                qzeros = planar_pack_cols(
                    zeros,
                    self.bits,
                    pack_dtype=self.pack_dtype,
                )
            else:
                raise NotImplementedError(f"Unsupported bits={self.bits}")

            self.register_buffer("qzeros", qzeros.to(dtype=self.pack_dtype))
            self.qzero_format(format=2)

            # assert
            # assert isinstance(self, TorchLinear), f"type: {self.__class_}"
            # wq = linear.weight.data
            # wq_dequantized = self.dequantize_weight().T
            # print(f"------ WQ -----")
            # print(wq)
            # print(f"------ WQ Dequantized -----")
            # print(wq_dequantized)
            # assert t.equal(wq, wq_dequantized)

            # print("self qw", self.qweight, self.scales, self.qzeros)

class AWQuantLinear(PackedGroupedQuantLinear):
    PACK_ARGS = ("scales", "zeros", "g_idx")
    # pack_gpu stages and reuses this module's own packer, so unlike GPTQ's
    # 32-bit-only pack_gpu it also handles GEMV_FAST's int16 storage words.
    PACK_GPU_SUPPORTS_NARROW_WORDS = True

    def __init__(self,
                 bias: bool = False,
                 register_buffers: bool = False,
                 **kwargs):
        super().__init__(bias=bias, register_buffers=False, **kwargs)


        in_features = self.in_features
        out_features = self.out_features

        if register_buffers:
            self.register_buffer(
                "qweight",
                t.zeros((in_features, math.ceil(out_features * self.bits / self.pack_dtype_bits)), dtype=self.pack_dtype),
            )
            self.register_buffer(
                "qzeros",
                t.zeros(
                    (in_features // self.group_size, math.ceil(out_features * self.bits / self.pack_dtype_bits)),
                    dtype=self.pack_dtype,
                ),
            )
            self.register_buffer(
                "scales",
                t.zeros(
                    (in_features // self.group_size, out_features),
                    dtype=t.float16,
                ),
            )

            if bias:
                self.register_buffer("bias", t.zeros(out_features, dtype=self.bias_dtype))
            else:
                self.bias = None

    @t.no_grad()
    @t.inference_mode(False)
    def pack_gpu(
        self,
        linear: nn.Module,
        scales: t.Tensor,
        zeros: t.Tensor,
        g_idx: Optional[t.Tensor] = None,
        *,
        block_in: int = 8192,
        device: Optional[t.device] = None,
    ):
        """Run the layer's AWQ ``pack()`` with its operands staged on CUDA.

        AWQ kernels have one N-axis packer regardless of the checkpoint
        backend, written as tensor operations. Staging the dense weight and
        affine tables on the accelerator reuses that exact codec instead of
        maintaining a second CUDA implementation. The packed buffers are
        moved back to CPU because that is the checkpoint/module contract.
        """
        del block_in

        if not t.cuda.is_available():
            raise RuntimeError("pack_gpu requires CUDA availability but none was detected.")
        pack = getattr(self, "pack", None)
        if not callable(pack):
            raise NotImplementedError(
                f"{type(self).__name__} does not expose an AWQ pack() implementation."
            )
        # Embeddings pack along a different axis and are not part of the
        # linear AWQ contract; keep them on the existing CPU path.
        if isinstance(linear, nn.Embedding):
            raise ValueError("pack_gpu does not support embedding layers")

        try:
            target_device = t.device(device) if device is not None else t.device("cuda")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"pack_gpu expected a CUDA device, got `{device}`") from exc
        if target_device.type != "cuda":
            raise ValueError(f"pack_gpu expected a CUDA device, got `{target_device}`")

        if scales is None or zeros is None:
            raise ValueError("AWQ packing requires explicit scales and zeros")

        # Do not move the caller's source layer: it may still be owned by the
        # model. A shallow copy with staged parameters keeps Linears and
        # Conv1D subclasses recognisable to the packer (e.g. Conv1D's transposed
        # weight layout) while only the staging copy lands on the accelerator.
        staged_linear = copy.copy(linear)
        staged_linear._parameters = {
            name: (param.detach().to(device=target_device) if isinstance(param, t.Tensor) else param)
            for name, param in linear._parameters.items()
        }
        staged_linear._buffers = {
            name: (buf.detach().to(device=target_device) if isinstance(buf, t.Tensor) else buf)
            for name, buf in linear._buffers.items()
        }

        scales_dev = scales.to(device=target_device)
        zeros_dev = zeros.to(device=target_device)
        g_idx_dev = g_idx.to(device=target_device) if g_idx is not None else None

        try:
            pack(
                linear=staged_linear,
                scales=scales_dev,
                zeros=zeros_dev,
                g_idx=g_idx_dev,
            )
        except Exception:
            # Do not leave a half-staged module behind when the caller wants
            # to retry with the CPU packer.
            self.to("cpu")
            raise

        # GPU packing is an execution detail: packed state stays CPU-resident
        # and byte-identical to the CPU packer.
        self.to("cpu")

    # TODO FIX ME. this hack was needed because other part of code forgot to call nn.module register_buffer()!
    def list_buffers(self) -> List:
        buf = super().list_buffers()
        return buf
