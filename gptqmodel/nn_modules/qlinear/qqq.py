# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# Adapted from vllm at https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/gptq_marlin.py

from functools import lru_cache
from typing import List, NamedTuple, Optional, Tuple

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.layout import is_transformers_conv1d

from ...adapter.adapter import Adapter, Lora
from ...models._const import CPU, DEVICE, PLATFORM
from ...nn_modules.qlinear import GroupedQuantLinear
from ...quantization import FORMAT, METHOD
from ...quantization.qqq_activation import QQQ_ACTIVATION_DTYPES, qqq_activation_quantize
from ...utils.arch import tuning_family
from ...utils.backend import BACKEND
from ...utils.logger import setup_logger
from ...utils.qqq import qqq_gemm, qqq_runtime_available, qqq_runtime_error
from ...utils.rocm import IS_ROCM
from ...utils.torch import dynamo_is_compiling
from ...utils.workspace import scratch
from ._adapter_output import finish_adapter
from ._compile_support import COMPILE_LEVEL
from ._numerics import fp32_epilogue_context, scaled_accumulation
from ._runtime_cache import tensor_cache_key


log = setup_logger()


# INT32 accumulation bound shared by every CPU INT8 GEMM path.  The most
# negative INT8 product is (-128) * (-128) = 16384, so one INT32 accumulator may
# sum at most floor((2**31 - 1) / 16384) = 131071 terms before it wraps.
# ``torch._int_mm`` and the packed CPU kernel both accumulate in INT32, and
# neither raises on overflow, so each path has to reject or split a longer
# contraction explicitly instead of relying on an exception.
INT8_INT32_MAX_REDUCTION = (2**31 - 1) // (128 * 128)

# Long contractions are summed in INT64 over bounded INT8 GEMM chunks.  65536
# is a power-of-two multiple of the 64-wide kernel alignment and keeps every
# partial sum at or below 2**30.
INT8_INT32_CHUNK_REDUCTION = 1 << 16

# The portable Torch fallback expands one INT8 weight plane per forward.  Its
# input rows are independent, so the plane is filled in bounded contiguous row
# chunks: the unpack and grouped FP32 intermediates stay small while one full
# INT8 result still reaches the integer GEMM.
_INT8_WEIGHT_CHUNK_ELEMENTS = 2 * 1024 * 1024

# The optional chunked fallback multiplies bounded input-row slices.
# A slice of one million output elements is 4 MiB in FP32.
_FALLBACK_GEMM_CHUNK_ELEMENTS = 1024 * 1024
# Each product has magnitude at most 128 * 128. FP32 represents every
# integer up through 2**24, including partial sums within this K bound.
_INT8_FP32_EXACT_REDUCTION = 2**24 // (128 * 128)

#: Transient INT8 activation-code budget for one fused portable GEMM chunk.
#: The codes are row-local, so a prefill can be processed in leading-axis
#: chunks without changing the output bits.
_GPU_ACTIVATION_CODE_CHUNK_ELEMENTS = 4 * 1024 * 1024
#: Minimum output plane per fused GEMM chunk.  Splitting a layer into chunks
#: smaller than this adds launch overhead without buying meaningful memory.
_GPU_ACTIVATION_OUTPUT_CHUNK_ELEMENTS = 16 * 1024 * 1024


@lru_cache(maxsize=1)
def _qqq_gpu_quantizer():
    try:
        from .qqq_cuda import dynamic_quant
    except ImportError:
        return None
    return dynamic_quant


@torch.library.custom_op("gptqmodel::qqq_dynamic_quant", mutates_args=(), device_types="cuda")
def _compiled_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep raw CUDA pointers outside the compiled graph."""
    from .qqq_cuda import dynamic_quant

    return dynamic_quant(x)


@_compiled_quant.register_fake
def _compiled_quant_fake(x):
    # The real op always returns contiguous INT8 codes, even for a strided
    # input, so the fake must not preserve the input's strides.
    return (
        x.new_empty(x.shape, dtype=torch.int8),
        x.new_empty((*x.shape[:-1], 1), dtype=torch.float32),
    )


@torch.library.custom_op("gptqmodel::qqq_repack", mutates_args=(), device_types="cuda")
def _compiled_repack(checkpoint: torch.Tensor, grouped: bool) -> torch.Tensor:
    from .qqq_cuda import repack_weight

    return repack_weight(checkpoint, grouped)


@_compiled_repack.register_fake
def _compiled_repack_fake(checkpoint, grouped):
    return checkpoint.new_empty((checkpoint.shape[0] * 2, checkpoint.shape[1] // 2))


@lru_cache(maxsize=1)
def _qqq_gpu_gemm():
    """Return the fused W4A8 GEMM launcher, or ``None`` without Triton."""

    try:
        from .qqq_gemm_triton import qqq_gemm
    except ImportError:
        return None
    return qqq_gemm


# ``qqq_gemm`` uses its ``C`` argument only as the INT32 global-reduce scratch
# of one call.  ``global_reduce`` writes each column slice before it reads that
# slice, so ``C`` carries no state across calls: the kernel produces
# bitwise-equal output from a zeroed buffer and from one filled with garbage
# (#4621).
#
# ``C`` is therefore allocated per call and returned to the caching allocator
# when the forward drops it.  Two earlier designs cached it, first per device
# (#4387) and then per device *and* stream (#4488), and both outlived the
# model: a thread pool that created its 32 pooled streams pinned 32 x 56 MiB on
# an 8B QQQ model for the life of the process, and ``del model`` released none
# of it (#4621).  A per-call allocation is stream-safe by construction: the
# allocator only reuses a freed block on the stream that freed it, and work on
# one stream is ordered by that stream.  On the 4096x14336 shapes it measured
# 0.0-0.3 us slower per call, where one kernel call is 13.9 us.


def _allocate_reduce_scratch(
    device: torch.device,
    out_features: int,
    max_par: int = 16,
    rows: Optional[int] = None,
) -> torch.Tensor:
    """Allocate the INT32 global-reduce scratch for one ``qqq_gemm`` call.

    The contiguous ``(reduce_rows, out_features)`` tensor is the kernel's
    ``C`` argument.  ``rows`` is the call's batch size; when it is omitted the
    conservative ``max_par * 64`` capacity is retained for direct callers.
    Nothing in ``C`` survives the call, so the caller may drop it as soon as
    the kernel has been enqueued.
    """

    row_count = max_par * 64 if rows is None else _reduce_scratch_rows(rows, max_par)
    return scratch(
        (row_count, out_features),
        dtype=torch.int32,
        device=torch.device(device),
    )


def _reduce_scratch_rows(rows: int, max_par: int) -> int:
    """Return the exact ``C`` rows the native kernel indexes for this batch.

    ``qqq_gemm.cu`` predicates every ``C`` access against the live batch row,
    so a batch up to 64 rows needs exactly ``rows`` scratch rows; a one-row
    decode no longer pays for the 16-row tensor-core tile pitch.  A larger
    batch launches ``min(max_par, rows // 64)`` parallel 64-row problems, each
    indexing 64 rows of ``C``.  The native validator uses the same bound, so
    allocating fewer rows is rejected before launch.
    """

    if rows <= 0:
        return 0
    if rows <= 64:
        return rows
    return 64 * min(max_par, rows // 64)


# The auto thread-config tables from ``qqq_gemm.cu``.  Keep both copies in
# sync: the Python allocator and the native validator must agree on whether a
# launch reaches ``global_reduce``.
_SMALL_BATCH_THREAD_CONFIGS = (
    (128, 128, 256),
    (128, 64, 128),
    (64, 256, 256),
    (64, 128, 128),
)
_LARGE_BATCH_THREAD_CONFIGS = (
    (64, 256, 256),
    (128, 128, 256),
    (64, 128, 128),
    (128, 64, 128),
)


def _qqq_thread_config(rows: int, in_features: int, out_features: int):
    """Mirror ``determine_thread_config`` in ``qqq_gemm.cu`` for the auto path."""

    configs = (
        _SMALL_BATCH_THREAD_CONFIGS if rows <= 16 else _LARGE_BATCH_THREAD_CONFIGS
    )
    for thread_k, thread_n, _num_threads in configs:
        if in_features % thread_k == 0 and out_features % thread_n == 0:
            return thread_k, thread_n
    return None


@lru_cache(maxsize=512)
def _qqq_uses_global_reduce(
    rows: int,
    in_features: int,
    out_features: int,
    group_size: int,
    max_par: int,
    sms: int,
    thread_k: int = -1,
    thread_n: int = -1,
) -> bool:
    """Whether any native QQQ launch for this problem calls ``global_reduce``.

    ``qqq_gemm.cu`` only reads or writes its INT32 ``C`` buffer inside
    ``global_reduce``, which runs when an output-column slice spans more than
    one threadblock.  When every launch assigns each block whole column slices
    (``iters % k_tiles == 0`` for every batch chunk), ``C`` is never touched and
    a one-row placeholder keeps the pointer valid.  Mirror ``qqq_cuda``'s
    thread selection, batch chunking, pipeline rounding and slice count so the
    Python allocator and the native validator agree.
    """

    if rows <= 0 or in_features <= 0 or out_features <= 0 or sms <= 0:
        return False
    if max_par <= 0:
        return True
    if thread_k != -1 and thread_n != -1:
        config = (thread_k, thread_n)
    else:
        config = _qqq_thread_config(rows, in_features, out_features)
    if config is None:
        return True
    thread_k, thread_n = config
    if (
        thread_k not in (64, 128)
        or thread_n < 64
        or in_features % thread_k
        or out_features % thread_n
    ):
        return True
    group_blocks = -1 if group_size == -1 else group_size // 16
    if group_blocks != -1 and in_features % group_blocks:
        return True
    thread_k_blocks = thread_k // 16
    thread_n_blocks = thread_n // 16
    k_tiles = in_features // 16 // thread_k_blocks
    n_tiles = out_features // 16 // thread_n_blocks
    if k_tiles <= 0 or n_tiles <= 0:
        return True
    ratio = 1 if group_blocks == -1 else group_blocks // thread_k_blocks
    if ratio <= 0:
        return True

    tot_m_blocks = (rows + 15) // 16
    pad = 16 * tot_m_blocks - rows
    index = 0
    while index < tot_m_blocks:
        thread_m_blocks = tot_m_blocks - index
        launch_rows = rows - 16 * index
        if thread_m_blocks > 4:
            par = min((16 * thread_m_blocks - pad) // 64, max_par)
            launch_rows = 64 * par
            index += 4 * (par - 1)
            thread_m_blocks = 4
        parallel = 1
        if launch_rows > 16 * thread_m_blocks:
            parallel = launch_rows // (16 * thread_m_blocks)
        iters = -(-(k_tiles * n_tiles * parallel) // sms)
        if group_blocks != -1:
            iters = ratio * (-(-iters // ratio))
        if iters % k_tiles:
            return True
        index += 4
    return False


@lru_cache(maxsize=None)
def _cuda_multi_processor_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# The Marlin-derived QQQ W4A8 kernel (``gptqmodel_ext/qqq/qqq_gemm.cu``) is
# written against CUDA inline PTX: ``cp.async``, ``mma.sync``, ``ldmatrix``,
# ``__cvta_generic_to_shared``, ``cvt.rn.f16.f32`` and ``ld.global.acquire.gpu``.
# hipify rewrites the bindings but cannot translate that PTX, so on gfx1201
# (RDNA4) hipcc rejects the build (20 errors, first at
# ``gptqmodel_ext/qqq/qqq_gemm.hip:61``).  QQQ therefore has no native ROCm
# kernel, and AUTO must select the portable ``QQQTorchLinear`` instead.
QQQ_ROCM_UNSUPPORTED = (
    "QQQ (BACKEND.QQQ) has no ROCm kernel: the Marlin-derived W4A8 extension "
    "uses CUDA-only inline PTX and cannot be built by hipcc. "
    "Use BACKEND.QQQ_TORCH, which is selected automatically for AUTO on AMD GPUs."
)


def _fake_qqq_int4(input, weight, scales, group_size):
    """FakeTensor shape for the packed QQQ CPU kernel (see ``extension.register_fake``)."""

    return input.new_empty((input.shape[0], weight.shape[0]), dtype=torch.float32)


@lru_cache(maxsize=1)
def _qqq_cpu_kernel():
    from ...extension import op as extension_op
    from ...extension import register_fake
    from ...utils.cpu_features import has_avx512_bf16

    if not has_avx512_bf16():
        return None
    try:
        kernel = extension_op("int4_qzero_group_scaled_cpu", "qqq_int4")
        register_fake("int4_qzero_group_scaled_cpu", "qqq_int4", _fake_qqq_int4)
        return kernel
    except (RuntimeError, ImportError, OSError) as exc:
        log.warning("QQQ packed CPU kernel unavailable: %s", exc)
        return None


def _workspace_numel(out_features: int, max_par: int) -> int:
    """Number of int32 slots ``qqq_gemm.cu`` indexes in the zeroed ``workspace``.

    The kernel uses ``workspace`` as its ``locks`` array and indexes it by
    output tile (``locks[slice_col]``), one tile per ``min_thread_n`` = 64
    output columns, for each of the ``max_par`` parallel batch-64 problems it
    may run. 128 is *not* the minimum tile width: a 64-column problem selects
    the ``thread_n = 64`` config, so ``n = 64`` needs one lock and ``n = 192``
    needs three.
    """

    return (out_features + 63) // 64 * max_par


def _invert_permutation(values) -> torch.Tensor:
    inverse = [0] * len(values)
    for index, value in enumerate(values):
        inverse[int(value)] = index
    # These fixed permutation tables are used after a meta-device checkpoint
    # restore, so they must contain real data even inside torch.device("meta").
    return torch.tensor(inverse, dtype=torch.long, device="cpu")


def _unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack eight unsigned 4-bit lanes per INT32 with INT32/INT8 temporaries.

    The previous implementation widened the packed tensor to INT64 and divided
    by eight INT64 divisors, materialising several ``8 * in_features *
    out_features`` byte temporaries per forward (issue #4387 item 4).  Shifting
    and masking in INT32 needs one packed-sized INT32 temporary and a
    ``packed.numel() * 8`` UINT8 result, and returns the same codes bit for bit.
    """

    rows, columns = packed.shape
    lanes = torch.empty((rows, columns * 8), dtype=torch.uint8, device=packed.device)
    shifted = torch.empty_like(packed)
    for lane in range(8):
        shifted.copy_(packed)
        shifted.bitwise_right_shift_(4 * lane)
        shifted.bitwise_and_(0xF)
        lanes[:, lane::8] = shifted
    return lanes


def mul(
    A, B, C, D, s1, s2, s3, workspace, thread_k=-1, thread_n=-1, sms=-1, max_par=16,
    bias=None,
):
    """INT8xINT4 multiply based on Marlin kernel; can be used within `torch.compile`.
    @A: `torch.int8` input matrix of shape `(m, k)` in standard row-major layout
    @B: `torch.int32` weight matrix of original shape `(k, n)` in the specified format; see `Layer.pack()`
    @C: `torch.int32` reduce buffer with `n` columns and at least
        ``_reduce_scratch_rows(m, max_par)`` rows, or one placeholder row when
        the launch geometry never calls ``global_reduce``
    @D: `torch.float16` or `torch.bfloat16` out matrix of shape `(m, n)` in standard row-major layout
    @s1: `torch.float32` activation per-token quantization scales of shape `(m, 1)`
    @s2: `torch.float32` weight per-channel quantization scales of shape `(1, n)`
    @s3: `torch.float16` weight per-group quantization scales of shape `(m / groupsize, n)`, it should be empty when group_size != -1
    @workspace: `torch.int32` tensor with at least `ceil(n / 64) * max_par` entries that are all zero
    @thread_k: `k` size of a thread_tile in `B` (can usually be left as auto -1)
    @thread_n: `n` size of a thread_tile in `B` (can usually be left as auto -1)
    @sms: number of SMs to use for the kernel (can usually be left as auto -1)
    @max_par: maximum number of batch 64 problems to solve in parallel for large input sizes
    @bias: optional `torch.float32` per-column bias of shape `(n,)`. The kernel adds it to the
        complete FP32 reduction before the single cast to the output dtype, so a pre-bias partial sum
        above 65504 no longer becomes `inf` and the result is not rounded twice (#5725).
    """
    if not qqq_runtime_available():
        raise ModuleNotFoundError("QQQ torch.ops kernels are not properly installed. Error: " + qqq_runtime_error())
    qqq_gemm(A, B, C, D, s1, s2, s3, workspace, thread_k, thread_n, sms, max_par, bias)


class QQQLinear(GroupedQuantLinear):
    # The AVX512 CPU forward drops these after building its packed cache, so
    # they have to be materialized before an export and required on load
    # (#5010). `s_group` is legitimately empty when `group_size` spans the whole
    # input, so only its presence is checked.
    CHECKPOINT_REQUIRED_BUFFERS = ("B", "s_group", "s_channel")
    # Per-channel layers (`group_size == in_features`) hold an empty
    # `s_group`; the kernel builds its own empty operand. Older saves dropped
    # every such key as shared storage (#5126), so accept a missing empty
    # entry. A grouped layer's non-empty `s_group` remains required.
    CHECKPOINT_OPTIONAL_EMPTY_BUFFERS = ("s_group",)

    # The native Marlin W4A8 `qqq_gemm` custom op has no fake impl and the
    # per-call reduce scratch/locks allocation is host-side; the JIT extension
    # is also unbuildable here (no CUDA toolkit). Static: EAGER.



    # The native Marlin-derived W4A8 kernel computes in INT32 and writes the
    # activation dtype: it has FP16 and BF16 output epilogues. FP32 activations
    # are not supported.

    #: Whether the native Marlin kernel's device restrictions apply: SM80 or
    #: newer on NVIDIA, and no ROCm. The portable FP32 kernel clears this.
    MARLIN_DEVICE_RESTRICTIONS = True

    TRAITS = frozenset({KERNEL_TRAIT.GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.EAGER,
        backends=(BACKEND.QQQ,),
        methods=(METHOD.QQQ,),
        formats={FORMAT.QQQ: 100},
        bits=(4,),
        group_sizes=(-1, 128),
        desc_act=(False,),
        sym=(True,),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(64,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=(torch.float16, torch.bfloat16),
    )

    # for transformers/optimum tests compat
    QUANT_TYPE = "qqq"
    PACK_ARGS = ("scales", "s_extra")

    IN_OUTPUT_FEATURES_DIVISIBLE_BY = [(64, 256), (128, 128), (128, 64), (64, 128)]

    def __init__(
        self, bits: int,
        group_size: int,
        desc_act: bool,
        sym: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Adapter = None,
        register_buffers: bool = True,
        **kwargs):
        self.tile = 16
        self.max_par = 16

        # self.original_in_features = in_features
        # self.original_out_features = out_features

        if desc_act:
            if group_size == -1:
                # A single group per output channel has no activation
                # permutation; v7.6.0 checkpoints carry the stale flag.
                desc_act = False
            else:
                raise ValueError("QQQ does not support activation ordering (`desc_act=True`).")

        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.QQQ),
            adapter=adapter,
            # QQQ does it's own buffer setup
            register_buffers=False,
            **kwargs)

        # QQQ only needs the code range, not packed GPTQ/AWQ storage metadata.
        self.maxq = (1 << self.bits) - 1

        # during quantization, we do are not loading tensors from disk so no need to preallocate buffers
        if register_buffers:
            self.register_buffer(
                "B",
                torch.empty(
                    (self.in_features // 16, self.out_features * 16 // 8), dtype=torch.int32
                ),
            )
            self.register_buffer(
                "s_channel",
                torch.empty(
                    (1, self.out_features),
                    dtype=torch.float32,
                ),
            )
            if self.group_size != self.in_features:
                self.register_buffer(
                    "s_group",
                    torch.empty(
                        (self.in_features // self.group_size, self.out_features),
                        dtype=torch.float16,
                    ),
                )
            else:
                self.register_buffer(
                    "s_group",
                    torch.tensor([], dtype=torch.float16),
                )
            self.register_buffer(
                "workspace",
                torch.zeros(
                    _workspace_numel(self.out_features, self.max_par), dtype=torch.int32
                ),
                persistent=False,
            )
        # Quantization builds this module with `register_buffers=False`, so the
        # bias attribute must be initialized outside the buffer preallocation
        # block or `pack()` cannot tell whether a bias is expected. A caller
        # that already knows the checkpoint width (the kernel rebuild path)
        # passes ``bias_dtype``; the packer adopts the source width otherwise.
        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features), dtype=self.bias_dtype))
        else:
            self.bias = None

        (
            self._perm,
            self._perm_i,
            self._scale_perm,
            self._scale_perm_i,
            self._scale_perm_single,
            self._scale_perm_single_i,
        ) = self._get_perms()

        # auto-optimize on post init
        # self.optimize()

    def _get_perms(self):
        perm = []
        for i in range(32):
            perm1 = []
            col = i // 4
            for block in [0, 1]:
                for row in [
                    4 * (i % 4),
                    4 * (i % 4) + 1,
                    4 * (i % 4) + 2,
                    4 * (i % 4) + 3,
                ]:
                    perm1.append(16 * row + col + 8 * block)
            for j in range(4):
                perm.extend([p + 256 * j for p in perm1])

        if self.group_size == self.in_features:
            interleave = [4, 0, 5, 1, 6, 2, 7, 3]
        else:
            interleave = [0, 2, 4, 6, 1, 3, 5, 7]
        perm = [
            perm[row * 8 + column]
            for row in range(len(perm) // 8)
            for column in interleave
        ]
        # Checkpoint restore constructs this module under torch.device("meta").
        # Invert the Python layout before materializing it: meta tensors cannot
        # be copied back to a list.
        perm_i = _invert_permutation(perm)
        perm = torch.tensor(perm, dtype=torch.long, device="cpu")
        scale_perm = []
        for i in range(8):
            scale_perm.extend([i + 8 * j for j in range(8)])
        scale_perm_i = _invert_permutation(scale_perm)
        scale_perm_single = []
        for i in range(4):
            scale_perm_single.extend([2 * i + j for j in [0, 1, 8, 9, 16, 17, 24, 25]])
        scale_perm_single_i = _invert_permutation(scale_perm_single)
        return perm, perm_i, scale_perm, scale_perm_i, scale_perm_single, scale_perm_single_i

    # def optimize(self, backend: str = "inductor", mode: str = None, fullgraph: bool = False):
    #     if self.optimized:
    #         return
    #
    #     # compile dequantize
    #     self.forward = torch_compile(self.forward, backend=backend, mode=mode, fullgraph=fullgraph)
    #
    #     super().optimize()

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        # Check the architecture before the runtime probe: probing the JIT
        # extension on ROCm spends ~18 s compiling before failing, and would
        # still be the wrong kernel even if a future hipify translated it.
        if IS_ROCM:
            return False, NotImplementedError(QQQ_ROCM_UNSUPPORTED)
        if not qqq_runtime_available():
            return False, ImportError(qqq_runtime_error())
        return True, None

    @classmethod
    def validate(cls, **args) -> Tuple[bool, Optional[Exception]]:
        # The shape gate raises, and runs before the runtime probe.
        in_features = args.get("in_features")
        out_features = args.get("out_features")
        if in_features and out_features and not any(
                in_features % thread_k == 0 and out_features % thread_n == 0
                    for thread_k, thread_n in cls.IN_OUTPUT_FEATURES_DIVISIBLE_BY
        ):
            raise ValueError(f"{cls} not supported `infeatures`: {in_features} and `outfeatures`: {out_features}.")

        return super().validate(**args)

    @classmethod
    def validate_device(cls, device: DEVICE | torch.device):
        # The native kernel runs Marlin, so it needs SM80 and has no ROCm path.
        # The portable subclass clears this flag: it computes with a plain FP32
        # matmul, so neither restriction applies to it. Keeping the difference
        # as data means one implementation and no `super()` call that skips a
        # class in the MRO.
        if not cls.MARLIN_DEVICE_RESTRICTIONS:
            super().validate_device(device)
            return
        # ROCm exposes the CUDA device namespace through torch, so the device
        # check alone would accept a cuda:N target.  Reject it explicitly here
        # instead of inferring CUDA capability from a HIP device.
        if IS_ROCM:
            raise NotImplementedError(QQQ_ROCM_UNSUPPORTED)
        super().validate_device(device)
        if (device.type if isinstance(device, torch.device) else device) in ("cuda", DEVICE.CUDA):
            targets = (
                (device,)
                if isinstance(device, torch.device)
                else tuple(torch.device(f"cuda:{index}") for index in range(torch.cuda.device_count()))
            )
            if not targets or any(torch.cuda.get_device_capability(target)[0] < 8 for target in targets):
                raise NotImplementedError("Marlin kernel only supports compute capability >= 8.0.")

    def post_init(self):
        super().post_init()

        self.s_channel = self.s_channel.to(dtype=torch.float32)
        self.s_group = self.s_group.to(dtype=torch.float16)
        self._validate_loaded_state()

    def _validate_loaded_state(self) -> None:
        """Reject a grouped checkpoint whose stored scale cannot decode.

        The grouped payload stores ``raw_group_scale / s_channel`` in FP16.
        A zero or non-finite ratio silently erases a nonzero group, so fail
        closed at load time instead of producing an all-zero weight plane.
        The channelwise payload stores one channel scale, which may be zero
        only for an all-zero output row.
        """

        channel = self.s_channel
        expected_channel = (1, self.out_features)
        if tuple(channel.shape) != expected_channel:
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: unexpected s_channel shape "
                f"{tuple(channel.shape)}; expected {expected_channel}."
            )

        if self.group_size == self.in_features:
            if not bool((torch.isfinite(channel) & (channel >= 0)).all()):
                raise ValueError(
                    "Channelwise QQQ requires one finite, non-negative s_channel per output."
                )
            return

        groups = self.in_features // self.group_size
        expected = (groups, self.out_features)
        if not bool((torch.isfinite(channel) & (channel > 0)).all()):
            raise ValueError("Grouped QQQ requires one finite, positive s_channel per output.")

        s_group = self.s_group
        if tuple(s_group.shape) != expected:
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: unexpected s_group shape "
                f"{tuple(s_group.shape)}; expected {expected}."
            )
        if not bool(torch.isfinite(s_group).all()):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: s_group contains non-finite values."
            )
        if bool((s_group < 0).any()):
            raise ValueError(
                f"{type(self).__name__} `{self.name}`: s_group contains negative values."
            )

        if not bool((s_group == 0).any()):
            return
        zero_scales = self._unpermute_scales(s_group == 0, self._scale_perm_i)
        # Decode only the affected groups, one at a time. B stores 16 input
        # rows per packed row and each group spans a whole number of these tiles.
        tiles = self.group_size // self.tile
        for group in zero_scales.any(dim=1).nonzero().flatten().tolist():
            codes = self._unpack_code_rows(self.B[group * tiles:(group + 1) * tiles])
            if bool((codes[:, zero_scales[group]] != 8).any()):
                raise ValueError("QQQ s_group is zero for a group with nonzero weight codes.")

    def _unpack_code_rows(self, packed: torch.Tensor) -> torch.Tensor:
        unpacked = _unpack_uint4(packed)
        perm_i = self._perm_i.to(device=unpacked.device)
        unpacked = unpacked.reshape(-1, self._perm_i.numel())[:, perm_i].reshape(
            packed.shape[0],
            self.out_features * self.tile,
        )
        return (
            unpacked.reshape(
                packed.shape[0],
                self.out_features // self.tile,
                self.tile,
                self.tile,
            )
            .permute(0, 2, 1, 3)
            .reshape(-1, self.out_features)
        )

    def _unpermute_scales(self, scales: torch.Tensor, inverse_perm: torch.Tensor) -> torch.Tensor:
        inverse_perm = inverse_perm.to(device=scales.device)
        return scales.reshape(-1, inverse_perm.numel())[:, inverse_perm].reshape(scales.shape)

    def list_buffers(self) -> List:
        buf = super().list_buffers()
        if hasattr(self, "B") and self.B is not None:
            buf.append(self.B)
        if hasattr(self, "s_channel") and self.s_channel is not None:
            buf.append(self.s_channel)
        if hasattr(self, "s_group") and self.s_group is not None:
            buf.append(self.s_group)
        if hasattr(self, "workspace") and self.workspace is not None:
            buf.append(self.workspace)
        return buf

    def _reduce_scratch(
        self,
        device: Optional[torch.device] = None,
        rows: Optional[int] = None,
    ) -> torch.Tensor:
        """Allocate the INT32 reduce scratch for this kernel call.

        The native kernel consumes ``C`` for the duration of one call and does
        not read its initial contents, so every call allocates its own buffer
        instead of sharing a process-wide cache that outlives the model
        (#4621).  One allocation also serves both the eager and the compiled
        path: nothing here can be captured as a graph constant.

        When the launch geometry gives every threadblock whole output-column
        slices, ``global_reduce`` never runs and ``C`` is never touched.  A
        single-row placeholder keeps the operand valid without allocating the
        full ``M x N`` INT32 reduce buffer for prefill.  Decode batches up to
        64 rows keep the original allocation so the hot path stays unchanged.
        """

        if device is None:
            device = self.B.device if hasattr(self, "B") else torch.device("cpu")
        # Keep the decode path unchanged: a batch up to 64 rows only ever
        # allocates at most 64 rows of C, so the geometry check is only worth
        # its host-side cost for the larger prefill scratch.
        if rows is not None and rows > 64:
            target = torch.device(device)
            if target.type == "cuda":
                index = target.index
                if index is None:
                    index = torch.cuda.current_device()
                sms = _cuda_multi_processor_count(index)
                # The native kernel always stages grouped scales as g128.
                group_size = -1 if self.group_size == self.in_features else 128
                if not _qqq_uses_global_reduce(
                    rows,
                    self.in_features,
                    self.out_features,
                    group_size,
                    self.max_par,
                    sms,
                ):
                    return torch.empty(
                        (1, self.out_features), dtype=torch.int32, device=target
                    )
            device = target
        return _allocate_reduce_scratch(
            device, self.out_features, self.max_par, rows=rows
        )

    def pack(self, linear: torch.nn.Module, scales: torch.Tensor, s_extra=None):
        """Pack a fake-quantized linear layer into the Marlin representation."""
        raw_scales = scales.t()
        zero_scales = None
        if self.group_size != self.in_features:
            if s_extra is None or s_extra.numel() != self.out_features:
                raise ValueError("Grouped QQQ pack requires one s_channel scale per output.")
            if raw_scales.shape != (self.in_features // self.group_size, self.out_features):
                raise ValueError("Grouped QQQ pack requires one scale per group and output.")
            s_extra = s_extra.reshape(1, -1).to(dtype=torch.float32)
            if not bool(torch.isfinite(s_extra).all()) or not bool((s_extra > 0).all()):
                raise ValueError(
                    "QQQ pack requires a finite, positive s_channel scale."
                )
            if not bool(torch.isfinite(raw_scales).all()):
                raise ValueError("QQQ pack requires finite group scales.")
            if bool((raw_scales < 0).any()):
                raise ValueError("QQQ pack requires non-negative group scales.")

            # The grouped payload stores raw_scale / s_channel in FP16. A
            # positive ratio that rounds to zero would erase a nonzero group at
            # decode time, so fail closed instead of persisting that checkpoint.
            zero_scales = raw_scales == 0
            ratio = raw_scales.float() / s_extra
            if not bool(torch.isfinite(ratio).all()):
                raise ValueError("QQQ pack produced a non-finite group scale ratio.")
            packed_s_group = ratio.to(dtype=torch.float16)
            if not bool(torch.isfinite(packed_s_group).all()):
                raise ValueError("QQQ pack produced a non-finite FP16 group scale.")
            lost = ~zero_scales & (packed_s_group == 0)
            if bool(lost.any()):
                raise ValueError(
                    "QQQ pack lost a nonzero group: its FP16 scale rounded to zero."
                )
            packed_s_group = packed_s_group.reshape(
                (-1, len(self._scale_perm))
            )[:, self._scale_perm].reshape((-1, self.out_features)).contiguous()
            packed_s_channel = s_extra.reshape(
                (-1, len(self._scale_perm_single))
            )[:, self._scale_perm_single].reshape((-1, self.out_features)).contiguous()
        else:
            if raw_scales.shape != (1, self.out_features):
                raise ValueError("Channelwise QQQ pack requires one scale per output.")
            if not bool(torch.isfinite(raw_scales).all()):
                raise ValueError("QQQ pack requires finite channel scales.")
            if bool((raw_scales < 0).any()):
                raise ValueError("QQQ pack requires non-negative channel scales.")

            zero_scales = raw_scales == 0
            packed_s_group = None
            packed_s_channel = (
                # The stored channel scale is FP32; dividing in FP16 first
                # can round a representable FP32 scale all the way to zero.
                (raw_scales.float() / (2 ** (8 - self.bits)))
                .reshape((-1, len(self._scale_perm_single)))[:, self._scale_perm_single]
                .to(dtype=torch.float32)
                .reshape((-1, self.out_features))
                .contiguous()
            )

        input_chunk_size = min(1024, self.in_features)
        output_chunk_size = min(256, self.out_features)
        input_chunk_size -= input_chunk_size % self.tile
        output_chunk_size -= output_chunk_size % 64
        if input_chunk_size == 0 or output_chunk_size == 0:
            raise ValueError(
                f"QQQ pack requires dimensions divisible by {self.tile} and 64, "
                f"got in_features={self.in_features}, out_features={self.out_features}"
            )

        weight = linear.weight.data
        if is_transformers_conv1d(linear):
            # ``transformers.Conv1D`` stores ``[in_features, out_features]``;
            # the tiling below addresses the logical ``[out, in]`` layout.
            weight = weight.t()

        code_scales = raw_scales
        if zero_scales is not None and bool(zero_scales.any()):
            if self.group_size != self.in_features:
                # Reduce each group to its extrema so validation needs only
                # group-sized metadata and finishes before any packed copies.
                grouped_weight = weight.reshape(self.out_features, -1, self.group_size)
                nonzero_groups = (grouped_weight.amin(dim=-1) != 0) | (
                    grouped_weight.amax(dim=-1) != 0
                )
                zero_groups = zero_scales.t().to(device=nonzero_groups.device)
                if bool((zero_groups & nonzero_groups).any()):
                    raise ValueError("QQQ pack found a zero group scale for nonzero weights.")
            else:
                nonzero_rows = (weight.amin(dim=1) != 0) | (weight.amax(dim=1) != 0)
                zero_rows = zero_scales.reshape(-1).to(device=nonzero_rows.device)
                if bool((zero_rows & nonzero_rows).any()):
                    raise ValueError(
                        "QQQ pack found a zero channel scale for nonzero weights."
                    )

            # Divide zero weights by one to get the zero code (nibble 8 for
            # grouped, nibble 0 for channelwise).
            code_scales = raw_scales.masked_fill(zero_scales, 1)

        packed_weight = torch.empty(
            (self.in_features // self.tile, self.out_features * 2),
            dtype=torch.int32,
            device=CPU,
        )
        perm = self._perm.to(device=weight.device)
        lane_shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=weight.device)
        for input_start in range(0, self.in_features, input_chunk_size):
            input_end = min(input_start + input_chunk_size, self.in_features)
            input_size = input_end - input_start
            if input_size % self.tile != 0:
                raise ValueError("QQQ pack input chunk is not tile aligned")

            input_indices = torch.arange(
                input_start,
                input_end,
                device=weight.device,
                dtype=torch.long,
            )
            if self.group_size != self.in_features:
                group_indices = torch.div(input_indices, self.group_size, rounding_mode="floor")

            for output_start in range(0, self.out_features, output_chunk_size):
                output_end = min(output_start + output_chunk_size, self.out_features)
                output_size = output_end - output_start
                if output_size % 64 != 0:
                    raise ValueError("QQQ pack output chunk is not permutation aligned")

                weight_chunk = weight[output_start:output_end, input_start:input_end].transpose(0, 1)
                # Expand only the active output tile, never all output columns.
                scale_chunk_view = code_scales[:, output_start:output_end]
                if self.group_size != self.in_features:
                    scale_chunk_view = scale_chunk_view.index_select(0, group_indices)
                codes = weight_chunk.float() / scale_chunk_view.float()
                del scale_chunk_view
                codes = torch.round(codes)
                if self.group_size != self.in_features:
                    codes.add_((self.maxq + 1) // 2).clamp_(0, self.maxq)
                else:
                    # Channelwise codes are signed INT4, unlike the biased
                    # unsigned codes used by the grouped representation.
                    codes.clamp_(-(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1)
                codes = codes.to(dtype=torch.int32)

                transformed = codes.reshape(
                    input_size // self.tile,
                    self.tile,
                    output_size // self.tile,
                    self.tile,
                ).permute(0, 2, 1, 3).reshape(
                    input_size // self.tile,
                    output_size * self.tile,
                )
                del codes
                transformed = transformed.reshape(-1, perm.numel()).index_select(1, perm).reshape(
                    input_size // self.tile,
                    output_size * self.tile,
                )
                # Each INT32 word holds eight 4-bit lanes. Shifting the lanes
                # into disjoint bit fields and summing produces the same word
                # as eight bitwise_or_ updates, in one broadcasted reduction.
                # index_select owns fresh storage, so the lanes can be
                # masked and shifted there without two more INT32 tiles.
                lanes = transformed.view(input_size // self.tile, output_size * 2, 8)
                lanes.bitwise_and_(0xF).bitwise_left_shift_(lane_shifts)
                packed_chunk = lanes.sum(dim=-1, dtype=torch.int32)
                del lanes

                packed_weight[
                    input_start // self.tile:input_end // self.tile,
                    output_start * 2:output_end * 2,
                ].copy_(packed_chunk.to(device=CPU))
                del transformed, packed_chunk

        self.register_buffer("B", packed_weight)
        if self.group_size != self.in_features:
            self.register_buffer("s_group", packed_s_group)
            self.register_buffer("s_channel", packed_s_channel)
        else:
            if "s_group" not in self._buffers:
                self.register_buffer(
                    "s_group",
                    torch.tensor([], dtype=torch.float16),
                )
            self.register_buffer("s_channel", packed_s_channel)
            self.register_buffer("s_group", torch.empty(0, dtype=torch.float16, device=packed_s_channel.device))
        # Quantization constructs QQQLinear with register_buffers=False. Its
        # packed instance still needs the nonpersistent runtime scratch buffers
        # that a checkpoint-loaded instance receives in __init__.
        if not hasattr(self, "workspace"):
            self.register_buffer(
                "workspace",
                torch.zeros(
                    _workspace_numel(self.out_features, self.max_par),
                    dtype=torch.int32,
                    device=packed_weight.device,
                ),
                persistent=False,
            )
        if linear.bias is not None:
            # A bias is model-dtype storage, not quantization state: narrowing
            # a finite BF16 bias into the FP16 placeholder turns e.g. 65536
            # into +inf before any kernel runs (#5603). Keep the source width
            # and let each forward promote it at the accumulation epilogue.
            bias = linear.bias.detach().to(device=packed_weight.device)
            if "bias" in self._buffers:
                if self.bias.dtype != bias.dtype:
                    self.register_buffer("bias", bias)
                else:
                    self.bias.copy_(bias)
            else:
                self.register_buffer("bias", bias)
            self.bias_dtype = bias.dtype
        elif not hasattr(self, "bias"):
            self.bias = None
        # A repack replaces ``B``/scales, so any derived CPU cache (and the
        # runtime-only layout it may have installed) is stale.
        clear = getattr(self, "clear_weight_cache", None)
        if callable(clear):
            clear()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Adopt the checkpoint bias width before the generic buffer copy.

        ``nn.Module.load_state_dict`` copies into the preallocated FP16
        placeholder, so a BF16 checkpoint bias would be narrowed - and can
        become +inf - before the kernel ever runs (#5603). Replacing the
        buffer with the checkpoint width makes the generic ``copy_`` exact.
        """
        key = prefix + "bias"
        incoming = state_dict.get(key)
        current = getattr(self, "bias", None)
        if (
            isinstance(incoming, torch.Tensor)
            and isinstance(current, torch.Tensor)
            and current.device.type != "meta"
            and incoming.dtype != current.dtype
            and incoming.shape == current.shape
        ):
            self.bias = incoming.to(device=current.device)
            self.bias_dtype = self.bias.dtype
        return super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    # activation int8 quantization
    def dynamic_quant(self, x: torch.Tensor):
        if (x.device.type == "cuda" and x.ndim and 0 < x.shape[-1] <= 32768
                and x.dtype in QQQ_ACTIVATION_DTYPES):
            if dynamo_is_compiling():
                return _compiled_quant(x)
            quantizer = _qqq_gpu_quantizer()
            if quantizer is not None:
                return quantizer(x)
        # The native kernel reads 1-D/2-D strided views directly and always
        # returns contiguous INT8 codes.  When it is unavailable, the portable
        # helper also returns a packed contiguous buffer, because ``qqq_gemm``
        # reads the operand row-major with no stride argument (#4740).
        #
        # GSQ calibration calls the same helper, so the Hessian and cross moment
        # describe the codes and FP32 scale this path produces rather than a
        # separate FP16-narrowed grid.
        return qqq_activation_quantize(x)

    def _kernel_bias(self, device) -> Optional[torch.Tensor]:
        """Return the FP32, output-column-ordered bias operand for this call.

        The kernel adds the bias to the complete FP32 reduction, so the launch
        operand must be FP32: narrowing a finite bias the activation dtype
        cannot hold would change the result before the cancellation (#5725).
        ``self.bias`` keeps the checkpoint width and order; the converted copy
        lives only for this call.
        """
        bias = self.bias
        if bias is None:
            return None
        if bias.device != device:
            bias = bias.to(device=device)
        if bias.dtype != torch.float32:
            bias = bias.to(dtype=torch.float32)
        if bias.dim() != 1:
            bias = bias.reshape(-1)
        return bias if bias.is_contiguous() else bias.contiguous()

    def _split_k_locks(self, device) -> torch.Tensor:
        """A fresh zeroed split-K lock array for one forward call.

        ``qqq_gemm.cu`` spins on and resets these counters, so a single
        per-module buffer lets two streams serving the same module corrupt each
        other's counters and deadlock (#4665). EXL3 allocates its locks per
        call for the same reason; this array is a few hundred int32 slots.
        """
        return scratch(
            _workspace_numel(self.out_features, self.max_par),
            dtype=torch.int32, device=device, zero=True,
        )

    def _gpu_activation_chunk_rows(
        self,
        activation: torch.Tensor,
        rows: int,
        output_chunk_elements: Optional[int] = None,
    ) -> Optional[int]:
        """Rows per fused-GEMM chunk, or ``None`` when the whole batch fits."""

        if rows <= 1 or activation.ndim < 2:
            return None
        if output_chunk_elements is None:
            output_chunk_elements = _GPU_ACTIVATION_OUTPUT_CHUNK_ELEMENTS
        # The chunk carries at least enough output work to amortize its launch,
        # while the activation codes stay within the bounded scratch budget.
        min_output_rows = (
            output_chunk_elements + self.out_features - 1
        ) // self.out_features
        max_code_rows = max(
            1, _GPU_ACTIVATION_CODE_CHUNK_ELEMENTS // self.in_features
        )
        chunk_rows = max(min_output_rows, max_code_rows)
        from .qqq_gemm_tiles import qqq_gemm_tile

        group_size = 0 if self.group_size == self.in_features else self.group_size
        block_m = qqq_gemm_tile(
            rows, group_size, tuning_family(activation.device)
        )[0]
        chunk_rows = ((chunk_rows + block_m - 1) // block_m) * block_m
        if chunk_rows >= rows:
            return None
        if activation.is_contiguous() or activation.ndim == 2:
            return chunk_rows
        if activation.ndim != 3:
            return None
        # A non-contiguous 3-D activation is chunked along its trailing leading
        # axis so each output slice stays contiguous in flattened row order.
        axis = 1 if activation.shape[1] != 1 else 0
        if activation.shape[axis] >= chunk_rows:
            return chunk_rows
        return None

    def _native_activation_chunk_rows(
        self, activation: torch.Tensor, rows: int
    ) -> Optional[int]:
        """Native chunk rows that never enlarge the per-call reduce scratch."""

        chunk_rows = self._gpu_activation_chunk_rows(activation, rows)
        if chunk_rows is None or activation.device.type != "cuda":
            return chunk_rows
        target = torch.device(activation.device)
        index = target.index
        if index is None:
            index = torch.cuda.current_device()
        sms = _cuda_multi_processor_count(index)
        # The native kernel always stages grouped scales as g128.
        group_size = -1 if self.group_size == self.in_features else 128

        def scratch_rows(batch_rows: int) -> int:
            if _qqq_uses_global_reduce(
                batch_rows,
                self.in_features,
                self.out_features,
                group_size,
                self.max_par,
                sms,
            ):
                return _reduce_scratch_rows(batch_rows, self.max_par)
            return 1

        full_rows = scratch_rows(rows)
        from .qqq_gemm_tiles import qqq_gemm_tile

        tile_group = 0 if self.group_size == self.in_features else self.group_size
        block_m = qqq_gemm_tile(
            rows, tile_group, tuning_family(activation.device)
        )[0]
        # ``qqq_cuda`` consumes up to ``max_par * 64`` rows per kernel launch.
        # Keep chunk boundaries on that batch pitch so chunking does not add
        # partial native launches beyond the full-batch call.
        batch_rows = 64 * self.max_par
        chunk_rows = ((chunk_rows + batch_rows - 1) // batch_rows) * batch_rows
        if chunk_rows >= rows:
            return None
        # The geometry check is not monotonic in the batch size.  Prefer a
        # larger launch-aligned chunk when it needs no more C rows than the full
        # batch it replaces, keeping launch overhead amortized.
        candidate = chunk_rows
        for _ in range(64):
            if candidate >= rows:
                break
            if scratch_rows(candidate) <= full_rows:
                return candidate
            candidate += block_m
        return None

    def _native_qqq_gemm_chunk(
        self,
        activation: torch.Tensor,
        out: torch.Tensor,
        bias: Optional[torch.Tensor],
        locks: torch.Tensor,
    ) -> None:
        """Quantize and multiply one bounded row chunk into ``out``."""

        rows = self.input_rows(activation)
        quant_a, s1 = self.dynamic_quant(activation)
        if quant_a.shape != (rows, self.in_features):
            quant_a = quant_a.reshape(rows, self.in_features)
        if s1.shape != (rows, 1):
            s1 = s1.reshape(rows, 1)
        mul(
            quant_a,
            self.B,
            self._reduce_scratch(activation.device, rows=rows),
            out,
            s1,
            self.s_channel,
            self.s_group,
            locks,
            max_par=self.max_par,
            bias=bias,
        )

    def _native_qqq_forward_chunked(
        self,
        activation: torch.Tensor,
        chunk_rows: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run the native GEMM over bounded activation-code chunks."""

        rows = self.input_rows(activation)
        out = torch.empty(
            (rows, self.out_features),
            dtype=out_dtype,
            device=activation.device,
        )
        bias = self._kernel_bias(activation.device)
        # Chunk launches are sequential on one stream; the kernel resets every
        # lock it touches, so one zeroed array serves the whole forward.
        locks = self._split_k_locks(activation.device)
        if activation.is_contiguous():
            flat = activation.reshape(rows, self.in_features)
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                self._native_qqq_gemm_chunk(
                    flat[start:stop], out[start:stop], bias, locks
                )
        elif activation.ndim == 2:
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                self._native_qqq_gemm_chunk(
                    activation[start:stop], out[start:stop], bias, locks
                )
        elif activation.shape[1] == 1:
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                self._native_qqq_gemm_chunk(
                    activation[start:stop], out[start:stop], bias, locks
                )
        else:
            axis_rows = activation.shape[1]
            for batch in range(activation.shape[0]):
                for start in range(0, axis_rows, chunk_rows):
                    stop = min(axis_rows, start + chunk_rows)
                    row_start = batch * axis_rows + start
                    self._native_qqq_gemm_chunk(
                        activation[batch, start:stop],
                        out[row_start:row_start + stop - start],
                        bias,
                        locks,
                    )
        return out

    def forward(self, A):
        rows = self.input_rows(A)
        A_dtype = A.dtype
        # The kernel writes the activation dtype, so it only has 16-bit output
        # epilogues. Do not narrow FP32 here: that would change the activation's
        # range before dynamic_quant.
        if rows != 0 and A_dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError(
                f"{type(self).__name__} supports FP16 and BF16 activations, got {A_dtype}. "
                "For FP32 activations, use BACKEND.QQQ_TORCH."
            )
        if rows == 0 or self.out_features == 0:
            return self.empty_linear_output(A)

        out_shape = A.shape[:-1] + (self.out_features,)
        if (
            rows > 16
            and rows * self.in_features > _GPU_ACTIVATION_CODE_CHUNK_ELEMENTS
            and A.device.type == "cuda"
        ):
            min_chunk_rows = max(
                (_GPU_ACTIVATION_OUTPUT_CHUNK_ELEMENTS + self.out_features - 1)
                // self.out_features,
                max(1, _GPU_ACTIVATION_CODE_CHUNK_ELEMENTS // self.in_features),
            )
            chunk_rows = (
                self._native_activation_chunk_rows(A, rows)
                if rows > min_chunk_rows
                else None
            )
            if chunk_rows is not None:
                D = self._native_qqq_forward_chunked(
                    A, chunk_rows, A_dtype
                ).reshape(out_shape)
                A_flat = (
                    A.reshape(rows, A.shape[-1])
                    if self.adapter is not None
                    else None
                )
                return finish_adapter(A_flat, D, self.adapter, output_dtype=A_dtype)
        quant_A, s1 = self.dynamic_quant(A)
        if quant_A.shape != (rows, A.shape[-1]):
            quant_A = quant_A.reshape(rows, A.shape[-1])
        if s1.shape != (rows, 1):
            s1 = s1.reshape(rows, 1)
        D = torch.empty(rows, self.out_features, dtype=A.dtype, device=A.device)
        mul(
            quant_A, # A
            self.B, # B
            self._reduce_scratch(A.device, rows=rows), # C
            D, # D
            s1, # s1
            self.s_channel, # s2
            self.s_group, # s3
            self._split_k_locks(A.device),
            max_par=self.max_par,
            bias=self._kernel_bias(A.device),
        )

        # TODO: check if we should reshape at end
        D = D.reshape(out_shape)

        A_flat = A.reshape(rows, A.shape[-1]) if self.adapter is not None else None
        return finish_adapter(A_flat, D, self.adapter, output_dtype=A_dtype)


class _GPUPackedWeight(NamedTuple):
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    key: tuple
    event: torch.cuda.Event
    stream: torch.cuda.Stream


class QQQTorchLinear(QQQLinear):
    # Measured on GB10 (sm_121), torch 2.11.0+cu130: eager, dynamo, aot_eager,
    # inductor and reduce-overhead all pass. Explicit torch.cuda.graph capture
    # fails: forward copies the CPU `_scale_perm_single_i` table to the device.
    # CPU, torch 2.16.0.dev20261021+cpu: eager=True, graph_breaks=0, and
    # dynamo/aot_eager/inductor all pass. The packed CPU kernel
    # (`qqq_int4`) now has a FakeTensor impl, and the traced forward reads the
    # kernel handle and packed cache the eager warmup published instead of
    # calling `_qqq_cpu_kernel()` (importlib) and `_packed_weight_for_cpu()`
    # (RLock + checkpoint rewrite). A compile before any eager call takes the
    # traceable `torch._int_mm` path instead.
    # ... and a static-cache `generate()` is a win on this torch kernel:
    # Qwen2.5-0.5B-Instruct QQQ, bf16, RTX 4090 (sm_89), torch 2.15.0+cu132,
    # 4 left-padded prompts x 32 greedy tokens: 2.08 s eager -> 0.48 s compiled
    # (4.3x), 1 dynamo graph, 0 graph breaks (#5102). The 172-graph /
    # 24-115-break number this declaration used to cite came from the AUTO
    # `QQQLinear` CUDA kernel, not from this torch kernel; #5075 made the packed
    # QQQ op traceable, so the copied reason was stale.


    TRAITS = frozenset({KERNEL_TRAIT.GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.COMPILE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.CUDAGRAPH,
        compile_level_by_device={"cpu": COMPILE_LEVEL.INDUCTOR},
        backends=(BACKEND.QQQ_TORCH,),
        methods=(METHOD.QQQ,),
        formats={FORMAT.QQQ: 90},
        bits=(4,),
        group_sizes=(-1, 128),
        desc_act=(False,),
        sym=(True,),
        in_features_divisible_by=(64,),
        out_features_divisible_by=(64,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM, DEVICE.XPU, DEVICE.NPU, DEVICE.MPS),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int32,),
        adapters=(Lora,),
        dtypes=tuple(QQQ_ACTIVATION_DTYPES),
    )
    QUANT_TYPE = "qqq"

    #: Runtime state that ``__init__`` normally creates. ``rehome_quantized_kernel``
    #: reinterprets an already-built ``QQQLinear`` by assigning ``__class__``, which
    #: never runs this ``__init__``, so every read has to find a class-level default
    #: as well (#4940; the same class-swap path broke #4451 before it).
    _torch_packed_cache = None
    _torch_packed_cache_key = None
    _torch_dropped_checkpoint = None
    #: Packed logical INT4 layout and unpermuted scales for the fused GPU
    #: GEMM.  This is the same 4-bits-per-weight storage as ``B``, not an
    #: expanded INT8/FP32 plane.
    _torch_gpu_packed_cache: _GPUPackedWeight | None = None
    #: Resolved packed-CPU kernel handle, published by the eager warmup so a
    #: traced forward never calls ``_qqq_cpu_kernel()`` (importlib is skipped by
    #: dynamo). ``None`` means the AVX512 kernel is unavailable.
    _torch_cpu_kernel = None
    # ``None`` means "no failed shape recorded yet": a shared class-level ``set``
    # would leak one module's failures into every other module.
    _torch_int_mm_failed_shapes = None

    #: This kernel computes with a plain FP32 matmul, so it needs neither the
    #: Marlin compute-capability floor nor the CUDA-only requirement. Without
    #: this, a pre-Ampere NVIDIA card that could run the fallback is rejected at
    #: selection time.
    MARLIN_DEVICE_RESTRICTIONS = False

    @classmethod
    def _init_runtime_state(cls, module) -> None:
        """Install per-instance runtime state on a class-swapped module.

        ``_switch_quant_linear_class`` assigns ``__class__`` without running
        ``__init__``, so the target kernel has to be able to initialise the
        attributes it reads. Keeping this a hook means the next attribute added
        here is picked up by the swap instead of raising ``AttributeError`` at
        the end of ``quantize()`` (#4940).
        """

        module._torch_packed_cache = None
        module._torch_packed_cache_key = None
        module._torch_dropped_checkpoint = None
        module._torch_gpu_packed_cache = None
        module._torch_cpu_kernel = None
        module._torch_int_mm_failed_shapes = set()

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.QQQ_TORCH)
        super().__init__(*args, **kwargs)
        # ``_torch_dropped_checkpoint`` is ``{name: (shape, dtype)}`` for the
        # checkpoint tensors the packed CPU cache replaced; ``None`` means the
        # checkpoint layout is still resident.
        self._init_runtime_state(self)

    def post_init(self):
        self._materialize_dropped_checkpoint()
        super().post_init()
        self.clear_weight_cache()

    def _failed_int_mm_shapes(self) -> set:
        """Per-instance ``torch._int_mm`` failure memo, created on demand."""

        failed_shapes = getattr(self, "_torch_int_mm_failed_shapes", None)
        if failed_shapes is None:
            failed_shapes = set()
            self._torch_int_mm_failed_shapes = failed_shapes
        return failed_shapes

    def clear_weight_cache(self) -> None:
        # The packed cache is the only remaining copy of ``B``/the scales once
        # it has replaced them, so restore the checkpoint layout first.
        self._materialize_dropped_checkpoint()
        self._torch_packed_cache = None
        self._torch_packed_cache_key = None
        self._torch_gpu_packed_cache = None
        self._failed_int_mm_shapes().clear()

    @classmethod
    def validate_once(cls) -> Tuple[bool, Optional[Exception]]:
        return True, None

    def _checkpoint_B(self) -> torch.Tensor:
        """Checkpoint-packed INT4 words for the live weight layout."""
        return self.B

    def _checkpoint_scale(self, name: str) -> torch.Tensor:
        """Checkpoint scale tensor for ``name`` for the live weight layout."""
        return getattr(self, name)

    def _unpack_weight_codes(self) -> torch.Tensor:
        return self._unpack_code_rows(self._checkpoint_B())

    def _gpu_weight_state_key(self):
        """Identity of the checkpoint weight and scales the GPU cache mirrors."""

        return (
            tensor_cache_key(self.B),
            tensor_cache_key(self.s_channel),
            tensor_cache_key(self.s_group),
            self.group_size,
            self.in_features,
            self.out_features,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def _build_gpu_packed_weight(self):
        """Build the packed logical INT4 layout for the fused GEMM.

        ``packed[k // 8, n]`` stores the code for ``k = 8 * (k // 8) + lane``
        in nibble ``lane``.  This is the checkpoint's 4-bits-per-weight
        storage in a decode-friendly order, not an INT8 or FP32 expansion, and
        the scales are the checkpoint scales unpermuted once.
        """
        from . import qqq_cuda

        checkpoint = self._checkpoint_B()
        if torch.version.hip is None and qqq_cuda.driver is not None and checkpoint.is_cuda:
            repack = _compiled_repack if dynamo_is_compiling() else qqq_cuda.repack_weight
            packed = repack(checkpoint, self.group_size != self.in_features)
        else:
            from .qqq_gemm_triton import _repack_qqq_weight

            packed = _repack_qqq_weight(checkpoint, self._perm_i)
        if self.group_size == self.in_features:
            s_group = torch.empty(
                0, dtype=self.s_group.dtype, device=packed.device
            )
        else:
            s_group = self._unpermute_scales(
                self._checkpoint_scale("s_group"), self._scale_perm_i
            ).contiguous()
        s_channel = (
            self._unpermute_scales(
                self._checkpoint_scale("s_channel"),
                self._scale_perm_single_i,
            )
            .to(torch.float32)
            .reshape(-1)
            .contiguous()
        )
        return packed, s_group, s_channel

    def _gpu_packed_weight(self):
        """Read the fused operands, ordering shared storage across streams."""

        if dynamo_is_compiling():
            cached = self._torch_gpu_packed_cache
            if cached is None:
                # These tensors belong to the graph. Publishing them would let
                # other streams and later graph replays consume graph-owned storage.
                return self._build_gpu_packed_weight()
        else:
            cached = self._get_or_build_gpu_packed_weight()

        current = torch.cuda.current_stream(cached.tensors[0].device)
        if current != cached.stream:
            current.wait_event(cached.event)
            for tensor in cached.tensors:
                tensor.record_stream(current)
        return cached.tensors

    def _get_or_build_gpu_packed_weight(self) -> _GPUPackedWeight:
        with self._cpu_transform_lock:
            key = self._gpu_weight_state_key()
            cached = self._torch_gpu_packed_cache
            if cached is None or cached.key != key:
                tensors = self._build_gpu_packed_weight()
                stream = torch.cuda.current_stream(self.B.device)
                event = torch.cuda.Event()
                event.record(stream)
                # Publish the operands and their readiness as one snapshot.
                cached = _GPUPackedWeight(tensors, key, event, stream)
                self._torch_gpu_packed_cache = cached
            return cached

    def _can_use_gpu_qqq_gemm(
        self,
        activation: torch.Tensor,
        quant_a: torch.Tensor,
        s1: torch.Tensor,
        rows: int | None = None,
    ) -> bool:
        """Whether the fused W4A8 GEMM serves this call.

        The kernel is enabled on the measured tuning families (Ada/Blackwell
        CUDA and RDNA4 ROCm).  Other families keep the portable Torch path
        until their launch is measured.  Compilation keeps the same fused
        launch. The graph reuses stream-ordered cached operands when available
        and builds call-local packed operands otherwise.
        """

        if not self._gpu_qqq_eligible(activation):
            return False
        if (
            quant_a.dtype is not torch.int8
            or not quant_a.is_contiguous()
            or quant_a.shape
            != (
                self.input_rows(activation) if rows is None else rows,
                self.in_features,
            )
        ):
            return False
        if (
            s1.dtype is not torch.float32
            or s1.device != activation.device
            or s1.numel() != quant_a.shape[0]
            or not s1.is_contiguous()
        ):
            return False
        return True

    def _gpu_qqq_eligible(self, activation: torch.Tensor) -> bool:
        """Whether the fused GEMM's static device and shape gates pass."""

        if activation.device.type != "cuda":
            return False
        if activation.dtype not in (torch.float16, torch.bfloat16):
            return False
        if _qqq_gpu_gemm() is None:
            return False
        if tuning_family(activation.device) not in (
            "ada",
            "blackwell",
            "rdna4",
        ):
            return False
        if getattr(self, "B", None) is None or self.B.device != activation.device:
            return False
        # INT32 accumulation is exact only while the reduction cannot wrap.
        if (
            self.in_features % 8
            or self.in_features > INT8_INT32_MAX_REDUCTION
        ):
            return False
        group_size = self.group_size
        if group_size == self.in_features:
            return True
        return group_size == 128 and self.in_features % 128 == 0

    def _gpu_qqq_bias(self, device: torch.device) -> Optional[torch.Tensor]:
        """Return the contiguous bias operand for one fused GEMM call."""

        bias = self.bias
        if bias is None:
            return None
        if bias.device != device:
            bias = bias.to(device)
        if bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            bias = bias.to(torch.float32)
        if not bias.is_contiguous():
            bias = bias.contiguous()
        return bias

    def _gpu_qqq_gemm_chunk(
        self,
        activation: torch.Tensor,
        out: torch.Tensor,
        packed: torch.Tensor,
        s_group: torch.Tensor,
        s_channel: torch.Tensor,
        bias: Optional[torch.Tensor],
        group_size: int,
    ) -> None:
        """Quantize and multiply one bounded row chunk into ``out``."""

        rows, in_features = out.shape[0], self.in_features
        quant_a, s1 = self.dynamic_quant(activation)
        if quant_a.shape != (rows, in_features):
            quant_a = quant_a.reshape(rows, in_features)
        if s1.shape != (rows, 1):
            s1 = s1.reshape(rows, 1)
        gemm = _qqq_gpu_gemm()
        gemm(
            quant_a,
            packed,
            s_group,
            s_channel,
            s1,
            bias,
            out,
            group_size=group_size,
        )

    def _gpu_qqq_forward_chunked(
        self,
        activation: torch.Tensor,
        chunk_rows: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run the fused GEMM over bounded activation-code chunks."""

        rows = self.input_rows(activation)
        in_features = self.in_features
        packed, s_group, s_channel = self._gpu_packed_weight()
        out = torch.empty(
            (rows, self.out_features),
            dtype=out_dtype,
            device=activation.device,
        )
        bias = self._gpu_qqq_bias(activation.device)
        group_size = 0 if self.group_size == in_features else self.group_size

        if activation.is_contiguous():
            flat = activation.reshape(rows, in_features)
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                self._gpu_qqq_gemm_chunk(
                    flat[start:stop],
                    out[start:stop],
                    packed,
                    s_group,
                    s_channel,
                    bias,
                    group_size,
                )
        elif activation.ndim == 2:
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                self._gpu_qqq_gemm_chunk(
                    activation[start:stop],
                    out[start:stop],
                    packed,
                    s_group,
                    s_channel,
                    bias,
                    group_size,
                )
        elif activation.shape[1] == 1:
            for start in range(0, rows, chunk_rows):
                stop = min(rows, start + chunk_rows)
                self._gpu_qqq_gemm_chunk(
                    activation[start:stop],
                    out[start:stop],
                    packed,
                    s_group,
                    s_channel,
                    bias,
                    group_size,
                )
        else:
            axis_rows = activation.shape[1]
            for batch in range(activation.shape[0]):
                for start in range(0, axis_rows, chunk_rows):
                    stop = min(axis_rows, start + chunk_rows)
                    row_start = batch * axis_rows + start
                    self._gpu_qqq_gemm_chunk(
                        activation[batch, start:stop],
                        out[row_start:row_start + stop - start],
                        packed,
                        s_group,
                        s_channel,
                        bias,
                        group_size,
                    )
        return out

    def _gpu_qqq_forward(
        self,
        quant_a: torch.Tensor,
        s1: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        packed, s_group, s_channel = self._gpu_packed_weight()
        out = torch.empty(
            (quant_a.shape[0], self.out_features),
            dtype=out_dtype,
            device=quant_a.device,
        )
        bias = self._gpu_qqq_bias(quant_a.device)
        group_size = 0 if self.group_size == self.in_features else self.group_size
        gemm = _qqq_gpu_gemm()
        return gemm(
            quant_a,
            packed,
            s_group,
            s_channel,
            s1,
            bias,
            out,
            group_size=group_size,
        )

    def _dequantize_weight_for_torch(self) -> tuple[torch.Tensor, torch.Tensor]:
        codes = self._unpack_weight_codes()
        s_channel = self._unpermute_scales(
            self._checkpoint_scale("s_channel"), self._scale_perm_single_i
        ).to(torch.float32)

        if self.group_size != self.in_features:
            s_group = self._unpermute_scales(
                self._checkpoint_scale("s_group"), self._scale_perm_i
            ).to(torch.float32)
            weight = self._grouped_weight_fp32(codes, s_group)
        else:
            signed = codes.to(torch.int8)
            signed.bitwise_xor_(8)
            signed.sub_(8)
            weight = signed.to(torch.float32)
            weight.mul_(16.0)

        return weight, s_channel

    def _grouped_weight_fp32(self, codes: torch.Tensor, s_group: torch.Tensor) -> torch.Tensor:
        """Expand grouped QQQ codes to the FP32 INT8-valued weight plane.

        ``codes`` is the UINT8 nibble plane and ``s_group`` holds the scales
        for those rows. A whole number of groups or a slice within one group
        uses a broadcast view. An odd tail spanning several groups uses a
        gather.
        """

        in_features, out_features = codes.shape
        weight = codes.to(torch.float32)
        weight.sub_(8.0)
        if self.group_size > 0 and in_features % self.group_size == 0:
            groups = in_features // self.group_size
            weight = weight.reshape(groups, self.group_size, out_features)
            weight.mul_(s_group.reshape(groups, 1, out_features))
            weight = weight.reshape(in_features, out_features)
        elif in_features < self.group_size and s_group.shape[0] == 1:
            weight.mul_(s_group)
        else:
            group_idx = torch.floor_divide(
                torch.arange(in_features, dtype=torch.int64, device=codes.device),
                self.group_size,
            )
            weight.mul_(s_group[group_idx])
        weight.round_()
        weight.clamp_(-128.0, 127.0)
        return weight

    def _int8_weight_for_forward(self) -> torch.Tensor:
        """Build the transient INT8 weight plane for one forward.

        This is deliberately not cached: an INT4-to-INT8 expansion is an
        expanded weight cache under ``AGENTS.md``.  Channel-wise codes are
        signed nibbles scaled by 16, so they convert directly to INT8 without
        an FP32 plane; grouped codes need the rounded FP32 product.  The plane
        is filled in contiguous input-row chunks so the unpack and grouped
        FP32 intermediates do not scale with the whole weight.
        """

        packed = self._checkpoint_B()
        s_group = None
        if self.group_size != self.in_features:
            s_group = self._unpermute_scales(
                self._checkpoint_scale("s_group"), self._scale_perm_i
            ).to(torch.float32)
        if self.in_features * self.out_features <= 4 * _INT8_WEIGHT_CHUNK_ELEMENTS:
            # Small layers keep one contiguous pass; chunking only saves
            # meaningful memory once the full plane is several chunks wide.
            codes = self._unpack_code_rows(packed)
            if s_group is not None:
                return self._grouped_weight_fp32(codes, s_group).to(torch.int8)
            signed = codes.to(torch.int8)
            signed.bitwise_xor_(8)
            signed.sub_(8)
            signed.mul_(16)
            return signed
        rows = self._int8_weight_chunk_rows()
        if rows >= self.in_features:
            return self._int8_weight_chunk(packed, 0, self.in_features, s_group)
        weight = torch.empty(
            (self.in_features, self.out_features),
            dtype=torch.int8,
            device=packed.device,
        )
        for in_start in range(0, self.in_features, rows):
            in_end = min(in_start + rows, self.in_features)
            weight[in_start:in_end].copy_(
                self._int8_weight_chunk(packed, in_start, in_end, s_group)
            )
        return weight

    def _int8_weight_chunk_rows(self) -> int:
        """Rows of the INT8 plane whose unpack/FP32 intermediates fit the budget."""

        if self.group_size != self.in_features and self.in_features % self.group_size:
            return self.in_features
        row_align = (
            self.group_size if self.group_size != self.in_features else self.tile
        )
        rows = _INT8_WEIGHT_CHUNK_ELEMENTS // max(1, self.out_features)
        rows -= rows % row_align
        rows = max(row_align, rows)
        return min(rows, self.in_features)

    def _fallback_gemm_chunk_rows(self) -> int:
        """Input rows whose FP32 weight slice fits the fallback GEMM budget."""

        row_align = (
            self.group_size if self.group_size != self.in_features else self.tile
        )
        rows = min(_INT8_FP32_EXACT_REDUCTION, _FALLBACK_GEMM_CHUNK_ELEMENTS // self.out_features)
        if rows < row_align:
            # The checkpoint stores 16 rows per tile and grouped scales span
            # 128 rows. A power-of-two subdivision stays within one group.
            rows = 1 << (max(self.tile, rows).bit_length() - 1)
        else:
            rows -= rows % row_align
        return min(rows, self.in_features)

    def _int8_weight_chunk(
        self,
        packed: torch.Tensor,
        in_start: int,
        in_end: int,
        s_group: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build one input-row slice of the transient INT8 weight plane."""

        codes = self._unpack_code_rows(
            packed[in_start // self.tile:in_end // self.tile]
        )
        if self.group_size != self.in_features:
            if self.in_features % self.group_size:
                return self._grouped_weight_fp32(codes, s_group).to(torch.int8)
            groups = (in_end - in_start) // self.group_size
            group_start = in_start // self.group_size
            return self._grouped_weight_fp32(
                codes, s_group[group_start:group_start + groups]
            ).to(torch.int8)
        signed = codes.to(torch.int8)
        signed.bitwise_xor_(8)
        signed.sub_(8)
        signed.mul_(16)
        return signed

    def _weight_chunk_fp32(
        self,
        packed: torch.Tensor,
        in_start: int,
        in_end: int,
        s_group: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Build one bounded input-row slice of the FP32 weight plane."""

        if self.group_size == self.in_features:
            return self._int8_weight_chunk(packed, in_start, in_end, None).to(torch.float32)
        codes = self._unpack_code_rows(
            packed[in_start // self.tile:in_end // self.tile]
        )
        group_start = in_start // self.group_size
        group_end = (in_end - 1) // self.group_size + 1
        return self._grouped_weight_fp32(codes, s_group[group_start:group_end])

    def _torch_weight_state_key(self):
        return (
            tensor_cache_key(self.B),
            tensor_cache_key(self.s_channel),
            tensor_cache_key(self.s_group),
            self.group_size,
            self.in_features,
            self.out_features,
        )

    def _pack_weight_codes_into(self, codes: torch.Tensor, packed: torch.Tensor) -> None:
        """Repack UINT8 codes into the checkpoint ``B`` word layout.

        Exact inverse of :meth:`QQQLinear._unpack_weight_codes`; the packing is
        a pure nibble permutation, so no value is rounded.
        """
        tile = self.tile
        in_features, out_features = codes.shape
        perm = self._perm.to(device=codes.device)
        transformed = (
            codes.reshape(in_features // tile, tile, out_features // tile, tile)
            .permute(0, 2, 1, 3)
            .reshape(in_features // tile, out_features * tile)
        )
        transformed = transformed.reshape(-1, perm.numel()).index_select(1, perm).reshape(
            in_features // tile, out_features * tile
        )
        for lane in range(8):
            field = transformed[:, lane::8].to(torch.int32)
            packed.bitwise_or_(field.bitwise_left_shift_(4 * lane))
            del field

    def _rebuild_checkpoint_B(self) -> torch.Tensor:
        """Rebuild the checkpoint ``B`` words from the packed CPU cache."""
        cached = self._torch_packed_cache
        if cached is None:
            raise RuntimeError(
                f"{type(self).__name__} has no packed CPU cache to rebuild its checkpoint weight from"
            )
        from .torch_cpu_avx512 import unpack_hf_int4

        packed = cached[0]
        # Each 16-row tile contains whole 1024-code permutations since
        # out_features is a multiple of 64. Write directly into its final
        # words so verification and export never need a full code plane.
        checkpoint = packed.new_zeros(
            (self.in_features // self.tile, self.out_features * 2), dtype=torch.int32
        )
        rows = self._int8_weight_chunk_rows()
        for start in range(0, self.in_features, rows):
            stop = min(start + rows, self.in_features)
            codes = unpack_hf_int4(
                packed, self.out_features, self.in_features, row_start=start, row_stop=stop
            ).t()
            if self.group_size == self.in_features:
                # The kernel-facing cache stores channel-wise codes biased by 8.
                codes.bitwise_xor_(8)
            self._pack_weight_codes_into(codes, checkpoint[start // self.tile:stop // self.tile])
            del codes
        return checkpoint

    def _rebuild_checkpoint_scales(self, name: str, shape, dtype) -> torch.Tensor:
        cached = self._torch_packed_cache
        if cached is None:
            raise RuntimeError(
                f"{type(self).__name__} has no packed CPU cache to rebuild its checkpoint scales from"
            )
        if name == "s_group":
            scales, perm = cached[1], self._scale_perm
        else:
            scales, perm = cached[2], self._scale_perm_single
        if scales.numel() == 0:
            return torch.empty(shape, dtype=dtype, device=scales.device)
        return (
            self._unpermute_scales(scales, torch.tensor(perm, dtype=torch.long))
            .to(dtype=dtype)
            .reshape(shape)
            .contiguous()
        )

    def _rebuild_checkpoint_tensors(self, descriptors) -> dict[str, torch.Tensor]:
        rebuilt = {"B": self._rebuild_checkpoint_B()}
        for name in ("s_group", "s_channel"):
            shape, dtype = descriptors[name]
            rebuilt[name] = self._rebuild_checkpoint_scales(name, shape, dtype)
        return rebuilt

    def _checkpoint_B(self) -> torch.Tensor:
        """Checkpoint ``B``, rebuilt transiently when the cache replaced it."""
        if self._torch_dropped_checkpoint is None:
            return self.B
        return self._rebuild_checkpoint_B()

    def _checkpoint_scale(self, name: str) -> torch.Tensor:
        """Checkpoint scales, rebuilt transiently when the cache replaced them."""
        tensor = getattr(self, name, None)
        if tensor is not None:
            return tensor
        descriptors = self._torch_dropped_checkpoint
        if descriptors is None:
            raise RuntimeError(
                f"{type(self).__name__} has no checkpoint {name} and no packed cache"
            )
        shape, dtype = descriptors[name]
        return self._rebuild_checkpoint_scales(name, shape, dtype)

    def _materialize_dropped_checkpoint(self) -> bool:
        """Restore ``B``/scales from the cache and forget the runtime-only layout."""
        with self._cpu_transform_lock:
            descriptors = getattr(self, "_torch_dropped_checkpoint", None)
            if descriptors is None:
                return False
            for name, tensor in self._rebuild_checkpoint_tensors(descriptors).items():
                self._buffers[name] = tensor
            self._torch_dropped_checkpoint = None
            if getattr(self, "_torch_packed_cache", None) is not None:
                self._torch_packed_cache_key = self._torch_weight_state_key()
            return True

    def iter_runtime_weight_tensors(self):
        """Yield the packed CPU operands that replaced the checkpoint buffers.

        ``_torch_packed_cache`` is a plain tuple, so a budget walk that only
        reads ``parameters()`` and ``buffers()`` misses almost all of the
        projection's weight bytes once the first forward has dropped
        ``B``/``s_group``/``s_channel`` (#5810).
        """

        yield from self._torch_packed_cache or ()
        cached = self._torch_gpu_packed_cache
        if cached is not None:
            yield from cached.tensors

    def materialize_checkpoint_layout_for_export(self) -> bool:
        """Publish the dropped checkpoint buffers so an export can see them.

        The packed cache is released in the same critical section. The rebuilt
        checkpoint buffers hold the exact same weight, so keeping both would
        leave two full copies resident after a save; the refreshed cache key
        would then make the next forward take the cache hit and never run the
        rebuild-and-verify drop (#5804). The next native forward rebuilds the
        packed terms and ``_maybe_drop_checkpoint_tensors()`` drops the
        checkpoint buffers again only after proving the inverse exact.
        """

        with self._cpu_transform_lock:
            materialized = self._materialize_dropped_checkpoint()
            if materialized:
                self._torch_packed_cache = None
                self._torch_packed_cache_key = None
            return materialized

    def _maybe_drop_checkpoint_tensors(self) -> bool:
        """Release the checkpoint copy once the cache proves it is rebuildable.

        Fails closed: any shape/dtype/value mismatch keeps both layouts
        resident, so an unverified inverse can never reach a saved checkpoint.
        """
        with self._cpu_transform_lock:
            if getattr(self, "_torch_dropped_checkpoint", None) is not None:
                return False
            descriptors = {}
            for name in ("B", "s_group", "s_channel"):
                tensor = self._buffers.get(name)
                if not isinstance(tensor, torch.Tensor):
                    return False
                descriptors[name] = (tuple(tensor.shape), tensor.dtype)
            try:
                rebuilt = self._rebuild_checkpoint_tensors(descriptors)
            except Exception:
                return False
            for name, tensor in rebuilt.items():
                current = self._buffers.get(name)
                if (
                    current is None
                    or tuple(current.shape) != tuple(tensor.shape)
                    or current.dtype != tensor.dtype
                    or not torch.equal(current, tensor)
                ):
                    return False
            # Publish the descriptor before dropping the buffers so a concurrent
            # reader never sees a missing tensor without a rebuild recipe.
            self._torch_dropped_checkpoint = descriptors
            for name in rebuilt:
                self._buffers[name] = None
            return True

    # ``inference_mode(False)`` first: the cached operands outlive this call, and
    # a tensor created under ``inference_mode`` cannot be saved for backward.
    # ``forward()`` runs the first forward of every ``generate()``/eval loop
    # inside ``inference_mode``, so without this the lazily-built cache held
    # inference tensors and the next grad-mode forward raised at
    # ``accum * s_channel`` (#5197). The plain ``no_grad`` below is required
    # too: on this torch, ``inference_mode(False)`` restores the enclosing grad
    # mode, and a cache built while rebuilding the checkpoint must never record
    # an autograd graph.
    @torch.inference_mode(False)
    @torch.no_grad()
    def _packed_weight_for_cpu(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the CPU kernel cache, then replace the checkpoint layout.

        The AVX512 ``qqq_int4`` kernel consumes packed INT4 codes and
        unpermuted scales, never the checkpoint ``B``/scales. Once the cache is
        built, :meth:`_maybe_drop_checkpoint_tensors` proves it can rebuild the
        checkpoint tensors bit for bit and drops them, so the packed weight is
        not resident twice (#4805). Any verification mismatch keeps both.

        The whole build runs under ``_cpu_transform_lock``, like the other CPU
        int4 kernels' ``_ensure_cpu_layout``: a concurrent cold forward would
        otherwise pass the cache check, then read ``B``/``s_channel`` after this
        thread dropped them (#4942).
        """
        from .torch_cpu_avx512 import pack_hf_int4

        with self._cpu_transform_lock:
            cached = getattr(self, "_torch_packed_cache", None)
            if cached is not None and getattr(self, "_torch_dropped_checkpoint", None) is not None:
                # The cache is the only resident weight; nothing can mutate it
                # behind the key without materializing the checkpoint first.
                return cached
            key = self._torch_weight_state_key()
            if cached is not None and getattr(self, "_torch_packed_cache_key", None) == key:
                return cached

            def pack_rows(start, stop):
                codes = self._unpack_code_rows(self.B[start // self.tile:stop // self.tile]).t()
                if self.group_size == self.in_features:
                    codes.bitwise_xor_(8)
                return pack_hf_int4(codes)

            rows = self._int8_weight_chunk_rows()
            if rows == self.in_features:
                packed = pack_rows(0, rows)
            else:
                # HF groups 32 output rows together for each input pair. Fill
                # those pairs from whole checkpoint tiles without a full code plane.
                packed = self.B.new_empty((self.out_features, self.in_features // 2), dtype=torch.uint8)
                groups = packed.view(self.out_features // 32, self.in_features // 2, 32)
                for start in range(0, self.in_features, rows):
                    stop = min(start + rows, self.in_features)
                    groups[:, start // 2:stop // 2].copy_(pack_rows(start, stop).view(self.out_features // 32, -1, 32))

            # Keep the scales in the checkpoint dtype: the kernel call widens the
            # group scales it needs, and an FP32 cache doubles their residency.
            s_channel = (
                self._unpermute_scales(self.s_channel, self._scale_perm_single_i)
                .to(self.s_channel.dtype)
                .contiguous()
            )
            if self.group_size == self.in_features:
                s_group = torch.empty(0, dtype=self.s_group.dtype, device=self.B.device)
            else:
                s_group = (
                    self._unpermute_scales(self.s_group, self._scale_perm_i)
                    .to(self.s_group.dtype)
                    .contiguous()
                )
            cached = (packed, s_group, s_channel)
            self._torch_packed_cache = cached
            self._torch_packed_cache_key = key
            self._maybe_drop_checkpoint_tensors()
            return cached

    def _packed_cpu_weight_device(self):
        weight = getattr(self, "B", None)
        if weight is not None:
            return weight.device
        packed = getattr(self, "_torch_packed_cache", None)
        if getattr(self, "_torch_dropped_checkpoint", None) is not None and packed is not None:
            return packed[0].device
        return None

    def _packed_cpu_matmul(self, quant_A: torch.Tensor):
        weight_device = self._packed_cpu_weight_device()
        if (
            quant_A.device.type != "cpu"
            or weight_device is None
            or weight_device.type != "cpu"
            or self.in_features > INT8_INT32_MAX_REDUCTION
        ):
            return None
        if dynamo_is_compiling():
            # ``_qqq_cpu_kernel()`` resolves the extension through
            # ``importlib`` (a dynamo-skipped call) and
            # ``_packed_weight_for_cpu()`` takes the transform lock and may drop
            # the checkpoint tensors. The eager warmup publishes both, so a
            # traced graph only reads them; without a warmup it falls through
            # to the traceable ``_int8_matmul`` path.
            kernel = getattr(self, "_torch_cpu_kernel", None)
            cached = getattr(self, "_torch_packed_cache", None)
            if kernel is None or cached is None:
                return None
            packed, s_group, s_channel = cached
            if s_group.dtype != torch.float32:
                s_group = s_group.to(torch.float32)
            return kernel(quant_A.contiguous(), packed, s_group, self.group_size), s_channel
        kernel = _qqq_cpu_kernel()
        self._torch_cpu_kernel = kernel
        if kernel is None:
            return None
        packed, s_group, s_channel = self._packed_weight_for_cpu()
        if s_group.dtype != torch.float32:
            s_group = s_group.to(torch.float32)
        return kernel(quant_A.contiguous(), packed, s_group, self.group_size), s_channel

    def _apply(self, fn, recurse=True):
        # A device move invalidates the cache's placement, so restore the
        # checkpoint layout before it is moved. ``super()._apply`` then clears
        # the derived cache. Post-forward dtype casts are rejected before this
        # runs (contracts/kernel/forward-dtype.md).
        self._materialize_dropped_checkpoint()
        return super()._apply(fn, recurse=recurse)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        with self._cpu_transform_lock:
            super()._save_to_state_dict(destination, prefix, keep_vars)
            descriptors = self._torch_dropped_checkpoint
            if descriptors is None:
                return
            for name, tensor in self._rebuild_checkpoint_tensors(descriptors).items():
                destination[prefix + name] = tensor if keep_vars else tensor.detach()

    def _load_from_state_dict(self, *args, **kwargs):
        self._materialize_dropped_checkpoint()
        return super()._load_from_state_dict(*args, **kwargs)

    def _int8_matmul_shape_key(self, quant_A: torch.Tensor, out_features: int):
        return (
            quant_A.device,
            int(quant_A.shape[0]),
            int(quant_A.shape[1]),
            int(out_features),
        )

    def _can_use_int8_matmul(self, quant_A: torch.Tensor) -> bool:
        """Whether the CPU ``torch._int_mm`` path can consume this activation."""

        if (
            quant_A.device.type != "cpu"
            or quant_A.dtype != torch.int8
            or quant_A.ndim != 2
            or not quant_A.is_contiguous()
            or not hasattr(torch, "_int_mm")
        ):
            return False
        shape_key = self._int8_matmul_shape_key(quant_A, self.out_features)
        if shape_key in self._failed_int_mm_shapes():
            return False
        weight_device = self._packed_cpu_weight_device()
        return weight_device is not None and weight_device == quant_A.device

    def _int8_matmul(self, quant_A: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
        shape_key = self._int8_matmul_shape_key(quant_A, weight.shape[1])
        failed_shapes = self._failed_int_mm_shapes()
        if (
            shape_key in failed_shapes
            or quant_A.device.type != "cpu"
            or quant_A.device != weight.device
            or quant_A.dtype != torch.int8
            or weight.dtype != torch.int8
            or quant_A.ndim != 2
            or weight.ndim != 2
            or not quant_A.is_contiguous()
            or not weight.is_contiguous()
            or not hasattr(torch, "_int_mm")
        ):
            return None
        try:
            reduction = int(quant_A.shape[1])
            if reduction <= INT8_INT32_MAX_REDUCTION:
                return torch._int_mm(quant_A, weight).to(torch.float32)
            # A longer contraction would wrap silently inside ``_int_mm``, so
            # the failure memo below would never see it.  Sum bounded chunks
            # in INT64 instead; each chunk stays inside the INT32 range and the
            # wider accumulator preserves the exact integer result.
            accum = None
            for start in range(0, reduction, INT8_INT32_CHUNK_REDUCTION):
                end = min(start + INT8_INT32_CHUNK_REDUCTION, reduction)
                partial = torch._int_mm(
                    quant_A[:, start:end].contiguous(),
                    weight[start:end].contiguous(),
                )
                if accum is None:
                    accum = partial.to(torch.int64)
                else:
                    accum = accum + partial.to(torch.int64)
            return accum.to(torch.float32)
        except (RuntimeError, NotImplementedError):
            # A build may not expose an integer GEMM kernel for this exact
            # shape. Remember only that shape so a later batch size/device can
            # still use the optimized path, and so a transient failure does not
            # permanently disable the module.
            failed_shapes.add(shape_key)
            return None

    def _int8_chunked_matmul(self, quant_A: torch.Tensor) -> torch.Tensor:
        """Multiply by bounded input-row weight slices in FP32.

        With chunking enabled, this path handles calls the fused GPU or CPU
        integer GEMMs cannot serve. Each slice unpacks, scales, rounds and
        widens only its own input rows. FP32 represents each chunk's integer
        dot product exactly. Reassemble longer reductions in integer space so
        that cancellation can recover low bits before the FP32 epilogue.
        """

        device = quant_A.device
        packed = self._checkpoint_B()
        s_group = None
        if self.group_size != self.in_features:
            s_group = self._unpermute_scales(
                self._checkpoint_scale("s_group"), self._scale_perm_i
            ).to(torch.float32)
        rows = self._fallback_gemm_chunk_rows()
        accum_dtype = torch.float32
        if self.in_features > _INT8_FP32_EXACT_REDUCTION:
            accum_dtype = (
                torch.int32 if self.in_features <= INT8_INT32_MAX_REDUCTION else torch.int64
            )
        accum = None
        with fp32_epilogue_context(device.type):
            for in_start in range(0, self.in_features, rows):
                in_end = min(in_start + rows, self.in_features)
                weight = self._weight_chunk_fp32(
                    packed, in_start, in_end, s_group
                ).to(device=device)
                activations = quant_A[:, in_start:in_end].to(torch.float32)
                if accum is not None and accum_dtype == torch.float32:
                    accum.addmm_(activations, weight)
                else:
                    partial = torch.matmul(activations, weight).to(accum_dtype)
                    if accum is None:
                        accum = partial
                    else:
                        accum.add_(partial)
                    del partial
                del weight, activations
        return accum.to(torch.float32)

    def forward(self, A):
        rows = self.input_rows(A)
        if rows == 0 or self.out_features == 0:
            if rows != 0 and not A.is_floating_point():
                raise ValueError("QQQ activation quantization requires a floating tensor")
            return self.empty_linear_output(
                A, operands=(getattr(self, "s_channel", None), self.bias)
            )

        A_dtype = A.dtype
        out_shape = A.shape[:-1] + (self.out_features,)
        if (
            rows * self.in_features > _GPU_ACTIVATION_CODE_CHUNK_ELEMENTS
            and self._gpu_qqq_eligible(A)
        ):
            chunk_rows = self._gpu_activation_chunk_rows(A, rows)
            if chunk_rows is not None:
                D = self._gpu_qqq_forward_chunked(
                    A, chunk_rows, A_dtype
                ).reshape(out_shape)
                A_flat = (
                    A.reshape(rows, A.shape[-1])
                    if self.adapter is not None
                    else None
                )
                return finish_adapter(A_flat, D, self.adapter)
        quant_A, s1 = self.dynamic_quant(A)
        if quant_A.shape != (rows, A.shape[-1]):
            quant_A = quant_A.reshape(rows, A.shape[-1])
        if s1.shape != (rows, 1):
            s1 = s1.reshape(rows, 1)
        if self._can_use_gpu_qqq_gemm(A, quant_A, s1, rows):
            D = self._gpu_qqq_forward(quant_A, s1, A_dtype).reshape(out_shape)
            A_flat = A.reshape(rows, A.shape[-1]) if self.adapter is not None else None
            return finish_adapter(A_flat, D, self.adapter)

        packed_result = self._packed_cpu_matmul(quant_A)
        if packed_result is not None:
            accum, s_channel = packed_result
        else:
            s_channel = self._unpermute_scales(
                self._checkpoint_scale("s_channel"), self._scale_perm_single_i
            ).to(torch.float32)
            if self.kernel.qqq_chunked_fallback:
                accum = None
                if self._can_use_int8_matmul(quant_A):
                    accum = self._int8_matmul(quant_A, self._int8_weight_for_forward())
                if accum is None:
                    accum = self._int8_chunked_matmul(quant_A)
            else:
                weight = self._int8_weight_for_forward()
                accum = self._int8_matmul(quant_A, weight)
                if accum is None:
                    with fp32_epilogue_context(A.device.type):
                        accum = torch.matmul(
                            quant_A.to(torch.float32),
                            weight.to(device=A.device, dtype=torch.float32),
                        )
        # Apply both scales through the overflow-safe product: the historical
        # left-to-right order overflows an FP32 intermediate for a finite
        # BF16 result (#5608), while the helper keeps that order's exact bits
        # whenever it is representable.
        accum = scaled_accumulation(
            accum,
            s1,
            s_channel.to(device=A.device, dtype=torch.float32),
        )
        if self.bias is not None:
            # The INT8 reduction and scales are still FP32 here. Add bias
            # before the output cast so a finite sum cannot overflow in FP16.
            accum = accum + self.bias.to(device=accum.device, dtype=accum.dtype)
        D = accum.to(dtype=A_dtype).reshape(out_shape)

        A_flat = A.reshape(rows, A.shape[-1]) if self.adapter is not None else None
        return finish_adapter(A_flat, D, self.adapter)


__all__ = ["QQQLinear", "QQQTorchLinear"]
