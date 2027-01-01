# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch
from torch import nn

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints
from gptqmodel_torch.awq import _AWQ_AFFINE_TILE_ELEMENTS, awq_affine_codes

from ...adapter.adapter import Adapter, Lora
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import AWQuantLinear
from ...quantization import FORMAT, METHOD
from ...quantization.awq.utils.packing_utils import source_weight_out_in
from ...utils.arch import tuning_family
from ...utils.awq import (
    awq_fast_gemm_forward_prefill,
    awq_fast_gemv_forward_decode,
    awq_runtime_available,
    awq_runtime_error,
)
from ...utils.backend import BACKEND
from ...utils.gemv import calculate_zeros_width
from ...utils.model_dequant import _dequantize_awq_gemv_fast
from ...utils.packing_math import scale_to_storage_dtype, scaled_zero_offset
from ._adapter_output import adapter_base_dtype, finish_adapter, finish_awq_output
from ._compile_support import COMPILE_LEVEL
from ._fusion_layout import FusionKernelSpec
from ._numerics import fp32_bias_operand, fp32_epilogue_context
from ._pack_validation import validate_pack_tensor


# Scratch contract:
# docs/kernel-scratch-lifecycle.md#portable-awq-gemv-and-gemv_fast-decode-scratch
#
# The portable GEMV_FAST reader reconstructs a bounded output-row tile, then
# multiplies bounded input-row chunks into a preallocated activation-dtype
# output. A full 4096x4096 FP32 weight (64 MiB) and full FP32 activation copy
# otherwise dominate the call.
_AWQ_GEMV_FAST_WEIGHT_TILE_BYTES = 32 * 1024 * 1024
_AWQ_GEMV_FAST_ACTIVATION_TILE_BYTES = 16 * 1024 * 1024
_AWQ_GEMV_FAST_PRODUCT_TILE_BYTES = 8 * 1024 * 1024
# Output-row tiling splits one matmul into per-panel GEMMs; above this row
# count the measured GEMM-shape cost outweighs the scratch saving.
_AWQ_GEMV_FAST_TILE_MAX_ROWS = 128


def _gemv_fast_output_tile_rows(out_features: int, in_features: int) -> int:
    """Return an output-row tile aligned to the packed four-row blocks."""

    budget_rows = _AWQ_GEMV_FAST_WEIGHT_TILE_BYTES // max(
        1, in_features * 4
    )
    tile_rows = max(4, (budget_rows // 4) * 4)
    return min(tile_rows, out_features)


def _gemv_fast_input_tile_rows(
    rows: int, in_features: int, tile_rows: int
) -> int:
    """Return an input-row tile bounding the FP32 activation and product."""

    activation_rows = _AWQ_GEMV_FAST_ACTIVATION_TILE_BYTES // max(
        1, in_features * 4
    )
    product_rows = _AWQ_GEMV_FAST_PRODUCT_TILE_BYTES // max(
        1, tile_rows * 4
    )
    return max(1, min(rows, activation_rows, product_rows))


def pack_intweight(unpacked_qweight, interleave, kstride):
    N = unpacked_qweight.shape[0]
    K = unpacked_qweight.shape[1]
    if N % interleave:
        raise ValueError(
            f"GEMV-fast out_features must be divisible by {interleave}: actual={N}"
        )
    if K % kstride:
        raise ValueError(
            f"GEMV-fast in_features must be divisible by {kstride}: actual={K}"
        )

    if interleave == 4 and kstride % 4 == 0:
        # Apply the two within-row permutations to column indices. Pack four
        # nibbles before interleaving the output rows, so the largest code
        # scratch only holds one nibble lane.
        columns = torch.arange(K, device=unpacked_qweight.device).reshape(-1, 4, 4, 2)
        columns = columns.permute(0, 2, 1, 3).reshape(-1, 4, 4, 2)
        columns = columns.permute(0, 1, 3, 2).reshape(-1, 4)
        # Four masked lanes occupy exactly 16 bits. Accumulate directly in
        # checkpoint storage, including the high nibble in the sign bit.
        lane_dtype = torch.int16 if unpacked_qweight.dtype == torch.int16 else torch.int32
        words = unpacked_qweight.index_select(1, columns[:, 0]).to(lane_dtype).bitwise_and_(15)
        for lane in range(1, 4):
            nibble = unpacked_qweight.index_select(1, columns[:, lane]).to(lane_dtype)
            nibble.bitwise_and_(15).bitwise_left_shift_(4 * lane)
            words.bitwise_or_(nibble)
            del nibble
        packed_rows = words.to(torch.int16).reshape(N // 4, 4, K // kstride, kstride // 4)
        return packed_rows.transpose(1, 2).reshape(N // 4, K)

    # Preserve the legacy path for other caller-supplied layouts.
    unpacked_qweight = unpacked_qweight.to(torch.int32) & 15

    # np.arange(32).reshape(4, 4, 2).transpose(1, 0, 2) => [0, 1, 8, 9, 16, 17, 24, 25, ...]
    Packed_Kernel = unpacked_qweight.reshape(N, K // 32, 4, 4, 2).permute(0, 1, 3, 2, 4)
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 32)

    # reorder each 8 weights for fast dequantization
    # [0, 1, 2, 3, 4, 5, 6, 7] => [0, 2, 4, 6, 1, 3, 5, 7]
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 4, 8)
    Packed_Kernel = Packed_Kernel.reshape(N, K // 32, 4, 4, 2).permute(0, 1, 2, 4, 3)
    Packed_Kernel = Packed_Kernel.reshape(N, K)

    # interleaving every four rows
    Packed_Kernel = Packed_Kernel.reshape(
        N // interleave, interleave, K // kstride, kstride
    )
    # N // 4, K // 64, 4, 64
    Packed_Kernel = Packed_Kernel.permute(0, 2, 1, 3)
    Packed_Kernel = Packed_Kernel.reshape(
        N // interleave, K // kstride, kstride, interleave
    )
    # Packing -> (N // 4, K // 64, 64)
    Packed_Kernel = (
            Packed_Kernel[..., 0]
            | (Packed_Kernel[..., 1] << 4)
            | (Packed_Kernel[..., 2] << 8)
            | (Packed_Kernel[..., 3] << 12)
    )
    # reshape to (N // 4, K), FP16 format
    return Packed_Kernel.reshape(N // interleave, K).to(torch.int16).contiguous()


class AwqGEMVFastLinear(AWQuantLinear):

    # The decode path calls the same native CUDA AWQ extension as
    # ``AwqGEMVLinear`` (``gemv_fast_forward_decode``/``gemm_fast_forward_prefill``),
    # so it has the same ROCm restriction; see ``AWQ_GEMV_ROCM_UNSUPPORTED``.


    # The bias is added after the kernel's FP16 result by a wide epilogue when
    # the stored width differs, so it keeps its checkpoint dtype.
    FUSION_LAYOUT = FusionKernelSpec("interleaved", pack_dtype=torch.int16, fields=('zeros_name',))
    MODEL_DTYPE_BUFFERS = ()

    # for transformers/optimum tests compat
    QUANT_TYPE = "awq_gemv_fast"

    # Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130): eager and an explicit
    # ``torch.cuda.graph`` capture both run with matching output. The native
    # GEMV_FAST ops (gemv_fast_forward_decode / gemm_fast_forward_prefill) have
    # no fake/meta kernel, so ``torch.compile`` stops at EAGER.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_GEMV_FAST,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMV_FAST: 30},
        bits=(4,),
        group_sizes=(128,),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(128,),
        out_features_divisible_by=(128,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int16,),
        adapters=(Lora,),
        dtypes=(torch.float16,),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    zeros_name = "qzeros"

    def __init__(
            self,
            bits: int,
            group_size: int,
            sym: bool,
            desc_act: bool,
            in_features: int,
            out_features: int,
            bias: bool = False,
            pack_dtype: torch.dtype = torch.int16,
            adapter: Adapter = None,
            register_buffers: bool = False,
            **kwargs,
    ):
        backend = kwargs.pop("backend", BACKEND.AWQ_GEMV_FAST)
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=backend,
            adapter=adapter,
            register_buffers=False,
            **kwargs)

        self.split_k_iters = 8
        self.interleave = 4

        # The GEMV_FAST packing is a bit special; qweight and scales/zeros do not use the same pack_dtype.
        # qweight is packaged using torch.int16.
        # scales/zeros are packaged using torch.int32.
        int32_pack_factor = 32 // self.bits

        if register_buffers:
            self.register_buffer(
                "qweight",
                torch.zeros((out_features // self.interleave, in_features // self.pack_factor * self.interleave),
                            dtype=self.pack_dtype),
            )
            self.register_buffer(
                self.zeros_name,
                torch.zeros(
                    calculate_zeros_width(in_features, self.group_size) * int32_pack_factor,
                    out_features,
                    dtype=torch.float16,
                ),
            )
            self.register_buffer(
                "scales",
                torch.zeros(
                    calculate_zeros_width(in_features, self.group_size) * int32_pack_factor,
                    out_features,
                    dtype=torch.float16,
                ),
            )

            if bias:
                self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float16))
            else:
                self.bias = None

    def forward(self, x: torch.Tensor):
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)
        # The availability probe resolves the JIT extension, so pay it once per
        # module. A failed probe is never memoised.
        if not getattr(self, "_runtime_ok", False):
            if not awq_runtime_available():
                raise ModuleNotFoundError(
                    "AWQ torch.ops kernels are not properly installed. Error: " + awq_runtime_error()
                )
            self._runtime_ok = True

        inputs = x
        inputs_dim = inputs.dim()

        batch_size = None
        n_tokens = None
        # Some linear layers in certain models (for example, opt-12m model.decoder.layers.0.fc1) receive inputs of shape `[B*S, H]`,
        # so it's necessary to check if the dimension is equal to 3.
        if inputs_dim == 3:
            batch_size, n_tokens, _ = inputs.shape

        input_dtype = inputs.dtype
        if input_dtype != torch.float16:
            inputs = inputs.to(dtype=torch.float16)
        if not inputs.is_contiguous():
            inputs = inputs.contiguous()

        self._ensure_runtime_buffers(device=inputs.device, dtype=inputs.dtype)

        zeros = self._runtime_zeros().contiguous()
        scales = self.scales.contiguous()
        # A biased layer adds the stored bias to the complete FP32 reduction
        # before the single output rounding. When the activation is FP16 (the
        # kernel's output dtype) and the bias is FP16/FP32, the native epilogue
        # can fuse that add into the kernel and write the activation dtype
        # directly, avoiding an FP32 output plane plus a host bias add and cast.
        # A wider bias or a wider activation dtype keeps the FP32 output path.
        bias = self.bias
        fused_bias = (
            bias is not None
            and input_dtype == torch.float16
            and bias.dtype in (torch.float16, torch.float32)
            and bias.dim() == 1
            and bias.shape[0] == self.out_features
            and bias.is_contiguous()
        )
        wide_bias = bias is not None and not fused_bias
        if inputs_dim == 3 and batch_size < 8 and n_tokens == 1:
            out = awq_fast_gemv_forward_decode(
                inputs,
                self.qweight,
                scales,
                zeros,
                inputs.numel() // inputs.shape[-1],
                self.out_features,
                self.in_features,
                self.group_size,
                fp32_output=wide_bias,
                bias=bias if fused_bias else None,
            )
        else:
            out = awq_fast_gemm_forward_prefill(
                inputs,
                self.qweight,
                scales,
                zeros,
                fp32_output=wide_bias,
                bias=bias if fused_bias else None,
            )

        out = finish_awq_output(
            x, out, self.adapter, input_dtype, pending_bias=None if fused_bias else bias,
        )
        return out

    def _ensure_runtime_buffers(self, *, device: torch.device, dtype: torch.dtype):
        if self.qweight.device != device or not self.qweight.is_contiguous():
            self.qweight = self.qweight.to(device=device).contiguous()

        zeros = self._runtime_zeros()
        if zeros.device != device or zeros.dtype != dtype:
            zeros = zeros.to(device=device, dtype=dtype).contiguous()
            if self.zeros_name == "qzeros":
                self.qzeros = zeros
            elif self.zeros_name == "scaled_zeros":
                self.scaled_zeros = zeros
            else:
                raise ValueError(f"Unsupported zeros buffer: {self.zeros_name}")

        if self.scales.device != device or self.scales.dtype != dtype:
            self.scales = self.scales.to(device=device, dtype=dtype).contiguous()

        if self.bias is not None and (
            self.bias.device != device or not self.bias.is_contiguous()
        ):
            # Move the bias, never narrow it: the forward epilogue adds a bias
            # stored at another width in FP32, and rewriting the buffer here
            # would silently turn a finite FP32 value into FP16 ``inf``.
            self.bias = self.bias.to(device=device).contiguous()

    def _runtime_zeros(self) -> torch.Tensor:
        if self.zeros_name == "qzeros":
            return self.qzeros
        if self.zeros_name == "scaled_zeros":
            return self.scaled_zeros
        raise ValueError(f"Unsupported zeros buffer: {self.zeros_name}")

    def pack(self, linear: nn.Module, scales: torch.Tensor, zeros: torch.Tensor, g_idx: torch.Tensor = None):
        # need scales and zeros info for real quantization
        assert scales is not None and zeros is not None

        weight = source_weight_out_in(linear)
        n, k = weight.shape
        shape = (n, (k + self.group_size - 1) // self.group_size)
        for field, value in (("scales", scales), ("zeros", zeros)):
            validate_pack_tensor(value, context="AWQ GEMV-fast", field=field, shape=shape, dtype=None)

        pack_num = 32 // self.bits
        qscales = torch.zeros(
            (
                scales.shape[0],
                calculate_zeros_width(self.in_features, self.group_size) * pack_num,
            ),
            dtype=torch.float16,
            device=scales.device,
        )
        # Reject an unrepresentable FP16 scale before replacing module state.
        qscales[:, : scales.shape[1]] = scale_to_storage_dtype(scales, qscales.dtype)
        stored_scales = qscales[:, : scales.shape[1]]
        # GEMV_FAST/LLM_AWQ store FP16 offsets in the checkpoint. Reject an
        # unrepresentable offset before replacing any packed module state.
        offsets = scaled_zero_offset(qscales[:, : scales.shape[1]], zeros)
        # The bias is not a quantization operand. Store it at the source width:
        # ``forward`` adds it in a wide FP32 epilogue, so narrowing it to the
        # FP16 scale dtype here could only turn a finite value into ``inf``.
        stored_bias = None if linear.bias is None else linear.bias.detach().clone()
        self.register_buffer("scales", qscales.transpose(1, 0).contiguous())
        if stored_bias is not None:
            self.register_buffer("bias", stored_bias)
        else:
            self.bias = None

        def pack_rows(rows: slice) -> torch.Tensor:
            codes = awq_affine_codes(
                weight[rows], stored_scales[rows], zeros[rows], self.group_size, (1 << self.bits) - 1,
            ).to(torch.int16)
            return pack_intweight(codes.contiguous(), interleave=4, kstride=64)

        # Keep four interleaved output rows together, including the last tile.
        tile_rows = 4 * max(1, _AWQ_AFFINE_TILE_ELEMENTS // max(4 * k, 1))
        if n <= tile_rows:
            qweight = pack_rows(slice(None))
        else:
            qweight = torch.empty((n // 4, k), device=weight.device, dtype=torch.int16)
            for start in range(0, n, tile_rows):
                stop = min(start + tile_rows, n)
                qweight[start // 4:stop // 4].copy_(pack_rows(slice(start, stop)))
        self.register_buffer("qweight", qweight)

        qzeros = torch.zeros_like(qscales)

        qzeros[:, : scales.shape[1]] = offsets
        self.register_buffer(self.zeros_name, qzeros.transpose(1, 0).contiguous())

    def extra_repr(self) -> str:
        return (
            "in_features={}, out_features={}, bias={}, bits={}, group_size={}".format(
                self.in_features,
                self.out_features,
                self.bias is not None,
                self.bits,
                self.group_size,
            )
        )


class LLMAwqLinear(AwqGEMVFastLinear):

    # Inherits the native-CUDA-only restriction from ``AwqGEMVFastLinear``; see
    # ``gemv_awq.AWQ_GEMV_ROCM_UNSUPPORTED``.


    # for transformers/optimum tests compat
    FUSION_LAYOUT = FusionKernelSpec("interleaved", pack_dtype=torch.int16, fields=('zeros_name',), zero_name='scaled_zeros')
    QUANT_TYPE = "llm-awq"

    # Same native GEMV_FAST ops as AwqGEMVFastLinear. Measured on sm_80 (A100-class, torch 2.15.0.dev20260928+cu130):
    # eager and an explicit ``torch.cuda.graph`` capture both run with matching
    # output; the missing fake/meta kernel keeps ``torch.compile`` at EAGER.
    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.GRAPH_CAPTURE,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_GEMV_FAST,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.LLM_AWQ: 100},
        bits=(4,),
        group_sizes=(128,),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(128,),
        out_features_divisible_by=(128,),
        devices=(DEVICE.CUDA,),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int16,),
        adapters=(Lora,),
        dtypes=(torch.float16,),
        compile_level=COMPILE_LEVEL.EAGER,
    )

    zeros_name = "scaled_zeros"


class AwqGEMVFastTorchLinear(AwqGEMVFastLinear):
    """Portable reader for the packed ``FORMAT.GEMV_FAST`` layout (#4736, #5109).

    The native GEMV_FAST extension is CUDA-only, so a quantize run that finishes
    on CPU -- or on ROCm, where hipcc cannot build that extension -- had no
    kernel for a GEMV_FAST checkpoint: ``quantize()`` raised after the whole
    calibration and the documented format/platform combination was unusable.
    This kernel reads the exact same interleaved INT16 ``qweight`` and FP16
    ``scales``/offset buffers and dequantizes them to a dense FP32 tile per
    forward, which keeps the checkpoint format unchanged and makes the
    in-session model runnable.

    It is a documented fallback, not an AUTO replacement: the priority-0
    ``CONSTRAINTS.formats`` entry keeps the accelerator AUTO order untouched, and
    ``select_quant_linear`` only reaches it for a target whose device family
    has no AUTO kernel through ``PORTABLE_FALLBACK``.

    The per-forward dense tile is a bounded temporary. It is never cached on
    the module, so the packed INT16 checkpoint storage stays the only
    persistent weight representation.
    """

    # 0 => supported for this layout, never auto-selected by AUTO.
    # Same packed layout contract as the native GEMV_FAST kernel, so a
    # CPU-packed checkpoint stays loadable by the CUDA extension.
    QUANT_TYPE = "awq_gemv_fast_torch"
    # Consumed by select_quant_linear() when AUTO has no kernel for the layout
    # on the target device family.

    # Measured with tests/kernels/compile_probe.py on torch 2.16 CPU and HIP
    # builds: eager=True, graph_breaks=0, and dynamo/aot_eager/inductor all
    # pass with output matching eager. Eager CUDA-graph capture is not claimed;
    # the per-forward dequantize allocates its scatter indices on every call.
    TRAITS = frozenset({
        KERNEL_TRAIT.PORTABLE_FALLBACK,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_TORCH,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.GEMV_FAST: 0},
        bits=(4,),
        group_sizes=(128,),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(128,),
        out_features_divisible_by=(128,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int16,),
        adapters=(Lora,),
        dtypes=(torch.float16,),
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="portable GEMV_FAST fallback; no measured static-cache win (#4984)",
    )

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("backend", BACKEND.AWQ_TORCH)
        super().__init__(*args, **kwargs)

    # Inference-only reader: never retain decoded weight tiles for autograd.
    @torch.no_grad()
    def forward(self, x: torch.Tensor):
        out_shape = x.shape[:-1] + (self.out_features,)
        if self.input_rows(x) == 0:
            return self.empty_linear_output(x)

        inputs = x.reshape(-1, x.shape[-1])
        input_dtype = inputs.dtype
        base_dtype = adapter_base_dtype(inputs, self.bias, self.adapter)

        # The portable reader used to run only on CPU, so the packed buffers
        # always matched the input. A partially placed or CPU-offloaded
        # accelerator module can still hold them on CPU, and dequantizing there
        # would move a dense weight over the bus. Move the packed words locally
        # instead of rewriting the module state from `forward`: the buffers
        # stay the checkpoint's, and the move stays inside this call.
        qweight, zeros, scales = self._packed_for(inputs.device)

        bias = (
            None
            if self.bias is None
            else fp32_bias_operand(self.bias, inputs.device)
        )
        rows = inputs.shape[0]
        bias_tiled = bias is None or (
            bias.ndim == 1 and bias.shape[0] == self.out_features
        )
        # Output-row splitting measured 0.76-0.84x on Blackwell, so CUDA
        # tiles only on Ada; CPU retains the bounded forward tiling.
        tile_path = (
            bias_tiled
            and self.out_features % 4 == 0
            and rows <= _AWQ_GEMV_FAST_TILE_MAX_ROWS
            and (
                inputs.device.type != "cuda"
                or tuning_family(inputs.device) == "ada"
            )
        )

        # FP32 accumulation with a single rounding at the end, matching the
        # accelerator GEMV_FAST kernels' accumulator width. An ambient autocast
        # would narrow this explicit FP32 matmul and round the product before
        # the bias cancels it (#5613), so the epilogue runs outside it and the
        # caller's context is restored afterwards.
        with fp32_epilogue_context(inputs.device.type):
            if not tile_path:
                # A non-standard broadcast bias keeps the historical full path.
                weight = _dequantize_awq_gemv_fast(
                    qweight,
                    zeros,
                    scales,
                    bits=self.bits,
                    group_size=self.group_size,
                )
                if weight.device != inputs.device:
                    weight = weight.to(device=inputs.device)
                output = torch.matmul(inputs.to(torch.float32), weight.t())
                if bias is not None:
                    if bias.dtype == torch.float64 and output.dtype != torch.float64:
                        output = output + bias
                    else:
                        output.add_(bias)
                if output.dtype != base_dtype:
                    output = output.to(dtype=base_dtype)
            else:
                output = torch.empty(
                    (rows, self.out_features),
                    dtype=base_dtype,
                    device=inputs.device,
                )
                tile_rows = _gemv_fast_output_tile_rows(
                    self.out_features, self.in_features
                )
                input_tile_rows = _gemv_fast_input_tile_rows(
                    rows, self.in_features, tile_rows
                )
                wide_inputs = (
                    inputs.to(torch.float32)
                    if rows <= input_tile_rows
                    else None
                )
                for out_start in range(0, self.out_features, tile_rows):
                    out_stop = min(out_start + tile_rows, self.out_features)
                    # qweight stores four output rows per packed block, and
                    # every declared output width is divisible by four.
                    block_start = out_start // 4
                    block_stop = out_stop // 4
                    weight = _dequantize_awq_gemv_fast(
                        qweight[block_start:block_stop],
                        zeros[:, out_start:out_stop],
                        scales[:, out_start:out_stop],
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    if weight.device != inputs.device:
                        weight = weight.to(device=inputs.device)
                    weight_t = weight.t()
                    bias_tile = (
                        None if bias is None else bias[out_start:out_stop]
                    )
                    for row_start in range(0, rows, input_tile_rows):
                        row_stop = min(row_start + input_tile_rows, rows)
                        x_chunk = (
                            wide_inputs[row_start:row_stop]
                            if wide_inputs is not None
                            else inputs[row_start:row_stop].to(torch.float32)
                        )
                        product = torch.matmul(
                            x_chunk,
                            weight_t,
                        )
                        if bias_tile is not None:
                            if (
                                bias_tile.dtype == torch.float64
                                and product.dtype != torch.float64
                            ):
                                # Keep the FP64 accumulation when the stored
                                # bias is wider than the FP32 product.
                                product = product + bias_tile
                            else:
                                product.add_(bias_tile)
                        output[row_start:row_stop, out_start:out_stop].copy_(
                            product
                        )
                        del product
                    del weight, weight_t

        return finish_adapter(
            inputs, output, self.adapter, output_dtype=input_dtype
        ).reshape(out_shape)

    def _packed_for(self, device: torch.device):
        """Return ``(qweight, zeros, scales)`` on ``device`` for one forward.

        Device only, and on the packed buffers: the checkpoint's stored dtype is
        never narrowed (unlike the native kernel's ``_ensure_runtime_buffers``),
        and no dense weight is derived here. The module state is not rewritten,
        so a compiled or captured forward sees no mutation on this path.
        """

        def _on(tensor: torch.Tensor) -> torch.Tensor:
            return tensor if tensor.device == device else tensor.to(device=device)

        return _on(self.qweight), _on(self._runtime_zeros()), _on(self.scales)


class LLMAwqTorchLinear(AwqGEMVFastTorchLinear, LLMAwqLinear):
    """Portable reader for ``FORMAT.LLM_AWQ`` (GEMV_FAST layout, ``scaled_zeros``).

    It stays an ``LLMAwqLinear`` so layout-keyed consumers (MLX transfer) keep
    treating it as an LLM_AWQ module; the Torch ``forward`` comes first in MRO.
    """

    # Must keep the `awq_` prefix: pack dispatch keys AWQ packers on it.
    QUANT_TYPE = "awq_llm_awq_torch"

    # Same forward and measurement as AwqGEMVFastTorchLinear.
    TRAITS = frozenset({
        KERNEL_TRAIT.PORTABLE_FALLBACK,
        KERNEL_TRAIT.GROUPED,
        KERNEL_TRAIT.PACKED_GROUPED,
    })
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.AWQ_TORCH,),
        methods=(METHOD.AWQ,),
        formats={FORMAT.LLM_AWQ: 0},
        bits=(4,),
        group_sizes=(128,),
        desc_act=(True, False),
        sym=(True, False),
        in_features_divisible_by=(128,),
        out_features_divisible_by=(128,),
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        platforms=(PLATFORM.ALL,),
        pack_dtypes=(torch.int16,),
        adapters=(Lora,),
        dtypes=(torch.float16,),
        compile_level=COMPILE_LEVEL.INDUCTOR,
        compile_eager_reason="portable GEMV_FAST fallback; no measured static-cache win (#4984)",
    )

    zeros_name = "scaled_zeros"


__all__ = ["AwqGEMVFastLinear", "LLMAwqLinear", "AwqGEMVFastTorchLinear", "LLMAwqTorchLinear"]
