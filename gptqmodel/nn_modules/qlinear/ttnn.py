# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Native TTNN dequant+matmul kernel for packed GPTQ weights.

``XLALinear`` reaches Tenstorrent through Torch/XLA.  This kernel bypasses
StableHLO and PJRT entirely: it owns a ``ttnn.MeshDevice`` and expresses the
whole GPTQ contract as TTNN ops, so nibble extraction, zero-point correction,
per-group scaling and the GEMM all execute on the Tensix cores.

Layout uploaded per layer (packed only, never dense weights):

- ``weight_words`` ``[out_features, in_features/8]`` uint32, transposed from the
  checkpoint so one output row is contiguous.
- ``zero_words`` ``[groups, out_features/8]`` uint32 (packed zero points).
- ``scales`` ``[groups, out_features]`` BF16 and ``g_idx`` ``[in_features]``.

Forward extracts the eight nibbles of each word with native uint32
``logical_right_shift``/``bitwise_and`` — bit-exact on Blackhole, unlike TT's
32-bit signed shift path — casts them to BF16, expands ``g_idx`` through
``ttnn.embedding`` on the scale and zero tables, and calls ``ttnn.linear``.

The GEMM uses ``MathFidelity.HiFi4`` with ``fp32_dest_acc_en``.  TT-Metal
defaults to ``LoFi`` with ``math_approx_mode``, which measured a 0.0456 maximum
absolute error on real OPT q_proj data; HiFi4 with FP32 accumulation measured
0.0093 — the same floor the dense FP32 Torch oracle itself shows — for no
measurable latency cost on this decode/prefill shape.

Tensor parallelism shards ``out_features`` across the mesh.  Each chip owns a
contiguous output slice with its matching zero-point columns and scale columns,
so every chip performs an independent, already-correct GEMM; ``all_gather``
reassembles the output features.  That path requires ``FABRIC_1D``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

from ...adapter.adapter import Adapter
from ...models._const import DEVICE, PLATFORM
from ...nn_modules.qlinear import GPTQQuantLinear
from ...quantization import FORMAT, METHOD
from ...utils.backend import BACKEND
from ...utils.resource_budget import DeviceAllocation, RuntimeAllocationUnavailable
from ...utils.tt_packing import (
    TT_GPTQ_PACK_BITS,
    TT_GPTQ_PACK_FACTOR,
    _repack_zero_words,
    _require_4bit_gptq,
)
from ...utils.ttnn_runtime import (
    TTNNMesh,
    TTNNUnavailable,
    close_mesh,
    current_mesh,
    dram_allocated_bytes,
    hold_mesh_lease,
    import_ttnn,
    is_ttnn_available,
    mesh_device_ids,
    open_mesh,
    release_mesh_lease,
    ttnn_device_count,
)
from ._compile_support import COMPILE_LEVEL
from ._g_idx import validate_g_idx_bounds


# Nibble lanes inside one int32/uint32 packed GPTQ word, low nibble first.
_NIBBLE_SHIFTS = tuple(4 * lane for lane in range(TT_GPTQ_PACK_FACTOR))


@dataclass(frozen=True)
class TTNNPackedLayer:
    """Device-resident packed tensors for one GPTQ layer."""

    weight_words: object
    zero_words: object
    scales: object
    g_idx: object
    bias: Optional[object]
    in_features: int
    out_features: int
    shard_out_features: int
    device_count: int
    compute_config: object
    # A checkpoint bias that BF16 cannot represent is uploaded as FP32 and
    # added to the FP32 accumulator after the GEMM (#5808).
    wide_bias: bool = False
    # BF16 residual of a checkpoint scale that BF16 cannot represent. When it
    # is present the dequantized weight is kept in FP32 (#5822).
    scale_residual: Optional[object] = None


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _same_device_buffer(left, right) -> bool:
    """Whether two TTNN tensor handles refer to the same device buffer."""

    return left.buffer_address() == right.buffer_address()


def _replace_released(ttnn_mod, source, result):
    """Return ``result`` and release ``source`` only if it owns another buffer.

    ``ttnn.reshape`` may return a metadata-only view sharing the input's
    device buffer, while transpose, permute, typecast and elementwise ops
    allocate a new one. ``ttnn.deallocate`` releases the shared storage even
    when another alias is alive, so a view's source must not be deallocated.
    """

    if _same_device_buffer(source, result):
        return result
    ttnn_mod.deallocate(source)
    return result


def _bias_fits_bf16(bias: torch.Tensor) -> bool:
    """Whether a checkpoint bias survives a BF16 round trip exactly (#5808).

    The fused launch operand is BF16, so a wider FP16 checkpoint value would
    be rounded before the GEMM epilogue sees it. Values that round-trip are
    kept on the cheap fused path; the rest take the FP32 add.
    """

    return bool(torch.equal(bias.to(torch.bfloat16).to(bias.dtype), bias))


def _scales_fit_bf16(scales: torch.Tensor) -> bool:
    """Whether every checkpoint scale survives a BF16 round trip exactly."""

    return bool(torch.equal(scales.to(torch.bfloat16).to(scales.dtype), scales))


def _split_bf16_residual(values: torch.Tensor):
    """Return BF16 high and BF16 residual tables whose FP32 sum is exact.

    ``ttnn.embedding`` only accepts BF16 tables, so a wider checkpoint scale
    is carried as two BF16 operands and recombined in FP32 (#5822).
    """

    high = values.to(torch.bfloat16)
    residual = (values.to(torch.float32) - high.to(torch.float32)).to(torch.bfloat16)
    return high, residual


def _shard_zero_words(
    zero_words: torch.Tensor, *, out_features: int, device_count: int
) -> torch.Tensor:
    """Repack the global zero table into one padded word row per mesh shard.

    A checkpoint packs zero points along the full output width, so a word can
    straddle a shard boundary: with ``out_features=40`` and four chips each
    shard owns ten columns but needs two whole words, while the global table has
    only five. Sharding those words by column gives a shard neither the whole
    word nor the right bit lane. Decode the logical nibbles, split by output
    column, and pack each shard separately so the column mapper receives
    ``device_count * ceil(shard_out / 8)`` words.
    """

    if device_count == 1:
        return zero_words
    groups = zero_words.shape[0]
    lane_shifts = torch.arange(0, 32, TT_GPTQ_PACK_BITS, dtype=torch.int64).view(1, 1, -1)
    nibbles = (zero_words.to(torch.int64).unsqueeze(-1) >> lane_shifts) & 0xF
    logical = nibbles.reshape(groups, -1)[:, :out_features]
    shard_out = out_features // device_count
    shifts = torch.arange(0, 32, TT_GPTQ_PACK_BITS, dtype=torch.int64)
    packed = []
    for shard in logical.split(shard_out, dim=1):
        pad = (-shard_out) % TT_GPTQ_PACK_FACTOR
        if pad:
            shard = torch.nn.functional.pad(shard, (0, pad))
        words = (shard.reshape(groups, -1, TT_GPTQ_PACK_FACTOR) << shifts).sum(-1)
        packed.append(words.to(torch.uint32))
    return torch.cat(packed, dim=1).contiguous()


def _ttnn_arch(ttnn):
    """Return the ``ttnn.Arch`` for this host instead of assuming one chip.

    ``ttnn`` exposes the architecture as a lowercase name (``"blackhole"``,
    ``"wormhole_b0"``); the compute-kernel config needs the enum.  Falling back
    to Blackhole would silently apply the wrong architecture's math rules on a
    Wormhole host, so an unknown name is an error.
    """

    name = str(ttnn.get_arch_name()).upper()
    arch = getattr(ttnn.Arch, name, None)
    if arch is None:
        raise TTNNUnavailable(
            f"TTNN reported architecture {ttnn.get_arch_name()!r}, which has no ttnn.Arch member"
        )
    return arch


class TTNNLinear(GPTQQuantLinear):
    """Packed 4-bit GPTQ linear executed by native TTNN ops on Tenstorrent."""

    # TTNN device tensors; no torch graph



    TRAITS = frozenset({KERNEL_TRAIT.GROUPED, KERNEL_TRAIT.PACKED_GROUPED})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        compile_level=COMPILE_LEVEL.NOT_APPLICABLE,
        backends=(BACKEND.GPTQ_TTNN,),
        methods=(METHOD.GPTQ,),
        formats={FORMAT.GPTQ: 15, FORMAT.GPTQ_V2: 15},
        bits=(4,),
        group_sizes=(-1, 16, 32, 64, 128, 256, 512, 1024),
        desc_act=(True, False),
        sym=(True,),
        in_features_divisible_by=(8,),
        out_features_divisible_by=(8,),
        devices=(DEVICE.XLA,),
        platforms=(PLATFORM.LINUX,),
        pack_dtypes=(torch.int32,),
        adapters=(),
        dtypes=(torch.bfloat16,),
    )
    QUANT_TYPE = "ttnn"

    def __init__(
        self,
        bits: int,
        group_size: int,
        sym: bool,
        desc_act: bool,
        in_features: int,
        out_features: int,
        bias: bool = False,
        pack_dtype: torch.dtype = torch.int32,
        adapter: Optional[Adapter] = None,
        register_buffers: bool = True,
        format: Optional[FORMAT] = None,
        **kwargs,
    ):
        if adapter is not None:
            raise NotImplementedError("TTNNLinear does not support adapters yet.")
        super().__init__(
            bits=bits,
            group_size=group_size,
            sym=sym,
            desc_act=desc_act,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            pack_dtype=pack_dtype,
            backend=kwargs.pop("backend", BACKEND.GPTQ_TTNN),
            adapter=None,
            register_buffers=register_buffers,
            format=format,
            **kwargs,
        )
        self._ttnn_layer: Optional[TTNNPackedLayer] = None
        self._ttnn_key = None
        # Per-chip storage measured when this layer uploaded its tensors, and
        # the chip ordinals those bytes live on (#5810).
        self._ttnn_device_ids = ()
        self._ttnn_device_bytes: Optional[int] = None

    # -- capability -------------------------------------------------------

    @classmethod
    def validate_device(cls, device):
        super().validate_device(device)

    @classmethod
    def validate_once(cls):
        if not is_ttnn_available():
            return False, TTNNUnavailable(
                "TTNNLinear requires the native Tenstorrent TTNN package."
            )
        try:
            count = ttnn_device_count()
        except Exception as exc:
            error = TTNNUnavailable("TTNNLinear could not enumerate Tenstorrent devices.")
            error.__cause__ = exc
            return False, error
        if count < 1:
            return False, TTNNUnavailable("no Tenstorrent devices are visible to TTNN.")
        return True, None

    @classmethod
    def _validate(cls, **args):
        ok, err = super()._validate(**args)
        if not ok:
            return ok, err
        in_features = args.get("in_features")
        out_features = args.get("out_features")
        # The uint32 nibble ABI consumes whole 8-code words, and the packed
        # zero table indexes whole 8-code output words too.
        for name, dim in (("in_features", in_features), ("out_features", out_features)):
            if dim is not None and dim % 8:
                return False, NotImplementedError(
                    f"{cls.__name__} requires `{name}` divisible by 8: actual {name} = `{dim}`."
                )
        return True, None

    # -- placement --------------------------------------------------------

    def _mesh(self) -> TTNNMesh:
        """Return the mesh this layer is placed on, opening it if needed.

        This goes through ``open_mesh`` even when a handle is already live so the
        runtime can reject a mesh whose chip count, ordinal, fabric or trace
        reservation does not match this layer's request.
        """

        return open_mesh(
            device_count=self._requested_device_count(),
            fabric=self._fabric_config(),
            device_id=self._requested_device_id(),
        )

    def _requested_device_count(self) -> int:
        requested = getattr(self, "ttnn_device_count", None)
        if requested is None:
            return 1
        return int(requested)

    def _requested_device_id(self) -> int:
        # The loader resolves an explicit `xla:N` request to this ordinal; a
        # bare `xla` or an unplaced load keeps the historical chip 0.
        requested = getattr(self, "ttnn_device_id", None)
        return 0 if requested is None else int(requested)

    def _fabric_config(self) -> str:
        # Collectives are only used when more than one chip participates.
        return "DISABLED" if self._requested_device_count() == 1 else "FABRIC_1D"

    # -- packed layout ----------------------------------------------------

    def _layout_key(self):
        from ._runtime_cache import tensor_cache_key

        tensors = (self.qweight, self.qzeros, self.scales, self.g_idx, self.bias)
        return (
            # ``tensor_cache_key`` tolerates a missing bias and inference tensors,
            # which do not expose a version counter. Reading ``._version``
            # directly crashed for both: an absent bias is ``None``, and a
            # checkpoint packed under ``InferenceMode`` raises ``RuntimeError``.
            tuple(tensor_cache_key(t) for t in tensors),
            self.qzero_format(),
            self._requested_device_count(),
            self._requested_device_id(),
        )

    def _build_layer(self) -> TTNNPackedLayer:
        key = self._layout_key()
        if self._ttnn_layer is not None and self._ttnn_key == key:
            return self._ttnn_layer

        ttnn = import_ttnn()
        _require_4bit_gptq(
            self.bits, self.pack_dtype, self.in_features, self.out_features,
            self.sym, self.planar,
        )
        groups = int(self.scales.shape[0])
        g_idx = self.g_idx.detach().to(device="cpu", dtype=torch.int64)
        validate_g_idx_bounds(g_idx, self.scales, layer_name=type(self).__name__)
        if g_idx.numel() != self.in_features:
            raise ValueError(f"g_idx length must equal {self.in_features}, got {g_idx.numel()}.")
        if int(g_idx.min()) < 0:
            g_idx = g_idx % groups

        # Packed-only host staging: view the signed checkpoint words as exact
        # bit patterns and transpose to output-major while still packed.
        weight_words = (
            self.qweight.detach().to(device="cpu", copy=True)
            .view(torch.uint32)[: _ceil_div(self.in_features, TT_GPTQ_PACK_FACTOR), : self.out_features]
            .transpose(0, 1).contiguous()
        )
        zero_words, _zero_neg_one = _repack_zero_words(
            self.qzeros, groups=groups, out_features=self.out_features,
            qzero_format=self.qzero_format(),
        )

        mesh = self._mesh()
        # Own a lease for as long as this layer keeps device tensors, so a
        # model's release_device closes the shared mesh only after its last
        # kernel lets go of it.
        hold_mesh_lease(self)
        dev = mesh.device
        device_count = mesh.num_devices
        # Measure the allocator before the upload so the budget can report the
        # exact per-chip storage these tensors add, including tile padding and
        # page rounding. An unreadable view is reported as unknown, not zero.
        try:
            allocated_before = dram_allocated_bytes(dev)
        except Exception:
            allocated_before = None

        # Tensor parallel: every chip owns a contiguous slice of out_features.
        if self.out_features % device_count:
            raise NotImplementedError(
                f"out_features={self.out_features} must be divisible by the "
                f"{device_count} TTNN devices in the mesh"
            )
        shard_out = self.out_features // device_count
        out_words_per_device = _ceil_div(shard_out, TT_GPTQ_PACK_FACTOR)
        zero_words_per_group = _ceil_div(self.out_features, TT_GPTQ_PACK_FACTOR)
        # Repack per shard before the column mapper: a globally packed word may
        # straddle two shards and cannot be sliced at a column boundary.
        zero_words = _shard_zero_words(
            zero_words, out_features=self.out_features, device_count=device_count
        )

        def _upload(tensor, dtype, mesh_mapper=None, layout=ttnn.TILE_LAYOUT):
            host = ttnn.from_torch(
                tensor,
                dtype=dtype,
                layout=layout,
                mesh_mapper=mesh_mapper,
            )
            return ttnn.to_device(host, dev)

        # ``g_idx`` is a lookup table consumed by ``ttnn.embedding``. Tiled
        # storage pads its single logical row to 32 physical rows: 96 KiB for
        # a 768-input projection instead of 24 KiB row-major (#5854). The
        # embedding operator accepts a row-major index tensor, so keep it
        # unpadded on the device.
        indices_layout = ttnn.ROW_MAJOR_LAYOUT

        bias_cpu = None
        bias_dtype = None
        wide_bias = False
        if self.bias is not None:
            bias_cpu = self.bias.detach().to("cpu").reshape(1, -1).contiguous()
            wide_bias = not _bias_fits_bf16(bias_cpu)
            if wide_bias:
                bias_dtype = ttnn.float32
                bias_cpu = bias_cpu.to(torch.float32)
            else:
                bias_dtype = ttnn.bfloat16
                bias_cpu = bias_cpu.to(torch.bfloat16)

        scales_cpu = self.scales.detach().to("cpu").contiguous()
        if _scales_fit_bf16(scales_cpu):
            scales_high = scales_cpu.to(torch.bfloat16).contiguous()
            scales_residual = None
        else:
            scales_high, scales_residual = _split_bf16_residual(scales_cpu)
            scales_high = scales_high.contiguous()
            scales_residual = scales_residual.contiguous()

        if device_count == 1:
            weight = _upload(weight_words, ttnn.uint32)
            zeros = _upload(zero_words, ttnn.uint32)
            scales = _upload(scales_high, ttnn.bfloat16)
            scale_residual = (
                None if scales_residual is None else _upload(scales_residual, ttnn.bfloat16)
            )
            indices = _upload(
                g_idx.to(torch.uint32).reshape(1, 1, 1, -1).contiguous(),
                ttnn.uint32,
                layout=indices_layout,
            )
            bias = None
            if bias_cpu is not None:
                bias = _upload(bias_cpu, bias_dtype)
        else:
            shard_rows = ttnn.shard_tensor_to_mesh_mapper(dev, 0)
            shard_cols = ttnn.shard_tensor_to_mesh_mapper(dev, 1)
            replicate = ttnn.replicate_tensor_to_mesh_mapper(dev)
            weight = _upload(weight_words, ttnn.uint32, shard_rows)
            zeros = _upload(zero_words, ttnn.uint32, shard_cols)
            scales = _upload(scales_high, ttnn.bfloat16, shard_cols)
            scale_residual = (
                None
                if scales_residual is None
                else _upload(scales_residual, ttnn.bfloat16, shard_cols)
            )
            indices = _upload(
                g_idx.to(torch.uint32).reshape(1, 1, 1, -1).contiguous(),
                ttnn.uint32,
                replicate,
                layout=indices_layout,
            )
            bias = None
            if bias_cpu is not None:
                bias = _upload(bias_cpu, bias_dtype, shard_cols)

        device_bytes = None
        if allocated_before is not None:
            try:
                allocated_after = dram_allocated_bytes(dev)
            except Exception:
                allocated_after = None
            if allocated_after is not None and allocated_after > allocated_before:
                device_bytes = allocated_after - allocated_before
        try:
            device_ids = mesh_device_ids(mesh)
        except Exception:
            device_ids = ()

        # Validate the sharded packed shapes once, here, so a checkpoint whose
        # layout cannot serve this mesh fails at load rather than mid-forward.
        if device_count > 1:
            if tuple(weight.shape) != (shard_out, _ceil_div(self.in_features, TT_GPTQ_PACK_FACTOR)):
                raise ValueError(
                    f"sharded weight shape {tuple(weight.shape)} does not match "
                    f"{(shard_out, _ceil_div(self.in_features, TT_GPTQ_PACK_FACTOR))}"
                )
            if tuple(zeros.shape)[1] != out_words_per_device:
                raise ValueError(
                    f"sharded zero shape {tuple(zeros.shape)} does not match "
                    f"{out_words_per_device} packed words per group"
                )
        elif zero_words.shape[1] != zero_words_per_group:
            raise ValueError(
                f"zero words per group {zero_words.shape[1]} does not match "
                f"{zero_words_per_group}"
            )

        compute_config = ttnn.init_device_compute_kernel_config(
            _ttnn_arch(ttnn),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )

        self._ttnn_layer = TTNNPackedLayer(
            weight_words=weight,
            zero_words=zeros,
            scales=scales,
            g_idx=indices,
            bias=bias,
            in_features=self.in_features,
            out_features=self.out_features,
            shard_out_features=shard_out,
            device_count=device_count,
            compute_config=compute_config,
            wide_bias=wide_bias,
            scale_residual=scale_residual,
        )
        self._ttnn_key = key
        self._ttnn_device_ids = device_ids
        self._ttnn_device_bytes = device_bytes
        return self._ttnn_layer

    # -- lifecycle --------------------------------------------------------

    def post_init(self):
        self._build_layer()

    def clear_weight_cache(self) -> None:
        layer, self._ttnn_layer = self._ttnn_layer, None
        self._ttnn_key = None
        self._ttnn_device_ids = ()
        self._ttnn_device_bytes = None
        if layer is None:
            return
        ttnn = import_ttnn()
        for tensor in (
            layer.weight_words, layer.zero_words, layer.scales,
            layer.g_idx, layer.bias, getattr(layer, "scale_residual", None),
        ):
            if tensor is not None:
                try:
                    ttnn.deallocate(tensor)
                except Exception:  # pragma: no cover - best-effort release
                    pass

    def iter_runtime_device_allocations(self):
        """Report the packed device tensors this layer owns (#5810).

        The bytes are the per-chip DRAM delta measured when the tensors were
        uploaded, so tile padding, allocator page rounding and replicated
        operands are included exactly as the device holds them. A layer that
        was never built owns no device storage; a built layer whose allocator
        could not be read reports its backend as unmeasured instead of zero.
        """

        if self._ttnn_layer is None:
            return
        if self._ttnn_device_bytes is None or not self._ttnn_device_ids:
            raise RuntimeAllocationUnavailable("ttnn")
        for index in self._ttnn_device_ids:
            yield DeviceAllocation(
                backend="ttnn", index=index, weights_bytes=self._ttnn_device_bytes
            )

    def release_device(self) -> bool:
        """Drop this layer's mesh lease and close the mesh when it is last.

        Returns ``True`` only when this call closed the shared mesh.  Another
        model's kernels can hold the same process-wide handle, so clearing this
        layer's tensors is not on its own a reason to tear the device down.
        """

        self.clear_weight_cache()
        if not release_mesh_lease(self):
            return False
        mesh = current_mesh()
        if mesh is not None:
            close_mesh(owner=mesh.owner)
        return True

    def pack(self, linear, scales, zeros, g_idx, **kwargs):
        self.clear_weight_cache()
        super().pack(linear, scales, zeros, g_idx, **kwargs)
        self.clear_weight_cache()

    # -- execution --------------------------------------------------------

    def _nibble_planes(self, ttnn, words):
        """Return the eight 4-bit planes of packed uint32 words, still integer.

        Planes are stacked on dim 0, not on the trailing dim. Measured on
        Blackhole p300c for ``[768, 96]`` words: stacking the eight planes on
        the trailing tile dimension costs 3.35 ms and a 4-way stack on it costs
        14.5 ms, because that dimension is not tile-aligned. Stacking on dim 0
        costs 0.03 ms and the following ``permute`` 0.13 ms, for the same bits.
        """

        planes = []
        try:
            for shift in _NIBBLE_SHIFTS:
                if shift == 0:
                    plane = ttnn.bitwise_and(words, 0xF)
                else:
                    shifted = ttnn.logical_right_shift(words, shift)
                    try:
                        plane = ttnn.bitwise_and(shifted, 0xF)
                    finally:
                        ttnn.deallocate(shifted)
                planes.append(plane)
            return ttnn.stack(planes, 0)
        finally:
            for plane in planes:
                ttnn.deallocate(plane)

    def _extract_codes(self, ttnn, words, rows):
        """Expand packed uint32 words into integer codes ``[rows, in]``."""

        planes = self._nibble_planes(ttnn, words)
        try:
            permuted = ttnn.permute(planes, (1, 2, 0))
        finally:
            ttnn.deallocate(planes)
        try:
            reshaped = ttnn.reshape(permuted, (rows, self.in_features))
        except BaseException:
            ttnn.deallocate(permuted)
            raise
        return _replace_released(ttnn, permuted, reshaped)

    def _logical_zeros(self, ttnn, words, groups, shard_out):
        """Expand packed zero points to logical BF16 codes ``[groups, shard_out]``.

        ``_repack_zero_words`` already converts GPTQ v1's serialised
        ``zero_point - 1`` into logical space while the codes are still packed
        (so the per-nibble carry cannot bleed into neighbouring fields).  The
        uploaded words are logical, and applying the ``+1`` again here would
        shift every zero point one step and halve the reconstructed weight.
        """

        packed_width = _ceil_div(shard_out, TT_GPTQ_PACK_FACTOR) * TT_GPTQ_PACK_FACTOR
        planes = self._nibble_planes(ttnn, words)
        try:
            permuted = ttnn.permute(planes, (1, 2, 0))
        finally:
            ttnn.deallocate(planes)
        try:
            reshaped = ttnn.reshape(permuted, (groups, packed_width))
        except BaseException:
            ttnn.deallocate(permuted)
            raise
        stacked = _replace_released(ttnn, permuted, reshaped)
        try:
            if packed_width != shard_out:
                sliced = stacked[:, :shard_out]
                stacked = _replace_released(ttnn, stacked, sliced)
            return ttnn.typecast(stacked, ttnn.bfloat16)
        finally:
            ttnn.deallocate(stacked)

    def _dequantize(self, ttnn, layer: TTNNPackedLayer):
        """Build the transient weight tile ``[in, shard_out]`` on device."""

        if layer.scale_residual is not None:
            return self._dequantize_wide(ttnn, layer)
        raw_codes = self._extract_codes(ttnn, layer.weight_words, layer.shard_out_features)
        try:
            codes = ttnn.typecast(raw_codes, ttnn.bfloat16)
        finally:
            ttnn.deallocate(raw_codes)
        zeros = group_scales = group_zeros = diff = product = None
        raw_scales = raw_zeros = None
        try:
            transposed = ttnn.transpose(codes, 0, 1)
            codes = _replace_released(ttnn, codes, transposed)
            zeros = self._logical_zeros(
                ttnn, layer.zero_words, int(self.scales.shape[0]), layer.shard_out_features
            )
            # Advance g_idx per input row so scale/zero stay aligned with codes.
            raw_scales = ttnn.embedding(
                layer.g_idx, layer.scales, layout=ttnn.TILE_LAYOUT
            )
            raw_zeros = ttnn.embedding(
                layer.g_idx, zeros, layout=ttnn.TILE_LAYOUT
            )
            reshaped = ttnn.reshape(
                raw_scales, (self.in_features, layer.shard_out_features)
            )
            group_scales = _replace_released(ttnn, raw_scales, reshaped)
            raw_scales = None
            reshaped = ttnn.reshape(
                raw_zeros, (self.in_features, layer.shard_out_features)
            )
            group_zeros = _replace_released(ttnn, raw_zeros, reshaped)
            raw_zeros = None
            diff = ttnn.subtract(codes, group_zeros)
            product = ttnn.multiply(diff, group_scales)
            return ttnn.typecast(product, ttnn.bfloat16)
        finally:
            for tensor in (
                raw_scales, raw_zeros, product, diff, group_scales, group_zeros,
                zeros, codes,
            ):
                if tensor is not None:
                    ttnn.deallocate(tensor)

    def _dequantize_wide(self, ttnn, layer: TTNNPackedLayer):
        """Build the transient FP32 weight tile ``[in, shard_out]`` (#5822).

        ``ttnn.embedding`` only accepts BF16 tables, so the scale is gathered
        from its BF16 high and residual tables and recombined in FP32. The
        decoded weight is then kept in FP32 all the way into the GEMM: a BF16
        weight tile would round a value such as ``1.00390625`` back to ``1``
        and erase a finite cancellation even when the scale itself was exact.
        """

        # Codes and zero points are small integers, so their difference is
        # exact in BF16; only the scale multiply needs FP32 (#5822).
        raw_codes = self._extract_codes(ttnn, layer.weight_words, layer.shard_out_features)
        try:
            codes = ttnn.typecast(raw_codes, ttnn.bfloat16)
        finally:
            ttnn.deallocate(raw_codes)
        zeros = high = residual = group_scales = group_zeros = diff = None
        raw_scales = raw_zeros = None
        try:
            transposed = ttnn.transpose(codes, 0, 1)
            codes = _replace_released(ttnn, codes, transposed)
            zeros = self._logical_zeros(
                ttnn, layer.zero_words, int(self.scales.shape[0]), layer.shard_out_features
            )
            high = ttnn.embedding(
                layer.g_idx, layer.scales, layout=ttnn.TILE_LAYOUT
            )
            residual = ttnn.embedding(
                layer.g_idx, layer.scale_residual, layout=ttnn.TILE_LAYOUT
            )
            try:
                # ``dtype=float32`` makes the binary op read BF16 and write FP32, so
                # the recombined scale is exact without a separate typecast tile.
                raw_scales = ttnn.add(high, residual, dtype=ttnn.float32)
            finally:
                ttnn.deallocate(high)
                ttnn.deallocate(residual)
                high = residual = None
            raw_zeros = ttnn.embedding(
                layer.g_idx, zeros, layout=ttnn.TILE_LAYOUT
            )
            reshaped = ttnn.reshape(
                raw_scales, (self.in_features, layer.shard_out_features)
            )
            group_scales = _replace_released(ttnn, raw_scales, reshaped)
            raw_scales = None
            reshaped = ttnn.reshape(
                raw_zeros, (self.in_features, layer.shard_out_features)
            )
            group_zeros = _replace_released(ttnn, raw_zeros, reshaped)
            raw_zeros = None
            diff = ttnn.subtract(codes, group_zeros, dtype=ttnn.float32)
            return ttnn.multiply(diff, group_scales, dtype=ttnn.float32)
        finally:
            for tensor in (
                raw_scales, raw_zeros, diff, group_scales, group_zeros,
                zeros, codes, high, residual,
            ):
                if tensor is not None:
                    ttnn.deallocate(tensor)

    def _compute_on_device(self, ttnn, layer: TTNNPackedLayer, activation):
        """Run dequant + GEMM (+ all_gather) on a resident activation.

        Returns the device output. The transient dequantized weight tile is
        released here; the caller owns ``activation`` and the returned tensor.
        """

        weights = self._dequantize(ttnn, layer)
        try:
            if layer.wide_bias or layer.scale_residual is not None:
                # A checkpoint bias or scale needs more bits than BF16 carries.
                # Run the dot wide and round the public output once, after the
                # FP32 bias add, so the fused BF16 operands cannot erase a
                # finite residual (#5808, #5822).
                if layer.scale_residual is not None:
                    dot_activation = ttnn.typecast(activation, ttnn.float32)
                    try:
                        wide = ttnn.linear(
                            dot_activation, weights, dtype=ttnn.float32,
                            compute_kernel_config=layer.compute_config,
                        )
                    finally:
                        ttnn.deallocate(dot_activation)
                else:
                    wide = ttnn.linear(
                        activation, weights, dtype=ttnn.float32,
                        compute_kernel_config=layer.compute_config,
                    )
                try:
                    if layer.bias is not None:
                        bias = layer.bias
                        cast_bias = bias.dtype != ttnn.float32
                        if cast_bias:
                            bias = ttnn.typecast(layer.bias, ttnn.float32)
                        biased = ttnn.add(wide, bias)
                        if cast_bias:
                            ttnn.deallocate(bias)
                        ttnn.deallocate(wide)
                        wide = biased
                    output = ttnn.typecast(wide, ttnn.bfloat16)
                finally:
                    ttnn.deallocate(wide)
            else:
                output = ttnn.linear(
                    activation, weights, bias=layer.bias,
                    compute_kernel_config=layer.compute_config,
                )
        finally:
            ttnn.deallocate(weights)

        if layer.device_count > 1:
            # all_gather returns a new tensor; release the per-chip partial so
            # only one output allocation is live while it is consumed.
            gathered = ttnn.all_gather(output, 1)
            ttnn.deallocate(output)
            output = gathered
        return output

    def forward_resident(self, x):
        """Forward on an activation that is already resident on the device.

        Returns another resident activation, so a chain of these layers moves
        no activation bytes over PCIe between them. See
        :mod:`gptqmodel.utils.tt_resident`.
        """

        from ...utils.tt_resident import TTDeviceTensor, is_device_tensor

        if self.training:
            raise NotImplementedError("TTNNLinear is inference-only.")
        if not is_device_tensor(x):
            raise TypeError(
                "forward_resident expects a TTDeviceTensor from "
                "gptqmodel.utils.tt_resident; use forward() for host activations."
            )
        if x.features != self.in_features:
            raise ValueError(f"expected input width {self.in_features}, got {x.features}.")

        ttnn = import_ttnn()
        layer = self._build_layer()
        mesh = x.mesh if x.mesh is not None else current_mesh()
        if mesh is None:
            raise RuntimeError("TTNNLinear has no open device; call post_init() first.")

        output = self._compute_on_device(ttnn, layer, x.tensor)
        return TTDeviceTensor(
            tensor=output,
            mesh=mesh,
            batch_shape=tuple(x.batch_shape),
            features=self.out_features,
        )

    def forward(self, x: torch.Tensor):
        from ...utils.tt_resident import is_device_tensor

        if is_device_tensor(x):
            # Resident chaining: skip both the upload and the readback.
            return self.forward_resident(x)

        if self.training:
            raise NotImplementedError("TTNNLinear is inference-only.")
        if x.device.type != "cpu":
            raise RuntimeError(
                "TTNNLinear accepts CPU activation tensors and moves them to the "
                f"TTNN device itself, got {x.device}."
            )
        if x.dtype != torch.bfloat16:
            raise NotImplementedError(f"TTNNLinear requires BF16 activations, got {x.dtype}.")
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected input width {self.in_features}, got {x.shape[-1]}.")

        ttnn = import_ttnn()
        layer = self._build_layer()
        mesh = current_mesh()
        if mesh is None:
            raise RuntimeError("TTNNLinear has no open device; call post_init() first.")
        dev = mesh.device

        out_shape = x.shape[:-1] + (self.out_features,)
        flat = x.reshape(-1, self.in_features).contiguous()

        if layer.device_count == 1:
            activation = ttnn.to_device(
                ttnn.from_torch(flat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), dev
            )
        else:
            activation = ttnn.to_device(
                ttnn.from_torch(
                    flat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.replicate_tensor_to_mesh_mapper(dev),
                ),
                dev,
            )

        output = self._compute_on_device(ttnn, layer, activation)
        try:
            host = self._to_host(ttnn, dev, output, layer)
        finally:
            # The device activation must not outlive this call, including when
            # the readback raises.
            ttnn.deallocate(activation)
            ttnn.deallocate(output)
        return host.reshape(out_shape)

    def _to_host(self, ttnn, dev, output, layer: TTNNPackedLayer) -> torch.Tensor:
        """Read a device tensor back as BF16 CPU activations."""

        if layer.device_count == 1:
            return ttnn.to_torch(output)
        composed = ttnn.to_torch(output, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))
        # Replicated shards concatenate on dim 0; every copy already holds the
        # fully gathered output features after all_gather.
        return composed[: composed.shape[0] // layer.device_count]

    def dequantize_weight(self, num_itr: int = 1):
        """Explicit host-side export of the packed weights (debug only)."""

        if num_itr != 1:
            raise NotImplementedError("TTNNLinear supports only the single-group layout.")
        ttnn = import_ttnn()
        layer = self._build_layer()
        mesh = current_mesh()
        weights = self._dequantize(ttnn, layer)
        if layer.device_count == 1:
            host = ttnn.to_torch(weights)
        else:
            composed = ttnn.to_torch(
                weights, mesh_composer=ttnn.ConcatMeshToTensor(mesh.device, dim=0)
            )
            # Weight shards are disjoint along out_features, so the replicated
            # composer stacks each chip's [in, shard_out] block.
            blocks = [
                composed[i * self.in_features: (i + 1) * self.in_features]
                for i in range(layer.device_count)
            ]
            host = torch.cat(blocks, dim=1)
        ttnn.deallocate(weights)
        return host


__all__ = ["TTNNLinear", "TTNNPackedLayer"]
