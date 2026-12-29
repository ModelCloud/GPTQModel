# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# adapted from https://github.com/Intelligent-Computing-Lab-Yale/GPTQv2
# adapted from @qwopqwop200 's [GPTQ-for-LLaMa](https://github.com/qwopqwop200/GPTQ-for-LLaMa/tree/cuda), which itself is based on [gptq](https://github.com/IST-DASLab/gptq)

import math
import time
from typing import Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.named_module import NamedModule
from ..quantization import QuantizeConfig
from ..utils.fallback import resolve_fallback_strategy, should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..utils.torch import torch_sync
from .config import mse_search_exponent, mse_uses_input_energy
from .device_order import ordered_partial_devices as _ordered_partial_devices
from .gar import (
    compose_final_perm,
    compute_global_perm,
    compute_local_perms,
    extend_perm_with_tail,
    invert_perm,
)
from .gptq import (
    GPTQ,
    _apply_column_permutation,
    _column_span,
    _dynamic_group_processing_blocks,
    _gather_columns,
    _move_static_groups,
    _permutation_scratch,
    _rank_one_outer,
    _static_group_of_column,
    accumulate_native_hessian_products,
    conv_patch_matrix,
    gather_symmetric_permutation,
    native_correction_precision,
)


log = setup_logger()


def _propagate_corrected_error(
    trailing_weight: torch.Tensor,
    block_error: torch.Tensor,
    trailing_factor: torch.Tensor,
    corrections: tuple[Tuple[torch.Tensor, torch.Tensor], ...],
) -> None:
    """Subtract ``A - B - C ...`` from ``W`` without a third trailing buffer."""

    rows, columns = trailing_weight.shape
    if rows == 0 or columns == 0:
        return
    delta = block_error.matmul(trailing_factor)
    if corrections:
        correction_product = torch.empty_like(delta)
        for left, right in corrections:
            torch.mm(left, right, out=correction_product)
            delta.sub_(correction_product)
    trailing_weight.sub_(delta)


def _permute_columns_in_place(tensor: torch.Tensor, perm: torch.Tensor) -> None:
    scratch, chunk = _permutation_scratch(tensor)
    try:
        _apply_column_permutation(tensor, perm, scratch, chunk)
    finally:
        del scratch


class NativeHessianGPTQ(GPTQ):
    """Capture paired dense and replay inputs with a private Hessian per device."""

    def __init__(
        self, module: NamedModule, qcfg: Optional[QuantizeConfig] = None,
        region_timer=None, *, use_native_delta: bool, paired_expert: bool = False,
    ):
        from ..looper.native_processor import NATIVE_INPUTS_STATE_KEY  # avoid import loop

        super().__init__(module, qcfg, region_timer=region_timer)

        self.H = None
        self.dXXT = None
        self._gptaq_batch_request_count = 0
        # GPTAQ accumulates a private Hessian/dXXT on each input device and
        # reduces them in device order. ``self.H``/``self.dXXT`` remain the
        # live single-device buffers until a second device appears.
        self._gptaq_device_hessian = {}
        self._gptaq_device_dxxT = {}
        self._gptaq_device_counts = {}
        self._gptaq_active_device = None
        self._gptaq_active_count = 0

        # Routed experts receive a different token subset on the quantized path
        # than they did on the full-precision pass, so `native_inps` cannot be
        # paired by call order. Fall back to dXXT = 0 (plain GPTQ) for them;
        # the structural mark comes from the model's module plan.
        self._use_native_delta = use_native_delta and (
            paired_expert or not module.state.get("is_routed_expert", False)
        )
        if self._use_native_delta:
            self.native_inps = module.state.pop(NATIVE_INPUTS_STATE_KEY)
        else:
            module.state.pop(NATIVE_INPUTS_STATE_KEY, None)
            self.native_inps = []

    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor],
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ):
        if row_weights is not None:
            raise ValueError("MoEQuant AGQ cannot be combined with GPTAQ.")
        with self.lock:
            self.fwd_counter += 1
            self.process_batch(inp, batch_index=batch_index)

    def process_batch(
        self, inp: torch.Tensor, batch_index: Optional[int] = None, *,
        residual_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[int, Optional[torch.Tensor], torch.device]:
        """Accumulate one batch; ``batch_index`` pairs it with its native input."""
        inp = inp.to(dtype=torch.float32)
        native_inp = None
        if self._use_native_delta:
            native_inp = self._take_native_input(batch_index).to(
                device=inp.device, dtype=torch.float32
            )
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
            if self._use_native_delta:
                native_inp = native_inp.unsqueeze(0)

        batch_request_count = inp.shape[0]

        if isinstance(self.module, (nn.Linear, Conv1D)):
            if len(inp.shape) > 2:
                inp = inp.reshape((-1, inp.shape[-1]))
                if self._use_native_delta:
                    native_inp = native_inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
            if self._use_native_delta:
                native_inp = native_inp.t()

        if isinstance(self.module, (nn.Conv1d, nn.Conv2d)):
            # Share GPTQ's grouped im2col geometry: it applies the layer's own
            # padding mode and folds groups the same way for every solver
            # (#3917, #5646, #5763).
            inp = conv_patch_matrix(self.module, inp, columns_first=True)
            if self._use_native_delta:
                native_inp = conv_patch_matrix(
                    self.module, native_inp, columns_first=True
                )

        token_count = inp.shape[1]
        if token_count == 0:
            return 0, None, inp.device

        self._accumulate_device_batch(inp, native_inp, batch_request_count, residual_delta)
        self._gptaq_batch_request_count += batch_request_count
        self.nsamples += token_count
        # The Hessian partial is accumulated per device above, so no per-batch
        # ``xtx`` is handed back to the caller.
        return token_count, None, inp.device

    def _accumulate_device_batch(
        self,
        inp: torch.Tensor,
        native_inp: Optional[torch.Tensor],
        batch_request_count: int,
        residual_delta: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate one batch into its own device's Hessian/dXXT partial."""

        device = inp.device
        use_native = self._use_native_delta

        # ``process_batch`` hands over ``[features, tokens]``; pad the feature
        # axis so the outer product matches the expanded TP Hessian (#5823).
        inp = self.pad_tp_features(inp)
        if use_native:
            native_inp = self.pad_tp_features(native_inp)

        if self._gptaq_active_device is not None and device != self._gptaq_active_device:
            # A second device appeared: demote the live single-device buffers
            # into the partial map and continue accumulating per device.
            self._gptaq_device_hessian[self._gptaq_active_device] = self.H
            if use_native:
                self._gptaq_device_dxxT[self._gptaq_active_device] = self.dXXT
            self._gptaq_device_counts[self._gptaq_active_device] = self._gptaq_active_count
            self._gptaq_active_device = None
            self._gptaq_active_count = 0
            self.H = None
            self.dXXT = None

        if self._gptaq_active_device is None and not self._gptaq_device_hessian:
            # First batch: keep the historical single-device live buffers so
            # direct callers can inspect ``task.H``/``task.dXXT``.
            self._gptaq_active_device = device
            self._gptaq_active_count = 0
            self.H = torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=device
            )
            if use_native:
                self.dXXT = torch.zeros_like(self.H)

        if self._gptaq_active_device is not None:
            hessian = self.H
            dxxT = self.dXXT
            device_count = self._gptaq_active_count
        else:
            hessian = self._gptaq_device_hessian.get(device)
            if hessian is None:
                hessian = torch.zeros(
                    (self.columns, self.columns), dtype=torch.float32, device=device
                )
            dxxT = self._gptaq_device_dxxT.get(device) if use_native else None
            if use_native and dxxT is None:
                dxxT = torch.zeros_like(hessian)
            device_count = self._gptaq_device_counts.get(device, 0)

        if device_count:
            ratio = device_count / (device_count + batch_request_count)
            hessian.mul_(ratio)
            if use_native:
                dxxT.mul_(ratio)

        # ``inp`` is [columns, tokens], so the sink-row cap must reduce over the
        # column axis and scale each token. Plain GPTQ applies the same cap to
        # its [tokens, columns] batch in ``compute_hessian_xtx``; without this
        # the correction path ignored ``HessianConfig.sink_row_cap_median_multiple``
        # (#5769). The native delta uses the same factors so ``dXXT`` stays the
        # cross product of the capped rows.
        cap_scale = self.resolve_sink_row_cap_scale(inp, None, feature_dim=0)
        if cap_scale is not None:
            cap_scale = cap_scale.unsqueeze(0)
            inp = inp * cap_scale
            if use_native:
                native_inp = native_inp * cap_scale

        if residual_delta is not None:
            if cap_scale is not None:
                residual_delta = residual_delta * cap_scale.T
            self._accumulate_residual(inp, residual_delta)

        device_count += batch_request_count
        scale = math.sqrt(2 / device_count)
        accumulate_native_hessian_products(hessian, dxxT, inp, native_inp, scale)

        if self._gptaq_active_device is not None:
            self._gptaq_active_count = device_count
        else:
            self._gptaq_device_hessian[device] = hessian
            if use_native:
                self._gptaq_device_dxxT[device] = dxxT
            self._gptaq_device_counts[device] = device_count

    def _finalize_gptaq_hessian(self, target_device: Optional[torch.device] = None) -> None:
        """Reduce per-device Hessian/dXXT partials in device order."""

        if not self._gptaq_device_hessian:
            return

        ordered_devices = _ordered_partial_devices(self._gptaq_device_hessian)
        if target_device is None:
            target_device = getattr(self.module, "target_device", None)
        if target_device is None:
            target_device = ordered_devices[0]
        target_device = torch.device(target_device)

        total = sum(self._gptaq_device_counts.values())
        if total <= 0:
            return

        hessian = torch.zeros(
            (self.columns, self.columns), dtype=torch.float32, device=target_device
        )
        dxxT = torch.zeros_like(hessian) if self._use_native_delta else None
        for device in ordered_devices:
            weight = self._gptaq_device_counts[device] / total
            hessian.add_(
                safe_move_to(
                    self._gptaq_device_hessian[device],
                    target_device,
                    dtype=torch.float32,
                ),
                alpha=weight,
            )
            if dxxT is not None:
                dxxT.add_(
                    safe_move_to(
                        self._gptaq_device_dxxT[device],
                        target_device,
                        dtype=torch.float32,
                    ),
                    alpha=weight,
                )

        self.H = hessian
        self.dXXT = dxxT
        self._gptaq_device_hessian.clear()
        self._gptaq_device_dxxT.clear()
        self._gptaq_device_counts.clear()

    def _align_gptaq_hessian_device(self) -> None:
        """Keep ``dXXT`` on the same device as ``H`` before quantization.

        ``_finalize_gptaq_hessian`` returns early when every batch came from
        one device. A caller that rehomed only ``H`` (issue #4312) then leaves
        ``dXXT`` behind, and ``_neutralize_dead_columns`` mixes devices.
        """

        if self.H is None or self.dXXT is None:
            return
        if self.dXXT.device != self.H.device:
            self.dXXT = safe_move_to(self.dXXT, self.H.device, dtype=torch.float32)

    def adopt_hessian_from(self, leader: "NativeHessianGPTQ") -> None:
        """Copy a sibling leader's ``H`` and ``dXXT`` instead of recomputing both.

        ``GPTAQ.add_batch`` depends only on the module input and the paired
        native input; both are bitwise identical for the members of one
        explicit ``:in=<tag>`` group (``NativeProcessor`` shares the sibling
        native entry storage).  The per-device partials are reduced on the
        leader first, so the follower holds exactly one private ``H`` and one
        private ``dXXT`` — the same two matrices it would have accumulated.
        """

        if leader is self:
            return
        if type(leader) is not type(self):
            raise TypeError(
                f"GPTAQ: cannot share Hessian with `{type(leader).__name__}` task `{leader.name}`."
            )
        if leader.columns != self.columns:
            raise ValueError(
                f"GPTAQ: cannot share Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )
        if leader._use_native_delta != self._use_native_delta:
            raise ValueError(
                f"GPTAQ: cannot share Hessian from `{leader.name}` (native delta="
                f"{leader._use_native_delta}) with `{self.name}` (native delta="
                f"{self._use_native_delta})."
            )

        leader._finalize_gptaq_hessian()
        with leader.lock:
            hessian = leader.H
            dxxT = leader.dXXT
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            batch_request_count = leader._gptaq_batch_request_count
            if hessian is None:
                target_device = torch.device(getattr(self, "dev", "cpu"))
                hessian_copy = torch.zeros(
                    (self.columns, self.columns),
                    dtype=torch.float32,
                    device=target_device,
                )
                dxxT_copy = None
            else:
                target_device = hessian.device
                hessian_copy = safe_move_to(
                    hessian.detach(), target_device, dtype=torch.float32, copy=True
                )
                dxxT_copy = (
                    None
                    if dxxT is None
                    else safe_move_to(
                        dxxT.detach(), target_device, dtype=torch.float32, copy=True
                    )
                )

        with self.lock:
            self.H = hessian_copy
            self.dXXT = dxxT_copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._gptaq_batch_request_count = batch_request_count
            self._gptaq_device_hessian.clear()
            self._gptaq_device_dxxT.clear()
            self._gptaq_device_counts.clear()
            self._gptaq_active_device = None
            self._gptaq_active_count = 0
            # The follower no longer replays batches, so its native inputs are
            # dead references to the shared sibling storage.
            self.native_inps = []

    def free(self):
        super().free()

        self.native_inps = []
        self._gptaq_device_hessian.clear()
        self._gptaq_device_dxxT.clear()
        self._gptaq_device_counts.clear()
        if hasattr(self, 'dXXT'):
            del self.dXXT


class GPTAQ(NativeHessianGPTQ):
    """GPTAQ quantizer with GPTQ-compatible public sample and loss reporting.

    GPTAQ's upstream Hessian recurrence is normalized by calibration requests.
    Keep that internal normalization intact while exposing token counts and a
    token-normalized average loss so logs remain comparable with GPTQ.
    """

    def _native_delta_requested(self, qcfg: Optional[QuantizeConfig]) -> bool:
        """Whether the configured correction needs paired native inputs."""

        gptaq_config = getattr(qcfg, "gptaq", None)
        # A config without a ``gptaq`` section keeps the historical behaviour
        # for direct callers.
        return gptaq_config is None or float(gptaq_config.alpha) > 0.0

    def _correction_coefficients(self) -> Tuple[float, float]:
        """Return the P1 and P2 residual coefficients for the solver."""

        gptaq_config = getattr(self.qcfg, "gptaq", None)
        if gptaq_config is None:
            raise ValueError("GPTAQ requires `gptaq` configuration.")
        return float(gptaq_config.alpha), 0.0

    def _capture_original_weight(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        """Snapshot the pre-quantization weight for a second correction term."""

        return None

    def __init__(self, module: NamedModule, qcfg: Optional[QuantizeConfig] = None, region_timer=None):
        super().__init__(
            module,
            qcfg,
            region_timer,
            use_native_delta=self._native_delta_requested(qcfg),
        )

    @staticmethod
    def _token_normalized_avg_loss(loss_sum: float, batch_request_count: int, token_count: int) -> float:
        """Convert GPTAQ's batch-normalized loss sum to GPTQ's token-normalized mean.

        GPTAQ scales its Hessian by ``2 / batch_request_count`` while GPTQ uses
        ``2 / token_count``. ``hessian_inverse`` returns the upper Cholesky
        factor of the inverse Hessian, so that scale changes the stored
        inverse-factor diagonal by its square root and the squared loss terms
        by its inverse. Convert that one linear factor before the final token
        average.
        """

        if token_count <= 0:
            raise ValueError("GPTAQ loss normalization requires at least one calibration token.")

        effective_batch_count = batch_request_count if batch_request_count > 0 else token_count
        batch_to_token = effective_batch_count / token_count
        return loss_sum * batch_to_token / token_count

    def _mlx_gptaq_block_supported(self, W, Hinv, blocksize) -> bool:
        """Whether the row-parallel Metal pass reproduces the eager GPTAQ loop.

        The kernel takes the same ``delta * Hinv - value * correction`` step as
        the eager loop, and the shared tail applies the same ``desc_act`` /
        ``act_group_aware`` permutation restore, so only the pieces the kernel
        does not model are excluded: static groups, the MSE shrink grid, tensor
        parallelism padding, and a block size that differs from the group.
        """

        if self.qcfg.static_groups or self._tp_pad_cols:
            return False
        if mse_search_exponent(self.qcfg, mse_uses_input_energy(self.qcfg)) > 0.0:
            return False
        group_size = self.qcfg.group_size
        if group_size not in (16, 32, 64, 128) or self.columns % group_size:
            return False
        if blocksize != group_size:
            return False
        return self._mlx_block_update_supported(W, Hinv, blocksize)

    @torch.inference_mode()
    def quantize(
            self,
            blocksize=128,
    ):
        self._finalize_gptaq_hessian()
        # Mirror GPTQ's shared low-sample decision: an unrouted expert can see a
        # few calibration rows, which is still not enough to trust its Hessian
        # (#5377).
        below_threshold = should_use_fallback(
            self.fallback,
            float(self.nsamples),
            self.expected_nsamples,
        )
        if self.nsamples == 0 or self.H is None or below_threshold:
            strategy = resolve_fallback_strategy(self.fallback)
            if self.nsamples == 0 or self.H is None:
                log.warn(
                    "Quantization: Module `%s` -> GPTAQ received no calibration "
                    "samples; using `%s` fallback quantization.",
                    self.name,
                    strategy.value,
                )
            else:
                log.warn(
                    "Quantization: Module `%s` -> GPTAQ observed %s samples, "
                    "below the fallback threshold; using `%s` fallback quantization.",
                    self.name,
                    self.nsamples,
                    strategy.value,
                )
            self.native_inps = []
            self.dXXT = None
            return self._fallback_quantize(strategy, blocksize)

        with native_correction_precision(
            self.H.device, None if self.dXXT is None else self.dXXT.device
        ):
            return self._quantize_calibrated(blocksize)

    def _quantize_calibrated(self, blocksize: int):
        # self.H = self.H.to(device=CUDA_0)
        # log.info(f"Quantization `{self.name}` using samples: `{self.nsamples}`")
        start = time.time()

        # Keep `hessian_inverse` eager: torch.compile on this path can deadlock/hang
        # when a RuntimeError is raised inside the damp-recovery loop and the graph
        # is re-entered.

        # Mirror GPTQ: the Hessian's device is the canonical quantization
        # device. Move a pre-cloned weight and the auxiliary `dXXT` there so
        # `_neutralize_dead_columns` never mixes devices (issue #4312).
        if self.module_copy is None:
            # log.info("copy W to cuda_1")
            W = self.clone_module(device=self.H.device)
        else:
            W = safe_move_to(self.module_copy, self.H.device)
            self.module_copy = None
        self._align_gptaq_hessian_device()

        H = self.H
        del self.H
        # One owner neutralizes the weight, the Hessian and GPTAQ's native
        # correction matrix before any grid is fitted (#5766, #5960). A grouped
        # pass fits each group it reads in the block loop below.
        # As in GPTQ: ``energy`` is in natural column order, ``ordered_energy`` in
        # the order the block pass sees.
        energy = self._search_energy(H)
        ordered_energy = energy
        self.prepare_block_grid(
            W,
            hessian=H,
            correction=self.dXXT if self._use_native_delta else None,
            fit_whole_row=self.qcfg.group_size == -1,
            energy=energy,
        )
        # ResComp keeps the pre-quantization working weight for its
        # compensation-aware residual.  The snapshot is taken after dead
        # columns are neutralized and before any permutation.
        W0 = self._capture_original_weight(W)

        # g_idx = []
        scale = []
        zero = []
        now_idx = 1

        if self.qcfg.static_groups:
            import copy

            groups = []
            for i in range(0, self.columns, self.qcfg.group_size):
                quantizer = copy.deepcopy(self.quantizer)
                self._fit_weight_params(
                    W[:, i: (i + self.qcfg.group_size)],
                    quantizer,
                    energy=_column_span(energy, i, i + self.qcfg.group_size),
                )

                scale.append(quantizer.scale)
                zero.append(quantizer.zero)
                groups.append(quantizer)

        if self.qcfg.desc_act:
            perm = torch.argsort(torch.diag(H), descending=True, stable=True)
            ordered_energy = _gather_columns(energy, perm)
            _permute_columns_in_place(W, perm)
            if W0 is not None:
                _permute_columns_in_place(W0, perm)
            H = gather_symmetric_permutation(H, perm)
            if self._use_native_delta:
                self.dXXT = gather_symmetric_permutation(self.dXXT, perm)
            invperm = torch.argsort(perm, stable=True)
        elif self.qcfg.act_group_aware:
            diag_h = torch.diag(H)
            local_perms, local_values = compute_local_perms(
                diag_h, self.qcfg.group_size, return_values=True
            )
            global_perm = compute_global_perm(
                diag_h,
                self.qcfg.group_size,
                precomputed_values=local_values,
            )
            del local_values
            final_perm = compose_final_perm(local_perms, global_perm, self.qcfg.group_size)
            final_perm = extend_perm_with_tail(final_perm, self.columns)
            ordered_energy = _gather_columns(energy, final_perm)
            _permute_columns_in_place(W, final_perm)
            if W0 is not None:
                _permute_columns_in_place(W0, final_perm)
            H = gather_symmetric_permutation(H, final_perm)
            if self._use_native_delta:
                self.dXXT = gather_symmetric_permutation(self.dXXT, final_perm)

        static_group_perm = None
        if self.qcfg.static_groups:
            if self.qcfg.desc_act:
                static_group_perm = perm
            elif self.qcfg.act_group_aware:
                static_group_perm = final_perm
        # One host read for the module instead of one per column (#5720).
        static_group_of_column = _static_group_of_column(static_group_perm, self.qcfg.group_size)

        alpha, beta = self._correction_coefficients()
        result_device = torch.device(self.module.weight.data.device)

        def _inverse_and_delta():
            # ResComp's P2 uses F X^T = H + D before damping mutates H.
            correction_total = (
                H + self.dXXT
                if self._use_native_delta and beta > 0.0
                else None
            )
            inverse, used_damp = self.hessian_inverse(H)
            if inverse is None or not self._use_native_delta:
                return inverse, used_damp, None, None
            # The native-delta product is another ``columns ** 2`` allocation,
            # so a solver workspace failure can surface here as well.
            p1 = (
                alpha * ((self.dXXT @ inverse.T).triu(diagonal=1)) @ inverse
                if alpha > 0.0
                else None
            )
            p2 = (
                beta * ((correction_total @ inverse.T).triu(diagonal=1)) @ inverse
                if correction_total is not None
                else None
            )
            return inverse, used_damp, p1, p2

        def _prepare_cpu(cdu_device):
            nonlocal H, W, W0, perm, invperm, final_perm, global_perm
            nonlocal static_group_perm, static_group_of_column, scale, zero
            H = H.to(device=cdu_device)
            W = W.to(device=cdu_device)
            if W0 is not None:
                W0 = W0.to(device=cdu_device)
            if self._use_native_delta:
                self.dXXT = self.dXXT.to(device=cdu_device)
            if self.qcfg.desc_act:
                # ``perm``/``invperm`` were built from the accelerator Hessian;
                # the epilogue indexes the host ``Q`` with them (issue #4538).
                perm = perm.to(device=cdu_device)
                invperm = invperm.to(device=cdu_device)
            elif self.qcfg.act_group_aware and not self.qcfg.static_groups:
                # The epilogue inverts ``global_perm`` on ``Q.device``.
                global_perm = global_perm.to(device=cdu_device)
            if self.qcfg.act_group_aware:
                final_perm = final_perm.to(device=cdu_device)
            if self.qcfg.static_groups:
                if self.qcfg.desc_act:
                    static_group_perm = perm
                elif self.qcfg.act_group_aware:
                    static_group_perm = final_perm
                # Only the device changed; rebuild so the map matches it.
                static_group_of_column = _static_group_of_column(
                    static_group_perm, self.qcfg.group_size)
            if self.qcfg.group_size == -1 and self.qcfg.desc_act:
                # An ungrouped ``desc_act`` module never refits the quantizer in
                # the block loop, so rebuild the pre-reorder measurement from
                # the natural column order to match a run that never left the
                # host.
                self._fit_weight_params(W[:, invperm], energy=energy)
            else:
                self._fit_weight_params(W, energy=ordered_energy)
            if self.qcfg.static_groups:
                scale, zero = _move_static_groups(groups, cdu_device)

        (Hinv, damp, P1_full, P2_full), cpu_fallback_used = self._run_with_accelerator_oom_cpu_fallback(
            _inverse_and_delta,
            source_device=H.device,
            stage="Hessian inverse",
            prepare_cpu=_prepare_cpu,
        )
        if Hinv is None:
            # Share GPTQ's data-independent RTN fallback instead of
            # dereferencing the missing inverse.
            self.H = None
            self.dXXT = None
            return self._rtn_fallback_after_hessian_failure(blocksize)
        # The block pass reads only Hinv/P1/P2. Rebinding the cell releases the
        # full fp32 Hessian captured by the inverse closures (#5717).
        H = None
        if self._use_native_delta:
            del self.dXXT

        # Apple silicon has no fused column kernel, and the eager loop is
        # dispatch-bound there. The row-parallel Metal pass takes the same
        # correction term, so GPTAQ gets the same speedup as plain GPTQ while
        # the trailing propagation stays in torch. The tail below is shared, so
        # the permutation restore and packing stay identical.
        if P2_full is None and self._mlx_gptaq_block_supported(W, Hinv, blocksize):
            scale, zero, loss_total = self._quantize_blocks_mlx(
                W, W, Hinv, blocksize, correction=P1_full
            )
        else:
            # The block loss is only consumed as one scalar, so keep a
            # block-sized fp32 scratch plus a device scalar instead of a full
            # rows x columns buffer (issue #5734). Every scratch column is
            # written before it is read. Allocating it after the inverse keeps
            # it out of the Hessian workspace peak.
            loss_scratch = torch.empty(
                (W.shape[0], min(blocksize, self.columns)),
                dtype=torch.float32,
                device=W.device,
            )
            loss_total = self._loss_accumulator(W.device)
            work_scratch = torch.empty_like(loss_scratch)
            quant_scratch = torch.empty_like(loss_scratch)
            errors_scratch = torch.empty_like(loss_scratch)
            pre_scratch = (
                torch.empty_like(errors_scratch)
                if P1_full is not None or P2_full is not None
                else None
            )

            group_size = -1 if self.qcfg.static_groups else self.qcfg.group_size
            for i1, i2 in _dynamic_group_processing_blocks(
                self.columns, blocksize, group_size
            ):
                count = i2 - i1

                # Keep one reused contiguous block for the working values and
                # one for the quantized result. The quantized columns overwrite
                # ``W`` once the block finishes, so no full rows x columns
                # output copy is needed.
                W1 = work_scratch[:, :count]
                W1.copy_(W[:, i1:i2])
                Q1 = quant_scratch[:, :count]
                Err1 = errors_scratch[:, :count]
                Losses1 = loss_scratch[:, :count]
                Hinv1 = Hinv[i1:i2, i1:i2]
                P1 = P1_full[i1:i2, i1:i2] if P1_full is not None else None
                P2 = P2_full[i1:i2, i1:i2] if P2_full is not None else None
                # The in-block updates below mutate ``W1``. The deferred native
                # delta product must see each column's pre-update working value,
                # exactly like the in-block ``P1``/``P2`` terms do; reading
                # ``W1`` after the loop would apply the correction to the
                # post-update weight (#5647).
                W1_pre = (
                    pre_scratch[:, :count]
                    if (P1 is not None or P2 is not None)
                    else None
                )
                W0_1 = W0[:, i1:i2] if P2 is not None else None

                for i in range(count):
                    w = W1[:, i]
                    if W1_pre is not None:
                        W1_pre[:, i] = w
                    d = Hinv1[i, i]

                    if self.qcfg.group_size != -1:
                        if not self.qcfg.static_groups:
                            if (i1 + i) % self.qcfg.group_size == 0:
                                self._fit_weight_params(
                                    W[:, (i1 + i): (i1 + i + self.qcfg.group_size)],
                                    energy=_column_span(ordered_energy, i1 + i, i1 + i + self.qcfg.group_size),
                                )

                            if ((i1 + i) // self.qcfg.group_size) - now_idx == -1:
                                scale.append(self.quantizer.scale)
                                zero.append(self.quantizer.zero)
                                now_idx += 1
                        else:
                            idx = i1 + i
                            if static_group_of_column is not None:
                                self.quantizer = groups[static_group_of_column[idx]]
                            else:
                                self.quantizer = groups[idx // self.qcfg.group_size]

                    q = self.quantizer.quantize(w.unsqueeze(1)).flatten()
                    Losses1[:, i] = (w - q) ** 2 / d ** 2

                    err1 = (w - q) / d
                    if P1 is None and P2 is None:
                        W1[:, i:] -= _rank_one_outer(err1, Hinv1[i, i:])
                    elif P2 is None:
                        W1[:, i:] -= _rank_one_outer(err1, Hinv1[i, i:]) - _rank_one_outer(w, P1[i, i:])
                    elif P1 is None:
                        W1[:, i:] -= _rank_one_outer(err1, Hinv1[i, i:]) - _rank_one_outer(W0_1[:, i] - w, P2[i, i:])
                    else:
                        W1[:, i:] -= (
                            _rank_one_outer(err1, Hinv1[i, i:])
                            - _rank_one_outer(w, P1[i, i:])
                            - _rank_one_outer(W0_1[:, i] - w, P2[i, i:])
                        )
                    Err1[:, i] = err1
                    Q1[:, i].copy_(q)

                self._accumulate_block_loss(loss_total, Losses1)
                W[:, i1:i2].copy_(Q1)

                if i2 < self.columns:
                    corrections = []
                    if P1 is not None:
                        corrections.append(
                            (W1_pre, P1_full[i1:i2, i2:self.columns])
                        )
                    if P2 is not None:
                        corrections.append(
                            (
                                W0[:, i1:i2] - W1_pre,
                                P2_full[i1:i2, i2:self.columns],
                            )
                        )
                    _propagate_corrected_error(
                        W[:, i2:],
                        Err1,
                        Hinv[i1:i2, i2:self.columns],
                        tuple(corrections),
                    )

            del work_scratch
            del quant_scratch
            del errors_scratch
            if pre_scratch is not None:
                del pre_scratch
            del loss_scratch

        Q = W
        del Hinv
        del P1_full
        del P2_full

        torch_sync()

        avg_loss = self._token_normalized_avg_loss(
            loss_total.item(),
            self._gptaq_batch_request_count,
            self.nsamples,
        )

        if not math.isfinite(avg_loss):
            print("Losses sum item:", loss_total.item())
            raise ValueError(f"Quantization: Failed due to non-finite loss for `{self.name}`")

        group_size = self.qcfg.group_size if self.qcfg.group_size != -1 else self.columns

        if self.qcfg.static_groups and self.qcfg.desc_act:
            g_idx = (perm // group_size).to(dtype=torch.int32, device=Q.device)
        else:
            g_idx = torch.arange(self.columns, dtype=torch.int32, device=Q.device) // group_size

        if self.qcfg.desc_act:
            invperm = invperm.to(device=Q.device)
            _permute_columns_in_place(Q, invperm)
            g_idx = g_idx[invperm]
        elif self.qcfg.act_group_aware:
            inv_final = invert_perm(final_perm).to(device=Q.device)
            _permute_columns_in_place(Q, inv_final)
            if not self.qcfg.static_groups:
                # Dynamic parameters were measured in reordered group order;
                # restore them to the natural group order the packer expects.
                inv_global_perm = invert_perm(global_perm)
                inv_global_perm_list = inv_global_perm.tolist()
                reordered_group_count = len(inv_global_perm_list)
                temp_scale = [scale[i] for i in inv_global_perm_list]
                temp_scale.extend(scale[reordered_group_count:])
                scale = temp_scale
                temp_zero = [zero[i] for i in inv_global_perm_list]
                temp_zero.extend(zero[reordered_group_count:])
                zero = temp_zero

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            Q = Q[:, :valid_cols]
            g_idx = g_idx[:valid_cols]

        Q = self._narrow_reconstruction(Q)

        # Q = Q.to(device=DEVICE_1)

        if scale == []:
            scale.append(self.quantizer.scale)
            zero.append(self.quantizer.zero)

        scale = torch.cat(scale, dim=1)
        zero = torch.cat(zero, dim=1)

        if self._tp_pad_cols:
            valid_cols = self._original_columns
            scale = self.truncate_last_dim(scale, valid_cols)
            zero = self.truncate_last_dim(zero, valid_cols)

        scale, zero = self._sanitize_scale_and_log(scale, zero)

        if cpu_fallback_used:
            log.info(
                "Quantization: Module `%s` -> CPU fallback complete; moving final quantized weights back to %s.",
                self.name,
                result_device,
            )
        Q = safe_move_to(Q, result_device)

        duration = time.time() - start

        return Q, scale, zero, g_idx, duration, avg_loss, damp, self.nsamples


__all__ = ["GPTAQ"]
