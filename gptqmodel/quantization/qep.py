# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QEP and one-step residual LPCD from arXiv:2504.09629 and 2512.01546."""

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..models.moe_lifecycle import is_all_token_expert_replay
from ..utils.fallback import should_use_fallback
from ..utils.p2p import safe_move_to
from .device_order import ordered_partial_devices
from .gptaq import NativeHessianGPTQ
from .gptq import _NativeInputQueue, native_correction_precision
from .jointq import JointQ


def corrected_weight(weight, gram, input_delta, residual_delta, *, alpha, beta, damp):
    """Solve (H + λI) ΔWᵀ = α Cᵀ Wᵀ + β Γ for [out, in] weights.

    H = Xqᵀ Xq, C = (X - Xq)ᵀ Xq, Γ = Xqᵀ (R - Rq).
    Any common normalization of H, C and Γ cancels from the solve.
    """
    with native_correction_precision(weight.device):
        energy = gram.diagonal().mean()
        if bool(energy == 0):
            return weight
        if not bool(torch.isfinite(energy) & (energy > 0)):
            raise ValueError("QEP/LPCD requires a finite calibration Gram matrix.")
        damped = gram.clone()
        damped.diagonal().add_(energy * damp)
        # Factor before allocating the projection-sized RHS. The undamped Gram
        # is reused by GPTQ, but its private damped copy is dead after Cholesky.
        factor = linalg_dispatch("cholesky", damped)
        del damped
        rhs = (input_delta.T @ weight.T).mul_(alpha)
        if residual_delta is not None:
            rhs.add_(residual_delta, alpha=beta)
        correction = torch.cholesky_solve(rhs, factor).T
        del rhs, factor
        result = weight + correction
        del correction
        if not bool(torch.isfinite(result).all()):
            raise ValueError("QEP/LPCD produced non-finite corrected weights.")
        return result


class QEP(NativeHessianGPTQ):
    """Correct the layer target, then delegate projection and packing to GPTQ."""

    def __init__(self, module, qcfg, region_timer=None, *, qep, lpcd, residual_path=None, paired_expert=False):
        from ..looper.residual_capture import NATIVE_RESIDUAL_STATE_KEY

        super().__init__(module, qcfg, region_timer, use_native_delta=True, paired_expert=paired_expert)
        self._paired_expert = paired_expert
        self.qep = qep
        self.lpcd = lpcd
        self.residual_path = residual_path
        self._residual_products = {}
        self.native_residual = (
            _NativeInputQueue(module.state.pop(NATIVE_RESIDUAL_STATE_KEY)) if lpcd is not None else None
        )

    def add_batch(self, inp, out, batch_index=None, row_weights=None):
        if self._paired_expert and not is_all_token_expert_replay():
            raise RuntimeError(f"QEP expert {self.name!r} requires matched all-token replay.")
        if self.native_residual is None:
            with native_correction_precision(inp.device):
                return super().add_batch(inp, out, batch_index=batch_index, row_weights=row_weights)
        if row_weights is not None:
            raise ValueError("LPCD does not support weighted calibration rows.")
        with self.lock, native_correction_precision(inp.device):
            self.fwd_counter += 1
            native = self.native_residual.take(batch_index, self.name)
            replay = out.reshape(-1, out.shape[-1]).float()
            native = safe_move_to(native, replay.device, dtype=torch.float32).reshape_as(replay)
            self.process_batch(
                inp, batch_index=batch_index,
                residual_delta=(native - replay) / self.residual_path.multiplier,
            )

    def _accumulate_residual(self, inp, residual_delta):
        # Normalized alongside H and C after the last replay batch.
        product = self._residual_products.get(inp.device)
        if product is None:
            product = inp.new_zeros((inp.shape[0], residual_delta.shape[-1]))
            self._residual_products[inp.device] = product
        product.addmm_(inp, residual_delta)

    @torch.inference_mode()
    def quantize(self, blocksize=128):
        try:
            self._finalize_gptaq_hessian()
            if self.nsamples > 0 and not should_use_fallback(
                self.fallback, float(self.nsamples), self.expected_nsamples
            ):
                self._prepare_target()
            return super().quantize(blocksize=blocksize)
        finally:
            self.native_inps = []
            self.native_residual = None
            self.dXXT = None
            self.module_copy = None
            self._residual_products.clear()

    def _prepare_target(self):
        self._align_gptaq_hessian_device()
        hessian = self.H
        # Some accelerators lack the full set of Cholesky operations in Torch.
        solve_device = hessian.device if hessian.device.type in ("cpu", "cuda") else torch.device("cpu")
        weight = self.clone_module(device=solve_device)
        residual = None
        if self.lpcd is not None:
            residual = weight.new_zeros((weight.shape[1], weight.shape[0]))
            for device in ordered_partial_devices(self._residual_products):
                residual.add_(
                    safe_move_to(self._residual_products[device], solve_device),
                    alpha=2.0 / self._gptaq_batch_request_count,
                )
        self._residual_products.clear()
        self.module_copy = corrected_weight(
            weight, safe_move_to(hessian, solve_device), safe_move_to(self.dXXT, solve_device), residual,
            alpha=(self.qep or self.lpcd).perccorr,
            beta=self.lpcd.perccorr if self.lpcd is not None else 0.0,
            damp=(self.lpcd or self.qep).percdamp,
        )
        # The shared capture uses GPTAQ's 2/requests convention. The projectors
        # and their diagnostics use GPTQ's 2/tokens convention.
        self.H.mul_(self._gptaq_batch_request_count / self.nsamples)
        self.dXXT = None

    def free(self):
        self.native_residual = None
        self._residual_products.clear()
        super().free()


class QEPJointQ(QEP, JointQ):
    """Apply the same correction before JointQ's warm start and refinement."""
