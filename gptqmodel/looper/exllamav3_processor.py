# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import copy
import math
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch.nn import Module
from torch.nn.modules.conv import _ConvNd

from gptqmodel.quantization.config import OffloadConfig
from gptqmodel_torch.conv1d import Conv1D

from ..exllamav3.modules.quant.exl3_lib.quantize import (
    EXL3_HESSIAN_NUMERICAL_CONTRACT,
    EXL3_HESSIAN_SYMMETRY_CONTRACT,
    clear_tile_workspace,
    quantize_exl3,
    reconstruct_exl3_tensors,
    validate_exl3_quantization_geometry,
)
from ..exllamav3.trellis import EXL3_CODEBOOK_MARKERS, validate_trellis_k
from ..looper.loop_processor import (
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    active_padding_mask,
)
from ..looper.named_module import NamedModule
from ..looper.shared_input import SharedInputCaptureProcessor
from ..models import BaseQModel
from ..models.writer import (
    PROCESS_USED_MEMORY,
    QUANT_LOG_LOSS_KIND,
)
from ..nn_modules.exllamav3 import ExllamaV3Linear
from ..quantization import QuantizeConfig
from ..quantization.config import (
    FORMAT,
    METHOD,
    CalibrationConfig,
    EXL3Config,
    FallbackStrategy,
    GPTQConfig,
)
from ..quantization.exl3_solver import (
    BestOf,
    GoldenSectionScaleSolverConfig,
    LDLQSolverConfig,
    choose_exl3_solver,
    normalize_exl3_scale_solver,
    normalize_exl3_solver,
)
from ..quantization.gptq import GPTQ
from ..utils.device import get_device
from ..utils.exl3_capture_batch_spool import (
    EXL3CaptureBatchSpool,
)
from ..utils.exl3_capture_frontier import (
    EXL3CaptureDescriptor,
    EXL3CaptureFrontierStore,
    EXL3CaptureRecord,
)
from ..utils.exl3_diagnostics import (
    EXL3_HESSIAN_CAPTURE_CONTRACT,
    exl3_quantization_failure_message,
    validate_exl3_hessian_metrics,
)
from ..utils.exl3_projection_checkpoint import (
    EXL3ProjectionCheckpointStore,
    build_projection_request,
    canonical_json_bytes,
    checkpoint_root_from_provenance,
    sha256_bytes,
)
from ..utils.exl3_router_candidates import (
    ROUTE_EVIDENCE_SCHEMA,
    ROUTE_EVIDENCE_SCHEMA_VERSION,
    ROUTER_CANDIDATE_CAPTURE_PAYLOAD_CONTRACT,
    ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA,
    ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA_VERSION,
    ZERO_ROUTE_RECOVERY_MODE_IDENTITY,
    ZERO_ROUTE_RECOVERY_MODE_MIXED,
    ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR,
    ZERO_ROUTE_RECOVERY_SCHEMA,
    ZERO_ROUTE_RECOVERY_SCHEMA_VERSION,
    has_learned_router_recovery,
    learned_router_ranked_choices,
    route_evidence_required,
    routed_expert_identity,
    validate_route_evidence,
    validate_zero_route_recovery,
    validate_zero_route_recovery_authorization,
    zero_route_recovery_enabled,
    zero_route_recovery_recipe,
)
from ..utils.exllamav3 import _resolve_linear_shape, create_exllamav3_module
from ..utils.fallback import (
    resolve_fallback_strategy,
    resolve_threshold,
    should_use_fallback,
)
from ..utils.host import to_cpu
from ..utils.kernel import get_kernel_config, resolve_kernel_config
from ..utils.logger import setup_logger
from ..utils.module_locks import parent_module_lock
from ..utils.torch import as_torch_device


log = setup_logger()


def _expand_family_owner_devices(
    devices: list[torch.device],
) -> list[torch.device]:
    """Give every index-less runtime family a concrete ordinal (#5093).

    A Hessian accumulator is shared by the data-parallel forward workers and
    keyed by device, so an index-less ``torch.device("cuda")`` cannot name an
    owner: ``Tensor.to("cuda")`` resolves to the calling worker's current
    device while the accumulator key stays ``"cuda"``, and the second worker's
    partial is then added to a tensor living on another device.

    Expanding a bare family to the visible ordinals of the active runtime makes
    ownership deterministic. ``torch.cuda.device_count`` is safe to call from
    workers (see ``pytorch_gil_0_compat.md``) and already reflects the
    process's visibility settings, so the ordinals are the ones the looper's
    device pool uses. CPU and already-indexed entries are preserved.
    """

    expanded: list[torch.device] = []
    for device in devices:
        if device.index is None and device.type == "cuda":
            count = torch.cuda.device_count()
            candidates = (
                [torch.device(device.type, index) for index in range(count)]
                if count > 0
                else [device]
            )
        else:
            candidates = [device]
        for candidate in candidates:
            if candidate not in expanded:
                expanded.append(candidate)
    return expanded


def routed_expert_owner_devices(qcfg, pool=None) -> list[torch.device]:
    """Devices a routed expert's Hessian may be owned by.

    ``DEVICE.ROCM`` has the value ``"rocm"``, which ``torch.device`` rejects, so
    every configured entry goes through ``as_torch_device`` (#4667). Dense
    modules never reach this path, which is why EXL3 worked on ROCm for them.

    ``pool`` is the looper's resolved MoE quantization pool
    (``ModuleLooper._moe_quant_devices`` after ``compute_device_filter``).
    Prefer it over re-deriving the devices from the config: the pool is
    already concrete and filtered to what this run may use. Otherwise a bare
    ``qcfg.placement.device`` family is expanded to its visible ordinals (#5093).
    """

    devices = [
        as_torch_device(device)
        for device in (getattr(qcfg, "moe_vram_strategy_devices", None) or [])
    ]
    if devices:
        return _expand_family_owner_devices(devices)
    if pool:
        return _expand_family_owner_devices(
            [torch.device(device) for device in pool]
        )
    configured = getattr(getattr(qcfg, "placement", None), "device", None)
    if configured is None:
        return []
    return _expand_family_owner_devices([as_torch_device(configured)])


_DEFERRED_RUNTIME_WEIGHT_STATE = "exl3_deferred_runtime_weight"
_DEFERRED_FINALIZE_WEIGHT_STATE = "exl3_deferred_finalize_weight"
_OUT_SCALES_TO_ARG = {
    "always": True,
    "never": False,
    "auto": None,
    None: None,
}


def build_exl3_quant_args(
    config: EXL3Config,
    *,
    bits: int | float,
    device: torch.device,
    solver: Optional[LDLQSolverConfig] = None,
) -> Dict[str, object]:
    """Build the common arguments for one resolved EXL3 projection.

    ``solver`` names the candidate to use when the config lists several.
    """
    codebook = config.codebook
    solver = config.solver if solver is None else solver
    if isinstance(solver, BestOf):
        raise ValueError(
            "EXL3: `BestOf` needs held-out calibration batches, which this solve does not "
            "capture. Set one `LDLQSolverConfig`."
        )
    search = config.scale_solver
    validate_trellis_k(
        bits,
        codebook == "mcg",
        codebook == "mul1",
        q4nx=codebook == "q4nx",
        r4nx=codebook == "r4nx",
    )
    quant_args: Dict[str, object] = {
        "K": bits,
        "devices": [device],
        "apply_out_scales": _OUT_SCALES_TO_ARG.get(config.out_scales, None),
        "sigma_reg": solver.damping,
        "seed": solver.seed,
        "scale_search": (search.low, search.high, search.tol),
    }
    if codebook in EXL3_CODEBOOK_MARKERS:
        quant_args[codebook] = True
    return quant_args


_EXL3_STARVED_MODULE_REMEDIES = (
    "provide more calibration data so the router selects the expert",
    "force the expert to be routed with `MoEConfig(routing=ExpertsRoutingOverride(...))`",
    "enable zero-route recovery",
    "configure a fallback threshold, for example "
    '`EXL3Config(fallback=Fallback(strategy=FallbackStrategy.RTN, threshold="0.5%"))`',
)


def resolve_exl3_hessian_fallback(
    capture: GPTQ,
    *,
    fallback: Any = None,
    expected_nsamples: Optional[int] = None,
) -> Optional[str]:
    """Decide whether EXL3 must quantize a module without a captured Hessian.

    Returns ``"zero_samples"`` or ``"below_threshold"`` when the module has no
    usable curvature and must take EXL3's uncalibrated ``fallback_quant`` path,
    and ``None`` when the capture is usable.

    A zero-sample capture is always quantized data-free: a zero Hessian has no
    curvature, and EXL3's uncalibrated grid is the only data-independent one,
    so it is used even when the configured threshold fallback is disabled --
    the same choice GPTQ makes in ``quantization/gptq.py``. EXL3 used to abort
    the whole run for such an expert (#4995).
    """

    nsamples = int(getattr(capture, "nsamples", 0) or 0)
    if nsamples <= 0:
        return "zero_samples"
    if should_use_fallback(fallback, float(nsamples), expected_nsamples):
        return "below_threshold"
    return None


def _release_exl3_capture_partials(capture: GPTQ) -> None:
    """Drop a starved capture's partials instead of reducing them into a zero H.

    Mirrors GPTQ's fallback path: the Hessian is not read, so the fp32 X^T X
    partials must not stay resident through the EXL3 solve.
    """

    lock = getattr(capture, "lock", None)
    if lock is not None:
        with lock:
            for attribute in (
                "_device_hessian_partials",
                "_device_hessian_partial_ready",
                "_device_sample_counts",
            ):
                mapping = getattr(capture, attribute, None)
                if mapping is not None:
                    mapping.clear()
            capture._hessian_dirty = False
    release = getattr(capture, "_release_deferred_hessian_sources", None)
    if callable(release):
        release()


def prepare_exl3_hessian(
    capture: GPTQ,
    *,
    target_device: torch.device,
    module_full_name: str,
    fallback: Any = None,
    expected_nsamples: Optional[int] = None,
) -> torch.Tensor:
    """Restore GPTQ's normalized capture to EXL3's raw X^T X contract.

    A starved module (no calibration activations, or fewer than the configured
    fallback threshold) gets a data-free identity proxy Hessian instead of
    aborting the run. The caller passes ``count=0`` to EXL3 for that module, so
    the quantizer takes its uncalibrated ``fallback_quant`` path -- the
    RTN-equivalent trellis grid (#4995). Modules with enough samples keep the
    captured Hessian, bit for bit.
    """

    fallback_reason = resolve_exl3_hessian_fallback(
        capture,
        fallback=fallback,
        expected_nsamples=expected_nsamples,
    )
    if fallback_reason is not None:
        _release_exl3_capture_partials(capture)
        columns = int(getattr(capture, "columns", 0) or 0)
        if columns <= 0:
            raise RuntimeError(
                f"EXL3 cannot build a data-free proxy Hessian for module "
                f"`{module_full_name}`: the capture reports no input width."
            )
        return torch.eye(columns, dtype=torch.float32, device=target_device)

    capture.finalize_hessian(target_device=target_device)
    # ``materialize_global_hessian`` has already reduced every per-device
    # partial into ``capture.H`` and only defers their release until the
    # consuming stream drains.  GPTQ's own ``quantize()`` releases them before
    # its memory-heavy phase; no EXL3 path did, so one fp32 C^2 partial stayed
    # live through the fp64 congruence, LDL and tile solve.  Nothing reads the
    # partials after finalization, so drain them now.
    capture._release_deferred_hessian_sources()
    hessian = capture.H
    if hessian is None:
        raise RuntimeError(
            f"EXL3 failed to capture Hessian for module `{module_full_name}`."
        )
    if capture.hessian_on_cpu_after_oom:
        # GPTQ can solve on CPU after an allocation failure. EXL3 needs its
        # Hessian on the target device, so an unavailable target raises here.
        hessian = capture.H = hessian.to(target_device)
    if capture.nsamples <= 0:
        raise RuntimeError(
            f"EXL3 captured no calibration activations for module `{module_full_name}`."
        )
    # GPTQ capture stores 2/N * X^T X. ExLlamaV3's H_data finalizer divides
    # by `count`, so restore the raw X^T X sum before handing it over.
    # Gate/up projections may share one normalized accumulator. EXL3 mutates
    # H_data while finalizing it, so each consumer gets a bounded working copy
    # while the canonical shared Hessian remains immutable on its owner GPU.
    if bool(getattr(capture, "hessian_is_shared", False)):
        hessian = hessian.detach().to(
            device=target_device,
            dtype=torch.float32,
            copy=True,
        )
    hessian.mul_(float(capture.nsamples) / 2.0)
    return hessian


def exl3_hessian_count(capture: GPTQ, fallback_reason: Optional[str]) -> int:
    """Return the sample count handed to EXL3 with a projection's Hessian.

    ``count=0`` selects EXL3's uncalibrated ``fallback_quant`` path, which is
    how a starved module gets the RTN-equivalent grid (#4995). A calibrated
    projection keeps its captured count so the quantizer divides by it.
    """

    if fallback_reason is not None:
        return 0
    return int(getattr(capture, "nsamples", 0) or 0)


def _router_recovery_candidates(
    router: Module,
    logits: torch.Tensor,
    indices: torch.Tensor,
    *,
    candidate_rank_min: int,
    candidate_rank_max: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return adjacent learned-router candidates, or none for hash routing."""

    if hasattr(router, "tid2eid"):
        rows = indices.shape[0]
        return (
            indices.new_empty((rows, 0), dtype=torch.int64),
            logits.new_empty((rows, 0), dtype=torch.float32),
        )
    if not has_learned_router_recovery(router):
        raise RuntimeError(
            "EXL3 recovery candidate capture requires a learned top-k or hash router"
        )
    router_top_k = int(indices.shape[-1])
    if candidate_rank_min != router_top_k + 1:
        raise RuntimeError(
            "EXL3 recovery candidates must start immediately after "
            f"router top-k: top_k={router_top_k} "
            f"candidate_rank_min={candidate_rank_min}"
        )
    ranked_scores, ranked_indices = learned_router_ranked_choices(
        router,
        logits,
        rank_max=candidate_rank_max,
        selected_indices=indices,
    )
    candidate_indices = ranked_indices[
        :, candidate_rank_min - 1 : candidate_rank_max
    ]
    candidate_score_gaps = (
        ranked_scores[:, router_top_k - 1 : router_top_k]
        - ranked_scores[:, candidate_rank_min - 1 : candidate_rank_max]
    ).float()
    return candidate_indices, candidate_score_gaps


class _EXL3NaturalRouteCapture:
    """Accumulate per-expert exposure during one native-router subset replay."""

    def __init__(
        self,
        processor: "EXL3Processor",
        *,
        layer_module: Module,
        subset: Dict[str, NamedModule],
    ) -> None:
        self.processor = processor
        self.spool = getattr(processor, "_active_capture_batch_spool", None)
        self.collect_route_evidence = True
        self._batch_payloads: dict[int, dict[str, Any]] = {}
        self.targets: dict[str, dict[str, Any]] = {}
        for task_name, named_module in subset.items():
            full_name = getattr(named_module, "full_name", None)
            identity = (
                processor._routed_expert_identity(full_name)
                if isinstance(full_name, str)
                else None
            )
            if identity is not None and task_name in processor.tasks:
                self.targets[task_name] = identity
        family_ids = {
            (identity["block_namespace"], identity["logical_layer"])
            for identity in self.targets.values()
        }
        if not self.targets or len(family_ids) != 1:
            raise ValueError(
                "EXL3 natural-route capture requires one routed block per subset"
            )
        self.family_id = next(iter(family_ids))
        provenance = processor._ledger_provenance()
        family_join = (
            provenance.get("family_join")
            if isinstance(provenance, dict)
            else None
        )
        self.recovery_recipe = zero_route_recovery_recipe(family_join)

        mlp = getattr(layer_module, "mlp", None)
        if mlp is None:
            mlp = getattr(layer_module, "ffn", None)
        self.router = getattr(mlp, "gate", None)
        if not isinstance(self.router, Module):
            raise ValueError("EXL3 natural-route capture could not resolve the router")

        self._lock = threading.Lock()
        self._handle = None
        self._router_calls = 0
        self._router_token_count = 0
        self._router_selected_route_count = 0
        self._router_top_k: int | None = None
        self._expert_counts: torch.Tensor | None = None
        self._gate_sums: torch.Tensor | None = None
        self._gate_squared_mass: torch.Tensor | None = None
        self._router_weight_dtypes: set[str] = set()
        self._mask_modes: set[str] = set()
        restored = getattr(processor, "_restored_route_accumulators", {}).pop(
            self.family_id, None
        )
        if restored is not None:
            self._expert_counts = restored["expert_counts"]
            self._gate_sums = restored["gate_sums"]
            self._gate_squared_mass = restored["gate_squared_mass"]
            self._router_calls = restored["router_calls"]
            self._router_token_count = restored["router_token_count"]
            self._router_selected_route_count = restored[
                "router_selected_route_count"
            ]
            self._router_top_k = restored["router_top_k"]
            self._router_weight_dtypes = set(
                restored["router_weight_dtypes"]
            )
            self._mask_modes = set(restored["mask_modes"])

    def __enter__(self) -> "_EXL3NaturalRouteCapture":
        if getattr(self.processor, "_active_natural_route_capture", None) is not None:
            raise RuntimeError("EXL3 batch capture context is already active")
        self.processor._active_natural_route_capture = self
        self._handle = self.router.register_forward_hook(self._capture)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        del exc_value, traceback
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.processor._active_natural_route_capture = None
        if exc_type is None and self._batch_payloads:
            raise RuntimeError("EXL3 capture ended with uncommitted batches")
        if exc_type is None and self.collect_route_evidence:
            self.processor._commit_natural_route_capture(self)
        return False

    def _capture(self, _module, inputs, output) -> None:
        paused_tls = getattr(self.processor, "_hooks_paused_tls", None)
        if paused_tls is not None and getattr(paused_tls, "value", False):
            return
        if not isinstance(output, (tuple, list)) or len(output) != 3:
            raise RuntimeError("EXL3 natural-route capture requires router triplets")
        logits, weights, indices = output
        router_input = (
            inputs[0]
            if isinstance(inputs, (tuple, list)) and inputs
            else None
        )
        if (
            not isinstance(logits, torch.Tensor)
            or not isinstance(weights, torch.Tensor)
            or not isinstance(indices, torch.Tensor)
            or weights.shape != indices.shape
            or weights.ndim != 2
            or logits.ndim != 2
            or logits.shape[0] != weights.shape[0]
            or not isinstance(router_input, torch.Tensor)
        ):
            raise RuntimeError(
                "EXL3 natural-route capture received malformed router output"
            )

        router_input = router_input.reshape(-1, router_input.shape[-1])
        # Expert implementations fan out the router's complete token matrix,
        # including padding rows.  Keep that raw view solely for proving the
        # input observed by each expert hook; route evidence and recovery data
        # below must continue to retain only calibration-valid rows.
        verification_router_input = router_input
        verification_top_indices = indices
        # Expert hooks receive every routed row, the BOS sinks included, so
        # route evidence keeps the same padding-only row set.
        keep_mask = active_padding_mask(self.processor)
        if keep_mask is None:
            mask_mode = "absent"
        else:
            flat_keep = keep_mask.reshape(-1).to(
                device=indices.device, dtype=torch.bool
            )
            if flat_keep.numel() != indices.shape[0]:
                raise RuntimeError(
                    "EXL3 natural-route mask does not align with router rows"
                )
            mask_mode = "all-valid" if bool(flat_keep.all().item()) else "filtered"
            weights = weights[flat_keep]
            indices = indices[flat_keep]
            logits = logits[flat_keep]
            router_input = router_input[flat_keep]

        if self.spool is not None:
            batch_index = self.processor.current_batch_index()
            if batch_index is None:
                raise RuntimeError(
                    "EXL3 router capture has no calibration batch index"
                )
            candidate_rank_min = self.recovery_recipe["candidate_rank_min"]
            candidate_rank_max = self.recovery_recipe["candidate_rank_max"]
            candidate_indices, candidate_score_gaps = _router_recovery_candidates(
                self.router,
                logits,
                indices,
                candidate_rank_min=candidate_rank_min,
                candidate_rank_max=candidate_rank_max,
            )
            with self._lock:
                if batch_index in self._batch_payloads:
                    raise RuntimeError("EXL3 router ran twice for one capture batch")
                self._batch_payloads[batch_index] = {
                    "router_input": router_input.detach(),
                    "top_weights": weights.detach(),
                    "top_indices": indices.detach(),
                    "verification_router_input": (
                        verification_router_input.detach()
                    ),
                    "verification_top_indices": (
                        verification_top_indices.detach()
                    ),
                    "candidate_indices": candidate_indices.detach(),
                    "candidate_score_gaps": candidate_score_gaps.detach(),
                    "num_experts": int(logits.shape[-1]),
                    "expert_rows": {},
                    "verified_gate_experts": set(),
                    "mask_mode": mask_mode,
                }

        num_experts = int(logits.shape[-1])
        top_k = int(indices.shape[-1])
        # CUDA weighted bincount uses atomic additions whose final low bits can
        # vary across otherwise identical runs. Route evidence is part of the
        # projection checkpoint identity, so reduce this small vector on CPU in
        # float64 and keep resume identities bit-stable.
        flat_indices = to_cpu(indices.detach().reshape(-1), dtype=torch.int64)
        flat_weights = to_cpu(weights.detach().reshape(-1), dtype=torch.float64)
        if flat_indices.numel() == 0:
            return
        counts = torch.bincount(flat_indices, minlength=num_experts)
        gate_sums = torch.bincount(
            flat_indices,
            weights=flat_weights,
            minlength=num_experts,
        )
        gate_squared_mass = torch.bincount(
            flat_indices,
            weights=flat_weights.square(),
            minlength=num_experts,
        )
        if any(
            value.numel() != num_experts
            for value in (counts, gate_sums, gate_squared_mass)
        ):
            raise RuntimeError(
                "EXL3 natural-route capture observed an invalid expert id"
            )
        counts = counts.to(dtype=torch.int64)
        gate_sums = gate_sums.to(dtype=torch.float64)
        gate_squared_mass = gate_squared_mass.to(dtype=torch.float64)

        with self._lock:
            if self._router_top_k is None:
                self._router_top_k = top_k
                self._expert_counts = torch.zeros_like(counts)
                self._gate_sums = torch.zeros_like(gate_sums)
                self._gate_squared_mass = torch.zeros_like(gate_squared_mass)
            elif (
                self._router_top_k != top_k
                or self._expert_counts.numel() != num_experts
            ):
                raise RuntimeError("EXL3 natural-route geometry changed during replay")
            self._expert_counts.add_(counts)
            self._gate_sums.add_(gate_sums)
            self._gate_squared_mass.add_(gate_squared_mass)
            self._router_calls += 1
            self._router_token_count += int(indices.shape[0])
            self._router_selected_route_count += int(flat_indices.numel())
            self._router_weight_dtypes.add(str(weights.dtype))
            self._mask_modes.add(mask_mode)

    def capture_expert_input(self, task_name: str, value: torch.Tensor) -> None:
        """Prove gate inputs or retain exact down inputs for the active batch."""

        if self.spool is None:
            return
        identity = self.targets.get(task_name)
        if identity is None:
            return
        batch_index = self.processor.current_batch_index()
        if batch_index is None:
            raise RuntimeError("EXL3 expert capture has no calibration batch index")
        with self._lock:
            payload = self._batch_payloads.get(batch_index)
            if payload is None:
                raise RuntimeError("EXL3 expert capture preceded its router record")
            rows = value.detach().reshape(-1, value.shape[-1])
            expert = identity["expert"]
            if self.spool.phase == "gate-up":
                verification_indices = payload["verification_top_indices"]
                verification_input = payload["verification_router_input"]
                row_major = torch.nonzero(
                    verification_indices.eq(expert), as_tuple=False
                )[:, 0]
                # Hugging Face's fused-expert reference implementations use
                # one_hot(...).permute(expert, top_k, token) followed by
                # torch.where(), which yields top-k-major token order.  Other
                # implementations use the row-major order above.  Both are
                # exact fan-outs of the same selected router rows.
                topk_major = torch.where(
                    verification_indices.transpose(0, 1).eq(expert)
                )[1]
                matches_router = False
                for expected_indices in (row_major, topk_major):
                    expected = verification_input.index_select(
                        0,
                        expected_indices.to(verification_input.device),
                    )
                    if rows.shape == expected.shape and torch.equal(
                        rows,
                        expected.to(device=rows.device),
                    ):
                        matches_router = True
                        break
                if not matches_router:
                    raise RuntimeError(
                        "EXL3 pre-fanout recovery rows differ from the gate hook"
                    )
                if identity["projection"] == "w1":
                    payload["verified_gate_experts"].add(expert)
            elif identity["projection"] == "w2":
                previous = payload["expert_rows"].setdefault(expert, rows)
                if previous is not rows:
                    raise RuntimeError("EXL3 down expert ran twice in one batch")

    def commit_batch(self, batch_index: int) -> None:
        """Durably publish one exact additive recovery input record."""

        if self.spool is None:
            return
        with self._lock:
            payload = self._batch_payloads.pop(batch_index, None)
        if payload is None:
            if batch_index in self.spool.committed_indices:
                return
            raise RuntimeError("EXL3 completed a batch without capture payload")
        selected_experts = {
            int(value)
            for value in payload["top_indices"].detach().unique().tolist()
        }
        tensors = {
            "router_input": payload["router_input"],
            "top_weights": payload["top_weights"],
            "top_indices": payload["top_indices"],
            "candidate_indices": payload["candidate_indices"],
            "candidate_score_gaps": payload["candidate_score_gaps"],
        }
        if self.spool.phase == "gate-up":
            if not selected_experts <= payload["verified_gate_experts"]:
                raise RuntimeError("EXL3 did not verify every selected gate input")
        else:
            if selected_experts != set(payload["expert_rows"]):
                raise RuntimeError("EXL3 did not capture every selected down input")
            tensors.update(
                {
                    f"expert_{expert:06d}": rows
                    for expert, rows in payload["expert_rows"].items()
                }
            )
        self.spool.commit(
            batch_index,
            tensors=tensors,
            metadata={
                "batch_index": batch_index,
                "mask_mode": payload["mask_mode"],
                "num_experts": payload["num_experts"],
                "selected_experts": sorted(selected_experts),
                "pre_fanout_gate_input_verified": self.spool.phase == "gate-up",
            },
        )

    def evidence_by_expert(self) -> dict[int, dict[str, Any]]:
        """Finalize the bounded route metrics needed by expert-family tiering."""

        if (
            self._router_calls <= 0
            or self._router_token_count <= 0
            or self._router_top_k is None
            or self._expert_counts is None
            or self._gate_sums is None
            or self._gate_squared_mass is None
        ):
            raise RuntimeError("EXL3 natural-route capture observed no router traffic")
        total_gate_sum = float(self._gate_sums.sum().item())
        total_gate_sq = float(self._gate_squared_mass.sum().item())
        if total_gate_sum <= 0 or total_gate_sq <= 0:
            raise RuntimeError(
                "EXL3 natural-route capture observed no positive gate mass"
            )
        namespace, logical_layer = next(
            iter(
                {
                    (identity["block_namespace"], identity["logical_layer"])
                    for identity in self.targets.values()
                }
            )
        )
        evidence: dict[int, dict[str, Any]] = {}
        for expert in sorted(
            {identity["expert"] for identity in self.targets.values()}
        ):
            route_count = int(self._expert_counts[expert].item())
            gate_sum = float(self._gate_sums[expert].item())
            gate_sq = float(self._gate_squared_mass[expert].item())
            evidence[expert] = {
                "schema": ROUTE_EVIDENCE_SCHEMA,
                "schema_version": ROUTE_EVIDENCE_SCHEMA_VERSION,
                "block_namespace": namespace,
                "logical_layer": logical_layer,
                "expert": expert,
                "router_calls": self._router_calls,
                "router_token_count": self._router_token_count,
                "router_selected_route_count": self._router_selected_route_count,
                "router_top_k": self._router_top_k,
                "expert_route_count": route_count,
                "expert_gate_weight_sum": gate_sum,
                "expert_gate_squared_mass": gate_sq,
                "total_gate_weight_sum": total_gate_sum,
                "total_gate_squared_mass": total_gate_sq,
                "expert_route_fraction": route_count
                / self._router_selected_route_count,
                "expert_gate_weight_mass_fraction": gate_sum / total_gate_sum,
                "expert_gate_squared_mass_fraction": gate_sq / total_gate_sq,
                "expert_gate_weight_mean": gate_sum / max(route_count, 1),
                "expert_gate_weight_rms": math.sqrt(gate_sq / max(route_count, 1)),
                "router_weight_dtypes": sorted(self._router_weight_dtypes),
                "mask_modes": sorted(self._mask_modes),
            }
        return evidence


_MODULE_INCLUDE_RETIRED_MESSAGE = (
    "EXL3Config.module_include was retired; express the allowlist with `dynamic` "
    r"negative rules, e.g. {'-:^(?!model\.layers\.\d+\.mlp\.experts\.).*': {}}"
)


def _reject_retired_module_include(qcfg: EXL3Config) -> None:
    if getattr(qcfg, "module_include", None) is not None:
        raise ValueError(_MODULE_INCLUDE_RETIRED_MESSAGE)


def clone_exllamav3_config_for_module(
    qcfg: EXL3Config,
    module_full_name: str,
    *,
    lm_head_name: str = "lm_head",
) -> Optional[EXL3Config]:
    """Clones and applies per-module EXL3 dynamic overrides, or skips the module."""

    _reject_retired_module_include(qcfg)
    resolved_cfg = qcfg.resolve_module_config(module_full_name)
    if resolved_cfg.excluded:
        return None

    qcfg_clone = copy.deepcopy(qcfg)
    # ``lm_head_name`` is the definition's canonical full module path. Matching
    # the leaf name as well would classify unrelated projections that share the
    # custom head's leaf name (for example ``model.layers.0.self_attn.proj``
    # when the head itself is ``proj``) as the output head.
    is_head = module_full_name == lm_head_name
    qcfg_clone.head_bits = resolved_cfg.get("head_bits", qcfg.head_bits) if is_head else None

    if qcfg.dynamic is not None:
        qcfg_clone.bits = resolved_cfg.get("bits", qcfg_clone.bits)

        out_scales_override = resolved_cfg.get("out_scales", None)
        if out_scales_override is not None:
            qcfg_clone.out_scales = out_scales_override

        codebook_override = resolved_cfg.get("codebook", None)
        if codebook_override is not None and codebook_override != qcfg.codebook:
            qcfg_clone.codebook = codebook_override
            if qcfg_clone.head_bits is not None:
                qcfg_clone.bits = qcfg_clone.head_bits

        calibration_override = resolved_cfg.get("calibration", None)
        if calibration_override is not None:
            qcfg_clone.calibration = calibration_override

        qcfg_clone.solver = normalize_exl3_solver(
            resolved_cfg.get("solver", None), base=qcfg_clone.solver
        )
        qcfg_clone.scale_solver = normalize_exl3_scale_solver(
            resolved_cfg.get("scale_solver", None), base=qcfg_clone.scale_solver
        )

    # The rules were normalized against the model defaults. This clone already
    # resolved its module, so its codebook must not reinterpret another rule.
    qcfg_clone.dynamic = None
    qcfg_clone.__post_init__()
    return qcfg_clone


class EXL3Processor(SharedInputCaptureProcessor):
    """Captures activations and repacks modules into ExLlamaV3 format."""

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
        ),
        checkpointing=CheckpointSupport.PRIMARY,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        forward: Optional[ForwardConfig] = None,
        lm_head_name: str = "lm_head",
    ):
        """Initializes EXL3 processing and tracks the lm_head naming convention."""

        _reject_retired_module_include(qcfg)
        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )
        self._init_shared_input_capture()

        self.avg_losses = []
        self.lm_head_name = lm_head_name
        self._stats_lock = threading.Lock()
        self._natural_route_evidence_cache: dict[
            tuple[str, int], dict[int, dict[str, Any]]
        ] = {}
        self._projection_checkpoint_store_initialized = False
        self._projection_checkpoint_store = None
        self._capture_frontier_store_initialized = False
        self._capture_frontier_store = None
        self._distributed_local_quant_locks: dict[str, threading.Lock] = {}
        # Packed projections whose dense replay weight has not been published
        # yet. A cancelled run must install the packed module instead of
        # leaving the placeholder weight in place (#5083).
        self._deferred_runtime_modules: dict[str, NamedModule] = {}
        self._deferred_runtime_lock = threading.Lock()
        # The looper's resolved MoE quantization pool; bound after the looper
        # computes it. Routed-expert Hessian ownership prefers it so capture
        # stays on devices `compute_device_filter` allowed (#5093).
        self.moe_quant_devices: list[torch.device] | None = None
        self._active_capture_batch_spool: EXL3CaptureBatchSpool | None = None
        self._active_capture_batch_layer: int | None = None
        self._active_natural_route_capture = None
        self._restored_route_accumulators: dict[
            tuple[str, int], dict[str, Any]
        ] = {}

    def set_calibration_dataset(self, calibration_dataset):
        """Rejects dataset replacement because EXL3 capture is fixed at construction."""

        raise NotImplementedError(
            "EXL3Processor's calibration_dataset cannot be modified"
        )

    def _ledger_provenance(self) -> dict[str, Any] | None:
        """Return the run provenance shared by every EXL3 projection."""

        if not isinstance(self.qcfg.meta, dict):
            return None
        provenance = self.qcfg.meta.get("ds4rt_error_ledger")
        if provenance is not None and not isinstance(provenance, dict):
            raise ValueError(
                "EXL3 `meta.ds4rt_error_ledger` provenance must be a dictionary"
            )
        return provenance

    def _routed_expert_identity(self, module_full_name):
        provenance = self._ledger_provenance()
        return routed_expert_identity(
            module_full_name,
            family_join=provenance.get("family_join") if isinstance(provenance, dict) else None,
        )

    def _projection_checkpoint_store_for_run(
        self, provenance: dict[str, Any] | None
    ) -> EXL3ProjectionCheckpointStore | None:
        """Construct one shared coordinator store and request index per run."""

        checkpoint_root = checkpoint_root_from_provenance(provenance)
        with self._stats_lock:
            if not getattr(
                self, "_projection_checkpoint_store_initialized", False
            ):
                self._projection_checkpoint_store = (
                    EXL3ProjectionCheckpointStore(checkpoint_root)
                    if checkpoint_root is not None
                    else None
                )
                self._projection_checkpoint_store_initialized = True
            store = getattr(self, "_projection_checkpoint_store", None)
        if store is not None and store.root != checkpoint_root:
            raise ValueError("EXL3 projection-checkpoint root changed during the run")
        return store

    def _capture_frontier_store_for_run(
        self, provenance: dict[str, Any] | None
    ) -> EXL3CaptureFrontierStore | None:
        """Construct the opt-in durable Hessian store at most once per run."""

        configured_root = get_kernel_config().exl3_capture_frontier
        root = Path(configured_root).expanduser().resolve() if configured_root else None
        family_join = (
            provenance.get("family_join")
            if isinstance(provenance, dict)
            else None
        )
        with self._stats_lock:
            if not getattr(self, "_capture_frontier_store_initialized", False):
                self._capture_frontier_store = (
                    EXL3CaptureFrontierStore(root, family_join=family_join)
                    if root is not None
                    else None
                )
                self._capture_frontier_store_initialized = True
            store = getattr(self, "_capture_frontier_store", None)
        if store is not None and store.root != root:
            raise ValueError("EXL3 capture-frontier root changed during the run")
        return store

    def _subset_capture_phase(
        self,
        subset: Dict[str, NamedModule],
    ) -> tuple[str, dict[str, dict[str, Any]]]:
        identities = {
            task_name: identity
            for task_name, named_module in subset.items()
            if isinstance(getattr(named_module, "full_name", None), str)
            and (identity := self._routed_expert_identity(named_module.full_name))
            is not None
        }
        projections = {identity["projection"] for identity in identities.values()}
        if projections and projections <= {"w1", "w3"}:
            return "gate-up", identities
        if projections == {"w2"}:
            return "down", identities
        raise RuntimeError("EXL3 capture subset is not one routed projection phase")

    @staticmethod
    def _route_batch_statistics(
        *,
        weights: torch.Tensor,
        indices: torch.Tensor,
        num_experts: int,
        mask_mode: str,
    ) -> dict[str, Any]:
        flat_indices = to_cpu(indices.detach().reshape(-1), dtype=torch.int64)
        flat_weights = to_cpu(weights.detach().reshape(-1), dtype=torch.float64)
        return {
            "expert_counts": torch.bincount(
                flat_indices, minlength=num_experts
            ).to(torch.int64),
            "gate_sums": torch.bincount(
                flat_indices, weights=flat_weights, minlength=num_experts
            ).to(torch.float64),
            "gate_squared_mass": torch.bincount(
                flat_indices,
                weights=flat_weights.square(),
                minlength=num_experts,
            ).to(torch.float64),
            "router_calls": 1,
            "router_token_count": int(indices.shape[0]),
            "router_selected_route_count": int(flat_indices.numel()),
            "router_top_k": int(indices.shape[-1]),
            "router_weight_dtypes": {str(weights.dtype)},
            "mask_modes": {str(mask_mode)},
        }

    @staticmethod
    def _merge_route_statistics(
        target: dict[str, Any] | None,
        addition: dict[str, Any],
    ) -> dict[str, Any]:
        if target is None:
            return addition
        for key in ("expert_counts", "gate_sums", "gate_squared_mass"):
            target[key].add_(addition[key])
        for key in (
            "router_calls",
            "router_token_count",
            "router_selected_route_count",
        ):
            target[key] += addition[key]
        if target["router_top_k"] != addition["router_top_k"]:
            raise RuntimeError("restored router top-k changed between batches")
        target["router_weight_dtypes"].update(addition["router_weight_dtypes"])
        target["mask_modes"].update(addition["mask_modes"])
        return target

    def restore_subset_capture_batches(
        self,
        *,
        layer_index: int,
        subset_index: int,
        subset_total: int,
        expected_batches: int,
        subset: Dict[str, NamedModule],
    ) -> frozenset[int]:
        """Rebuild live Hessians from durable batches before missing forwards."""

        configured_root = get_kernel_config().exl3_capture_batch_spool
        if not configured_root:
            self._active_capture_batch_spool = None
            self._active_capture_batch_layer = None
            return frozenset()
        phase, identities = self._subset_capture_phase(subset)
        checkpoint_interval = get_kernel_config().exl3_capture_batch_checkpoint_interval
        if checkpoint_interval <= 0:
            raise RuntimeError("EXL3 capture checkpoint interval must be positive")
        family_ids = {
            (identity["block_namespace"], identity["logical_layer"])
            for identity in identities.values()
        }
        if len(family_ids) != 1:
            raise RuntimeError("capture batch subset crosses routed blocks")
        ownership: dict[str, str] = {}
        for task_name, identity in identities.items():
            task = self.tasks.get(task_name)
            capture = task.get("capture") if isinstance(task, dict) else None
            owner = getattr(capture, "hessian_accumulator_device", None)
            if owner is None:
                raise RuntimeError("capture batch task has no Hessian owner")
            previous = ownership.setdefault(str(identity["expert"]), str(owner))
            if previous != str(owner):
                raise RuntimeError("expert Hessian ownership differs by projection")
        provenance = self._ledger_provenance()
        spool = EXL3CaptureBatchSpool(
            configured_root,
            layer_index=layer_index,
            subset_index=subset_index,
            subset_total=subset_total,
            expected_batches=expected_batches,
            payload_contract=ROUTER_CANDIDATE_CAPTURE_PAYLOAD_CONTRACT,
            phase=phase,
            module_names=sorted(
                named.full_name for named in subset.values()
            ),
            provenance={
                "family_join": (
                    provenance.get("family_join")
                    if isinstance(provenance, dict)
                    else None
                )
            },
            ownership=ownership,
            checkpoint_interval=checkpoint_interval,
        )
        self._active_capture_batch_spool = spool
        self._active_capture_batch_layer = layer_index

        task_by_expert: dict[int, tuple[str, GPTQ]] = {}
        for task_name, identity in identities.items():
            if (
                phase == "gate-up" and identity["projection"] != "w1"
            ) or (phase == "down" and identity["projection"] != "w2"):
                continue
            task = self.tasks[task_name]
            task_by_expert[identity["expert"]] = (task_name, task["capture"])

        restored_stats = None
        for batch_index in sorted(spool.committed_indices):
            tensors, metadata = spool.load(batch_index)
            if phase == "gate-up":
                router_input = tensors["router_input"]
                indices = tensors["top_indices"].to(torch.int64)
                weights = tensors["top_weights"]
                num_experts = metadata.get("num_experts")
                if (
                    isinstance(num_experts, bool)
                    or not isinstance(num_experts, int)
                    or num_experts <= 0
                ):
                    raise RuntimeError(
                        "restored EXL3 capture batch lacks router geometry"
                    )
                restored_stats = self._merge_route_statistics(
                    restored_stats,
                    self._route_batch_statistics(
                        weights=weights,
                        indices=indices,
                        num_experts=num_experts,
                        mask_mode=metadata.get("mask_mode", "absent"),
                    ),
                )
                for expert, (_task_name, capture) in task_by_expert.items():
                    row_indices = torch.nonzero(
                        indices.eq(expert), as_tuple=False
                    )[:, 0]
                    if row_indices.numel():
                        capture.add_batch(
                            router_input.index_select(0, row_indices),
                            torch.empty(0),
                            batch_index=batch_index,
                        )
            else:
                for expert, (_task_name, capture) in task_by_expert.items():
                    key = f"expert_{expert:06d}"
                    rows = tensors.get(key)
                    if rows is not None:
                        capture.add_batch(
                            rows,
                            torch.empty(0),
                            batch_index=batch_index,
                        )
            del tensors
        if restored_stats is not None:
            self._restored_route_accumulators[next(iter(family_ids))] = (
                restored_stats
            )
        return spool.committed_indices

    def forward_committed_batch_indices(
        self, *, layer_index: int
    ) -> frozenset[int]:
        spool = getattr(self, "_active_capture_batch_spool", None)
        if spool is None or getattr(
            self, "_active_capture_batch_layer", None
        ) != layer_index:
            return frozenset()
        return spool.committed_indices

    def forward_batch_completed(self, *, layer_index: int, batch_index: int) -> None:
        capture = getattr(self, "_active_natural_route_capture", None)
        if capture is not None and getattr(
            self, "_active_capture_batch_layer", None
        ) == layer_index:
            capture.commit_batch(batch_index)
            interval = get_kernel_config().exl3_memory_telemetry_interval_batches
            spool = getattr(self, "_active_capture_batch_spool", None)
            complete = (
                spool is not None
                and len(spool.committed_indices)
                == int(spool.key["expected_batches"])
            )
            if interval > 0 and (batch_index % interval == 0 or complete):
                self._enforce_capture_memory_limits(
                    context=f"layer-{layer_index}-batch-{batch_index}"
                )

    def _enforce_capture_memory_limits(self, *, context: str) -> dict[str, Any]:
        """Stop after a durable batch if host or device capture memory is unsafe."""

        kernel = get_kernel_config()
        host_limit = kernel.exl3_host_rss_limit_bytes
        cuda_limit = kernel.exl3_cuda_allocation_limit_bytes
        summary = self.log_capture_memory_summary(context)
        rss = int(summary.get("process_rss_bytes", 0))
        if host_limit > 0 and rss > host_limit:
            raise RuntimeError(
                f"EXL3 host RSS safety limit exceeded after {context}: "
                f"actual={rss} limit={host_limit}"
            )
        if cuda_limit > 0:
            cuda_devices = summary.get("cuda_devices", {})
            for device, values in cuda_devices.items():
                allocated = int(values.get("allocated_bytes", 0))
                if allocated > cuda_limit:
                    raise RuntimeError(
                        f"EXL3 CUDA allocation safety limit exceeded after "
                        f"{context}: device={device} actual={allocated} "
                        f"limit={cuda_limit}"
                    )
            if any(
                int(values.get("reserved_bytes", 0)) > cuda_limit
                for values in cuda_devices.values()
            ):
                # Long attention forwards can leave large, fragmented cache
                # segments around the live Hessians. They are not recovery
                # state and can prevent the next workspace mapping.
                torch.cuda.empty_cache()
                summary = self.log_capture_memory_summary(
                    f"{context}-after-cache-trim"
                )
                for device, values in summary.get("cuda_devices", {}).items():
                    allocated = int(values.get("allocated_bytes", 0))
                    if allocated > cuda_limit:
                        raise RuntimeError(
                            f"EXL3 CUDA allocation safety limit exceeded after "
                            f"{context}: device={device} actual={allocated} "
                            f"limit={cuda_limit}"
                        )
        return summary

    @staticmethod
    def _subset_task_names_by_full_name(
        subset: Dict[str, NamedModule],
    ) -> dict[str, str]:
        names: dict[str, str] = {}
        for task_name, named_module in subset.items():
            full_name = getattr(named_module, "full_name", None)
            if not isinstance(full_name, str) or full_name in names:
                raise RuntimeError("EXL3 capture subset has invalid module identities")
            names[full_name] = task_name
        return names

    def restore_subset_capture_frontier(
        self,
        *,
        layer_index: int,
        subset_index: int,
        subset_total: int,
        subset: Dict[str, NamedModule],
    ) -> bool:
        """Index normalized Hessians and route evidence before subset replay."""

        provenance = self._ledger_provenance()
        store = self._capture_frontier_store_for_run(provenance)
        if store is None:
            return False
        task_names = self._subset_task_names_by_full_name(subset)
        records = store.restore_index(
            layer_index=layer_index,
            subset_index=subset_index,
            subset_total=subset_total,
            subset=subset,
        )
        if records is None:
            return False
        if set(records) != set(task_names):
            raise RuntimeError("EXL3 capture frontier restored incomplete tasks")

        route_cache = getattr(self, "_natural_route_evidence_cache", None)
        if route_cache is None:
            route_cache = {}
            self._natural_route_evidence_cache = route_cache
        requires_routes = route_evidence_required(provenance)
        restored_shared_states: dict[int, EXL3CaptureRecord] = {}
        for full_name, record in records.items():
            task_name = task_names[full_name]
            task = self.tasks.get(task_name)
            if not isinstance(task, dict):
                raise RuntimeError(f"EXL3 capture task disappeared: `{full_name}`")
            capture: GPTQ = task["capture"]
            state_id = id(getattr(capture, "_hessian_state", capture))
            shared_record = restored_shared_states.get(state_id)
            if shared_record is None:
                if (
                    getattr(capture, "nsamples", 0) != 0
                    or getattr(capture, "H", None) is not None
                    or getattr(capture, "_device_hessian_partials", {})
                    or getattr(capture, "_device_sample_counts", {})
                ):
                    raise RuntimeError(
                        f"EXL3 refused to mix live and restored capture for `{full_name}`"
                    )
                restored_shared_states[state_id] = record
            elif (
                shared_record.path != record.path
                or shared_record.sample_count != record.sample_count
            ):
                raise RuntimeError(
                    "EXL3 shared gate/up frontier records differ"
                )
            if requires_routes and record.route_evidence is None:
                raise RuntimeError(
                    f"EXL3 restored no required route evidence for `{full_name}`"
                )
            if shared_record is None:
                capture.nsamples = record.sample_count
                capture._device_hessian_partials.clear()
                capture._device_sample_counts.clear()
                capture._hessian_dirty = False
                capture._final_hessian_device_hint = None
            task["capture_frontier_record"] = record
            task["route_evidence"] = copy.deepcopy(record.route_evidence)
            if record.zero_route_recovery is not None:
                task["zero_route_recovery"] = copy.deepcopy(
                    record.zero_route_recovery
                )

            identity = self._routed_expert_identity(full_name)
            if identity is not None and record.route_evidence is not None:
                family_id = (
                    identity["block_namespace"],
                    identity["logical_layer"],
                )
                family = route_cache.setdefault(family_id, {})
                previous = family.setdefault(
                    identity["expert"], copy.deepcopy(record.route_evidence)
                )
                if previous != record.route_evidence:
                    raise RuntimeError(
                        f"EXL3 restored conflicting route evidence for `{full_name}`"
                    )
        log.info(
            "EXL3 capture frontier indexed lazily: layer=%s subset=%s/%s modules=%s",
            layer_index,
            subset_index + 1,
            subset_total,
            len(records),
        )
        return True

    def commit_subset_capture_frontier(
        self,
        *,
        layer_index: int,
        subset_index: int,
        subset_total: int,
        subset: Dict[str, NamedModule],
    ) -> None:
        """Durably commit captures before any projection quantization starts."""

        provenance = self._ledger_provenance()
        store = self._capture_frontier_store_for_run(provenance)
        if store is None:
            return
        requires_routes = route_evidence_required(provenance)
        descriptors = []
        captures_by_name: dict[str, GPTQ] = {}
        for task_name, named_module in subset.items():
            task = self.tasks.get(task_name)
            full_name = getattr(named_module, "full_name", None)
            if not isinstance(task, dict) or not isinstance(full_name, str):
                raise RuntimeError("EXL3 cannot persist an incomplete capture task")
            capture: GPTQ = task["capture"]
            route_evidence = task.get("route_evidence")
            if requires_routes and route_evidence is None:
                raise RuntimeError(
                    f"EXL3 captured no required route evidence for `{full_name}`"
                )
            captures_by_name[full_name] = capture
            descriptors.append(
                EXL3CaptureDescriptor(
                    module=full_name,
                    sample_count=int(capture.nsamples),
                    route_evidence=copy.deepcopy(route_evidence),
                    zero_route_recovery=copy.deepcopy(
                        task.get("zero_route_recovery")
                    ),
                )
            )
        before = self.capture_memory_summary()
        manifest = store.commit_streaming(
            layer_index=layer_index,
            subset_index=subset_index,
            subset_total=subset_total,
            subset=subset,
            descriptors=descriptors,
            hessian_loader=lambda full_name: captures_by_name[
                full_name
            ].snapshot_hessian(target_device=torch.device("cpu")),
        )
        batch_spool = getattr(self, "_active_capture_batch_spool", None)
        if batch_spool is not None:
            batch_spool.discard()
            self._active_capture_batch_spool = None
            self._active_capture_batch_layer = None
        after = self.capture_memory_summary()
        log.info(
            "EXL3 capture frontier committed streaming: layer=%s subset=%s/%s "
            "modules=%s manifest=%s memory_before=%s memory_after=%s",
            layer_index,
            subset_index + 1,
            subset_total,
            len(manifest["captures"]),
            manifest["manifest_sha256"],
            before,
            after,
        )

    def _hydrate_capture_frontier(
        self,
        *,
        task_entry: dict[str, Any],
        capture: GPTQ,
        target_device: torch.device,
    ) -> None:
        """Load only the restored Hessian needed by the current projection."""

        record = task_entry.get("capture_frontier_record")
        if record is None:
            return
        if not isinstance(record, EXL3CaptureRecord):
            raise RuntimeError("EXL3 restored capture record is malformed")
        store = self._capture_frontier_store_for_run(self._ledger_provenance())
        if store is None:
            raise RuntimeError("EXL3 restored capture store disappeared")
        capture_lock = getattr(capture, "lock", None)
        lock_context = capture_lock if capture_lock is not None else nullcontext()
        with lock_context:
            if getattr(capture, "_device_hessian_partials", {}):
                raise RuntimeError("EXL3 refused to mix lazy and live capture state")
            if capture.H is None:
                if target_device.type == "cpu":
                    # Keep durable frontier payloads in owned host storage.
                    host_hessian = store.load_record_hessian(record, device="cpu")
                    hessian = host_hessian.to(
                        device=target_device,
                        dtype=torch.float32,
                        non_blocking=False,
                        copy=True,
                    )
                    del host_hessian
                else:
                    # Copy straight from the mapped payload to the owner device.
                    hessian = store.load_record_hessian(
                        record, device=target_device
                    )
                if target_device.type == "cuda":
                    torch.cuda.synchronize(target_device)
                capture.H = hessian
                capture.nsamples = record.sample_count
                capture._hessian_dirty = False
                capture._final_hessian_device_hint = target_device
            elif capture.nsamples != record.sample_count:
                raise RuntimeError("EXL3 shared lazy capture sample count differs")
            task_entry.pop("capture_frontier_record", None)

    @staticmethod
    def _tensor_storage_summary(value: Any) -> dict[str, int]:
        """Count unique tensor storage reachable from a bounded object tree."""

        summary = {
            "tensor_count": 0,
            "storage_count": 0,
            "meta_tensor_count": 0,
            "host_bytes": 0,
            "device_bytes": 0,
        }
        seen_containers: set[int] = set()
        seen_storages: set[tuple[str, int, int]] = set()
        pending = [value]
        while pending:
            current = pending.pop()
            if isinstance(current, torch.Tensor):
                summary["tensor_count"] += 1
                if current.device.type == "meta":
                    summary["meta_tensor_count"] += 1
                    continue
                try:
                    storage = current.untyped_storage()
                    storage_bytes = int(storage.nbytes())
                    data_ptr = int(storage.data_ptr())
                except (RuntimeError, TypeError):
                    storage_bytes = current.numel() * current.element_size()
                    data_ptr = id(current)
                storage_key = (str(current.device), data_ptr, storage_bytes)
                if storage_key in seen_storages:
                    continue
                seen_storages.add(storage_key)
                summary["storage_count"] += 1
                byte_key = (
                    "host_bytes"
                    if current.device.type == "cpu"
                    else "device_bytes"
                )
                summary[byte_key] += storage_bytes
                continue
            if isinstance(current, dict):
                identity = id(current)
                if identity not in seen_containers:
                    seen_containers.add(identity)
                    pending.extend(current.values())
                continue
            if isinstance(current, (list, tuple, set)):
                identity = id(current)
                if identity not in seen_containers:
                    seen_containers.add(identity)
                    pending.extend(current)
        return summary

    @staticmethod
    def _process_memory_summary() -> dict[str, int]:
        """Read resident-memory ownership classes from Linux procfs."""

        summary = {
            "process_rss_bytes": 0,
            "process_pss_bytes": 0,
            "process_private_dirty_bytes": 0,
            "process_anon_bytes": 0,
            "process_file_bytes": 0,
            "process_shmem_bytes": 0,
            "process_swap_bytes": 0,
        }
        proc_fields = {
            "Rss": "process_rss_bytes",
            "Pss": "process_pss_bytes",
            "Private_Dirty": "process_private_dirty_bytes",
            "Anonymous": "process_anon_bytes",
            "Pss_File": "process_file_bytes",
            "Pss_Shmem": "process_shmem_bytes",
            "Swap": "process_swap_bytes",
        }
        try:
            with open("/proc/self/smaps_rollup", "r", encoding="ascii") as source:
                for line in source:
                    name, separator, remainder = line.partition(":")
                    target = proc_fields.get(name)
                    if target is None or not separator:
                        continue
                    fields = remainder.split()
                    if fields:
                        summary[target] = int(fields[0]) * 1024
        except (OSError, ValueError):
            try:
                with open("/proc/self/statm", "r", encoding="ascii") as source:
                    resident_pages = int(source.read().split()[1])
                summary["process_rss_bytes"] = (
                    resident_pages * os.sysconf("SC_PAGE_SIZE")
                )
            except (OSError, IndexError, ValueError):
                pass
        return summary

    @staticmethod
    def _model_tensor_summary(model: Any | None) -> dict[str, int]:
        """Inventory materialized model storage without touching tensor data."""

        candidate = model
        if not isinstance(candidate, torch.nn.Module):
            candidate = getattr(model, "model", None)
        if not isinstance(candidate, torch.nn.Module):
            return EXL3Processor._tensor_storage_summary(None)
        tensors = list(candidate.parameters()) + list(candidate.buffers())
        return EXL3Processor._tensor_storage_summary(tensors)

    def capture_memory_summary(self, model: Any | None = None) -> dict[str, Any]:
        """Report process, cache, model, and capture tensor ownership."""

        summary = {
            "task_count": 0,
            "lazy_frontier_records": 0,
            "host_hessian_bytes": 0,
            "device_hessian_bytes": 0,
            "host_partial_bytes": 0,
            "device_partial_bytes": 0,
            "host_dense_quant_source_bytes": 0,
            "device_dense_quant_source_bytes": 0,
        }
        summary.update(self._process_memory_summary())

        cache = getattr(self, "inputs_cache", None)
        cache_payload = (
            getattr(cache, "layer_inputs", []),
            getattr(cache, "layer_input_kwargs", []),
            getattr(cache, "position_ids", []),
            getattr(cache, "attention_masks", []),
        )
        cache_summary = self._tensor_storage_summary(cache_payload)
        for key, value in cache_summary.items():
            summary[f"input_cache_{key}"] = value

        model_summary = self._model_tensor_summary(model)
        for key, value in model_summary.items():
            summary[f"model_{key}"] = value

        summary["cuda_allocated_bytes"] = 0
        summary["cuda_reserved_bytes"] = 0
        summary["cuda_devices"] = {}
        try:
            for device_index in range(torch.cuda.device_count()):
                allocated = int(torch.cuda.memory_allocated(device_index))
                reserved = int(torch.cuda.memory_reserved(device_index))
                summary["cuda_allocated_bytes"] += allocated
                summary["cuda_reserved_bytes"] += reserved
                summary["cuda_devices"][f"cuda:{device_index}"] = {
                    "allocated_bytes": allocated,
                    "reserved_bytes": reserved,
                }
        except (RuntimeError, TypeError):
            pass

        seen_sources: set[int] = set()
        seen_capture_storages: set[tuple[str, int, int]] = set()
        for task in self.tasks.values():
            if not isinstance(task, dict):
                continue
            summary["task_count"] += 1
            if isinstance(task.get("capture_frontier_record"), EXL3CaptureRecord):
                summary["lazy_frontier_records"] += 1
            capture = task.get("capture")
            hessian = getattr(capture, "H", None)
            if isinstance(hessian, torch.Tensor):
                storage = hessian.untyped_storage()
                storage_key = (
                    str(hessian.device),
                    int(storage.data_ptr()),
                    int(storage.nbytes()),
                )
                if storage_key not in seen_capture_storages:
                    seen_capture_storages.add(storage_key)
                    key = (
                        "host_hessian_bytes"
                        if hessian.device.type == "cpu"
                        else "device_hessian_bytes"
                    )
                    summary[key] += storage.nbytes()
            for partial in getattr(capture, "_device_hessian_partials", {}).values():
                storage = partial.untyped_storage()
                storage_key = (
                    str(partial.device),
                    int(storage.data_ptr()),
                    int(storage.nbytes()),
                )
                if storage_key in seen_capture_storages:
                    continue
                seen_capture_storages.add(storage_key)
                key = (
                    "host_partial_bytes"
                    if partial.device.type == "cpu"
                    else "device_partial_bytes"
                )
                summary[key] += storage.nbytes()
            named_module = getattr(capture, "_named_module", None)
            state = getattr(named_module, "state", None)
            source = state.get("quant_source_module") if isinstance(state, dict) else None
            if isinstance(source, torch.nn.Module) and id(source) not in seen_sources:
                seen_sources.add(id(source))
                for tensor in list(source.parameters()) + list(source.buffers()):
                    key = (
                        "host_dense_quant_source_bytes"
                        if tensor.device.type == "cpu"
                        else "device_dense_quant_source_bytes"
                    )
                    summary[key] += tensor.numel() * tensor.element_size()
        return summary

    def log_capture_memory_summary(
        self, context: str, model: Any | None = None
    ) -> dict[str, Any]:
        summary = self.capture_memory_summary(model=model)
        log.info("EXL3 capture memory: context=%s summary=%s", context, summary)
        return summary

    def _distributed_local_quant_lock(self, device: torch.device) -> threading.Lock:
        """Serialize trellis search independently on each coordinator GPU."""

        device_key = str(device)
        with self._stats_lock:
            locks = getattr(self, "_distributed_local_quant_locks", None)
            if locks is None:
                locks = {}
                self._distributed_local_quant_locks = locks
            return locks.setdefault(device_key, threading.Lock())

    def subset_forward_capture_context(
        self,
        *,
        layer_module: Module,
        subset: Dict[str, NamedModule],
    ):
        """Capture natural router exposure in the existing subset forward."""

        provenance = self._ledger_provenance()
        if not route_evidence_required(provenance):
            return nullcontext()
        targets = {
            task_name: identity
            for task_name, named_module in subset.items()
            if task_name in self.tasks
            and isinstance(getattr(named_module, "full_name", None), str)
            and (identity := self._routed_expert_identity(named_module.full_name)) is not None
        }
        if not targets:
            return nullcontext()
        family_ids = {
            (identity["block_namespace"], identity["logical_layer"])
            for identity in targets.values()
        }
        if len(family_ids) != 1:
            raise ValueError(
                "EXL3 natural-route capture requires one routed block per subset"
            )
        family_id = next(iter(family_ids))
        cache = getattr(self, "_natural_route_evidence_cache", None)
        if cache is None:
            cache = {}
            self._natural_route_evidence_cache = cache
        cached = cache.get(family_id)
        target_experts = {identity["expert"] for identity in targets.values()}
        if cached is not None and target_experts.issubset(cached):
            self._attach_natural_route_evidence(targets, cached)
            if getattr(self, "_active_capture_batch_spool", None) is None:
                return nullcontext()
            capture = _EXL3NaturalRouteCapture(
                self,
                layer_module=layer_module,
                subset=subset,
            )
            capture.collect_route_evidence = False
            return capture
        return _EXL3NaturalRouteCapture(
            self,
            layer_module=layer_module,
            subset=subset,
        )

    def _commit_natural_route_capture(
        self,
        capture: _EXL3NaturalRouteCapture,
    ) -> None:
        """Bind one subset's route evidence to its projection capture tasks."""

        evidence_by_expert = capture.evidence_by_expert()
        family_id = next(
            iter(
                {
                    (identity["block_namespace"], identity["logical_layer"])
                    for identity in capture.targets.values()
                }
            )
        )
        cache = getattr(self, "_natural_route_evidence_cache", None)
        if cache is None:
            cache = {}
            self._natural_route_evidence_cache = cache
        previous_family = cache.get(family_id)
        if previous_family is not None:
            for expert, evidence in evidence_by_expert.items():
                previous = previous_family.get(expert)
                if previous is not None and previous != evidence:
                    raise RuntimeError(
                        f"EXL3 natural-route evidence changed for {family_id} expert {expert}"
                    )
            previous_family.update(evidence_by_expert)
            evidence_by_expert = previous_family
        else:
            cache[family_id] = evidence_by_expert
        self._attach_natural_route_evidence(capture.targets, evidence_by_expert)

    def _attach_natural_route_evidence(
        self,
        targets: dict[str, dict[str, Any]],
        evidence_by_expert: dict[int, dict[str, Any]],
    ) -> None:
        """Attach one immutable block distribution to projection tasks."""

        for task_name, identity in targets.items():
            task = self.tasks.get(task_name)
            if task is None:
                raise RuntimeError(
                    f"EXL3 route capture lost task `{task_name}` before commit"
                )
            evidence = evidence_by_expert.get(identity["expert"])
            if evidence is None:
                raise RuntimeError(
                    f"EXL3 route capture lacks expert {identity['expert']}"
                )
            previous = task.get("route_evidence")
            if previous is not None and previous != evidence:
                raise RuntimeError(
                    f"EXL3 route evidence changed for task `{task_name}`"
                )
            task["route_evidence"] = evidence

    def plan_subset_zero_route_recovery(
        self,
        *,
        subset: Dict[str, NamedModule],
        layer_module: Module,
    ) -> tuple[str, ...]:
        """Plan deterministic top-ups for under-covered learned top-k routers."""

        provenance = self._ledger_provenance()
        if not route_evidence_required(provenance):
            return ()
        family_join = (
            provenance.get("family_join")
            if isinstance(provenance, dict)
            else None
        )
        recipe = zero_route_recovery_recipe(family_join)
        authorization = self._zero_route_recovery_authorization(provenance)
        mlp = getattr(layer_module, "mlp", None)
        if mlp is None:
            mlp = getattr(layer_module, "ffn", None)
        router = getattr(mlp, "gate", None)
        learned_topk_router = has_learned_router_recovery(router)
        recovery_tasks: list[str] = []
        counts_by_expert: dict[int, int] = {}
        family_ids: set[tuple[str, int]] = set()
        for task_name in sorted(subset):
            named_module = subset[task_name]
            identity = self._routed_expert_identity(
                getattr(named_module, "full_name", "")
            )
            task = self.tasks.get(task_name)
            if identity is None or not isinstance(task, dict):
                continue
            capture = task.get("capture")
            route_evidence = task.get("route_evidence")
            if not isinstance(route_evidence, dict):
                raise RuntimeError(
                    f"EXL3 coverage census lacks natural-route evidence for "
                    f"`{named_module.full_name}`"
                )
            natural_count = route_evidence.get("expert_route_count")
            captured_count = getattr(capture, "nsamples", None)
            if (
                isinstance(natural_count, bool)
                or not isinstance(natural_count, int)
                or natural_count < 0
                or isinstance(captured_count, bool)
                or not isinstance(captured_count, int)
                or captured_count != natural_count
            ):
                raise RuntimeError(
                    "EXL3 natural capture and router census disagree for "
                    f"`{named_module.full_name}`: capture={captured_count} "
                    f"routes={natural_count}"
                )
            family_ids.add(
                (identity["block_namespace"], identity["logical_layer"])
            )
            previous = counts_by_expert.setdefault(
                identity["expert"], natural_count
            )
            if previous != natural_count:
                raise RuntimeError(
                    "EXL3 projection siblings have inconsistent natural counts "
                    f"for expert {identity['expert']}"
                )
            if (
                authorization is not None
                and learned_topk_router
                and natural_count < recipe["target_sample_count"]
            ):
                recovery_tasks.append(task_name)
        if len(family_ids) > 1:
            raise RuntimeError("EXL3 coverage census crossed routed blocks")
        if counts_by_expert:
            values = list(counts_by_expert.values())
            log.info(
                "EXL3 natural-route census: family=%s experts=%s min=%s mean=%.3f "
                "max=%s zero=%s",
                next(iter(family_ids)),
                len(values),
                min(values),
                sum(values) / len(values),
                max(values),
                sum(value == 0 for value in values),
            )
        return tuple(recovery_tasks)

    def _zero_route_recovery_authorization(
        self,
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Resolve either a plan-native or content-bound continuation authority."""

        provenance = self._ledger_provenance() if provenance is None else provenance
        family_join = (
            provenance.get("family_join")
            if isinstance(provenance, dict)
            else None
        )
        if not isinstance(family_join, dict):
            return None
        recipe = zero_route_recovery_recipe(family_join)
        if zero_route_recovery_enabled(provenance):
            family_digest = sha256_bytes(canonical_json_bytes(family_join))
            authorization = {
                "schema": ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA,
                "schema_version": ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA_VERSION,
                "kind": "immutable-family-join",
                "recovery_contract": ZERO_ROUTE_RECOVERY_SCHEMA,
                "trigger": recipe["trigger"],
                "sample_source": recipe["sample_source"],
                "capture_method": recipe["capture_method"],
                "selection_policy": recipe["selection_policy"],
                "candidate_rank_min": recipe["candidate_rank_min"],
                "candidate_rank_max": recipe["candidate_rank_max"],
                "target_sample_count": recipe["target_sample_count"],
                "identity_calibration_policy": recipe[
                    "identity_calibration_policy"
                ],
                "family_join_sha256": family_digest,
                "authorization_sha256": family_digest,
            }
        else:
            meta = getattr(self.qcfg, "meta", None)
            authorization = (
                meta.get("ds4rt_zero_route_recovery")
                if isinstance(meta, dict)
                else None
            )
            if authorization is None:
                return None
        return validate_zero_route_recovery_authorization(
            authorization,
            family_join=family_join,
        )

    def finish_subset_zero_route_recovery(
        self,
        *,
        subset: Dict[str, NamedModule],
        task_names: tuple[str, ...],
    ) -> None:
        """Bind one completed direct-expert top-up to each recovered capture."""

        if not task_names:
            return
        provenance = self._ledger_provenance()
        family_join = (
            provenance.get("family_join")
            if isinstance(provenance, dict)
            else None
        )
        authorization = self._zero_route_recovery_authorization(provenance)
        if not isinstance(family_join, dict) or authorization is None:
            raise RuntimeError("EXL3 route-coverage top-up lost its authorization")
        recipe = zero_route_recovery_recipe(family_join)
        recovered_by_expert: dict[int, tuple[str, int, int]] = {}
        for task_name in task_names:
            named_module = subset.get(task_name)
            task = self.tasks.get(task_name)
            identity = self._routed_expert_identity(
                getattr(named_module, "full_name", "")
            )
            if identity is None or not isinstance(task, dict):
                raise RuntimeError("EXL3 route-coverage top-up lost a target task")
            route_evidence = task.get("route_evidence")
            capture = task.get("capture")
            recovery_capture = task.get("zero_route_recovery_capture")
            total_count = getattr(capture, "nsamples", None)
            natural_count = (
                route_evidence.get("expert_route_count")
                if isinstance(route_evidence, dict)
                else None
            )
            if (
                not isinstance(route_evidence, dict)
                or isinstance(natural_count, bool)
                or not isinstance(natural_count, int)
                or not 0
                <= natural_count
                < recipe["target_sample_count"]
                or not isinstance(recovery_capture, dict)
                or isinstance(total_count, bool)
                or not isinstance(total_count, int)
                or total_count != recipe["target_sample_count"]
            ):
                raise RuntimeError(
                    "EXL3 under-coverage recovery did not produce a valid "
                    f"capture for `{named_module.full_name}`"
                )
            recovery_mode = recovery_capture.get("recovery_mode")
            router_augmented_count = recovery_capture.get(
                "router_augmented_sample_count"
            )
            identity_count = recovery_capture.get("identity_calibration_count")
            if (
                recovery_mode
                not in {
                    ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR,
                    ZERO_ROUTE_RECOVERY_MODE_IDENTITY,
                    ZERO_ROUTE_RECOVERY_MODE_MIXED,
                }
                or isinstance(router_augmented_count, bool)
                or not isinstance(router_augmented_count, int)
                or router_augmented_count < 0
                or isinstance(identity_count, bool)
                or not isinstance(identity_count, int)
                or identity_count < 0
                or natural_count + router_augmented_count + identity_count
                != total_count
            ):
                raise RuntimeError(
                    "EXL3 under-coverage recovery metadata disagrees with the "
                    f"capture for `{named_module.full_name}`"
                )
            previous = recovered_by_expert.setdefault(
                identity["expert"],
                (recovery_mode, router_augmented_count, identity_count),
            )
            if previous != (
                recovery_mode,
                router_augmented_count,
                identity_count,
            ):
                raise RuntimeError(
                    "EXL3 route-coverage siblings captured different row counts"
                )
            task["zero_route_recovery"] = {
                "schema": ZERO_ROUTE_RECOVERY_SCHEMA,
                "schema_version": ZERO_ROUTE_RECOVERY_SCHEMA_VERSION,
                "trigger": recipe["trigger"],
                "sample_source": recipe["sample_source"],
                "capture_method": recipe["capture_method"],
                "selection_policy": recipe["selection_policy"],
                "candidate_rank_min": recipe["candidate_rank_min"],
                "candidate_rank_max": recipe["candidate_rank_max"],
                "selection_cap": recipe["selection_cap"],
                "target_sample_count": recipe["target_sample_count"],
                "identity_calibration_policy": recipe[
                    "identity_calibration_policy"
                ],
                "block_namespace": identity["block_namespace"],
                "logical_layer": identity["logical_layer"],
                "expert": identity["expert"],
                "natural_sample_count": natural_count,
                "router_augmented_sample_count": router_augmented_count,
                "identity_calibration_count": identity_count,
                "total_sample_count": total_count,
                "forced_pass_count": 1,
                "recovery_mode": recovery_mode,
                "candidate_rows_observed": recovery_capture[
                    "candidate_rows_observed"
                ],
                "candidate_rows_selected": recovery_capture[
                    "candidate_rows_selected"
                ],
                "candidate_rank_histogram": copy.deepcopy(
                    recovery_capture["candidate_rank_histogram"]
                ),
                "candidate_score_gap": copy.deepcopy(
                    recovery_capture["candidate_score_gap"]
                ),
                "authorization": copy.deepcopy(authorization),
            }
            task.pop("zero_route_recovery_capture", None)
        log.info(
            "EXL3 route-coverage top-up complete: experts=%s modules=%s rows=%s",
            len(recovered_by_expert),
            len(task_names),
            sorted(set(recovered_by_expert.values())),
        )

    def validate_subset_capture_readiness(
        self,
        *,
        subset: Dict[str, NamedModule],
        layer_module: Module,
    ) -> None:
        """Fail before fan-out unless every natural or recovered capture is exact."""

        provenance = self._ledger_provenance()
        if not route_evidence_required(provenance):
            return
        family_join = provenance.get("family_join")
        recipe = zero_route_recovery_recipe(family_join)
        authorization = self._zero_route_recovery_authorization(provenance)
        mlp = getattr(layer_module, "mlp", None)
        if mlp is None:
            mlp = getattr(layer_module, "ffn", None)
        router = getattr(mlp, "gate", None)
        learned_topk_router = has_learned_router_recovery(router)
        for task_name in sorted(subset):
            named_module = subset[task_name]
            identity = self._routed_expert_identity(
                getattr(named_module, "full_name", "")
            )
            task = self.tasks.get(task_name)
            if identity is None or not isinstance(task, dict):
                continue
            capture = task.get("capture")
            sample_count = getattr(capture, "nsamples", None)
            route_evidence = task.get("route_evidence")
            recovery = task.get("zero_route_recovery")
            if (
                isinstance(sample_count, bool)
                or not isinstance(sample_count, int)
                or sample_count <= 0
                or not isinstance(route_evidence, dict)
            ):
                raise RuntimeError(
                    "EXL3 capture readiness failed for "
                    f"`{named_module.full_name}`"
                )
            natural_count = route_evidence.get("expert_route_count")
            recovery_required = (
                authorization is not None
                and learned_topk_router
                and natural_count < recipe["target_sample_count"]
            )
            if recovery_required:
                if not isinstance(recovery, dict):
                    raise RuntimeError(
                        "EXL3 under-covered learned-router capture lacks recovery evidence for "
                        f"`{named_module.full_name}`"
                    )
                validate_zero_route_recovery(
                    recovery,
                    identity=identity,
                    sample_count=sample_count,
                    family_join=family_join,
                    expected_authorization=authorization,
                )
                validate_route_evidence(
                    route_evidence,
                    identity=identity,
                    sample_count=natural_count,
                    allow_zero=natural_count == 0,
                )
            else:
                if recovery is not None:
                    raise RuntimeError(
                        "EXL3 sufficient natural capture was relabeled as recovery for "
                        f"`{named_module.full_name}`"
                    )
                validate_route_evidence(
                    route_evidence,
                    identity=identity,
                    sample_count=sample_count,
                )

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        """Builds the capture task and resolved EXL3 config for one module."""

        del kwargs

        module_qcfg = clone_exllamav3_config_for_module(
            self.qcfg, module.full_name, lm_head_name=getattr(self, "lm_head_name", "lm_head"),
        )
        if module_qcfg is None:
            return
        # The fallback is honoured for starved modules at quantization time
        # (#4995); EXL3 used to discard it here. An explicitly passed fallback
        # wins over the (deep-copied) module config.
        resolved_fallback = (
            fallback
            if fallback is not None
            else getattr(module_qcfg, "fallback", None)
        )

        in_features, out_features = _resolve_linear_shape(module)
        validate_exl3_quantization_geometry(
            in_features,
            out_features,
            label=f"EXL3 projection `{module.full_name}`",
        )

        capture_qcfg = GPTQConfig(
            # This GPTQ object captures the Hessian. The EXL3 packer uses
            # the precise rate from module_qcfg when quantization starts.
            bits=max(2, int(module_qcfg.runtime_bits)),
            group_size=-1,
            desc_act=False,
            sym=True,
            # This short-lived config owns only the in-memory Hessian capture
            # for one projection. Enabling the generic completed-module
            # offloader creates one unused TemporaryDirectory per projection
            # (768 per DeepSeek V4 MoE block) and repeats that setup every
            # layer. The enclosing EXL3 config remains responsible for actual
            # module offload through its explicitly configured shared path.
            offload=OffloadConfig(enabled=False),
            placement=module_qcfg.placement,
            pack_dtype=module_qcfg.pack_dtype,
            act_group_aware=False,
        )

        task = GPTQ(module=module, qcfg=capture_qcfg)
        task.expected_nsamples = getattr(self, "total_calibration_tokens", None)
        task.quantizer.configure(perchannel=True)
        # ``capture`` keeps every batch, so sample counts, route evidence and the
        # final solve are the same with and without `BestOf`. The held-out
        # batches are captured a second time on their own.
        task.exl3_held_out = None
        task.exl3_held_out_check = None
        if isinstance(module_qcfg.solver, BestOf):
            self._require_best_of_support(module_qcfg.solver, module.full_name)
            task.exl3_held_out = GPTQ(module=module, qcfg=capture_qcfg)
            task.exl3_held_out_check = module_qcfg.solver.check

        self.tasks[module.name] = {
            "capture": task,
            "qcfg": module_qcfg,
            "fallback": resolved_fallback,
        }

    def _require_best_of_support(self, solver: BestOf, module_full_name: str) -> None:
        """Reject `BestOf` before calibration when nothing could be held out."""

        batches = int(getattr(self, "num_batches", 0) or 0)
        if batches < solver.check.every:
            raise ValueError(
                f"EXL3 `BestOf` for `{module_full_name}` holds out one calibration batch in "
                f"{solver.check.every}, but this run has {batches}. Provide more batches (or a "
                "smaller `batch_size`), raise `HeldOut(fraction=...)`, or set one `LDLQSolverConfig`."
            )
        provenance = self._ledger_provenance()
        if (
            self._projection_checkpoint_store_for_run(provenance) is not None
            or self._capture_frontier_store_for_run(provenance) is not None
            or get_kernel_config().exl3_capture_batch_spool
        ):
            # Those stores restore the full Hessian without replaying batches,
            # so a resumed run would have no held-out part.
            raise ValueError(
                f"EXL3 `BestOf` for `{module_full_name}` cannot run with EXL3 projection or "
                "capture checkpoints: they do not store the held-out Hessian."
            )

    def is_skipped(self, module: NamedModule) -> bool:
        """Reports whether preprocessing omitted this module from EXL3 work."""

        return self.tasks.get(module.name, False) is False

    def bind_moe_quant_devices(self, devices) -> None:
        """Record the looper's resolved routed-expert quantization pool (#5093)."""

        self.moe_quant_devices = [torch.device(device) for device in devices]

    def has_captured_input_ids(self, name: str) -> bool:
        """Report live or lazily restored calibration coverage."""

        task = self.tasks.get(name)
        if not isinstance(task, dict):
            return False
        capture = task.get("capture")
        return bool(getattr(capture, "nsamples", 0) > 0)

    def pre_process_fwd_hook(
        self, name: str
    ) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Returns the forward hook that feeds captured batches into the EXL3 task."""

        if self.shared_input_leader(name) is not None:
            def skip(module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                """Follower of a shared-input group: the leader collects this Hessian."""

                active_batch_capture = getattr(
                    self, "_active_natural_route_capture", None
                )
                if active_batch_capture is not None:
                    active_batch_capture.capture_expert_input(name, inp[0].data)
                del module, inp, out
            return skip

        def tmp(module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            """Records one activation batch for the EXL3 capture task."""

            capture = self.tasks[name]["capture"]
            batch_idx = self.current_batch_index()
            active_batch_capture = getattr(
                self, "_active_natural_route_capture", None
            )
            if active_batch_capture is not None:
                active_batch_capture.capture_expert_input(name, inp[0].data)
            rows = self.calibration_rows(inp[0].data)
            capture.add_batch(rows, out.data, batch_index=batch_idx)
            held_out = getattr(capture, "exl3_held_out", None)
            if held_out is not None:
                if batch_idx is None:
                    raise RuntimeError(
                        f"EXL3 `BestOf` cannot place an unnumbered calibration batch for `{name}`."
                    )
                if capture.exl3_held_out_check.holds_out(batch_idx):
                    held_out.add_batch(rows, out.data, batch_index=batch_idx)
            del inp, out

        return tmp

    # -- shared-input Hessian dedup ----------------------------------------

    def begin_shared_input_capture(
        self,
        model,
        subset_names,
        is_lm_head_module: bool = False,
    ):
        """Bind each routed expert's accumulator before its subset captures.

        The looper sets ``preferred_quant_device`` in ``build_subset_plan``,
        after ``preprocess`` has created the capture tasks, so ownership is
        bound here. A run without an explicit MoE strategy has no placement;
        keep the #5093 pool-order fallback there.
        """

        subset_names = list(subset_names)
        for name in subset_names:
            entry = self.tasks.get(name)
            if not isinstance(entry, dict):
                continue
            capture = entry.get("capture")
            module = getattr(capture, "_named_module", None)
            if capture is None or module is None:
                continue
            if not getattr(module, "moe_enabled", False):
                continue
            if capture.hessian_accumulator_device is not None:
                continue
            preferred_device = module.state.get("preferred_quant_device")
            if preferred_device is not None:
                self._set_capture_owner(capture, torch.device(preferred_device))
                continue
            identity = self._routed_expert_identity(module.full_name)
            devices = routed_expert_owner_devices(
                self.qcfg, getattr(self, "moe_quant_devices", None)
            )
            if identity is not None and devices:
                self._set_capture_owner(
                    capture, devices[identity["expert"] % len(devices)]
                )
        return super().begin_shared_input_capture(
            model, subset_names, is_lm_head_module
        )

    @staticmethod
    def _set_capture_owner(capture: GPTQ, device: torch.device) -> None:
        """Bind a projection's Hessian accumulators to one device."""

        capture.set_hessian_accumulator_device(device)
        held_out = getattr(capture, "exl3_held_out", None)
        if held_out is not None:
            held_out.set_hessian_accumulator_device(device)

    def _shared_input_task(self, name: str):
        entry = self.tasks.get(name)
        if not isinstance(entry, dict):
            return None
        return entry.get("capture")

    def _shared_input_task_enabled(self, capture: GPTQ) -> bool:
        if capture is None:
            return False
        if not getattr(capture, "_hessian_capture_enabled", True):
            return False
        return not capture.hessian_is_shared

    def _shared_input_task_adopt(self, follower: GPTQ, leader: GPTQ) -> None:
        # EXL3 only reads the finalized Hessian; it never calls GPTQ.quantize,
        # which is what forces GPTQ's shared-input followers to keep a private
        # copy. Sharing the ref-counted accumulator is the zero-copy path.
        follower.share_hessian_state_from(leader)
        if getattr(follower, "exl3_held_out", None) is not None:
            follower.exl3_held_out.share_hessian_state_from(leader.exl3_held_out)

    def _shared_input_task_signature(self, capture: GPTQ):
        if type(capture) is not GPTQ:
            return None
        hessian = capture.qcfg.hessian
        return (
            "gptq",
            int(capture.columns),
            str(hessian.staging_dtype),
            hessian.chunk_size,
            hessian.chunk_bytes,
            # Only projections that hold out the same batches can share.
            getattr(capture, "exl3_held_out_check", None),
        )

    def _is_lm_head(self, module: NamedModule) -> bool:
        """Returns whether the named module corresponds to the model lm_head."""

        return module.full_name == self.lm_head_name

    def _target_bits(self, module: NamedModule, module_qcfg: EXL3Config) -> int | float:
        """Chooses lm_head-specific bitwidth overrides when configured."""

        if self._is_lm_head(module) and module_qcfg.head_bits is not None:
            return module_qcfg.head_bits
        return module_qcfg.runtime_bits

    def _build_quant_args(
        self,
        module: NamedModule,
        module_qcfg: EXL3Config,
        device: torch.device,
        solver: Optional[LDLQSolverConfig] = None,
    ) -> Dict[str, object]:
        """Builds the argument bundle passed into the EXL3 quantizer."""

        return build_exl3_quant_args(
            module_qcfg,
            bits=self._target_bits(module, module_qcfg),
            device=device,
            solver=solver,
        )

    def _choose_solver(
        self,
        module: NamedModule,
        module_qcfg: EXL3Config,
        capture: GPTQ,
        *,
        hessian: torch.Tensor,
        weight: torch.Tensor,
        fallback_reason: Optional[str],
    ) -> tuple[LDLQSolverConfig, dict[str, Any]]:
        """Resolve `BestOf` for one projection; return the winner and the scores.

        ``hessian`` is the raw ``X^T X`` over every batch, on the solve device.
        """

        best_of: BestOf = module_qcfg.solver
        held_out = capture.exl3_held_out
        total_count = int(capture.nsamples)
        held_out_count = int(held_out.nsamples)
        if fallback_reason is not None or not 0 < held_out_count < total_count:
            # A starved module, or a routed expert whose rows all landed on one
            # side of the split. There is nothing to compare, so say so.
            log.warn(
                f"EXL3: `{module.full_name}` has no usable held-out rows "
                f"({held_out_count} of {total_count}); using the first `BestOf` candidate."
            )
            return best_of.candidates[0], {"scores": None, "held_out_rows": held_out_count}

        held_out_hessian = prepare_exl3_hessian(
            held_out, target_device=hessian.device, module_full_name=module.full_name
        )

        def solve(candidate: LDLQSolverConfig, fitted: torch.Tensor) -> torch.Tensor:
            weight_q, _, _ = quantize_exl3(
                weight=weight.clone(),
                H_data={
                    "H": fitted,
                    "count": total_count - held_out_count,
                    "single_use": True,
                    "finalized": False,
                },
                quant_args=self._build_quant_args(
                    module, module_qcfg, hessian.device, solver=candidate
                ),
                return_weight_q=True,
            )
            return weight_q

        winner, scores = choose_exl3_solver(
            best_of, weight=weight, total=hessian, held_out=held_out_hessian, solve=solve
        )
        # The per-module table cuts its last column at normal terminal widths.
        errors = ", ".join(
            f"damping={candidate.damping:g} seed={candidate.seed}: {score:.6g}"
            for candidate, score in zip(best_of.candidates, scores)
        )
        log.info(
            f"EXL3: `{module.full_name}` `BestOf` chose damping={winner.damping:g} "
            f"seed={winner.seed}; held-out errors: {errors}"
        )
        return winner, {
            "scores": [
                {**candidate.to_dict(), "held_out_error": score}
                for candidate, score in zip(best_of.candidates, scores)
            ],
            "held_out_rows": held_out_count,
        }

    def _quant_input_weight(self, capture: GPTQ, device: torch.device) -> torch.Tensor:
        """Exports the captured dense weight in EXL3's padded quantizer layout.

        The quantizer expects ``(in_features, stored_out_features)`` with a
        128-aligned output width. The extra output columns are zero and are
        cropped by ``ExllamaV3Linear.forward`` after reconstruction.
        """

        normalized = capture.clone_module(copy=True, device=device)
        weight = normalized.t().contiguous().to(torch.float32)
        in_features, out_features = int(weight.shape[0]), int(weight.shape[1])
        named_module = getattr(capture, "_named_module", None)
        label = (
            f"EXL3 projection `{named_module.full_name}`"
            if isinstance(named_module, NamedModule)
            else "EXL3 projection"
        )
        stored_outputs = validate_exl3_quantization_geometry(
            in_features,
            out_features,
            label=label,
        )
        if stored_outputs == out_features:
            return weight
        padded = torch.zeros(
            (in_features, stored_outputs),
            dtype=weight.dtype,
            device=weight.device,
        )
        padded[:, :out_features].copy_(weight)
        del weight
        return padded

    def _restore_module_weight(
        self, module: NamedModule, quantized_weight: torch.Tensor
    ) -> torch.Tensor:
        """Reshapes the EXL3 output weight back into the wrapped module layout."""

        target = module.module if isinstance(module, NamedModule) else module

        if isinstance(target, Conv1D):
            stored = quantized_weight
            if stored.shape[1] > target.weight.shape[1]:
                stored = stored[:, : target.weight.shape[1]]
            return stored.contiguous().view_as(target.weight.data)

        if isinstance(target, (torch.nn.Linear, _ConvNd)):
            stored = quantized_weight
            if stored.shape[1] > target.weight.shape[0]:
                stored = stored[:, : target.weight.shape[0]]
            return stored.t().contiguous().view_as(target.weight.data)

        raise NotImplementedError(
            f"Unsupported EXL3 module type: {target.__class__.__name__}"
        )

    def _stage_runtime_weight(
        self,
        *,
        module: NamedModule,
        out_tensors: dict[str, torch.Tensor],
        target_device: torch.device,
    ) -> None:
        """Drop the dense source and defer reconstruction until layer replay.

        ``process()`` has already started streaming the packed result to the
        module's CPU state and, when configured, committed the same tensors to
        the projection checkpoint.  Reconstructing every result here makes one
        complete dense expert family accumulate either on CUDA or in host RAM
        while Hessian/capture state is still live.  A META placeholder retains
        only shape and dtype; the replay preparation hook reconstructs directly
        onto the final balanced forward device after quantization has released
        the Hessians.
        """

        del target_device
        required = {"trellis", "suh", "svh"}
        if not required.issubset(out_tensors):
            raise RuntimeError(
                f"EXL3 packed result is incomplete for `{module.full_name}`"
            )
        target = module.module
        weight = target.weight
        marker = {
            "dtype": str(weight.dtype),
            "shape": list(weight.shape),
            "requires_grad": bool(weight.requires_grad),
        }
        placeholder = torch.nn.Parameter(
            torch.empty(tuple(weight.shape), dtype=weight.dtype, device="meta"),
            requires_grad=weight.requires_grad,
        )
        with parent_module_lock(module.full_name):
            target.weight = placeholder
            module.state[_DEFERRED_RUNTIME_WEIGHT_STATE] = marker
        module.state.pop("quant_source_module", None)
        # Record the projection so a run that never reaches the next replay can
        # still publish it. The mapping is keyed by full name because the
        # placeholder outlives this subset's `NamedModule` wrapper.
        with self._deferred_runtime_guard():
            self._deferred_runtime_registry()[module.full_name] = module

    def prepare_runtime_weight_for_forward(
        self,
        *,
        module: NamedModule,
        target_device: torch.device | str,
    ) -> torch.nn.Module | None:
        """Materialize one deferred dense EXL3 replay weight on its final GPU."""

        marker = module.state.get(_DEFERRED_RUNTIME_WEIGHT_STATE)
        if marker is None:
            return None
        if not isinstance(marker, dict):
            raise RuntimeError(
                f"EXL3 deferred replay marker is malformed for `{module.full_name}`"
            )
        target = module.module
        if not getattr(target.weight, "is_meta", False):
            raise RuntimeError(
                f"EXL3 deferred replay weight is unexpectedly materialized for "
                f"`{module.full_name}`"
            )
        if marker.get("shape") != list(target.weight.shape) or marker.get(
            "dtype"
        ) != str(target.weight.dtype):
            raise RuntimeError(
                f"EXL3 deferred replay geometry changed for `{module.full_name}`"
            )

        module.stream_sync()
        packed_names = ("trellis", "suh", "svh", "su", "sv", *EXL3_CODEBOOK_MARKERS)
        packed = {
            name: module.state[name]
            for name in packed_names
            if isinstance(module.state.get(name), torch.Tensor)
        }
        if not {"trellis", "suh", "svh"}.issubset(packed):
            raise RuntimeError(
                f"EXL3 deferred replay tensors are incomplete for `{module.full_name}`"
            )

        target_device = torch.device(target_device)
        with self._distributed_local_quant_lock(target_device):
            runtime_weight = reconstruct_exl3_tensors(
                packed,
                device=target_device,
                dtype=target.weight.dtype,
            )
            restored_weight = self._restore_module_weight(module, runtime_weight)
            replay_weight = torch.nn.Parameter(
                restored_weight,
                requires_grad=bool(marker.get("requires_grad", False)),
            )
            with parent_module_lock(module.full_name):
                target.weight = replay_weight
                module.state.pop(_DEFERRED_RUNTIME_WEIGHT_STATE, None)
            with self._deferred_runtime_guard():
                self._deferred_runtime_registry().pop(module.full_name, None)
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            del runtime_weight, restored_weight
        return target

    def prepare_layer_post_quantize(
        self,
        *,
        model: BaseQModel,
        layer_module: Module,
        layer_index: int,
        processed_modules: Dict[str, NamedModule],
        is_lm_head_module: bool,
    ) -> None:
        """Retire deferred META weights when a layer needs no final replay.

        EXL3 drops each dense source weight after packing and reconstructs it
        only for propagation replay. The terminal decoder layer has no next
        layer, so reconstructing its complete dense expert family would waste
        substantial memory and compute. Replace only those authenticated META
        placeholders with zero-sized CPU sentinels; ``submodule_finalize``
        immediately swaps each owner for its packed EXL3 module.
        """

        del model, layer_module, layer_index, is_lm_head_module
        for module in processed_modules.values():
            if not isinstance(module, NamedModule):
                continue
            marker = module.state.get(_DEFERRED_RUNTIME_WEIGHT_STATE)
            if marker is None:
                continue
            if not isinstance(marker, dict):
                raise RuntimeError(
                    f"EXL3 deferred replay marker is malformed for `{module.full_name}`"
                )
            target = module.module
            weight = getattr(target, "weight", None)
            if not isinstance(weight, torch.Tensor) or not weight.is_meta:
                raise RuntimeError(
                    "EXL3 terminal finalization expected a deferred META weight for "
                    f"`{module.full_name}`"
                )
            if marker.get("shape") != list(weight.shape) or marker.get(
                "dtype"
            ) != str(weight.dtype):
                raise RuntimeError(
                    f"EXL3 deferred replay geometry changed for `{module.full_name}`"
                )
            sentinel = torch.nn.Parameter(
                torch.empty(0, dtype=weight.dtype, device="cpu"),
                requires_grad=bool(marker.get("requires_grad", False)),
            )
            with parent_module_lock(module.full_name):
                target.weight = sentinel
                module.state[_DEFERRED_FINALIZE_WEIGHT_STATE] = marker
                module.state.pop(_DEFERRED_RUNTIME_WEIGHT_STATE, None)
            # ``submodule_finalize`` retires this projection next, so recovery
            # must not publish it a second time.
            with self._deferred_runtime_guard():
                self._deferred_runtime_registry().pop(module.full_name, None)

    def _log_calibration_fallback(
        self,
        module: NamedModule,
        capture: GPTQ,
        fallback: Any,
        reason: str,
    ) -> None:
        """Report a starved module the way GPTQ's fallback path does (#4995)."""

        strategy = resolve_fallback_strategy(fallback)
        threshold, _ = resolve_threshold(
            fallback, getattr(capture, "expected_nsamples", None)
        )
        if reason == "zero_samples":
            log.warn(
                "EXL3: Module `%s` -> no calibration samples reached this module; "
                "quantizing with a data-free proxy Hessian (EXL3's uncalibrated, "
                "RTN-equivalent grid) instead of quantizing a zero Hessian.",
                module.full_name,
            )
        else:
            log.warn(
                "EXL3: Module `%s` -> %d calibration samples are below the configured "
                "fallback threshold; quantizing with a data-free proxy Hessian "
                "(EXL3's uncalibrated, RTN-equivalent grid).",
                module.full_name,
                int(getattr(capture, "nsamples", 0) or 0),
            )
        if threshold is None:
            log.warn(
                "EXL3: Module `%s` -> `EXL3Config.fallback` disables the threshold "
                "fallback, but a zero-sample module cannot use a captured Hessian. "
                "Remedies: %s.",
                module.full_name,
                "; ".join(_EXL3_STARVED_MODULE_REMEDIES),
            )
        if strategy is not FallbackStrategy.RTN:
            log.warn(
                "EXL3: Module `%s` -> the configured `%s` fallback strategy has no "
                "data-free EXL3 equivalent; the RTN-equivalent proxy grid is used.",
                module.full_name,
                strategy.value,
            )

    def _hessian_for_module(
        self,
        module: NamedModule,
        capture: GPTQ,
        task_entry: dict[str, Any],
        staging_device: torch.device,
    ) -> tuple[torch.Tensor, Optional[str]]:
        """Prepare a projection's Hessian, honouring the starved-module fallback.

        Returns the Hessian and the fallback reason (``None`` for a calibrated
        projection). The reason decides the ``count`` handed to EXL3 and the
        Hessian-metric contract the packed result must satisfy (#4995).
        """

        fallback = task_entry.get("fallback")
        expected_nsamples = getattr(capture, "expected_nsamples", None)
        fallback_reason = resolve_exl3_hessian_fallback(
            capture,
            fallback=fallback,
            expected_nsamples=expected_nsamples,
        )
        if fallback_reason is not None:
            self._log_calibration_fallback(module, capture, fallback, fallback_reason)
        hessian = prepare_exl3_hessian(
            capture,
            target_device=staging_device,
            module_full_name=module.full_name,
            fallback=fallback,
            expected_nsamples=expected_nsamples,
        )
        return hessian, fallback_reason

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        """Quantize and stage one projection on its device."""

        del subset, previous_subset, subset_index, subset_total

        provenance = self._ledger_provenance()
        base_title = f"Quantizing {module.name} in layer"
        self.draw_progress(base_title)

        task_entry = self.tasks[module.name]
        capture: GPTQ = task_entry["capture"]
        module_qcfg: EXL3Config = task_entry["qcfg"]

        target_device = torch.device(device or get_device(module.module))
        if target_device.type != "cuda":
            raise ValueError("EXL3 quantization requires CUDA/HIP execution.")

        restored_frontier = task_entry.get("capture_frontier_record") is not None
        accumulator_device = getattr(capture, "hessian_accumulator_device", None)
        staging_device = (
            torch.device("cpu")
            if restored_frontier
            else (accumulator_device or target_device)
        )
        self._hydrate_capture_frontier(
            task_entry=task_entry,
            capture=capture,
            target_device=staging_device,
        )
        hessian, fallback_reason = self._hessian_for_module(
            module,
            capture,
            task_entry,
            staging_device,
        )
        solver = module_qcfg.solver
        solver_choice = None
        quant_args = self._build_quant_args(
            module,
            module_qcfg,
            target_device,
            # `BestOf` is resolved below, once the Hessian is on the device.
            solver=solver.candidates[0] if isinstance(solver, BestOf) else solver,
        )
        input_weight = self._quant_input_weight(capture, staging_device)
        checkpoint_store = self._projection_checkpoint_store_for_run(provenance)
        checkpoint_request = None
        checkpoint_result = None
        checkpoint_hit = False
        if checkpoint_store is not None:
            family_join = (
                provenance.get("family_join")
                if isinstance(provenance, dict)
                else None
            )
            quantizer_contract = {
                "bits": quant_args["K"],
                "codebook": module_qcfg.codebook,
                "apply_out_scales": quant_args["apply_out_scales"],
                "sigma_reg": float(quant_args["sigma_reg"]),
                "seed": int(quant_args["seed"]),
                "hessian_capture": EXL3_HESSIAN_CAPTURE_CONTRACT,
                "hessian_numerical": EXL3_HESSIAN_NUMERICAL_CONTRACT,
                "hessian_symmetry": EXL3_HESSIAN_SYMMETRY_CONTRACT,
            }
            if module_qcfg.scale_solver != GoldenSectionScaleSolverConfig():
                # Named only when changed, so existing checkpoints still match.
                quantizer_contract["scale_search"] = list(quant_args["scale_search"])
            checkpoint_request = build_projection_request(
                module_full_name=module.full_name,
                layer_index=module.layer_index,
                input_weight=input_weight,
                hessian=hessian,
                sample_count=capture.nsamples,
                quantizer_contract=quantizer_contract,
                family_join=family_join,
                route_evidence=task_entry.get("route_evidence"),
                zero_route_recovery=task_entry.get("zero_route_recovery"),
                uncalibrated=fallback_reason is not None,
            )
            checkpoint_store.reserve_module_request(checkpoint_request)
            loaded_checkpoint = checkpoint_store.load(checkpoint_request)
        else:
            loaded_checkpoint = None

        if loaded_checkpoint is None:
            wait_started = time.perf_counter()
            # EXL3 caches trellis scratch tensors and a quantization stream
            # per physical device.  The device worker pool may contain
            # several host workers for staging/transport overlap, but two
            # quantize_exl3 calls on the same GPU would alias that scratch
            # state.  Serialize the device-local kernel region; different GPUs
            # retain their independent locks and still execute concurrently.
            quant_lock = self._distributed_local_quant_lock(target_device)
            with quant_lock:
                if hessian.device != target_device:
                    hessian = hessian.to(
                        device=target_device,
                        dtype=torch.float32,
                        non_blocking=False,
                        copy=True,
                    )
                if input_weight.device != target_device:
                    input_weight = input_weight.to(
                        device=target_device,
                        dtype=torch.float32,
                        non_blocking=False,
                        copy=True,
                    )
                torch.cuda.synchronize(target_device)
                if isinstance(solver, BestOf):
                    solver, solver_choice = self._choose_solver(
                        module,
                        module_qcfg,
                        capture,
                        hessian=hessian,
                        weight=input_weight,
                        fallback_reason=fallback_reason,
                    )
                    quant_args = self._build_quant_args(
                        module, module_qcfg, target_device, solver=solver
                    )
                h_data = {
                    "H": hessian,
                    # A starved module is quantized against the data-free
                    # proxy with count=0, which selects EXL3's uncalibrated
                    # `fallback_quant` path (#4995).
                    "count": exl3_hessian_count(capture, fallback_reason),
                    "single_use": True,
                    "finalized": False,
                }
                quant_started = time.perf_counter()
                try:
                    _weight_q, proxy_err, out_tensors = quantize_exl3(
                        weight=input_weight,
                        H_data=h_data,
                        quant_args=quant_args,
                        return_weight_q=False,
                    )
                except Exception as error:
                    raise RuntimeError(
                        exl3_quantization_failure_message(
                            error=error,
                            module_full_name=module.full_name,
                            request_sha256=(
                                checkpoint_request.get("request_sha256")
                                if checkpoint_request is not None
                                else None
                            ),
                            hessian=hessian,
                            sample_count=capture.nsamples,
                            sigma_reg=float(quant_args["sigma_reg"]),
                        )
                    ) from error
                del _weight_q
                duration = time.perf_counter() - quant_started
            device_names = [str(device) for device in quant_args["devices"]]
            quantizer_metrics = quant_args.get("error_metrics")
            execution_result = {
                "kind": "coordinator",
                "coordinator_quant_lock_wait_seconds": quant_started - wait_started,
            }
            if not isinstance(quantizer_metrics, dict):
                raise RuntimeError(
                    f"EXL3 quantizer returned no structured error metrics for `{module.full_name}`."
                )
            try:
                validate_exl3_hessian_metrics(
                    quantizer_metrics,
                    sample_count=capture.nsamples,
                    sigma_reg=float(quant_args["sigma_reg"]),
                    uncalibrated=fallback_reason is not None,
                )
            except RuntimeError as error:
                raise RuntimeError(
                    f"{error} for `{module.full_name}`"
                ) from error
            if isinstance(proxy_err, torch.Tensor):
                proxy_err = proxy_err.item()
            checkpoint_result = {
                "duration_seconds": duration,
                "proxy_error": proxy_err,
                "device_names": device_names,
                "quantizer_metrics": quantizer_metrics,
                # Part of the stored result schema; only the removed remote
                # workers ever set it.
                "execution_contract": None,
                "execution_result": execution_result,
            }
            if checkpoint_store is not None:
                checkpoint_store.commit(
                    checkpoint_request,
                    out_tensors,
                    checkpoint_result,
                )
        else:
            out_tensors, checkpoint_result = loaded_checkpoint
            duration = checkpoint_result.get("duration_seconds")
            proxy_err = checkpoint_result.get("proxy_error")
            device_names = checkpoint_result.get("device_names")
            quantizer_metrics = checkpoint_result.get("quantizer_metrics")
            execution_result = checkpoint_result.get("execution_result")
            # Results committed before the error ledger was removed also carry
            # a "ledger_record"; nothing reads it, so those checkpoints still hit.
            if (
                not isinstance(duration, (int, float))
                or isinstance(duration, bool)
                or not isinstance(device_names, list)
                or not all(isinstance(value, str) for value in device_names)
                or not isinstance(quantizer_metrics, dict)
                or checkpoint_result.get("execution_contract") is not None
            ):
                raise ValueError("EXL3 projection checkpoint result is malformed")
            checkpoint_hit = True

        stream_payload = dict(out_tensors)
        if module.bias is not None:
            stream_payload["bias"] = module.bias.detach()
        module.stream_state_payload_to_cpu(stream_payload)

        self._stage_runtime_weight(
            module=module,
            out_tensors=out_tensors,
            target_device=target_device,
        )

        workspace_summary = getattr(capture, "_borrow_workspace_last_summary", None)
        workspace_totals = getattr(capture, "_borrow_workspace_totals", None)

        extra = {
            PROCESS_USED_MEMORY: self.device_memory_report(),
            QUANT_LOG_LOSS_KIND: quantizer_metrics["reported_metric_kind"],
            # The writer and the DS4 MTP attach check that every module named
            # here was packed before publication.
            "exl3_module": module.full_name,
            "exl3_projection_checkpoint": (
                checkpoint_request.get("request_sha256")
                if checkpoint_request is not None
                else None
            ),
            "exl3_projection_checkpoint_hit": checkpoint_hit,
            "exl3_execution_result": execution_result,
        }
        if solver_choice is not None:
            extra["exl3_solver"] = {**solver.to_dict(), **solver_choice}

        if workspace_summary:
            requests = int(workspace_summary.get("requests", 0) or 0)
            if requests:
                hit_rate = float(workspace_summary.get("hit_rate", 0.0) or 0.0)
                chunk_rows = workspace_summary.get("chunk_rows")
                extra["workspace_cache_requests"] = str(requests)
                extra["workspace_cache_hit_rate"] = f"{hit_rate:.1%}"
                extra["workspace_stage_dtype"] = workspace_summary.get(
                    "staging_dtype", ""
                )
                if chunk_rows is not None:
                    extra["workspace_chunk_rows"] = str(chunk_rows)
        if workspace_totals:
            total_requests = int(workspace_totals.get("requests", 0) or 0)
            if total_requests:
                cumulative_hit_rate = (
                    float(workspace_totals.get("materialized_hits", 0) or 0.0)
                    / total_requests
                )
                extra["workspace_total_requests"] = str(total_requests)
                extra["workspace_total_hit_rate"] = f"{cumulative_hit_rate:.1%}"

        stat = self.record_stat_row(
            module,
            loss=proxy_err,
            nsamples=capture.nsamples,
            damp=f"{quant_args['sigma_reg']:.5f}",
            duration=duration,
            extra=extra,
        )

        held_out = getattr(capture, "exl3_held_out", None)
        if held_out is not None:
            held_out.free()
        capture.free()
        del input_weight, out_tensors, stream_payload
        return stat

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Builds and installs the ExLlamaV3 module from the staged tensors."""

        del kwargs

        module.stream_sync()

        finalize_marker = module.state.pop(_DEFERRED_FINALIZE_WEIGHT_STATE, None)
        if finalize_marker is not None:
            weight = getattr(module.module, "weight", None)
            if (
                not isinstance(finalize_marker, dict)
                or not isinstance(weight, torch.Tensor)
                or weight.device.type != "cpu"
                or weight.numel() != 0
                or str(weight.dtype) != finalize_marker.get("dtype")
            ):
                raise RuntimeError(
                    "EXL3 terminal finalize sentinel is invalid for "
                    f"`{module.full_name}`"
                )

        tensors: Dict[str, torch.Tensor] = {}
        with self._stats_lock:
            module.state.pop("w", None)
            for tensor_name in (
                "trellis",
                "suh",
                "svh",
                "su",
                "sv",
                "bias",
                *EXL3_CODEBOOK_MARKERS,
            ):
                tensor = module.state.pop(tensor_name, None)
                if tensor is not None:
                    tensors[tensor_name] = tensor.clone()

        parent_key = getattr(module, "full_name", getattr(module, "name", None))
        with parent_module_lock(parent_key):
            create_exllamav3_module(
                module_root=model.model,
                name=module.full_name,
                submodule=module,
                tensors=tensors,
                kernel=resolve_kernel_config(self.qcfg),
            )

        module.unregister_parameter("weight")
        if getattr(module, "bias", None) is not None:
            module.unregister_parameter("bias")
        with self._deferred_runtime_guard():
            self._deferred_runtime_registry().pop(module.full_name, None)

    def finalize(self, model: BaseQModel, **kwargs):
        """Marks the model as EXL3-quantized and runs shared finalization logic."""

        model.quantized = True
        model.quantize_config.method = METHOD.EXL3
        model.quantize_config.format = FORMAT.EXL3
        model.qlinear_kernel = ExllamaV3Linear
        super().finalize(model=model, **kwargs)

    def finalize_deferred_runtime_weights(self, model: BaseQModel) -> None:
        """Publish packed projections whose replay weight a stop left deferred.

        ``_stage_runtime_weight`` replaces each packed projection's dense weight
        with a META placeholder and records the module here. Only the next
        layer replay (``prepare_runtime_weight_for_forward``) rebuilt the dense
        weight, so a stop at ``quant_complete`` -- or any exception or Ctrl-C
        between a packed subset and the next replay -- left the in-flight
        layer's projections on META and the session model could not forward
        (#5083). ``offload_to_disk=True`` happened to escape because its layer
        shells are restored from the checkpoint instead.

        Install the packed ``ExllamaV3Linear`` for those modules, exactly as
        ``submodule_finalize`` does on the success path. That reuses the packed
        trellis already staged in ``NamedModule.state``, so it adds no dense
        copy, and it is what a completed run leaves for a processor whose
        layers are finalized. Each module is independent: one failure is logged
        and the rest still run.
        """

        with self._deferred_runtime_guard():
            registry = self._deferred_runtime_registry()
            pending = list(registry.values())
            registry.clear()
        for module in pending:
            try:
                self._publish_deferred_runtime_module(module=module, model=model)
            except Exception:
                log.warning(
                    "EXL3: failed to publish the deferred runtime weight of `%s` "
                    "while recovering a cancelled or failed run",
                    getattr(module, "full_name", getattr(module, "name", "?")),
                    exc_info=True,
                )

    def _deferred_runtime_guard(self) -> threading.Lock:
        """Return the registry lock, creating it for ``__new__``-built fixtures.

        ``EXL3Processor.__new__`` tests drive ``process()`` without ``__init__``;
        a missing registry must not make the staging path fail.
        """

        lock = getattr(self, "_deferred_runtime_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._deferred_runtime_lock = lock
        return lock

    def _deferred_runtime_registry(self) -> dict[str, NamedModule]:
        """Return the deferred-weight registry, creating it on first use."""

        registry = getattr(self, "_deferred_runtime_modules", None)
        if registry is None:
            registry = {}
            self._deferred_runtime_modules = registry
        return registry

    def _publish_deferred_runtime_module(
        self, *, module: NamedModule, model: BaseQModel
    ) -> None:
        """Install one deferred projection's packed module in the model tree."""

        if module.state.get(_DEFERRED_RUNTIME_WEIGHT_STATE) is None:
            return
        weight = getattr(module.module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            module.state.pop(_DEFERRED_RUNTIME_WEIGHT_STATE, None)
            return
        if not weight.is_meta:
            # The next replay published the dense replay weight already.
            module.state.pop(_DEFERRED_RUNTIME_WEIGHT_STATE, None)
            return
        if module.state.get(_DEFERRED_FINALIZE_WEIGHT_STATE) is not None:
            # `prepare_layer_post_quantize` already retired this projection to
            # its terminal sentinel; its own finalize owns the publication.
            module.state.pop(_DEFERRED_RUNTIME_WEIGHT_STATE, None)
            return
        # ``submodule_finalize`` installs the packed module and consumes the
        # staged trellis/sign tensors, so no dense copy is retained.
        self.submodule_finalize(module, model)

    def release_run_workspace(self) -> None:
        """Drop the per-stream EXL3 tile scratch cached for this run."""

        with self._deferred_runtime_guard():
            self._deferred_runtime_registry().clear()
        clear_tile_workspace()

    calibration_dataset_owner = "EXL3Processor"

    def name(self) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "exl3"


__all__ = ["EXL3Processor", "clone_exllamav3_config_for_module"]
