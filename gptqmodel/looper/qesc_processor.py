# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager

import torch

from ..looper.gptq_processor import GPTQProcessor
from ..quantization.config import FORMAT, METHOD
from ..quantization.qesc import (
    find_routers,
    qesc_calibrate_router,
    validate_qesc_router,
)


class QESCProcessor(GPTQProcessor):
    """GPTQ expert quantization with EAC-MoE QESC router calibration.

    The processor inherits all GPTQ capture, packing and checkpoint behavior.
    It adds two lifecycle pieces: a pre-mutation teacher capture (performed by
    ``BaseQModel`` before this processor runs) and a dedicated serial replay
    that calibrates each router on all calibration batches before the
    routed-expert capture pass consumes the updated routing.
    """

    method = METHOD.QESC
    format = FORMAT.GPTQ
    supports_attention_sink_weight = False

    def __init__(self, *args, teacher_cache=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._qesc_teacher_cache = teacher_cache or {}
        self._qesc_captured_router_ids = set(self._qesc_teacher_cache)
        self._qesc_calibrated_routers = set()
        self._qesc_capture_suppressed = False

    def name(self) -> str:  # type: ignore[override]
        return "qesc"

    def _qesc_subset_has_routed_experts(self, subset) -> bool:
        for named in subset.values():
            state = getattr(named, "state", None)
            if isinstance(state, dict) and state.get("is_routed_expert"):
                return True
            if getattr(named, "full_name", "").find(".experts.") >= 0:
                return True
        return False

    def _qesc_valid_mask(self, inputs: torch.Tensor):
        from ..looper.loop_processor import active_padding_mask

        mask = active_padding_mask(self)
        if not torch.is_tensor(mask):
            return None
        flat = mask.reshape(-1).to(device=inputs.device, dtype=torch.bool)
        if flat.numel() != inputs.shape[0]:
            raise RuntimeError(
                "QESC router input row count does not match the active padding mask: "
                f"{inputs.shape[0]} vs {flat.numel()}."
            )
        return flat

    @staticmethod
    def _qesc_hidden_input(args, kwargs):
        if args and torch.is_tensor(args[0]):
            return args[0]
        for key in ("hidden_states", "x"):
            value = kwargs.get(key)
            if torch.is_tensor(value):
                return value
        raise RuntimeError("QESC router forward has no tensor hidden input.")

    def pre_process_fwd_hook(self, name: str):
        """Suppress Hessian capture during the dedicated router-calibration pass."""

        base_hook = super().pre_process_fwd_hook(name)
        if not callable(base_hook):
            return base_hook

        def hook(module, inputs, output):
            if self._qesc_capture_suppressed:
                return None
            return base_hook(module, inputs, output)

        return hook

    @staticmethod
    def _qesc_teacher_row_count(teacher: dict) -> int:
        if "top_values" in teacher:
            return teacher["top_values"].shape[0]
        return teacher["logits"].shape[0]

    def prepare_subset_forward_capture(
        self,
        *,
        layer_module,
        subset,
        run_forward_batches,
        shared_kv_cache_dict,
        reuse_kv,
    ):
        """Calibrate every router in this layer on all batches before expert capture.

        The routed-expert subset forward must run after the attention subset has
        been quantized. A dedicated serial forward pass with captures suppressed
        collects the router inputs for every batch; calibration then aggregates
        all non-padding rows before the real capture pass routes experts under
        the updated router.
        """

        del shared_kv_cache_dict, reuse_kv
        if not self._qesc_subset_has_routed_experts(subset):
            return

        routers = find_routers(layer_module)
        if not routers:
            raise RuntimeError(
                "QESC found a routed-expert subset but no router module in the layer."
            )

        pending = []
        for _, router in routers:
            router_id = id(router)
            if router_id in self._qesc_calibrated_routers:
                continue
            per_batch = self._qesc_teacher_cache.get(router_id)
            if not per_batch:
                raise RuntimeError(
                    "QESC router calibration is missing its teacher capture for "
                    f"{router.__class__.__name__}."
                )
            weight = getattr(router, "weight", None)
            if not isinstance(weight, torch.nn.Parameter) or weight.ndim != 2:
                raise RuntimeError("QESC router calibration requires a 2-D weight parameter.")
            validate_qesc_router(router)
            pending.append((router, router_id, per_batch))
        if not pending:
            return

        collected = {router_id: {} for _, router_id, _ in pending}
        handles = []

        def make_router_hook(router_id):
            def hook(_module, args, kwargs):
                batch_index = self.current_batch_index()
                if batch_index is None:
                    raise RuntimeError(
                        "QESC router calibration requires an active calibration batch index."
                    )
                hidden = self._qesc_hidden_input(args, kwargs)
                flat = hidden.reshape(-1, hidden.shape[-1])
                valid = self._qesc_valid_mask(flat)
                if valid is not None:
                    flat = flat[valid]
                per_router = collected[router_id]
                if batch_index in per_router:
                    raise RuntimeError(
                        "QESC router calibration observed the same router more than "
                        "once in a calibration batch."
                    )
                student_dtype = (
                    torch.float64 if hidden.dtype == torch.float64 else torch.float32
                )
                per_router[batch_index] = (
                    flat.detach().to(device="cpu", dtype=student_dtype).clone()
                )

            return hook

        for router, router_id, _ in pending:
            handles.append(
                router.register_forward_pre_hook(make_router_hook(router_id), with_kwargs=True)
            )

        self._qesc_capture_suppressed = True
        try:
            run_forward_batches(
                current_subset=subset,
                shared_kv_cache_dict={},
                need_outputs=False,
                reuse_kv=False,
                progress_pb=None,
                progress_title=None,
                progress_stage="QESC router calibration",
                force_serial=True,
                apply_moe_config=False,
            )
        finally:
            self._qesc_capture_suppressed = False
            for handle in handles:
                handle.remove()

        updates = []
        for router, router_id, per_batch in pending:
            student_rows = collected[router_id]
            if set(student_rows) != set(per_batch):
                raise RuntimeError(
                    "QESC router calibration observed a different batch set than "
                    "the teacher capture."
                )
            student_chunks = []
            for batch_index in sorted(per_batch):
                teacher = per_batch[batch_index]
                teacher_rows = self._qesc_teacher_row_count(teacher)
                student = student_rows[batch_index]
                if student.shape[0] != teacher_rows:
                    raise RuntimeError(
                        "QESC teacher/student row mismatch: "
                        f"{teacher_rows} vs {student.shape[0]}"
                    )
                student_chunks.append(student)

            if not student_chunks:
                raise RuntimeError("QESC router calibration received no calibration batches.")
            student_inputs = torch.cat(student_chunks, dim=0)
            first_teacher = per_batch[sorted(per_batch)[0]]
            if "top_values" in first_teacher:
                teacher_batch = {
                    "top_values": torch.cat(
                        [per_batch[index]["top_values"] for index in sorted(per_batch)],
                        dim=0,
                    ),
                    "top_indices": torch.cat(
                        [per_batch[index]["top_indices"] for index in sorted(per_batch)],
                        dim=0,
                    ),
                }
            else:
                teacher_batch = {
                    "logits": torch.cat(
                        [per_batch[index]["logits"] for index in sorted(per_batch)],
                        dim=0,
                    ),
                    "inputs": torch.cat(
                        [per_batch[index]["inputs"] for index in sorted(per_batch)],
                        dim=0,
                    ),
                }
            updated, _ = qesc_calibrate_router(
                teacher_batch.get("logits"),
                student_inputs,
                router.weight.detach(),
                top_k=int(self.qcfg.qesc_top_k),
                steps=int(self.qcfg.qesc_steps),
                variant=str(self.qcfg.qesc_variant),
                teacher_inputs=teacher_batch.get("inputs"),
                teacher_top_values=teacher_batch.get("top_values"),
                teacher_top_indices=teacher_batch.get("top_indices"),
            )
            updates.append((router, updated))

        with torch.no_grad():
            for router, updated in updates:
                router.weight.data.copy_(
                    updated.to(device=router.weight.device, dtype=router.weight.dtype)
                )
        for router, router_id, _ in pending:
            self._qesc_calibrated_routers.add(router_id)
            self._qesc_teacher_cache.pop(router_id, None)

    @contextmanager
    def subset_forward_capture_context(self, *, layer_module, subset):
        if self._qesc_subset_has_routed_experts(subset):
            routers = find_routers(layer_module)
            if not routers:
                raise RuntimeError(
                    "QESC found a routed-expert subset but no router module in the layer."
                )
            for _, router in routers:
                router_id = id(router)
                if router_id not in self._qesc_captured_router_ids:
                    raise RuntimeError(
                        "QESC router calibration has no teacher capture for "
                        f"{router.__class__.__name__}."
                    )
                if router_id not in self._qesc_calibrated_routers:
                    raise RuntimeError(
                        "QESC router calibration did not complete before the routed-expert "
                        "capture forward."
                    )
        yield

    def finalize(self, model, **kwargs):
        missing = self._qesc_captured_router_ids - self._qesc_calibrated_routers
        if missing:
            raise RuntimeError(
                "QESC router calibration did not run for every captured router "
                f"({len(missing)} of {len(self._qesc_captured_router_ids)} missing)."
            )
        self._qesc_teacher_cache.clear()
        super().finalize(model=model, **kwargs)


__all__ = ["QESCProcessor"]
