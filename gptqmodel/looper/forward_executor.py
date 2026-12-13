# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Forward execution logic for cached layer and subset batches."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from queue import SimpleQueue
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .. import DEVICE_THREAD_POOL
from ..nn_modules.hooked_linear import StopForward
from ..utils.logger import setup_logger
from ..utils.looper_helpers import (
    clone_module_for_devices,
    forward_batch_worker,
    move_nested_to_device,
    move_replay_kwarg_to_device,
    rehome_module_to_device,
    release_module_replicas,
    replay_keep_mask,
    select_forward_devices,
)
from ..utils.model import move_to, nested_move_to
from ..utils.torch import torch_sync
from .input_cache import CapturedAttentionMasks, DiskBackedLayerOutputWriter, spill_writer


if TYPE_CHECKING:  # pragma: no cover - imports for typing only
    from logbar.progress import ProgressBar

    from .loop_processor import LoopProcessor
    from .module_looper import ModuleLooper


def position_ids_for_batch(
    position_ids: Optional[Sequence[Optional[torch.Tensor]]],
    batch_index: int,
) -> Optional[torch.Tensor]:
    """Return one calibration batch's captured ``position_ids``, or ``None``.

    Capture keeps ``position_ids`` parallel to ``layer_inputs``: a batch whose
    first decoder layer received no explicit ids stores ``None`` in its slot
    (for example a Qwen3-VL row whose mRoPE ids live in the rotary
    embeddings). Replay then omits the kwarg instead of inventing zeros, so
    the layer takes the same default path it took during capture. Continuation
    checkpoints written before the parallel invariant may end early; a missing
    trailing slot means the same thing as a captured ``None``.
    """

    if not position_ids or batch_index >= len(position_ids):
        return None
    return position_ids[batch_index]


class ForwardExecutor:
    """Own the layer/subset forward execution logic for ModuleLooper."""

    def __init__(self, looper: "ModuleLooper", logger=None) -> None:
        """Bind the executor to the looper that owns device state and helpers."""

        self.looper = looper
        self.log = logger or setup_logger()

    def _output_collection(
        self,
        *,
        processor: "LoopProcessor",
        ordered_module_names: Optional[List[str]],
        layer_index: int,
        expected_batches: int,
        need_outputs: bool,
        progress_stage: Optional[str],
        apply_moe_config: bool,
    ):
        if not need_outputs:
            return []
        spill_path = getattr(getattr(processor, "calibration", None), "spill_path", None)
        forward = getattr(processor, "forward", None)
        # A subset forward whose capture hooks stop each batch early (the
        # stage's early-stop policy) yields no output a spill could store.
        stops_early = ordered_module_names is not None and (
            getattr(forward, "replay_after_process", False)
            or getattr(forward, "subset_early_stop", False)
        )
        if spill_path is not None and expected_batches > 0 and not stops_early:
            return spill_writer(
                spill_path,
                layer_index=layer_index,
                expected_batches=expected_batches,
            )
        return []

    @staticmethod
    @contextmanager
    def _abort_output_spill_on_error(collection):
        try:
            yield
        except BaseException:
            if isinstance(collection, DiskBackedLayerOutputWriter):
                collection.abort()
            raise

    @staticmethod
    def _store_output(collection, index: int, tensor: torch.Tensor, *, target_device: torch.device) -> None:
        if isinstance(collection, DiskBackedLayerOutputWriter):
            collection.put(index, [tensor], restore_device=target_device)
            return
        value = [move_to(tensor, device=target_device)]
        put = getattr(collection, "put", None)
        if callable(put):
            put(index, value)
            return
        # List-backed collections append, so a skipped batch would shift every
        # later batch onto the wrong input kwargs/mask/position ids. Pad the
        # missing slots before storing at the batch's own index.
        while len(collection) < index:
            collection.append([])
        if len(collection) == index:
            collection.append(value)
        else:
            collection[index] = value

    @staticmethod
    def _release_consumed_input(layer_inputs, batch_idx: int) -> None:
        """Drop one replayed batch from a mutable input cache at its last use.

        A post-quant replay that feeds ``receive_layer_inputs`` is the final
        reader of the cached activations. Emptying each slot as its output is
        stored keeps the previous activation set from staying resident until
        the whole replay ends. Disk-backed caches are immutable and hold no
        resident activations, so only list-backed caches are cleared.
        """

        if isinstance(layer_inputs, list):
            layer_inputs[batch_idx] = []

    @staticmethod
    def _store_missing_output(collection, index: int) -> None:
        """Keep the batch's slot when its forward legitimately produced nothing."""

        if callable(getattr(collection, "put", None)):
            # Indexed writers record an explicit empty slot so a legitimate
            # early stop cannot look like an incomplete spill (#7831).
            put_empty = getattr(collection, "put_empty", None)
            if callable(put_empty):
                put_empty(index)
            else:
                collection.put(index, [])
            return
        while len(collection) <= index:
            collection.append([])

    @staticmethod
    def _pad_output_slots(collection, expected_batches: int) -> None:
        """Pad trailing early-stopped batches so every input batch keeps a slot."""

        if callable(getattr(collection, "put", None)):
            fill_missing = getattr(collection, "fill_missing", None)
            if callable(fill_missing):
                fill_missing()
            return
        while len(collection) < expected_batches:
            collection.append([])

    @staticmethod
    def _finish_outputs(collection):
        finalize = getattr(collection, "finalize", None)
        return finalize() if callable(finalize) else collection

    @staticmethod
    def _batch_placement(layer_inputs, batch_idx: int) -> Tuple[bool, Optional[torch.device]]:
        """Resolve one replay batch's presence and device without reading it.

        Lazy sequences advertise placement from validated metadata. Opening a
        disk-backed batch reads its shard and hashes the whole file, so the
        placement scan must not materialize batches it only schedules.
        """

        placement = getattr(layer_inputs, "batch_placement", None)
        if callable(placement):
            return placement(batch_idx)
        batch = layer_inputs[batch_idx]
        if not batch:
            return False, None
        return True, batch[0].device

    @staticmethod
    def _shared_kv_key(layer_index: int, batch_idx: int) -> Tuple[int, int]:
        """Identity of one batch's cross-layer KV inside the shared cache.

        A layer's KV is per calibration batch: batch ``b`` of the consuming
        layer may only observe the KV that batch ``b`` produced. Keying by
        layer alone serves batch 0's tensors to every later batch (and fails
        outright when their shapes differ).
        """

        return (layer_index, batch_idx)

    def _filter_forward_devices(self, devices: List[torch.device]) -> List[torch.device]:
        """Apply `compute_device_filter` to the forward device pool, preserving order."""

        quant_config = getattr(self.looper.gptq_model, "quantize_config", None)
        compute_device_filter = getattr(quant_config, "compute_device_filter", None)
        if compute_device_filter is None:
            return list(devices)

        filtered = compute_device_filter(devices)
        if len(filtered) < 1:
            self.log.warn(
                "compute_device_filter returned empty device list. "
                "Using all devices for forward execution."
            )
            return list(devices)
        return list(filtered)

    def _resolve_batch_progress(
        self,
        processor: "LoopProcessor",
        layer_inputs: List[List[torch.Tensor]],
        progress_rows_per_batch: Optional[List[int]] = None,
        progress_total_rows: Optional[int] = None,
    ) -> Tuple[int, List[int], int]:
        """Normalize batch and row progress accounting for a forward pass."""

        total_batches = self.looper._resolve_batch_total(processor.num_batches, layer_inputs)
        batch_row_counts = progress_rows_per_batch or self.looper._collect_row_counts(layer_inputs)
        batch_row_counts = list(batch_row_counts)
        if len(batch_row_counts) > total_batches:
            batch_row_counts = batch_row_counts[:total_batches]
        elif len(batch_row_counts) < total_batches:
            batch_row_counts.extend([0] * (total_batches - len(batch_row_counts)))

        total_rows = progress_total_rows if progress_total_rows is not None else sum(batch_row_counts)
        if total_rows <= 0 and total_batches > 0:
            total_rows = total_batches
        total_rows = max(total_rows, 1)
        return total_batches, batch_row_counts, total_rows

    def _moe_forward_context(
        self,
        *,
        module: torch.nn.Module,
        processor: "LoopProcessor",
        current_subset: Optional[Dict[str, Any]],
        ordered_module_names: Optional[List[str]],
        apply_moe_config: bool,
    ):
        """Pick the MoE routing context for a forward pass."""

        if not apply_moe_config:
            # Replay forwards opt out of quant-time MoE overrides and bypass hooks.
            return nullcontext()
        if self.looper.moe_routing_override:
            return self.looper.MoERoutingOverrideContext(module, self.looper.moe_routing_override)
        if not getattr(self.looper, "moe_routing_bypass", False):
            return nullcontext()

        should_use_lifecycle = getattr(self.looper, "_should_use_moe_lifecycle", None)
        if callable(should_use_lifecycle) and not should_use_lifecycle(
            module,
            processor,
            current_subset=current_subset,
        ):
            return nullcontext()

        return self.looper.MoELifecycleContext(
            self.looper,
            module,
            processor,
            current_subset,
            ordered_module_names,
        )

    def run(
        self,
        *,
        module: torch.nn.Module,
        processor: "LoopProcessor",
        current_subset: Optional[Dict[str, Any]] = None,
        ordered_module_names: Optional[List[str]] = None,
        layer_inputs: List[List[torch.Tensor]],
        layer_input_kwargs: List[Dict[str, torch.Tensor]],
        position_ids: List[Optional[torch.Tensor]],
        attention_masks: List[torch.Tensor],
        cur_layer_device: torch.device,
        is_lm_head_module: bool,
        shared_kv_cache_dict: Dict[Tuple[int, int], torch.Tensor],
        layer_index: int,
        need_outputs: bool,
        reuse_kv: bool,
        progress_pb: "ProgressBar" | None = None,
        progress_title: Optional[str] = None,
        progress_stage: Optional[str] = None,
        progress_rows_per_batch: Optional[List[int]] = None,
        progress_total_rows: Optional[int] = None,
        force_serial: bool = False,
        preserve_module_devices: bool = False,
        apply_moe_config: bool = True,
        consume_inputs: bool = False,
        select_forward_devices_fn: Callable[[Optional[torch.device]], List[torch.device]] = select_forward_devices,
    ) -> List[List[torch.Tensor]]:
        """Dispatch the cached batches through the most appropriate forward path."""

        if not force_serial:
            quant_config = getattr(self.looper.gptq_model, "quantize_config", None)
            if quant_config is not None and not getattr(quant_config, "auto_forward_data_parallel", True):
                force_serial = True

        if force_serial:
            return self.run_single(
                module=module,
                processor=processor,
                current_subset=current_subset,
                ordered_module_names=ordered_module_names,
                layer_inputs=layer_inputs,
                layer_input_kwargs=layer_input_kwargs,
                position_ids=position_ids,
                attention_masks=attention_masks,
                cur_layer_device=cur_layer_device,
                is_lm_head_module=is_lm_head_module,
                shared_kv_cache_dict=shared_kv_cache_dict,
                layer_index=layer_index,
                need_outputs=need_outputs,
                reuse_kv=reuse_kv,
                progress_pb=progress_pb,
                progress_title=progress_title,
                progress_stage=progress_stage,
                progress_rows_per_batch=progress_rows_per_batch,
                progress_total_rows=progress_total_rows,
                preserve_module_devices=preserve_module_devices,
                apply_moe_config=apply_moe_config,
                consume_inputs=consume_inputs,
            )

        devices = select_forward_devices_fn(cur_layer_device)
        # Apply `compute_device_filter` before staging replicas. Filtering only in
        # `run_parallel` leaves a full copy of the module on every excluded GPU,
        # which both defeats the caller's device restriction and can OOM the
        # device it was meant to avoid.
        devices = self._filter_forward_devices(devices)
        if len(devices) <= 1:
            # `select_forward_devices` expands the device family and the
            # compute filter may have removed the original base device. The
            # serial fallback must stage inputs and rehome the module on the
            # surviving device instead of the pre-filter `cur_layer_device`.
            single_device = devices[0] if devices else cur_layer_device
            return self.run_single(
                module=module,
                processor=processor,
                current_subset=current_subset,
                ordered_module_names=ordered_module_names,
                layer_inputs=layer_inputs,
                layer_input_kwargs=layer_input_kwargs,
                position_ids=position_ids,
                attention_masks=attention_masks,
                cur_layer_device=single_device,
                is_lm_head_module=is_lm_head_module,
                shared_kv_cache_dict=shared_kv_cache_dict,
                layer_index=layer_index,
                need_outputs=need_outputs,
                reuse_kv=reuse_kv,
                progress_pb=progress_pb,
                progress_title=progress_title,
                progress_stage=progress_stage,
                progress_rows_per_batch=progress_rows_per_batch,
                progress_total_rows=progress_total_rows,
                preserve_module_devices=preserve_module_devices,
                apply_moe_config=apply_moe_config,
                consume_inputs=consume_inputs,
            )

        return self.run_parallel(
            module=module,
            processor=processor,
            current_subset=current_subset,
            ordered_module_names=ordered_module_names,
            layer_inputs=layer_inputs,
            layer_input_kwargs=layer_input_kwargs,
            position_ids=position_ids,
            attention_masks=attention_masks,
            cur_layer_device=cur_layer_device,
            is_lm_head_module=is_lm_head_module,
            shared_kv_cache_dict=shared_kv_cache_dict,
            layer_index=layer_index,
            need_outputs=need_outputs,
            reuse_kv=reuse_kv,
            devices=devices,
            devices_filtered=True,
            progress_pb=progress_pb,
            progress_title=progress_title,
            progress_stage=progress_stage,
            progress_rows_per_batch=progress_rows_per_batch,
            progress_total_rows=progress_total_rows,
            apply_moe_config=apply_moe_config,
            consume_inputs=consume_inputs,
        )

    def run_single(
        self,
        *,
        module: torch.nn.Module,
        processor: "LoopProcessor",
        current_subset: Optional[Dict[str, Any]] = None,
        ordered_module_names: Optional[List[str]] = None,
        layer_inputs: List[List[torch.Tensor]],
        layer_input_kwargs: List[Dict[str, torch.Tensor]],
        position_ids: List[Optional[torch.Tensor]],
        attention_masks: List[torch.Tensor],
        cur_layer_device: torch.device,
        is_lm_head_module: bool,
        shared_kv_cache_dict: Dict[Tuple[int, int], torch.Tensor],
        layer_index: int,
        need_outputs: bool,
        reuse_kv: bool,
        progress_pb: "ProgressBar" | None = None,
        progress_title: Optional[str] = None,
        progress_stage: Optional[str] = None,
        progress_rows_per_batch: Optional[List[int]] = None,
        progress_total_rows: Optional[int] = None,
        preserve_module_devices: bool = False,
        apply_moe_config: bool = True,
        consume_inputs: bool = False,
    ) -> List[List[torch.Tensor]]:
        """Run the forward pass sequentially on the current device."""

        outputs = self._output_collection(
            processor=processor,
            ordered_module_names=ordered_module_names,
            layer_index=layer_index,
            expected_batches=self.looper._resolve_batch_total(
                processor.num_batches, layer_inputs
            ),
            need_outputs=need_outputs,
            progress_stage=progress_stage,
            apply_moe_config=apply_moe_config,
        )
        with self._abort_output_spill_on_error(outputs):
            write_shared_kv_cache = bool(getattr(self.looper.gptq_model, "write_shared_kv_cache", False))
            total_batches, batch_row_counts, total_rows = self._resolve_batch_progress(
                processor,
                layer_inputs,
                progress_rows_per_batch=progress_rows_per_batch,
                progress_total_rows=progress_total_rows,
            )
            processed_rows = 0
            module_placed = preserve_module_devices
            stage_label = progress_stage or "Forward"
            committed_indices = frozenset(
                getattr(outputs, "committed_indices", frozenset())
            ).union(processor.forward_committed_batch_indices(layer_index=layer_index))

            for batch_idx in range(total_batches):
                if batch_idx in committed_indices:
                    rows_for_batch = batch_row_counts[batch_idx]
                    processed_rows = min(
                        processed_rows + max(rows_for_batch, 1), total_rows
                    )
                    continue
                cached_layer_inputs = layer_inputs[batch_idx]
                if not cached_layer_inputs:
                    # A previous pass legitimately produced no activation for this
                    # batch (MoE early stop). Keep the slot for downstream
                    # alignment, but there is nothing to forward.
                    rows_for_batch = (
                        batch_row_counts[batch_idx]
                        if batch_idx < len(batch_row_counts)
                        else 0
                    )
                    processed_rows = min(
                        processed_rows + max(rows_for_batch, 1), total_rows
                    )
                    continue
                processor._set_current_batch_index(batch_idx)
                try:
                    # Each batch consumes the KV its own batch produced in the
                    # previous layer. Reading this outside the loop handed batch
                    # 0's KV to every batch of the consuming layer.
                    prev_kv = (
                        shared_kv_cache_dict.get(
                            self._shared_kv_key(layer_index - 1, batch_idx)
                        )
                        if reuse_kv
                        else None
                    )
                    exec_device = cur_layer_device
                    if preserve_module_devices:
                        module_target = getattr(module, "target_device", None)
                        if module_target is not None:
                            exec_device = module_target

                    # Capture input device before moving - used for output placement
                    cached_layer_kwargs = layer_input_kwargs[batch_idx]
                    input_device = cached_layer_inputs[0].device if cached_layer_inputs else cur_layer_device

                    layer_input = move_nested_to_device(cached_layer_inputs, device=exec_device)

                    raw_mask = attention_masks[batch_idx]
                    attn_tensor = raw_mask if raw_mask is None else move_nested_to_device(raw_mask, device=exec_device)

                    keep_mask = replay_keep_mask(
                        CapturedAttentionMasks.keep_for_batch(attention_masks, batch_idx),
                        attn_tensor,
                        layer_input,
                        exec_device,
                    )

                    additional_inputs: Dict[str, Optional[torch.Tensor]] = {"attention_mask": attn_tensor}

                    pos = position_ids_for_batch(position_ids, batch_idx)
                    if pos is not None:
                        additional_inputs["position_ids"] = move_nested_to_device(pos, device=exec_device)

                    for key, value in cached_layer_kwargs.items():
                        if key in ["cache", "past_key_values", "past_key_value"]:
                            continue
                        additional_inputs[key] = move_replay_kwarg_to_device(key, value, exec_device)

                    if reuse_kv and prev_kv is not None:
                        additional_inputs["kv_last_layer"] = move_nested_to_device(prev_kv, device=exec_device)

                    additional_inputs["use_cache"] = False
                    additional_inputs = self.looper.gptq_model.prepare_layer_replay_kwargs(
                        layer=module,
                        layer_input=layer_input,
                        additional_inputs=additional_inputs,
                        target_device=exec_device,
                    )
                    keep_mask = self.looper.gptq_model.prepare_layer_replay_keep_mask(
                        layer=module,
                        layer_input=layer_input,
                        additional_inputs=additional_inputs,
                        keep_mask=keep_mask,
                        target_device=exec_device,
                    )
                    calibration_keep_mask = processor.calibration_keep_mask(
                        keep_mask,
                        batch_index=batch_idx,
                        layer_input=layer_input,
                    )
                    self.looper._set_processor_mask(
                        processor, calibration_keep_mask, padding_mask=keep_mask
                    )

                    if not module_placed:
                        rehome_module_to_device(
                            module,
                            cur_layer_device,
                            move_parameters=True,
                            move_buffers=True,
                            root_module=getattr(self.looper.gptq_model, "model", None),
                        )
                        module_placed = True

                    with self._moe_forward_context(
                        module=module,
                        processor=processor,
                        current_subset=current_subset,
                        ordered_module_names=ordered_module_names,
                        apply_moe_config=apply_moe_config,
                    ):
                        module_output = None
                        try:
                            with torch.no_grad():
                                if is_lm_head_module:
                                    module_output = module(*layer_input)
                                else:
                                    module_output = module(*layer_input, **additional_inputs)
                        except StopForward:
                            module_output = None
                        finally:
                            self.looper._set_processor_mask(processor, None)

                    del layer_input
                    del attn_tensor
                    del keep_mask
                    del calibration_keep_mask
                    del additional_inputs

                    if (
                        (reuse_kv or write_shared_kv_cache)
                        and module_output is not None
                        and isinstance(module_output, tuple)
                        and len(module_output) > 0
                    ):
                        # Always overwrite. The pre-quant (FP) forward publishes
                        # its KV first, then the post-quant replay republishes the
                        # KV for the same batch; only the replay's KV matches the
                        # quantized hidden states that feed the next layer. An
                        # `is None` guard would pin the stale FP capture forever.
                        shared_kv_cache_dict[
                            self._shared_kv_key(layer_index, batch_idx)
                        ] = module_output[-1]

                    if module_output is not None:
                        calib_device_cfg = self.looper.gptq_model.quantize_config.calibration_data_device
                        target_device = input_device if calib_device_cfg is not None else cur_layer_device
                        update_replay_kwargs = getattr(
                            self.looper.gptq_model,
                            "update_layer_replay_kwargs_from_output",
                            None,
                        )
                        if callable(update_replay_kwargs):
                            update_replay_kwargs(
                                layer=module,
                                layer_output=module_output,
                                layer_input_kwargs=cached_layer_kwargs,
                                target_device=target_device,
                            )

                    if need_outputs:
                        if module_output is not None:
                            primary = module_output[0] if isinstance(module_output, tuple) else module_output
                            # Move output back to the same device where input was stored
                            # This preserves calibration data placement when calibration_data_device is set
                            calib_device_cfg = self.looper.gptq_model.quantize_config.calibration_data_device
                            target_device = input_device if calib_device_cfg is not None else cur_layer_device
                            self._store_output(outputs, batch_idx, primary, target_device=target_device)
                        else:
                            # StopForward is a normal MoE early-stop outcome. Keep
                            # the batch's slot so later batches stay aligned with
                            # their own kwargs, mask, and position ids.
                            self._store_missing_output(outputs, batch_idx)

                    if module_output is not None:
                        del module_output

                    processor.forward_batch_completed(layer_index=layer_index, batch_index=batch_idx)

                    rows_for_batch = batch_row_counts[batch_idx] if batch_idx < len(batch_row_counts) else 0
                    if rows_for_batch <= 0:
                        rows_for_batch = self.looper._batch_row_count(cached_layer_inputs) if layer_inputs and batch_idx < len(layer_inputs) else 1
                        rows_for_batch = max(rows_for_batch, 1)

                    processed_rows = min(processed_rows + rows_for_batch, total_rows)
                    if progress_pb is not None:
                        if progress_title:
                            progress_pb.title(progress_title)
                        progress_pb.current_iter_step = processed_rows
                        progress_pb.subtitle(f"{stage_label} rows {processed_rows}/{total_rows}").draw()
                    if consume_inputs:
                        # This replay is the last reader of the cached activations.
                        self._release_consumed_input(layer_inputs, batch_idx)
                        cached_layer_inputs = []
                finally:
                    processor._set_current_batch_index(None)

            self._pad_output_slots(outputs, total_batches)
            return self._finish_outputs(outputs)

    def run_parallel(
        self,
        *,
        module: torch.nn.Module,
        processor: "LoopProcessor",
        current_subset: Optional[Dict[str, Any]] = None,
        ordered_module_names: Optional[List[str]] = None,
        layer_inputs: List[List[torch.Tensor]],
        layer_input_kwargs: List[Dict[str, torch.Tensor]],
        position_ids: List[Optional[torch.Tensor]],
        attention_masks: List[torch.Tensor],
        cur_layer_device: torch.device,
        is_lm_head_module: bool,
        shared_kv_cache_dict: Dict[Tuple[int, int], torch.Tensor],
        layer_index: int,
        need_outputs: bool,
        reuse_kv: bool,
        devices: List[torch.device],
        devices_filtered: bool = False,
        progress_pb: "ProgressBar" | None = None,
        progress_title: Optional[str] = None,
        progress_stage: Optional[str] = None,
        progress_rows_per_batch: Optional[List[int]] = None,
        progress_total_rows: Optional[int] = None,
        apply_moe_config: bool = True,
        consume_inputs: bool = False,
        clone_module_for_devices_fn=clone_module_for_devices,
        forward_batch_worker_fn=forward_batch_worker,
        device_thread_pool=DEVICE_THREAD_POOL,
    ) -> List[List[torch.Tensor]]:
        """Fan batches across device replicas and preserve result ordering."""

        # `run` filters the pool once before the serial/parallel decision and
        # passes the survivors here. Direct parallel calls still resolve the
        # filter at entry so the staged replicas and batch assignment always
        # come from the same pool.
        if not devices_filtered:
            devices = self._filter_forward_devices(devices)

        effective_title = progress_title or (progress_stage or "Forward")
        total_batches, batch_row_counts, total_rows = self._resolve_batch_progress(
            processor,
            layer_inputs,
            progress_rows_per_batch=progress_rows_per_batch,
            progress_total_rows=progress_total_rows,
        )
        stage_label = progress_stage or "Forward"
        output_collection = self._output_collection(
            processor=processor,
            ordered_module_names=ordered_module_names,
            layer_index=layer_index,
            expected_batches=total_batches,
            need_outputs=need_outputs,
            progress_stage=progress_stage,
            apply_moe_config=apply_moe_config,
        )
        with self._abort_output_spill_on_error(output_collection):
            committed_indices = frozenset(
                getattr(output_collection, "committed_indices", frozenset())
            ).union(processor.forward_committed_batch_indices(layer_index=layer_index))

            replica_pb: "ProgressBar" | None = None
            replica_title = ""
            replica_completed = 0

            if progress_pb is not None:
                progress_pb.title(effective_title)
                if len(devices) > 1:
                    replica_title = f"{stage_label}: replicate to {len(devices)} devices"
                    replica_pb = self.log.pb(range(len(devices))).manual().set(show_left_steps=False)
                    replica_pb.title(replica_title).subtitle("Staging module...").draw()
                else:
                    device_label = str(devices[0]) if devices else "<device>"
                    progress_pb.subtitle(f"{stage_label}: staging on {device_label}").draw()

            def _replica_progress(idx: int, total: int, device: torch.device, step: str) -> None:
                """Update the progress bar while replicas are materialized."""

                nonlocal replica_completed
                device_label = str(device)
                if replica_pb is not None:
                    if step == "stage":
                        replica_pb.title(replica_title).subtitle(f"Stage {device_label}").draw()
                        return
                    if idx > replica_completed:
                        replica_completed = idx
                        replica_pb.title(replica_title).subtitle(f"{device_label} {idx}/{total}").next().draw()
                    else:
                        replica_pb.title(replica_title).subtitle(f"{device_label} {idx}/{total}").draw()
                elif progress_pb is not None:
                    stage_msg = (
                        f"{stage_label}: staging on {device_label}"
                        if step == "stage"
                        else f"{stage_label}: {step} {idx}/{total} on {device_label}"
                    )
                    progress_pb.title(effective_title).subtitle(stage_msg).draw()

            progress_cb = _replica_progress if progress_pb is not None else None

            torch_sync()

            try:
                module_replicas = clone_module_for_devices_fn(
                    module,
                    devices,
                    progress_callback=progress_cb,
                    root_module=getattr(self.looper.gptq_model, "model", None),
                )
            finally:
                if replica_pb is not None:
                    replica_pb.close()
                if progress_pb is not None:
                    progress_pb.title(effective_title).subtitle(f"{stage_label} rows 0/{total_rows}").draw()

            moe_contexts = []
            try:
                for _device, replica in module_replicas.items():
                    ctx = self._moe_forward_context(
                        module=replica,
                        processor=processor,
                        current_subset=current_subset,
                        ordered_module_names=ordered_module_names,
                        apply_moe_config=apply_moe_config,
                    )

                    if not isinstance(ctx, nullcontext):
                        ctx.__enter__()
                        moe_contexts.append(ctx)

                write_shared_kv_cache = bool(getattr(self.looper.gptq_model, "write_shared_kv_cache", False))
                results: Dict[int, torch.Tensor | None] = {}
                input_devices: Dict[int, torch.device] = {}
                processed_rows = 0

                forward_devices = devices

                device_segments: Dict[torch.device, List[int]] = {}
                num_devices = len(forward_devices)

                # Check if balanced mode is active - if so, assign batches where data already resides
                calib_device_cfg = self.looper.gptq_model.quantize_config.calibration_data_device
                is_balanced_mode = calib_device_cfg == "balanced"

                if is_balanced_mode:
                    # In balanced mode, assign each batch to the device where its input resides
                    for device in forward_devices:
                        device_segments[device] = []
                    for batch_idx in range(total_batches):
                        if batch_idx in committed_indices:
                            continue
                        batch_present, batch_device = self._batch_placement(layer_inputs, batch_idx)
                        if not batch_present:
                            continue
                        # Check if this device is in our forward_devices, otherwise use first one
                        if batch_device in device_segments:
                            device_segments[batch_device].append(batch_idx)
                        else:
                            # Fallback: data is on a device not in forward_devices, use round-robin
                            fallback_device = forward_devices[batch_idx % num_devices]
                            device_segments[fallback_device].append(batch_idx)
                else:
                    # Default behavior: split batches contiguously across devices
                    pending_indices = []
                    for index in range(total_batches):
                        if index in committed_indices:
                            continue
                        batch_present, _ = self._batch_placement(layer_inputs, index)
                        if batch_present:
                            pending_indices.append(index)
                    pending_start = 0
                    for index, device in enumerate(forward_devices):
                        remaining_batches = max(
                            len(pending_indices) - pending_start, 0
                        )
                        remaining_devices = max(num_devices - index, 1)
                        segment_length = remaining_batches // remaining_devices
                        remainder = remaining_batches % remaining_devices
                        if remainder > 0:
                            segment_length += 1

                        if segment_length <= 0:
                            device_segments[device] = []
                            continue

                        segment_end = min(
                            pending_start + segment_length, len(pending_indices)
                        )
                        device_segments[device] = pending_indices[
                            pending_start:segment_end
                        ]
                        pending_start = segment_end

                batches_by_device = {device: iter(indices) for device, indices in device_segments.items()}
                ready_futures = SimpleQueue()
                pending_futures = {}

                def submit_next(device: torch.device) -> None:
                    batch_idx = next(batches_by_device[device], None)
                    if batch_idx is None:
                        return
                    replica = module_replicas[device]
                    cached_layer_inputs = layer_inputs[batch_idx]
                    cached_layer_kwargs = layer_input_kwargs[batch_idx]
                    cached_attention_mask = attention_masks[batch_idx]
                    cached_position_ids = position_ids_for_batch(
                        position_ids, batch_idx
                    )
                    input_devices[batch_idx] = (
                        cached_layer_inputs[0].device
                        if cached_layer_inputs
                        else cur_layer_device
                    )
                    submitter = (
                        device_thread_pool.submit_serial
                        if device.type in ("cuda", "xpu", "npu", "mps")
                        else device_thread_pool.submit
                    )
                    prev_kv = (
                        shared_kv_cache_dict.get(
                            self._shared_kv_key(layer_index - 1, batch_idx)
                        )
                        if reuse_kv
                        else None
                    )

                    future = submitter(
                        device,
                        forward_batch_worker_fn,
                        replica,
                        processor,
                        batch_idx,
                        cached_layer_inputs,
                        cached_layer_kwargs,
                        cached_attention_mask,
                        cached_position_ids,
                        gptq_model=self.looper.gptq_model,
                        support_batch_quantize=self.looper.support_batch_quantize,
                        is_lm_head_module=is_lm_head_module,
                        need_output=need_outputs,
                        reuse_kv=reuse_kv,
                        prev_kv=prev_kv,
                        write_shared_kv_cache=write_shared_kv_cache,
                        captured_keep_mask=CapturedAttentionMasks.keep_for_batch(attention_masks, batch_idx),
                    )
                    pending_futures[future] = device
                    add_callback = getattr(future, "add_done_callback", None)
                    if callable(add_callback):
                        add_callback(ready_futures.put)
                    else:
                        # Direct callers can supply a synchronous result handle.
                        ready_futures.put(future)

                try:
                    for device in forward_devices:
                        if device in batches_by_device:
                            submit_next(device)

                    while pending_futures:
                        future = ready_futures.get()
                        device = pending_futures.pop(future)
                        batch_idx, module_output, kv_next = future.result()
                        input_device = input_devices.pop(batch_idx, cur_layer_device)
                        if need_outputs:
                            if module_output is not None:
                                target_device = input_device if calib_device_cfg is not None else cur_layer_device
                                # Move each batch result to its final target device as
                                # soon as the worker finishes.
                                primary = module_output[0] if isinstance(module_output, tuple) else module_output
                                if callable(getattr(output_collection, "put", None)):
                                    self._store_output(output_collection, batch_idx, primary, target_device=target_device)
                                else:
                                    results[batch_idx] = move_to(primary, device=target_device)
                                del module_output
                            elif callable(getattr(output_collection, "put", None)):
                                # The list path records the gap when it assembles
                                # ordered_outputs; an indexed spill writer must
                                # record it now or finalize sees a missing batch.
                                self._store_missing_output(output_collection, batch_idx)
                        if (reuse_kv or write_shared_kv_cache) and kv_next is not None:
                            # Overwrite so the replay pass replaces the FP KV of
                            # the same (layer, batch) slot instead of keeping it.
                            shared_kv_cache_dict[
                                self._shared_kv_key(layer_index, batch_idx)
                            ] = nested_move_to(kv_next, device=cur_layer_device)

                        processor.forward_batch_completed(layer_index=layer_index, batch_index=batch_idx)

                        rows_for_batch = batch_row_counts[batch_idx] if batch_idx < len(batch_row_counts) else 0
                        if rows_for_batch <= 0:
                            rows_for_batch = self.looper._batch_row_count(layer_inputs[batch_idx]) if layer_inputs and batch_idx < len(layer_inputs) else 1
                            rows_for_batch = max(rows_for_batch, 1)

                        processed_rows = min(processed_rows + rows_for_batch, total_rows)
                        if progress_pb is not None:
                            if progress_title:
                                progress_pb.title(progress_title)
                            progress_pb.current_iter_step = processed_rows
                            progress_pb.subtitle(f"{stage_label} rows {processed_rows}/{total_rows}").draw()

                        if consume_inputs:
                            # Every worker for this batch has resolved, so the
                            # cached activation is no longer read.
                            self._release_consumed_input(layer_inputs, batch_idx)
                        submit_next(device)
                except BaseException:
                    # Workers can still own replica state after any failure, including an
                    # interrupt or an error while producing an output on the caller thread.
                    # Wait for all submitted work before the outer teardown releases it.
                    for future in pending_futures:
                        try:
                            future.result()
                        except BaseException:
                            continue  # Preserve the first failure that initiated teardown.
                    raise
            finally:
                for ctx in moe_contexts:
                    try:
                        ctx.__exit__(None, None, None)
                    except Exception:
                        self.log.debug("Error closing a MoE replay context during replica cleanup", exc_info=True)
                moe_contexts.clear()
                # Break each discarded replica's self-bound instance methods before
                # dropping it: the cycle otherwise keeps the replica and its device
                # tensors alive until a GC pass, which accumulated dead MoE layer
                # replicas on the second GPU (#6158). Released in the ``finally``
                # so a failed forward does not leak them either.
                release_module_replicas(module, module_replicas)

            if not need_outputs:
                return []

            if callable(getattr(output_collection, "put", None)):
                self._pad_output_slots(output_collection, total_batches)
                return self._finish_outputs(output_collection)

            ordered_outputs: List[List[torch.Tensor]] = []
            for idx in range(total_batches):
                primary = results.get(idx)
                if primary is None:
                    # `StopForward` (MoE early-stop) is a normal outcome and yields no
                    # output. Keep the slot (like `run_single`) so batches that did
                    # produce output stay aligned with their input kwargs, mask, and
                    # position ids.
                    ordered_outputs.append([])
                    continue
                ordered_outputs.append([primary])

            return ordered_outputs
