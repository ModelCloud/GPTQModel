# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""TWLA processor: validate, solve, pack, and optionally allocate A-bits."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import nn

from ..looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from ..looper.loop_processor import bind_resolved_module_config
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..nn_modules.qlinear.twla import TwlaTorchLinear
from ..quantization.twla import ila_amp_dp
from ..utils.logger import log_time_block, setup_logger


log = setup_logger()


def _layer_index(name: str) -> Optional[int]:
    parts = name.split(".")
    for index, part in enumerate(parts[:-1]):
        if part in ("layers", "h", "blocks", "block") and parts[index + 1].isdigit():
            return int(parts[index + 1])
    return None


def _nll(model: BaseQModel, batch) -> float:
    """Return the token-weighted validation NLL over the batch.

    Rows are scored one at a time: a full-batch forward materializes
    ``rows * seq_len * vocab`` logits (tens of GiB for a 150k vocabulary),
    which fails on a shared device.  Every row keeps its full attention
    context, so the value is identical to a single full-batch forward.
    """

    input_ids, attention_mask = batch
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    # A target is scoreable only when its source position is also real. Masking
    # the target alone still scores the padding-to-first-token step of a
    # left-padded row (the same rule the measure NLL applies in
    # `gptqmodel/measure/metrics.py`).
    labels[:, 1:].masked_fill_(attention_mask[:, :-1] == 0, -100)
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for index in range(input_ids.shape[0]):
            row_ids = input_ids[index : index + 1]
            row_mask = attention_mask[index : index + 1]
            row_labels = labels[index : index + 1]
            output = model.model(
                input_ids=row_ids,
                attention_mask=row_mask,
                labels=row_labels,
                use_cache=False,
            )
            loss = output.loss if hasattr(output, "loss") else output[0]
            # Causal-LM losses are the mean over labels shifted by one.
            valid = int((row_labels[:, 1:] != -100).sum())
            total_loss += float(loss.detach().float().item()) * valid
            total_tokens += valid
    return total_loss / max(total_tokens, 1)


def apply_ila_amp(model: BaseQModel, qcfg, batch) -> Optional[Dict]:
    """Search per-layer activation widths with ILA-AMP and apply them.

    ``batch`` is a CPU ``(input_ids, attention_mask)`` pair.  Every
    ``TwlaTorchLinear`` must already be packed.  Returns the search summary,
    or ``None`` when the model cannot be scored (meta/offloaded parameters,
    multiple devices, or an infeasible budget).
    """

    qmodules = [
        (name, module)
        for name, module in model.model.named_modules()
        if isinstance(module, TwlaTorchLinear)
    ]
    if not qmodules:
        return None
    by_layer: Dict[int, list[TwlaTorchLinear]] = {}
    for name, module in qmodules:
        layer = _layer_index(name)
        if layer is not None:
            by_layer.setdefault(layer, []).append(module)
    if not by_layer:
        log.warn("TWLA ILA-AMP: no decoder layer indices found; leaving activation bits unchanged.")
        return None

    parameters = list(model.model.parameters())
    if any(parameter.is_meta for parameter in parameters):
        log.warn("TWLA ILA-AMP: model parameters are meta/offloaded; skipping NLL search.")
        return None
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        log.warn(
            "TWLA ILA-AMP: model spans multiple devices (%s); skipping NLL search.",
            ", ".join(sorted(str(device) for device in devices)),
        )
        return None
    original_device = next(iter(devices))
    device = original_device
    if device.type == "cpu" and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())

    batch = (batch[0].to(device), batch[1].to(device))
    moved = device != original_device
    if moved:
        try:
            model.model.to(device)
        except RuntimeError as exc:
            log.warn("TWLA ILA-AMP: cannot place the model on %s (%s); skipping.", device, exc)
            return None
    model.model.eval()
    candidates = tuple(int(value) for value in qcfg.ila_amp_candidates)
    baseline_bits = int(qcfg.ila_amp_baseline_bits)
    layers = sorted(by_layer)
    layer_count = len(layers)

    def set_layer_bits(layer: int, bits: int) -> None:
        for qmodule in by_layer[layer]:
            qmodule._set_activation_bits(bits)

    try:
        for layer in layers:
            set_layer_bits(layer, baseline_bits)
        baseline_nll = _nll(model, batch)
        unary = torch.zeros((layer_count, len(candidates)), dtype=torch.float64)
        pair = torch.zeros((layer_count, len(candidates), len(candidates)), dtype=torch.float64)

        for layer_index, layer in enumerate(layers):
            for candidate_index, bits in enumerate(candidates):
                if bits == baseline_bits:
                    continue
                set_layer_bits(layer, bits)
                unary[layer_index, candidate_index] = _nll(model, batch) - baseline_nll
                set_layer_bits(layer, baseline_bits)

        if float(qcfg.ila_amp_pair_beta) > 0.0:
            for layer_index in range(1, layer_count):
                previous, current = layers[layer_index - 1], layers[layer_index]
                for prev_index, prev_bits in enumerate(candidates):
                    for curr_index, curr_bits in enumerate(candidates):
                        if prev_bits == baseline_bits and curr_bits == baseline_bits:
                            continue
                        set_layer_bits(previous, prev_bits)
                        set_layer_bits(current, curr_bits)
                        pair[layer_index, prev_index, curr_index] = (
                            _nll(model, batch)
                            - baseline_nll
                            - unary[layer_index - 1, prev_index]
                            - unary[layer_index, curr_index]
                        )
                        set_layer_bits(previous, baseline_bits)
                        set_layer_bits(current, baseline_bits)

        budget = int(round(float(qcfg.ila_amp_avg_bits) * layer_count))
        try:
            assignment, objective, used = ila_amp_dp(
                unary,
                pair,
                candidates,
                budget,
                pair_beta=float(qcfg.ila_amp_pair_beta),
            )
        except ValueError as exc:
            log.warn("TWLA ILA-AMP: %s; leaving activation bits unchanged.", exc)
            return None
        for layer, bits in zip(layers, assignment):
            set_layer_bits(layer, bits)
        summary = {
            "baseline_bits": baseline_bits,
            "budget": int(budget),
            "used_budget": int(used),
            "objective": float(objective),
            "candidates": candidates,
            "bits": {int(layer): int(bits) for layer, bits in zip(layers, assignment)},
        }
        model.twla_activation_bits = summary["bits"]
        model.twla_ila_amp = summary
        log.info(
            "TWLA ILA-AMP: layers=%d budget=%d used=%d objective=%.6f bits=%s",
            layer_count,
            budget,
            used,
            objective,
            summary["bits"],
        )
        return summary
    finally:
        if moved:
            model.model.to(original_device)


class TwlaProcessor(GPTQProcessor):
    """TWLA calibration processor.

    KOTMS and E2M-ATQ run inside :class:`~gptqmodel.quantization.twla.TWLA`
    on the calibration device.  The processor only resolves the per-module
    config, rejects shapes the packed layout cannot represent, creates the
    solver task, and packs the solver payload into a
    :class:`TwlaTorchLinear` during finalization.
    """

    # TWLA (refused earlier by method) has its own solver, and
    # CalibrationConfig.attention_sink_weight is not validated for it.
    supports_attention_sink_weight = False

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        qcfg_clone = clone_gptq_config_for_module(
            self.qcfg,
            module.full_name,
            fallback=fallback,
            resolved_cfg=resolved_cfg,
        )
        if qcfg_clone is None:
            return
        bind_resolved_module_config(module, resolved_cfg)
        if int(qcfg_clone.bits) != 2 or bool(qcfg_clone.sym) or bool(qcfg_clone.desc_act):
            raise ValueError(
                "TWLA requires `bits=2`, `sym=False`, and `desc_act=False` for every module."
            )
        group_size = int(qcfg_clone.group_size)
        if group_size != -1 and group_size % 16:
            raise ValueError("TWLA `group_size` must be -1 or a multiple of 16.")

        # Forward-only capture modules keep their dense weight and are never
        # finalized, so the packed-layout constraints do not apply to them.
        if not module.state.get("capture_only"):
            linear = module.module
            if not isinstance(linear, nn.Linear):
                raise NotImplementedError(
                    f"TWLA currently supports nn.Linear projections only, "
                    f"got {type(linear).__name__} for `{module.full_name}`."
                )
            if int(linear.in_features) % 16:
                raise ValueError(
                    f"TWLA module `{module.full_name}` has in_features={linear.in_features}; "
                    "the packed ternary layout requires a multiple of 16."
                )

        tmp = self._new_task(module, qcfg_clone, kwargs.get("region_timer", None))
        tmp.expected_nsamples = getattr(self, "total_calibration_tokens", None)
        self.tasks[module.name] = tmp

    def release_calibration_dataset(self):
        """Snapshot the ILA-AMP validation batch before the shared dataset drops.

        The looper releases ``calibration_dataset`` right after the input
        capture phase, which runs before every module is quantized and before
        :meth:`finalize` performs the activation-bit search.  Keep a small
        token batch so the search still has validation data.
        """

        if self.qcfg.ila_amp and getattr(self, "_ila_batch", None) is None:
            self._ila_batch = self._validation_batch()
        super().release_calibration_dataset()

    def _new_task(self, module: NamedModule, qcfg, region_timer):
        from ..quantization.twla import TWLA

        return TWLA(module=module, qcfg=qcfg, region_timer=region_timer)

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        if module.state.get("capture_only"):
            # Forward-only capture projections keep their dense weight.
            module.state.pop("twla_result", None)
            return
        module.stream_sync()
        result = module.state.pop("twla_result", None)
        if result is None:
            raise RuntimeError(
                f"TWLAProcessor: module `{module.full_name}` has no packed TWLA result."
            )
        # The shared processor stores the GPTQ-shaped tuple on the module so
        # its default packer can consume it.  TWLA packs from ``result``
        # instead; drop the unused copies before building the kernel.
        for key in ("q_scales", "q_zeros", "q_g_idx", "pack_wq"):
            module.state.pop(key, None)

        layer = model.model.get_submodule(module.full_name)
        qmodule = self.build_quant_module(module, model, model.qlinear_kernel)
        if qmodule is None:
            return
        if not isinstance(qmodule, TwlaTorchLinear):
            raise RuntimeError(
                f"TWLAProcessor: selected kernel `{type(qmodule).__name__}` "
                "is not TwlaTorchLinear."
            )
        with log_time_block("pack", logger=log, module_name=module.full_name):
            qmodule.pack(linear=layer, **result)
        self.publish_quant_module(module, model, qmodule)

    def _validation_batch(self):
        dataset = getattr(self, "calibration_dataset", None)
        if not dataset:
            return None
        limit = int(self.qcfg.ila_amp_rows)
        seq_len = int(self.qcfg.ila_amp_seq_len)
        rows = []
        for row in list(dataset):
            if len(rows) >= limit:
                break
            if isinstance(row, dict):
                ids = row.get("input_ids")
                mask = row.get("attention_mask")
            else:
                ids, mask = row, None
            if ids is None:
                continue
            ids = torch.as_tensor(ids, dtype=torch.long)
            mask = None if mask is None else torch.as_tensor(mask, dtype=torch.long)
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
                if mask is not None and mask.ndim == 1:
                    mask = mask.unsqueeze(0)
            for index in range(ids.shape[0]):
                if len(rows) >= limit:
                    break
                row_ids = ids[index, :seq_len]
                row_mask = None
                if mask is not None:
                    row_mask = mask[index, : row_ids.numel()] if mask.ndim > 1 else mask[: row_ids.numel()]
                rows.append((row_ids, row_mask))
        if not rows:
            return None
        max_len = max(int(ids.numel()) for ids, _ in rows)
        input_ids = torch.zeros((len(rows), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long)
        for index, (ids, mask) in enumerate(rows):
            input_ids[index, : ids.numel()] = ids
            attention_mask[index, : ids.numel()] = 1 if mask is None else mask[: ids.numel()]
        return input_ids, attention_mask

    def _apply_ila_amp(self, model: BaseQModel) -> None:
        batch = getattr(self, "_ila_batch", None)
        if batch is None:
            batch = self._validation_batch()
        if batch is None:
            log.warn("TWLA ILA-AMP: no calibration rows available; skipping NLL search.")
            return
        apply_ila_amp(model, self.qcfg, batch)

    def finalize(self, model: BaseQModel, **kwargs):
        if self.qcfg.ila_amp:
            self._apply_ila_amp(model)
        super().finalize(model=model, **kwargs)

    def name(self) -> str:
        return "twla"

    calibration_dataset_owner = "TwlaProcessor"

    def has_captured_input_ids(self, name: str) -> bool:
        return self.tasks[name].fwd_counter > 0


__all__ = ["TwlaProcessor", "apply_ila_amp"]
