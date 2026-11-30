# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Entry point that runs OSTQuant before the GPTQ calibration loop."""

from __future__ import annotations

from typing import Dict, Sequence

import torch

from ...utils.logger import setup_logger
from ..config import METHOD
from .state import build_ost_state, fuse_state
from .train import train_ost_transforms


log = setup_logger()


def _model_device(model: torch.nn.Module) -> torch.device:
    devices = {parameter.device for parameter in model.parameters()}
    if not devices:
        raise ValueError("OSTQuant: the model has no parameters.")
    if len(devices) != 1:
        rendered = ", ".join(sorted(str(device) for device in devices))
        raise ValueError(
            "OSTQuant requires a model on one device; found parameters on "
            f"{rendered}. Load the model without a multi-device `device_map`."
        )
    return next(iter(devices))


def ostquant_ready(owner) -> None:
    """Validate everything that must fail before the model is mutated."""

    config = getattr(owner, "quantize_config", None)
    if config is None or getattr(config, "method", None) != METHOD.OSTQUANT:
        return
    if getattr(owner, "turtle_model", None) is not None:
        raise ValueError(
            "OSTQuant requires materialized model weights; this model is still a "
            "lazy checkpoint shell. Load it with `QuantizeConfig(offload_to_disk=False)` "
            "before calling quantize()."
        )
    model = getattr(owner, "model", None)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("OSTQuant: the owner does not expose a torch model.")
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError(
            "OSTQuant requires materialized model weights; the model still "
            "contains meta parameters."
        )
    _model_device(model)
    if getattr(config, "p2p", None) is not None:
        raise ValueError("OSTQuant does not support `p2p` multi-device placement.")


def _extract_logits(outputs) -> torch.Tensor:
    logits = getattr(outputs, "logits", None)
    if logits is None and isinstance(outputs, (tuple, list)):
        logits = outputs[0]
    if not isinstance(logits, torch.Tensor):
        raise TypeError("OSTQuant: the model forward did not return logits.")
    return logits


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    difference = (actual - expected).norm()
    denominator = expected.norm().clamp_min(1e-12)
    return float((difference / denominator).item())


def _verification_batch(batches: Sequence[Dict[str, torch.Tensor]], device: torch.device):
    for batch in batches:
        moved = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        moved.setdefault("use_cache", False)
        if moved.get("input_ids") is not None:
            return moved
    raise ValueError("OSTQuant: no calibration batch with `input_ids` is available.")


def apply_ostquant(
    owner,
    batches: Sequence[Dict[str, torch.Tensor]],
    *,
    log_=None,
) -> Dict[str, float]:
    """Run the transformation optimization, fuse it, and verify neutrality."""

    config = owner.quantize_config
    logger = log_ or log
    model = owner.model
    target = owner._pre_quantize_device()
    current = _model_device(model)
    original_device = current
    if target.type == "cpu" and current.type != "cpu":
        # `_pre_quantize_device` falls back to CPU when the config does not
        # name a device. Keep an already-placed accelerator model there instead
        # of copying it back to the host.
        target = current
    try:
        if current != target:
            logger.info("OSTQuant: moving the materialized model from %s to %s.", current, target)
            model.to(target)
            current = target
        dtype = next(model.parameters()).dtype

        state = build_ost_state(
            owner,
            device=current,
            dtype=dtype,
            seed=config.ost_seed,
            womi=config.ost_womi,
            bits=config.bits,
            group_size=config.group_size,
            sym=config.sym,
            lm_head=bool(config.lm_head),
        )

        # The student replaces the embedding and head weights independently, so
        # a tied pair must be separated before `functional_call` sees it. The
        # fused checkpoint keeps them separate, matching the rotation stage.
        embedding = model.get_submodule(state.embedding_name)
        head = model.get_submodule(state.head_name)
        tied = bool(getattr(model.config, "tie_word_embeddings", False)) and (
            head.weight is embedding.weight
        )
        original_head_weight = head.weight
        if tied:
            head.weight = torch.nn.Parameter(original_head_weight.detach().clone())
            model.config.tie_word_embeddings = False

        rollback = None
        try:
            stats = train_ost_transforms(
                state,
                model,
                batches,
                steps=config.ost_steps,
                learning_rate=config.ost_learning_rate,
                scaling_learning_rate=config.ost_scaling_learning_rate,
                top_k=config.ost_kl_top,
                seed=config.ost_seed,
                device=current,
            )

            verification = _verification_batch(batches, current)
            with torch.no_grad():
                teacher_logits = _extract_logits(model(**verification))
                # The model is still in its original frame here: training only
                # updated the detached transform parameters.
                pre_fusion_logits = teacher_logits.clone()

            rollback = fuse_state(state, model)
            with torch.no_grad():
                fused_logits = _extract_logits(model(**verification))
            if not bool(torch.isfinite(fused_logits).all()):
                raise RuntimeError("OSTQuant: the fused model produced non-finite logits.")
            relative = _relative_error(fused_logits, pre_fusion_logits)
            if relative > float(config.ost_neutrality_tol):
                raise RuntimeError(
                    "OSTQuant: the fused transformations changed the unquantized "
                    f"logits by {relative:.3e}, above the configured tolerance "
                    f"{config.ost_neutrality_tol:.3e}. No weights were changed."
                )
        except BaseException:
            if rollback is not None:
                rollback()
            if tied:
                head.weight = original_head_weight
                model.config.tie_word_embeddings = True
            raise

        stats["neutrality_relative_error"] = relative
        logger.info(
            "OSTQuant: fused %d layers (neutrality error %.3e, final loss %.6f).",
            len(state.layers),
            relative,
            stats.get("final_loss", 0.0),
        )
        return stats
    finally:
        if current != original_device:
            # The quantize loop expects to stage one layer at a time from the
            # model's original placement; leaving the whole fused model on the
            # accelerator would double its residency during the GPTQ pass.
            model.to(original_device)


__all__ = ["apply_ostquant", "ostquant_ready"]
