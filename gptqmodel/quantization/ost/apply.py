# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Entry point that runs OSTQuant before the GPTQ calibration loop."""

from __future__ import annotations

import math
from typing import Dict, Sequence

import torch

from ...utils.logger import setup_logger
from ...utils.tied_weights import (
    lm_head_is_tied,
    snapshot_materialized_tied_weights,
)
from ..config import METHOD, mse_search_exponent
from .common import extract_logits as _extract_logits
from .state import build_ost_state, fuse_state
from .train import _verification_batch, train_ost_transforms


log = setup_logger()
_MISSING = object()


def _weights_share_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left is right:
        return True
    if getattr(left, "is_meta", False) or getattr(right, "is_meta", False):
        return False
    try:
        return (
            left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
            and left.data_ptr() == right.data_ptr()
        )
    except Exception:  # pragma: no cover - backend without storage pointers
        return False


def _model_device(model: torch.nn.Module) -> torch.device:
    devices = {parameter.device for parameter in model.parameters()}
    if not devices:
        raise ValueError("OSTQuant: the model has no parameters.")
    if len(devices) != 1:
        rendered = ", ".join(sorted(str(device) for device in devices))
        raise ValueError(
            "OSTQuant requires a model on one device; found parameters on "
            f"{rendered}. Load the model with a single-device `device=` (no multi-device `placement=`)."
        )
    return next(iter(devices))


def ostquant_ready(owner) -> None:
    """Validate everything that must fail before the model is mutated."""

    config = getattr(owner, "quantize_config", None)
    if config is None or getattr(config, "method", None) != METHOD.OSTQUANT:
        return
    if config.dynamic:
        raise ValueError("OSTQuant: `dynamic` overrides cannot be used for transform training.")
    if getattr(owner, "checkpoint_source", None) is not None:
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
    if getattr(config.placement, "p2p", None) is not None:
        raise ValueError("OSTQuant does not support `p2p` multi-device placement.")


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    dtype = torch.promote_types(expected.dtype, torch.float32)
    # Accumulate beside the fused logits. The pre-fusion reference may have
    # been parked on the host so it does not overlap fusion and the second
    # forward on the accelerator; move one bounded chunk at a time.
    device = actual.device
    squared_error = actual.new_zeros((), dtype=dtype)
    squared_reference = actual.new_zeros((), dtype=dtype)
    # Widen in chunks so a large vocabulary does not require full FP32 logits.
    elements_per_chunk = 1 << 20
    for actual_chunk, reference_chunk in zip(
        actual.flatten().split(elements_per_chunk),
        expected.flatten().split(elements_per_chunk),
        strict=True,
    ):
        actual_chunk = actual_chunk.to(dtype=dtype)
        reference_chunk = reference_chunk.to(device=device, dtype=dtype)
        difference = actual_chunk - reference_chunk
        squared_error.add_(torch.dot(difference, difference))
        squared_reference.add_(torch.dot(reference_chunk, reference_chunk))
    error, reference = torch.stack((squared_error, squared_reference)).sqrt().tolist()
    return error / max(reference, 1e-12) if math.isfinite(reference) else math.inf


def _neutrality_tolerance(config, storage_dtype: torch.dtype) -> float:
    """The post-fusion logit budget for the model's storage dtype.

    The fusion is exact in the FP32 work dtype; the residual comes from the
    single cast back to the storage dtype. bfloat16 keeps three fewer
    mantissa bits than float16 (eps 2^-7 vs 2^-10), so that cast moves the
    logits about eight times more. Scale the configured budget only when the
    storage dtype is coarser than float16; float16 and float32 keep the
    configured value. The default is tight enough for FP16/FP32 storage and
    the scaled BF16 budget (8e-2) still admits the measured BF16 residual.
    """

    epsilon_ratio = torch.finfo(storage_dtype).eps / torch.finfo(torch.float16).eps
    return float(config.ost_neutrality_tol) * max(1.0, epsilon_ratio)


@torch.inference_mode(False)
def apply_ostquant(
    owner,
    batches: Sequence[Dict[str, torch.Tensor]],
    *,
    log_=None,
) -> Dict[str, float]:
    """Run the transformation optimization, fuse it, and verify neutrality.

    On success the fused model stays on the compute device so the GPTQ loop can
    consume it without a whole-model copy back to the original placement.
    """

    config = owner.quantize_config
    logger = log_ or log
    model = owner.model
    target = owner._pre_quantize_device()
    current = _model_device(model)
    original_device = current
    training_modes = [(module, module.training) for module in model.modules()]
    fused_on_device = False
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
        model.eval()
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
            mse=mse_search_exponent(config),
            grid_budget=config.mse.grid_budget,
            lm_head=bool(config.lm_head),
        )

        # The student replaces the embedding and head weights independently, so
        # a tied pair must be separated before `functional_call` sees it. The
        # fused checkpoint keeps them separate, matching the rotation stage.
        embedding = model.get_submodule(state.embedding_name)
        head = model.get_submodule(state.head_name)
        shared = _weights_share_storage(head.weight, embedding.weight)
        tied = shared or bool(lm_head_is_tied(model, state.head_name))
        original_head_weight = head.weight
        previous_tie = getattr(model.config, "tie_word_embeddings", _MISSING)
        if tied and shared:
            head.weight = torch.nn.Parameter(
                original_head_weight.detach().clone(), requires_grad=original_head_weight.requires_grad,
            )
        if tied:
            model.config.tie_word_embeddings = False

        rollback = None
        try:
            tokenizer = getattr(owner, "tokenizer", None)
            padding_side = getattr(tokenizer, "padding_side", None) or "right"
            pad_token_id = int(getattr(tokenizer, "pad_token_id", None) or 0)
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
                batch_size=config.ost_batch_size,
                micro_batch_size=config.ost_micro_batch_size,
                padding_side=padding_side,
                pad_token_id=pad_token_id,
                teacher_cache=config.ost_teacher_cache,
                teacher_cache_max_mb=config.ost_teacher_cache_max_mb,
            )

            verification = _verification_batch(
                batches,
                current,
                micro_batch_size=config.ost_micro_batch_size,
                padding_side=padding_side,
                pad_token_id=pad_token_id,
            )
            with torch.no_grad():
                pre_fusion_logits = _extract_logits(model(**verification))
            if pre_fusion_logits.device.type != "cpu":
                # Keep only the fused logits on the accelerator while fusion
                # and the second verification forward run. The reference is
                # needed again for the neutrality check, so park it on the
                # host instead of holding two full logits planes in device
                # memory.
                pre_fusion_logits = pre_fusion_logits.to("cpu")

            rollback = fuse_state(state, model)
            with torch.no_grad():
                fused_logits = _extract_logits(model(**verification))
            if not bool(torch.isfinite(fused_logits).all()):
                raise RuntimeError("OSTQuant: the fused model produced non-finite logits.")
            relative = _relative_error(fused_logits, pre_fusion_logits)
            del pre_fusion_logits, fused_logits, verification
            neutrality_tolerance = _neutrality_tolerance(config, state.dtype)
            if not math.isfinite(relative) or relative > neutrality_tolerance:
                raise RuntimeError(
                    "OSTQuant: the fused transformations changed the unquantized "
                    f"logits (relative error {relative:.3e}, tolerance "
                    f"{neutrality_tolerance:.3e}). No weights were changed."
                )
        except BaseException:
            if rollback is not None:
                rollback()
            if tied:
                head.weight = original_head_weight
                if previous_tie is _MISSING:
                    if hasattr(model.config, "tie_word_embeddings"):
                        delattr(model.config, "tie_word_embeddings")
                else:
                    model.config.tie_word_embeddings = previous_tie
            raise

        stats["neutrality_relative_error"] = relative
        # Fusion passed its neutrality check, so the host snapshots are no
        # longer needed for rollback. Unbind them now instead of holding the
        # full host copy through staging and the GPTQ loop.
        del rollback
        if tied:
            # The student split the tied pair before training and the fused
            # model now owns independent embedding and head storage. Refresh
            # the load-time snapshot so writers and the GPTQ loop resolve the
            # head from the live layout instead of the original checkpoint.
            snapshot_materialized_tied_weights(model)
        logger.info(
            "OSTQuant: fused %d layers (neutrality error %.3e, final loss %.6f).",
            len(state.layers),
            relative,
            stats.get("final_loss", 0.0),
        )
        stats["staged_fused_checkpoint"] = False
        if bool(getattr(config, "ost_stage_fused_checkpoint", False)):
            from .stage import stage_fused_model

            try:
                stats["staged_fused_checkpoint"] = stage_fused_model(
                    owner, model, logger=logger
                )
            except Exception as exc:
                # Staging is a memory optimization, not a correctness step.
                # Keep the fused model when the temporary checkpoint cannot be
                # built or reopened.
                logger.warn(
                    "OSTQuant: fused checkpoint staging failed (%s); keeping "
                    "the materialized model.",
                    type(exc).__name__,
                )
        # Keep the fused model on `current`. The GPTQ loop starts on this
        # device, captures its first-layer inputs there, and returns every
        # finished layer to CPU as it advances. Copying the whole model back
        # here only adds a full device-to-host transfer and a host-to-device
        # transfer for every decoder layer the loop stages next.
        fused_on_device = True
        return stats
    finally:
        for module, was_training in training_modes:
            module.training = was_training
        if not fused_on_device and current != original_device:
            # A failed stage must not leave the mutated model on the
            # accelerator. The successful path deliberately leaves it there
            # for the GPTQ loop to consume.
            model.to(original_device)


__all__ = ["apply_ostquant", "ostquant_ready"]
