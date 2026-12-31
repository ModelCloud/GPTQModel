# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fisher-sampled output-gradient diagonal precomputation for KronQ."""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

import torch
from torch.nn.functional import cross_entropy

from ..utils.logger import setup_logger
from ..utils.torch import as_torch_device, tf32_high_precision_guard


log = setup_logger()


class KronQGradientError(ValueError):
    """Explicit KronQ calibration or gradient-collection error."""


def _strip_sequence(
    ids: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if mask is None:
        return ids.reshape(-1)
    keep = mask.reshape(-1).bool()
    return ids.reshape(-1)[keep]


@torch.inference_mode(False)
def collect_kronq_gradients(
    model: torch.nn.Module,
    projections: Dict[str, torch.nn.Module],
    batches: Iterable[dict],
    *,
    device,
    seed: int = 0,
    fisher_samples: int = 1,
    exclude_token_ids: Optional[Iterable[int]] = None,
) -> Dict[str, torch.Tensor]:
    """Collect per-projection output-gradient Gram diagonals on CPU.

    For every stripped calibration sequence, sample ``fisher_samples`` label
    sequences from the shifted causal-LM logits and accumulate
    the diagonal of ``g^T g * 2 / kept_tokens`` per projection. Each
    projection is averaged over its observed backward passes.
    """

    if not projections:
        raise KronQGradientError("KronQ gradient collection requires at least one projection.")
    if isinstance(fisher_samples, bool) or not isinstance(fisher_samples, int) or fisher_samples <= 0:
        raise KronQGradientError(
            f"KronQ fisher_samples must be a positive integer, got {fisher_samples!r}."
        )
    device = as_torch_device(device)
    excluded = (
        tuple(int(token_id) for token_id in exclude_token_ids)
        if exclude_token_ids is not None
        else ()
    )
    excluded_set = set(excluded)

    parameters = list(model.parameters())
    requires_grad = [parameter.requires_grad for parameter in parameters]
    training_modes = [(module, module.training) for module in model.modules()]
    forward_handles = []
    diagonals = {name: torch.zeros(
        int(module.out_features),
        dtype=torch.float32,
        device="cpu",
    ) for name, module in projections.items()}
    counts = dict.fromkeys(projections, 0)
    rng = torch.Generator(device=device).manual_seed(int(seed))
    sequences = 0

    try:
        model.eval()
        model.requires_grad_(False)

        def make_hook(name: str):
            def hook(module, args, output):
                del module, args
                if not torch.is_grad_enabled():
                    return

                def accumulate(gradient):
                    rows = gradient.reshape(-1, gradient.shape[-1])
                    if keep is not None:
                        if rows.shape[0] != keep.shape[0]:
                            raise KronQGradientError(
                                f"KronQ cannot apply token exclusions to `{name}`: "
                                "the projection gradient rows differ from the input tokens."
                            )
                        rows = rows[keep.to(rows.device)]
                    kept = rows.shape[0]
                    if kept <= 0:
                        return
                    # One FP32 copy holds the scaled rows; the square and
                    # reduction run in place so the hook does not overlap
                    # three full-size FP32 planes for a wide projection.
                    scaled = rows.to(dtype=torch.float32, copy=True)
                    scaled.mul_(math.sqrt(2.0 / kept))
                    scaled.square_()
                    diagonal = scaled.sum(dim=0)
                    diagonals[name].add_(diagonal.to(device="cpu"))
                    counts[name] += 1

                output.register_hook(accumulate)

            return hook

        hooks = {name: make_hook(name) for name in projections}
        for name, module in projections.items():
            forward_handles.append(module.register_forward_hook(hooks[name]))
        embeddings = model.get_input_embeddings()
        forward_handles.append(
            embeddings.register_forward_hook(
                lambda _module, _args, output: output.requires_grad_(True)
            )
        )

        with torch.inference_mode(False), torch.enable_grad(), tf32_high_precision_guard():
            for batch in batches:
                ids = batch["input_ids"].to(device)
                mask = batch.get("attention_mask")
                if mask is not None:
                    mask = mask.to(device)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                    if mask is not None:
                        mask = mask.unsqueeze(0)
                rows_ids = ids.split(1)
                rows_mask = (
                    mask.split(1) if mask is not None else [None] * len(rows_ids)
                )
                for row_ids, row_mask in zip(rows_ids, rows_mask, strict=True):
                    tokens = _strip_sequence(row_ids[0], None if row_mask is None else row_mask[0])
                    if tokens.numel() == 0:
                        continue
                    if tokens.numel() < 2:
                        raise KronQGradientError(
                            "KronQ gradient calibration requires at least two tokens per sequence."
                        )
                    tokens = tokens.to(device=device, dtype=torch.long)
                    keep = None
                    if excluded_set:
                        keep = torch.ones_like(tokens, dtype=torch.bool)
                        for token_id in excluded_set:
                            keep &= tokens != token_id
                        if bool(keep.all()):
                            keep = None
                    logits = model(input_ids=tokens[None, :], use_cache=False).logits
                    if not hasattr(logits, "ndim") or logits.ndim != 3:
                        raise KronQGradientError(
                            "KronQ gradient calibration requires causal-LM logits "
                            "with shape [batch, tokens, vocab]."
                        )
                    shift_logits = logits[:, :-1, :]
                    if shift_logits.shape[1] == 0:
                        raise KronQGradientError(
                            "KronQ gradient calibration requires at least one shifted token."
                        )
                    probs = shift_logits.float().softmax(dim=-1)
                    # A NaN softmax row can trigger a device assertion in multinomial.
                    if not bool(torch.isfinite(probs.detach().amax())):
                        raise KronQGradientError(
                            "KronQ gradient calibration produced non-finite sampling probabilities."
                        )
                    flat_probs = probs.reshape(-1, probs.shape[-1])
                    sampled_labels = [
                        torch.multinomial(flat_probs, 1, generator=rng).reshape(
                            shift_logits.shape[:2]
                        )
                        for _ in range(fisher_samples)
                    ]
                    del probs, flat_probs
                    for sample_index, sampled in enumerate(sampled_labels):
                        loss = cross_entropy(
                            shift_logits.float().reshape(-1, shift_logits.shape[-1]),
                            sampled.reshape(-1),
                            reduction="mean",
                        )
                        if not bool(torch.isfinite(loss).all()):
                            raise KronQGradientError(
                                "KronQ gradient calibration produced a non-finite loss."
                            )
                        loss.backward(retain_graph=sample_index + 1 < fisher_samples)
                    del logits, shift_logits, sampled_labels
                    sequences += 1
                    if sequences % 16 == 0:
                        log.info(
                            f"KronQ: collected output-gradient diagonals for {sequences} sequences"
                        )

        if sequences == 0:
            raise KronQGradientError(
                "KronQ gradient calibration requires at least one nonempty sequence."
            )
        for name, diagonal in diagonals.items():
            count = counts[name]
            if count <= 0:
                raise KronQGradientError(
                    f"KronQ gradient for `{name}` was never observed during calibration."
                )
            diagonal.div_(count)
            if not bool(torch.isfinite(diagonal).all()):
                raise KronQGradientError(
                    f"KronQ gradient diagonal for `{name}` is non-finite."
                )
        return diagonals
    finally:
        for handle in forward_handles:
            handle.remove()
        for parameter, old in zip(parameters, requires_grad, strict=True):
            parameter.requires_grad_(old)
        model.train(training_modes[0][1])
        for module, was_training in training_modes:
            module.training = was_training


@torch.inference_mode(False)
def collect_model_kronq_gradients(
    qmodel,
    batches,
    *,
    exclude_token_ids=None,
) -> Dict[str, torch.Tensor]:
    """Collect G for every projection that KronQ will quantize."""

    from ..utils.model import get_layers_with_prefixes, has_cpu_offload_hooks
    from ..utils.offload import materialize_remaining_meta_modules

    model, config = qmodel.model, qmodel.quantize_config
    if has_cpu_offload_hooks(model):
        raise KronQGradientError(
            "KronQ gradient calibration does not support CPU-offload dispatch hooks; "
            "load the model with its weights materialized."
        )
    subsets = qmodel.simple_layer_modules(model.config, config)
    layers, paths = get_layers_with_prefixes(model, qmodel.extract_layers_node())
    projections = {}
    for index, (path, layer) in enumerate(zip(paths, layers, strict=True)):
        if not qmodel.should_quantize_layer(layer, path, index, config):
            continue
        for subset in subsets:
            for relative in subset:
                name = f"{path}.{relative}"
                if config.dynamic_get(layer_name=name) is False:
                    continue
                try:
                    projection = layer.get_submodule(relative)
                except AttributeError:
                    continue
                if not qmodel.should_quantize_module(model, name, projection, config):
                    continue
                if not isinstance(projection, torch.nn.Linear):
                    raise KronQGradientError(
                        f"KronQ requires a torch.nn.Linear projection at `{name}`."
                    )
                projections[name] = projection
    if config.lm_head and config.dynamic_get(layer_name=qmodel.lm_head) is not False:
        lm_head = model.get_submodule(qmodel.lm_head)
        if not isinstance(lm_head, torch.nn.Linear):
            raise KronQGradientError(
                f"KronQ requires a torch.nn.Linear projection at `{qmodel.lm_head}`."
            )
        projections[qmodel.lm_head] = lm_head
    if not projections:
        raise KronQGradientError(
            "KronQ gradient calibration found no projections to quantize."
        )

    device = as_torch_device(config.placement.device)
    materialize_remaining_meta_modules(qmodel)
    original_device = model.device
    try:
        model.to(device)
        return collect_kronq_gradients(
            model,
            projections,
            batches,
            device=device,
            seed=int(config.seed),
            fisher_samples=int(config.fisher_samples),
            exclude_token_ids=exclude_token_ids,
        )
    finally:
        model.to(original_device)


__all__ = [
    "KronQGradientError",
    "collect_kronq_gradients",
    "collect_model_kronq_gradients",
]
