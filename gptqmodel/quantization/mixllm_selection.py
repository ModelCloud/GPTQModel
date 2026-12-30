# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Global output-channel salience selection for MixLLM."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, Optional

import torch
import torch.nn.functional as F

from ..utils.logger import setup_logger
from ..utils.torch import as_torch_device, tf32_high_precision_guard


log = setup_logger()


class MixLLMGradientError(ValueError):
    """Explicit MixLLM salience calibration error."""


def salience_from_gradients(
    gradients: Dict[str, torch.Tensor],
    deltas: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Compute per-output-row salience ``mean_d |u_d + u_d^2 / 2|``.

    ``u_d = g_d^T delta`` is the first-order weight-gradient dot product.
    Inputs may be ``[O, K]`` (one sample) or ``[D, O, K]`` (averaged over
    samples); every sample is scored before averaging.
    """

    if set(gradients) != set(deltas):
        raise MixLLMGradientError("MixLLM gradients and deltas must name the same projections.")
    scores = {}
    for name, gradient in gradients.items():
        delta = deltas[name]
        if gradient.shape != delta.shape:
            raise MixLLMGradientError(
                f"MixLLM gradient/delta shape mismatch for `{name}`: {tuple(gradient.shape)} vs {tuple(delta.shape)}."
            )
        if gradient.ndim == 2:
            gradient = gradient.unsqueeze(0)
            delta = delta.unsqueeze(0)
        elif gradient.ndim != 3:
            raise MixLLMGradientError("MixLLM gradient tensors must be [O, K] or [D, O, K].")
        u = (gradient.to(torch.float64) * delta.to(torch.float64)).sum(dim=-1)
        per_sample = (u + 0.5 * u.square()).abs()
        scores[name] = per_sample.mean(dim=0).to(torch.float32)
    return scores


def select_high_rows(scores: Dict[str, torch.Tensor], total_rows: int) -> Dict[str, list[int]]:
    """Select ``total_rows`` globally most salient rows with stable ties.

    Rows are ordered by descending salience; exact ties resolve by module
    insertion order then row index. Returned per-module indices are sorted.
    """

    names = list(scores)
    for name in names:
        score = scores[name]
        if score.ndim != 1 or not torch.is_tensor(score):
            raise MixLLMGradientError(f"MixLLM salience for `{name}` must be a 1-D tensor.")
    if total_rows < 0:
        raise MixLLMGradientError("MixLLM total high-row count must be non-negative.")
    flat = torch.cat([scores[name].to(torch.float64) for name in names]) if names else torch.empty(0)
    if total_rows > flat.numel():
        raise MixLLMGradientError(
            f"MixLLM requested {total_rows} high rows but only {flat.numel()} rows exist."
        )
    selected = {name: [] for name in names}
    if total_rows == 0 or not names:
        return selected
    # Stable descending sort keeps the original module/row order for ties.
    _, order = torch.sort(flat, descending=True, stable=True)
    chosen = order[:total_rows].tolist()
    offsets = []
    cursor = 0
    for name in names:
        length = int(scores[name].numel())
        offsets.append((name, cursor, cursor + length))
        cursor += length
    for flat_index in chosen:
        for name, start, stop in offsets:
            if start <= flat_index < stop:
                selected[name].append(flat_index - start)
                break
    for name in names:
        selected[name] = sorted(selected[name])
    return selected


def _strip_sequence(ids: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    ids = ids.reshape(-1)
    if mask is None:
        return ids
    keep = mask.reshape(-1).bool()
    return ids[keep]


@torch.inference_mode(False)
def collect_mixllm_scores(
    model: torch.nn.Module,
    projections: Dict[str, torch.nn.Module],
    batches: Iterable[dict],
    *,
    device,
    low_delta_fn: Callable[[torch.Tensor], torch.Tensor],
    exclude_token_ids: Optional[Iterable[int]] = None,
) -> Dict[str, torch.Tensor]:
    """Collect mean per-output-row MixLLM salience on CPU.

    Each calibration sequence runs one next-token cross-entropy backward pass.
    For every observed projection the weight gradient ``g = dL/dW`` is dotted
    with the fixed low-bit quantization delta, and Eq. (4) is accumulated.
    """

    if not projections:
        raise MixLLMGradientError("MixLLM salience collection requires at least one projection.")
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
    handles = []
    scores = {
        name: torch.zeros(int(module.out_features), dtype=torch.float64, device="cpu")
        for name, module in projections.items()
    }
    counts = dict.fromkeys(projections, 0)
    observed = set()
    captures = {name: [] for name in projections}
    sequences = 0

    try:
        model.eval()
        model.requires_grad_(False)
        deltas = {}
        for name, module in projections.items():
            with torch.no_grad():
                weight = module.weight.detach()
                delta = low_delta_fn(weight)
                if tuple(delta.shape) != tuple(weight.shape):
                    raise MixLLMGradientError(
                        f"MixLLM delta shape mismatch for `{name}`."
                    )
                deltas[name] = delta.to(device="cpu", dtype=torch.float64)

        def make_hook(name: str):
            def hook(module, args, output):
                if not args or not torch.is_tensor(args[0]):
                    raise MixLLMGradientError(f"MixLLM projection `{name}` has no tensor input.")
                entry = [args[0].detach(), None]
                captures[name].append(entry)

                def save_gradient(gradient):
                    entry[1] = gradient.detach()

                if not torch.is_tensor(output):
                    raise MixLLMGradientError(f"MixLLM projection `{name}` produced a non-tensor output.")
                if not output.requires_grad:
                    output.requires_grad_(True)
                output.register_hook(save_gradient)

            return hook

        for name, module in projections.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        embeddings = model.get_input_embeddings()
        handles.append(
            embeddings.register_forward_hook(
                lambda _m, _a, output: output.requires_grad_(True) if torch.is_tensor(output) else output
            )
        )

        with torch.inference_mode(False), torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False), tf32_high_precision_guard():
            for batch in batches:
                ids = torch.as_tensor(batch["input_ids"], dtype=torch.long)
                mask = batch.get("attention_mask")
                if mask is not None:
                    mask = torch.as_tensor(mask)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                    if mask is not None:
                        mask = mask.unsqueeze(0)
                for row_ids, row_mask in zip(ids.split(1), (mask.split(1) if mask is not None else [None] * len(ids))):
                    tokens = _strip_sequence(row_ids[0], None if row_mask is None else row_mask[0])
                    if tokens.numel() < 2:
                        continue
                    tokens = tokens.to(device=device, dtype=torch.long)
                    keep = None
                    if excluded_set:
                        keep = torch.ones_like(tokens, dtype=torch.bool)
                        for token_id in excluded_set:
                            keep &= tokens != token_id
                    logits = model(input_ids=tokens[None, :], use_cache=False).logits
                    if not torch.is_tensor(logits) or logits.ndim != 3:
                        raise MixLLMGradientError("MixLLM salience requires causal-LM logits.")
                    shifted = logits[:, :-1, :].float()
                    labels = tokens[1:].to(device)
                    keep_rows = None
                    if keep is not None:
                        # Shifted logits at positions 0..L-2 predict targets
                        # tokens[1..L-1], so exclusion is keyed on target
                        # positions. The same mask selects the matching input
                        # rows after dropping the final (unpredicted) position.
                        keep_rows = keep[1:]
                        if not bool(keep_rows.any()):
                            continue
                        shifted = shifted[:, keep_rows, :]
                        labels = labels[keep_rows]
                    loss = F.cross_entropy(
                        shifted.reshape(-1, shifted.shape[-1]),
                        labels.reshape(-1),
                        reduction="mean",
                    )
                    if not torch.isfinite(loss):
                        raise MixLLMGradientError("MixLLM salience loss is non-finite.")
                    loss.backward()
                    for name, module in projections.items():
                        contributed = False
                        for input_tensor, output_gradient in captures[name]:
                            if output_gradient is None:
                                continue
                            x = input_tensor.reshape(-1, input_tensor.shape[-1]).to(torch.float64)
                            g = output_gradient.reshape(-1, output_gradient.shape[-1]).to(torch.float64)
                            if keep_rows is not None:
                                if x.shape[0] != keep_rows.numel() + 1:
                                    raise MixLLMGradientError(
                                        f"MixLLM cannot align token exclusions for `{name}`."
                                    )
                                x = x[:-1][keep_rows]
                                g = g[:-1][keep_rows]
                            weight_grad = g.transpose(0, 1) @ x
                            delta = deltas[name].to(device=device)
                            u = (weight_grad * delta).sum(dim=1)
                            score = (u + 0.5 * u.square()).abs().to(device="cpu", dtype=torch.float64)
                            scores[name].add_(score)
                            contributed = True
                        if contributed:
                            observed.add(name)
                            counts[name] += 1
                        captures[name].clear()
                    model.zero_grad(set_to_none=True)
                    sequences += 1
                    if sequences % 16 == 0:
                        log.info(f"MixLLM: scored salience for {sequences} calibration sequences")

        if sequences == 0:
            raise MixLLMGradientError("MixLLM salience calibration requires at least one sequence.")
        for name, total in scores.items():
            if name not in observed or counts[name] <= 0:
                raise MixLLMGradientError(
                    f"MixLLM salience for `{name}` was never observed during calibration."
                )
            total.div_(counts[name])
            if not bool(torch.isfinite(total).all()):
                raise MixLLMGradientError(f"MixLLM salience for `{name}` is non-finite.")
        return {name: total.to(torch.float32) for name, total in scores.items()}
    finally:
        for handle in handles:
            handle.remove()
        for parameter, old in zip(parameters, requires_grad, strict=True):
            parameter.requires_grad_(old)
        model.train(training_modes[0][1])
        for module, was_training in training_modes:
            module.training = was_training
