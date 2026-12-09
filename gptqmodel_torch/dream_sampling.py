# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Dream's shifted-logit diffusion over a mutable bidirectional token canvas."""

import torch
from torch.nn import functional as F


def top_p_logits(logits, top_p):
    scores, order = logits.sort(dim=-1, descending=True, stable=True)
    probabilities = scores.softmax(dim=-1)
    # Keep the token that reaches the probability threshold.
    discard = probabilities.cumsum(dim=-1)[..., :-1] > top_p
    discard = F.pad(discard, (1, 0), value=False)
    return logits.masked_fill(torch.zeros_like(discard).scatter_(-1, order, discard), torch.finfo(logits.dtype).min)


def top_k_logits(logits, top_k):
    threshold = logits.topk(min(top_k, logits.size(-1)), dim=-1).values[..., -1, None]
    # Including every tie is independent of the order returned by topk.
    return logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)


def sample_tokens(logits, temperature=0.0, top_p=None, top_k=None, margin_confidence=False, neg_entropy=False):
    temperature = temperature or 0.0
    if temperature > 0:
        logits = logits / temperature
    if top_p is not None and top_p < 1:
        logits = top_p_logits(logits, top_p)
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = logits.softmax(dim=-1)
    if temperature > 0 and probs.numel():
        tokens = torch.multinomial(probs, 1).squeeze(-1)
        confidence = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    else:
        confidence, tokens = probs.max(dim=-1)
    if margin_confidence:
        values = probs.topk(2, dim=-1).values
        confidence = values[:, 0] - values[:, 1]
    if neg_entropy:
        probabilities = probs.float()
        confidence = (probabilities * (probabilities + 1e-10).log()).sum(dim=-1)
    return confidence, tokens


def _select_refinements(confidence, masked, fraction, temperature):
    counts = (masked.sum(dim=-1) * fraction).long()
    maximum = int(counts.max())
    if not maximum:
        return torch.zeros_like(masked)
    if not temperature:
        selected = confidence.argsort(dim=-1, descending=True, stable=True)[:, :maximum]
    else:
        # The sample is without replacement. Rows with fewer live slots may
        # draw beyond their own budget, which the rank mask discards.
        scores = (confidence / temperature).softmax(dim=-1).nan_to_num()
        scores = torch.where(masked.any(dim=-1, keepdim=True), scores, 1.0)
        selected = torch.multinomial(scores, maximum)
    within_budget = torch.arange(maximum, device=masked.device)[None, :] < counts[:, None]
    return torch.zeros_like(masked).scatter_(-1, selected, within_budget) & masked


def dream_refinement(forward, ids, attention_mask, config, *, tokens_hook=None, logits_hook=None, history=None):
    """Yield the canvas and a final-step flag after each denoising pass."""
    extra = config.max_length - ids.size(1)
    canvas = F.pad(ids, (0, extra), value=config.mask_token_id)
    keep, positions = None, None
    if attention_mask is not None and not attention_mask.bool().all():
        keep = F.pad(attention_mask.bool(), (0, extra), value=True)
        positions = (keep.long().cumsum(dim=-1) - 1).masked_fill(~keep, 1)
        keep = keep[:, None, :, None] & keep[:, None, None, :]
    if tokens_hook is not None:
        canvas = tokens_hook(None, canvas, None)
    times = torch.linspace(1, config.eps, config.steps + 1, device=ids.device)
    sampling = (config.temperature, config.top_p, config.top_k)
    for step in range(config.steps):
        masked = canvas == config.mask_token_id
        if attention_mask is not None:
            masked[:, :ids.size(1)] &= attention_mask.bool()
        scores = forward(canvas, keep, positions, use_cache=False).logits
        shifted = torch.cat((scores[:, :1], scores[:, :-1]), dim=1)
        if logits_hook is not None:
            shifted = logits_hook(step, canvas, shifted)
        last = step == config.steps - 1
        fraction = 1.0 if last else 1 - times[step + 1] / times[step]
        if config.alg == "origin":
            update = torch.rand(int(masked.sum()), device=canvas.device) < fraction
            chosen = masked.clone()
            chosen[masked] = update
            _, tokens = sample_tokens(shifted[chosen], *sampling)
            canvas[chosen] = tokens
        else:
            confidence, tokens = sample_tokens(
                shifted[masked], *sampling, margin_confidence=config.alg == "topk_margin",
                neg_entropy=config.alg == "entropy",
            )
            if last:
                canvas[masked] = tokens
            else:
                ranking = confidence.new_full(canvas.shape, -torch.inf)
                ranking[masked] = confidence
                chosen = _select_refinements(ranking, masked, fraction, config.alg_temp)
                proposals = torch.full_like(canvas, config.mask_token_id)
                proposals[masked] = tokens
                canvas[chosen] = proposals[chosen]
        if tokens_hook is not None:
            canvas = tokens_hook(step, canvas, shifted)
        if history is not None:
            history.append(canvas.clone())
        yield canvas, last
