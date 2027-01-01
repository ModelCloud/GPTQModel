# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime-only policy for generation and native continuous dispatch."""

from collections.abc import Mapping

from gptqmodel_torch.kv_policy import KVCacheConfig


def validate_generation_controls(options):
    """Reject framework selectors before dispatching to any generation backend."""
    config = options.get("generation_config")
    for key in ("cache_implementation", "cache_config", "max_cache_len", "disable_compile", "compile_config"):
        value = config.get(key) if isinstance(config, Mapping) else getattr(config, key, None)
        if key in options or value is not None:
            target = "compile=CompileConfig(...)" if "compile" in key else "kv=KVCacheConfig(...)"
            raise TypeError(f"Generation option {key} was removed. Use {target}")


def resolve_kv(model, kv, *, configuring=False):
    """A call policy replaces the entire model policy, including dense overrides."""
    policy = getattr(model, "kv_config", None) if kv is None else kv
    if policy is not None:
        if not isinstance(policy, KVCacheConfig):
            raise TypeError("kv must be a KVCacheConfig")
        if not configuring and policy.state != getattr(getattr(model, "kv_config", None), "state", None):
            raise ValueError("Recurrent state must be set through configure_kv before generation")
        if policy.backend != "dynamic" and getattr(model, "_runtime_generate", None) is not None:
            raise ValueError("External runtime generation requires dynamic KV")
    return policy


def generate_paged(model, inputs, policy, options, *, batch=False):
    """Run greedy decoder-only requests through the same dispatcher as continuous_batcher."""
    import torch

    from ..models.ports.runtime.paged_attention_cache import GenerationOutput, RequestStatus

    if not batch and (isinstance(inputs, str) or (isinstance(inputs, list) and inputs and isinstance(inputs[0], str))):
        if model.tokenizer is None:
            raise ValueError("Paged text input requires a tokenizer")
        inputs = model.tokenizer(inputs, return_tensors="pt", padding=True, padding_side="left")
    if hasattr(inputs, "items"):
        options = {**inputs, **options}
        inputs = None
    if inputs is None:
        inputs = options.pop("input_ids", None)
    config = getattr(model.model, "generation_config", None)
    budget = options.pop("max_new_tokens", None)
    if type(budget) is not int or budget < 1:
        raise ValueError("Paged generation requires positive max_new_tokens")
    if options.pop("do_sample", False) or options.pop("num_beams", 1) != 1 or not options.pop("use_cache", True):
        raise ValueError("Paged generation requires greedy decoding with use_cache=True")
    eos = options.pop("eos_token_id", getattr(config, "eos_token_id", None))
    eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
    pad = options.pop("pad_token_id", getattr(config, "pad_token_id", None))
    mask = options.pop("attention_mask", None)
    batching = options.pop("batching", None)
    if options:
        raise ValueError(f"Unsupported paged generation options: {sorted(options)}")
    if batch:
        if mask is not None:
            raise ValueError("generate_batch requires unpadded token lists")
        if not isinstance(inputs, (tuple, list)) or not all(isinstance(row, (list, tuple)) for row in inputs):
            raise TypeError("generate_batch requires a list of token lists")
        prompts = inputs
    else:
        if not torch.is_tensor(inputs) or inputs.ndim != 2 or inputs.dtype not in (torch.long, torch.int):
            raise ValueError("Paged generation requires a batch of integer input_ids")
        prompts = inputs.tolist()
        if mask is not None:
            if (
                not torch.is_tensor(mask) or mask.shape != inputs.shape
                or not ((mask == 0) | (mask == 1)).all()
                or (mask[:, 1:] < mask[:, :-1]).any()
            ):
                raise ValueError("Paged generation requires a binary left-padding mask")
            prompts = [row[-n:] if n else [] for row, n in zip(prompts, mask.sum(-1).long().tolist())]
    if not prompts or any(not row for row in prompts):
        raise ValueError("Paged generation requires nonempty prompts")
    dispatch = model.continuous_dispatch(kv=policy, batching=batching)
    generated = [[] for _ in prompts]
    for i, prompt in enumerate(prompts):
        dispatch.submit(i, prompt, max_new_tokens=budget, eos_token_ids=eos)
    remaining = len(prompts)
    while remaining:
        for i, token, done in dispatch.step():
            generated[i].append(token)
            remaining -= int(done)
    if batch:
        return {
            str(i): GenerationOutput(request_id=str(i), prompt_ids=list(prompt), generated_tokens=generated[i],
                                     status=RequestStatus.FINISHED)
            for i, prompt in enumerate(prompts)
        }
    width = max(map(len, generated))
    if pad is None:
        pad = eos[0] if eos else 0
    suffix = inputs.new_tensor([row + [pad] * (width - len(row)) for row in generated])
    return torch.cat((inputs, suffix), dim=1)
