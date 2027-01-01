# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Expert-Balanced Self-Sampling (EBSS) for MoE calibration.

Clean-room implementation of Algorithm 1 in:

    Zhixuan Chen, Xing Hu, Dawei Yang, Zukang Xu, Xu Chen, Zhihang Yuan,
    Sifan Zhou, and Jiangyong Yu.  "MoEQuant: Enhancing Quantization for
    Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and
    Affinity Guidance."  ICML 2025, PMLR 267:8245-8260.
    https://arxiv.org/abs/2505.03804

The public MoEQuant implementation uses a greedy corpus filter for its
calibration set; this module follows the paper's beam search instead.  It
keeps the retained branches in one batched KV cache and advances them with
one batched single-token forward per step.  Cache types that cannot reorder
their batch axis keep the per-branch fallback.

The generated token IDs are fed directly to ``CalibrationConfig`` as
``List[List[int]]``.  Decoding and re-tokenizing would change the model's own
distribution and is deliberately avoided.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from ..quantization.config import EBSSConfig
from .deterministic_order import deterministic_topk
from .logger import setup_logger
from .model import (
    MOE_TOPK_FIELD_NAMES,
    _get_local_expert_count,
    find_moe_routing_modules,
)
from .p2p import safe_module_to, safe_move_to


log = setup_logger()

_INTEGER_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _router_top_k(router: nn.Module, indices: Optional[torch.Tensor]) -> int:
    for field_name in MOE_TOPK_FIELD_NAMES:
        value = getattr(router, field_name, None)
        if isinstance(value, int) and value > 0:
            return value
    if indices is not None and indices.ndim >= 1 and indices.shape[-1] > 0:
        return int(indices.shape[-1])
    raise ValueError(
        f"EBSS: router `{type(router).__name__}` exposes neither a positive top-k "
        "field nor integer routing indices."
    )


def _router_num_experts(router: nn.Module, indices: Optional[torch.Tensor]) -> int:
    value = _get_local_expert_count(router)
    if value is not None:
        return value
    if indices is not None and indices.numel() > 0:
        return int(indices.max().item()) + 1
    raise ValueError(
        f"EBSS: router `{type(router).__name__}` exposes no expert count; "
        "cannot compute the expert-balance term."
    )


def _extract_router_indices(output: Any, router: nn.Module) -> torch.Tensor:
    """Return the router's hard top-k assignments from any supported shape.

    Ports on the Transformers 5.23 ABI return either ``(logits, scores,
    indices)`` or a plain logits tensor.  Integer tensors in a tuple are the
    authoritative assignments; a logits-only router is resolved with its own
    ``top_k``.  Anything else fails closed instead of guessing.
    """

    indices: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None

    if isinstance(output, dict):
        for key in ("indices", "top_k_index", "selected_experts"):
            value = output.get(key)
            if torch.is_tensor(value) and value.dtype in _INTEGER_DTYPES:
                indices = value
                break
        for key in ("logits", "router_logits"):
            value = output.get(key)
            if torch.is_tensor(value) and value.is_floating_point():
                logits = value
                break
    elif isinstance(output, (tuple, list)):
        for value in output:
            if torch.is_tensor(value) and value.dtype in _INTEGER_DTYPES:
                indices = value
            elif torch.is_tensor(value) and value.is_floating_point() and logits is None:
                logits = value
    elif torch.is_tensor(output):
        if output.dtype in _INTEGER_DTYPES:
            indices = output
        elif output.is_floating_point():
            logits = output

    if indices is None and logits is not None:
        expert_count = _get_local_expert_count(router)
        if logits.ndim == 0 or (expert_count is not None and logits.shape[-1] != expert_count):
            raise ValueError(f"EBSS: expected logits with an expert axis of size {expert_count}, got {logits.shape}.")
        top_k = _router_top_k(router, None)
        indices = torch.topk(logits, min(top_k, int(logits.shape[-1])), dim=-1).indices

    if indices is None:
        raise ValueError(
            f"EBSS: router `{type(router).__name__}` returned no integer routing "
            "indices and no logits; cannot compute expert usage."
        )
    if indices.ndim == 1:
        return indices.reshape(-1, 1)
    if indices.ndim == 2:
        return indices
    if indices.ndim == 3 and indices.shape[-1] == 1:
        return indices.squeeze(-1)
    if indices.ndim == 3 and indices.shape[1] == 1:
        return indices.squeeze(1)
    raise ValueError(
        "EBSS: unsupported router-index shape "
        f"{tuple(indices.shape)}; expected [tokens], [tokens, top_k], or a "
        "singleton trailing/leading expert axis."
    )


class _RoutingObserver:
    """Collect one forward pass's hard expert assignments, keyed by layer."""

    def __init__(self, model: nn.Module):
        self.model = model
        self._handles: List[Any] = []
        self._current: Dict[str, torch.Tensor] = {}
        self._num_experts: Dict[str, int] = {}

    def __enter__(self) -> "_RoutingObserver":
        candidates = set(find_moe_routing_modules(self.model))
        routers = {name: module for name, module in self.model.named_modules() if name and module in candidates}
        # LM heads and MoE blocks can mirror their gates' top-k metadata.
        # Their outputs are vocabulary logits or hidden states, not routes.
        ancestors = set()
        for name in routers:
            parent = name.rpartition(".")[0]
            while parent and parent not in ancestors:
                ancestors.add(parent)
                parent = parent.rpartition(".")[0]
        if not routers:
            raise ValueError(
                "EBSS requires a MoE model with discoverable routing modules; "
                "none were found."
            )
        try:
            for name, router in routers.items():
                if name in ancestors:
                    continue
                self._handles.append(router.register_forward_hook(self._make_hook(name, router)))
        except BaseException:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._current.clear()
        return False

    def _make_hook(self, key: str, router: nn.Module):
        def hook(_module, _inputs, output):
            indices = _extract_router_indices(output, router)
            num_experts = _router_num_experts(router, indices)
            previous = self._num_experts.get(key)
            if previous is not None and previous != num_experts:
                raise ValueError(
                    f"EBSS: routers in `{key}` disagree on the expert count "
                    f"({previous} vs {num_experts}); cannot build one balance term."
                )
            self._num_experts[key] = num_experts
            # Keep the batch axis so a batched beam step can attribute each
            # routing decision to its own candidate.  ``indices`` is
            # [tokens, top_k]; EBSS incremental forwards carry one token per
            # batch row, so every row here is one candidate.
            rows = indices.reshape(indices.shape[0], -1).to(torch.int64)
            row_offsets = torch.arange(
                rows.shape[0], dtype=torch.int64, device=rows.device
            ).unsqueeze(1) * num_experts
            flat = (rows + row_offsets).masked_select(
                (rows >= 0) & (rows < num_experts)
            )
            counts = torch.bincount(
                flat.to(device="cpu"),
                minlength=rows.shape[0] * num_experts,
            ).reshape(rows.shape[0], num_experts).to(torch.int64)
            existing = self._current.get(key)
            if existing is None:
                self._current[key] = counts
            elif existing.shape[0] != counts.shape[0]:
                raise ValueError(
                    f"EBSS: router `{key}` changed its batch size within one "
                    f"forward ({existing.shape[0]} vs {counts.shape[0]})."
                )
            else:
                self._current[key] = existing + counts

        return hook

    def begin_forward(self) -> None:
        self._current = {}

    def end_forward(self) -> Dict[str, torch.Tensor]:
        if not self._current:
            raise ValueError("EBSS: model forward produced no routing assignments.")
        result = {
            key: value.sum(dim=0).to(torch.int64)
            for key, value in self._current.items()
        }
        self._current = {}
        return result

    def end_forward_split(self) -> Dict[str, torch.Tensor]:
        """Return per-batch-row routing counts from the last forward."""

        if not self._current:
            raise ValueError("EBSS: model forward produced no routing assignments.")
        result = {key: value.clone() for key, value in self._current.items()}
        self._current = {}
        return result

    @property
    def num_experts(self) -> Dict[str, int]:
        return dict(self._num_experts)


@dataclass
class _Candidate:
    tokens: List[int]
    log_prob_sum: float
    usage: Dict[str, torch.Tensor]
    cache: Any
    log_probs: torch.Tensor


def _merge_usage(
    base: Dict[str, torch.Tensor],
    extra: Dict[str, torch.Tensor],
    num_experts: Dict[str, int],
) -> Dict[str, torch.Tensor]:
    merged = {key: value.clone() for key, value in base.items()}
    for key, counts in extra.items():
        existing = merged.get(key)
        if existing is None:
            merged[key] = counts.clone()
        else:
            merged[key] = existing + counts
    for key in num_experts:
        merged.setdefault(key, torch.zeros(num_experts[key], dtype=torch.int64))
    return merged


def _expert_balance(usage: Dict[str, torch.Tensor], num_experts: Dict[str, int]) -> float:
    """Return the paper's layer-averaged expert-balance term (Eq. 3-4)."""

    sigmas: List[float] = []
    for key, counts in usage.items():
        expert_count = int(num_experts.get(key, 0))
        total = int(counts.sum().item())
        if expert_count <= 1 or total <= 0:
            sigmas.append(0.0)
            continue
        frequencies = counts.to(dtype=torch.float64) / float(total)
        sigmas.append(float(frequencies.std(correction=1).item()))
    if not sigmas:
        return 0.0
    return sum(sigmas) / float(len(sigmas))


def _candidate_scores(
    candidates: Sequence["_Candidate"],
    vocab_size: int,
    num_experts: Dict[str, int],
    temperature: float,
) -> torch.Tensor:
    """Write each beam's score into one flat buffer for deterministic selection."""

    scores = torch.empty(
        len(candidates) * vocab_size,
        dtype=torch.float32,
        device=candidates[0].log_probs.device,
    )
    offset = 0
    for candidate in candidates:
        sigma = _expert_balance(candidate.usage, num_experts)
        length = len(candidate.tokens)
        block = scores[offset : offset + vocab_size]
        offset += vocab_size
        block.copy_(candidate.log_probs)
        block.add_(candidate.log_prob_sum)
        block.neg_()
        block.div_(float(length + 1))
        block.add_(sigma / float(temperature))
    return scores


def _input_device(model: nn.Module) -> torch.device:
    embeddings = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embeddings is not None:
        for parameter in embeddings.parameters():
            if not parameter.is_meta:
                return parameter.device
    for parameter in model.parameters():
        if not parameter.is_meta:
            return parameter.device
    raise ValueError("EBSS requires materialized model weights; the model is still on meta.")


def _model_tensor_bytes(model: nn.Module) -> int:
    """Bytes held by the model's distinct parameters and buffers."""

    seen = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        if id(tensor) in seen or tensor.is_meta:
            continue
        seen.add(id(tensor))
        total += tensor.numel() * tensor.element_size()
    return total


def _model_fits_on_device(model: nn.Module, device: torch.device) -> bool:
    """Whether a full-model staging copy has room beside the EBSS workspace.

    A CUDA device is the only runtime here that reports free memory cheaply.
    Other runtimes keep the previous best-effort attempt and fall back if the
    allocation raises.
    """

    if device.type != "cuda":
        return True

    from .resource_budget import device_memory_bytes

    free_bytes, _ = device_memory_bytes(device.index)
    if free_bytes is None:
        return True

    weights = _model_tensor_bytes(model)
    # The search holds a KV cache with up to ``width`` rows and a batch of
    # one-token activations. Reserve 10% of the weights (at least 256 MiB) so a
    # full-model move does not leave the search itself without headroom.
    reserve = max(256 * 1024 * 1024, weights // 10)
    return weights + reserve <= free_bytes


def _snapshot_tensor_placements(
    model: nn.Module,
) -> List[Tuple[nn.Module, str, str, torch.device]]:
    """Record every module-owned tensor's device before a staging move."""

    placements: List[Tuple[nn.Module, str, str, torch.device]] = []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            placements.append((module, "_parameters", name, parameter.device))
        for name, buffer in module.named_buffers(recurse=False):
            placements.append((module, "_buffers", name, buffer.device))
    return placements


def _restore_tensor_placements(
    placements: List[Tuple[nn.Module, str, str, torch.device]],
) -> None:
    """Move every recorded tensor back to its original device.

    Tensors are updated through ``.data`` so their identity (and tied
    embedding/head relationships) survives the round trip. That also covers
    non-persistent buffers such as rotary tables.
    """

    with torch.no_grad():
        for module, attribute, name, device in placements:
            holder = getattr(module, attribute, None)
            if holder is None:
                continue
            tensor = holder.get(name)
            if tensor is None or tensor.is_meta or tensor.device == device:
                continue
            tensor.data = safe_move_to(tensor.data, device)


def _move_module_direct_tensors(module: nn.Module, device: torch.device) -> None:
    """Move only ``module``'s own tensors, never its children."""

    with torch.no_grad():
        for _, parameter in list(module.named_parameters(recurse=False)):
            if parameter.is_meta or parameter.device == device:
                continue
            parameter.data = safe_move_to(parameter.data, device)
        for _, buffer in list(module.named_buffers(recurse=False)):
            if buffer.is_meta or buffer.device == device:
                continue
            buffer.data = safe_move_to(buffer.data, device)


def _resolve_decoder_layers(
    model: nn.Module,
    layer_prefixes: Optional[Sequence[str]],
) -> List[nn.Module]:
    """Resolve the decoder-layer modules named by ``extract_layers_node()``."""

    if isinstance(layer_prefixes, str):
        layer_prefixes = (layer_prefixes,)
    modules = dict(model.named_modules())
    layers: List[nn.Module] = []
    seen = set()
    for prefix in layer_prefixes or ():
        if not isinstance(prefix, str) or not prefix:
            continue
        container = modules.get(prefix)
        if container is None:
            continue
        children = list(container.children())
        if not children and any(True for _ in container.parameters()):
            children = [container]
        for child in children:
            if id(child) in seen or not any(True for _ in child.parameters()):
                continue
            seen.add(id(child))
            layers.append(child)
    return layers


def _is_out_of_memory(error: BaseException) -> bool:
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(error, oom_type):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def _empty_device_cache(device: torch.device) -> None:
    if device.type != "cuda":
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


@contextmanager
def _layerwise_model_execution(
    model: nn.Module,
    device: torch.device,
    layer_prefixes: Optional[Sequence[str]],
):
    """Run forwards with one decoder layer resident at a time.

    The ``CpuOffload`` hook moves a layer to the execution device for
    its forward and the chain offloads the previous layer before loading the
    next one. Everything outside the decoder layers (embeddings, rotary
    buffers, final norm and head) is small enough to stay resident.
    """

    from ..weight_loader import cpu_offload_with_hook

    layers = _resolve_decoder_layers(model, layer_prefixes)
    if not layers:
        raise ValueError("EBSS layer-wise staging requires at least one decoder layer.")

    placements = _snapshot_tensor_placements(model)
    hooks: List[Any] = []
    previous = None
    try:
        for layer in layers:
            _, hook = cpu_offload_with_hook(
                layer,
                execution_device=device,
                prev_module_hook=previous,
            )
            hooks.append(hook)
            previous = hook

        layer_modules = {id(module) for layer in layers for module in layer.modules()}
        for module in model.modules():
            if id(module) in layer_modules:
                continue
            _move_module_direct_tensors(module, device)

        yield
    finally:
        for hook in reversed(hooks):
            try:
                hook.offload()
            except Exception as error:
                log.warn("MoEQuant EBSS: could not offload a staged layer: %s", error)
        for hook in hooks:
            try:
                hook.remove()
            except Exception as error:
                log.warn("MoEQuant EBSS: could not remove a staging hook: %s", error)
        _restore_tensor_placements(placements)


def _generate_with_staged_device(
    model: nn.Module,
    config: EBSSConfig,
    *,
    progress: Optional[Any],
    target_device: torch.device,
    layer_prefixes: Optional[Sequence[str]],
) -> List[List[int]]:
    """Run the search on ``target_device``, restoring the model afterwards."""

    placements = _snapshot_tensor_placements(model)

    if _model_fits_on_device(model, target_device):
        log.info(
            "MoEQuant EBSS: staging the full model on %s for the search.",
            target_device,
        )
        try:
            safe_module_to(model, target_device)
        except BaseException as error:
            _restore_tensor_placements(placements)
            if not _is_out_of_memory(error) or torch.device("cpu") == target_device:
                raise
            _empty_device_cache(target_device)
            log.warn(
                "MoEQuant EBSS: the full model did not fit on %s (%s); "
                "switching to layer-wise staging.",
                target_device,
                error,
            )
        else:
            try:
                sentences = _sample_ebss_sequences(
                    model,
                    config,
                    progress=progress,
                    device=target_device,
                )
            except BaseException as error:
                _restore_tensor_placements(placements)
                if not _is_out_of_memory(error):
                    raise
                _empty_device_cache(target_device)
                log.warn(
                    "MoEQuant EBSS: the full-model search ran out of memory on %s; "
                    "switching to layer-wise staging.",
                    target_device,
                )
            else:
                _restore_tensor_placements(placements)
                return sentences
    else:
        log.warn(
            "MoEQuant EBSS: model weights need %.1f MiB but %s does not have "
            "enough free memory; using layer-wise staging.",
            _model_tensor_bytes(model) / (1024 * 1024),
            target_device,
        )

    if _resolve_decoder_layers(model, layer_prefixes):
        try:
            with _layerwise_model_execution(model, target_device, layer_prefixes):
                return _sample_ebss_sequences(
                    model,
                    config,
                    progress=progress,
                    device=target_device,
                )
        except BaseException as error:
            if not _is_out_of_memory(error):
                raise
            _empty_device_cache(target_device)
            log.warn(
                "MoEQuant EBSS: layer-wise staging also ran out of memory on %s; "
                "falling back to the model's existing placement.",
                target_device,
            )
    else:
        log.warn(
            "MoEQuant EBSS: no decoder layers were provided for layer-wise "
            "staging; falling back to the model's existing placement."
        )

    return _sample_ebss_sequences(
        model,
        config,
        progress=progress,
        device=_input_device(model),
    )


def _vocab_size(model: nn.Module) -> int:
    config = getattr(model, "config", None)
    value = getattr(config, "vocab_size", None)
    if isinstance(value, int) and value > 0:
        return value
    embeddings = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if embeddings is not None and getattr(embeddings, "weight", None) is not None:
        return int(embeddings.weight.shape[0])
    raise ValueError("EBSS cannot resolve the model vocabulary size.")


def generate_ebss_calibration(
    model: nn.Module,
    config: EBSSConfig,
    *,
    progress: Optional[Any] = None,
    device: Optional[Any] = None,
    layer_prefixes: Optional[Sequence[str]] = None,
) -> List[List[int]]:
    """Generate ``config.num_sentences`` token sequences with Algorithm 1.

    The first token of each sentence is drawn uniformly from the vocabulary.
    Its constant ``-log V`` prior cancels from every ranking, so ``R_S`` starts
    at zero.  The balance term uses the prefix's routing statistics because the
    next token's routing is only known after the branch is forwarded; the final
    sentence score uses the complete sequence.

    ``progress`` is an optional callable invoked as ``progress(sentence_index,
    total)`` after each sentence.  The model is temporarily switched to eval
    mode; each module's training mode and every routing hook are restored in ``finally``.

    ``device`` requests the device the search must execute on.  When it differs
    from the model's current input-embedding device the model is staged there
    for the search and its previous placement is restored afterwards.  A model
    that does not fit is run one decoder layer at a time using the layer paths
    in ``layer_prefixes`` (normally ``BaseQModel.extract_layers_node()``).
    """

    if not isinstance(config, EBSSConfig):
        raise TypeError("generate_ebss_calibration expects an EBSSConfig.")
    if config.width < 1:
        raise ValueError("EBSS width must be at least 1.")
    max_positions = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if (
        isinstance(max_positions, int)
        and max_positions > 0
        and int(config.seq_len) > max_positions
    ):
        raise ValueError(
            f"EBSS seq_len={int(config.seq_len)} exceeds the model's "
            f"max_position_embeddings={max_positions}."
        )

    from .torch import as_torch_device

    current_device = _input_device(model)
    target_device = None if device is None else as_torch_device(device)
    if target_device is None or target_device == current_device:
        return _sample_ebss_sequences(
            model,
            config,
            progress=progress,
            device=current_device,
        )
    return _generate_with_staged_device(
        model,
        config,
        progress=progress,
        target_device=target_device,
        layer_prefixes=layer_prefixes,
    )


def _cache_reorder_api(cache: Any) -> Optional[str]:
    """Return the API that can duplicate this cache's rows, if any.

    The batched beam step replaces the retained parents' cache rows with one
    forward for all of them, so every layer must be able to reorder and
    duplicate rows on its batch axis.

    ``transformers.Cache`` exposes two names for that, and they are *not*
    interchangeable across layer types: ``batch_select_indices`` is missing
    from ``LinearAttnLayer``, ``LinearAttentionAndStatic*Layer`` and the
    ``Static*`` layers, while ``reorder_cache`` is the beam-search API every
    shipped layer implements.  Probing the ``Cache`` object alone therefore
    accepted hybrid models and then raised
    ``AttributeError: 'LinearAttnLayer' object has no attribute
    'batch_select_indices'`` on the first beam step (#6303).

    ``"batch"`` keeps the existing fast path wherever it is supported, so
    attention-only models are unaffected; ``"reorder"`` adds the hybrid
    families (Mamba / GatedDeltaNet + attention, conv-state LFM2-MoE).
    Legacy tuple caches and custom cache objects have neither and keep the
    per-candidate forward path.
    """

    layers = getattr(cache, "layers", None)
    if layers is None:
        return "batch" if callable(getattr(cache, "batch_select_indices", None)) else None
    if all(callable(getattr(layer, "batch_select_indices", None)) for layer in layers):
        return "batch"
    if all(callable(getattr(layer, "reorder_cache", None)) for layer in layers):
        return "reorder"
    return None


def _sample_ebss_sequences(
    model: nn.Module,
    config: EBSSConfig,
    *,
    progress: Optional[Any],
    device: torch.device,
) -> List[List[int]]:
    vocab_size = _vocab_size(model)
    training_modes = [(module, module.training) for module in model.modules()]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(config.seed))
    sentences: List[List[int]] = []

    observer = _RoutingObserver(model)
    try:
        model.eval()
        with observer:
            with torch.inference_mode():
                for sentence_index in range(config.num_sentences):
                    first = int(torch.randint(0, vocab_size, (1,), generator=generator).item())
                    observer.begin_forward()
                    output = model(
                        input_ids=torch.tensor([[first]], dtype=torch.long, device=device),
                        use_cache=True,
                    )
                    cache = getattr(output, "cache", None)
                    if cache is None:
                        raise ValueError(
                            "EBSS requires a model forward that returns `cache`; "
                            f"{type(model).__name__} returned none."
                        )
                    row_logits = output.logits[0, -1]
                    if row_logits.numel() < vocab_size:
                        vocab_size = int(row_logits.numel())
                    log_probs = torch.log_softmax(
                        row_logits[:vocab_size].to(dtype=torch.float32), dim=-1
                    )
                    del row_logits, output
                    usage = observer.end_forward()
                    candidates = [
                        _Candidate(
                            tokens=[first],
                            log_prob_sum=0.0,
                            usage=_merge_usage({}, usage, observer.num_experts),
                            cache=cache,
                            log_probs=log_probs,
                        )
                    ]
                    reorder_api = _cache_reorder_api(cache)
                    batched_cache = cache if reorder_api is not None else None

                    for step in range(1, int(config.seq_len)):
                        width = min(int(config.width), len(candidates) * vocab_size)
                        scores = _candidate_scores(
                            candidates,
                            vocab_size,
                            observer.num_experts,
                            float(config.temperature),
                        )
                        # A NaN propagates through amin. Individual masked tokens
                        # have infinite cost and are harmless if a finite option exists.
                        valid = torch.isfinite(scores.amin())
                        # Eqs. 9–10 minimize the joint perplexity and imbalance cost.
                        top_indices = deterministic_topk(
                            scores, width, largest=False
                        )[1]
                        del scores
                        # Use the existing host transfer for the validity check.
                        flat_indices = top_indices.masked_fill(~valid, -1).tolist()
                        if flat_indices[0] < 0:
                            raise ValueError("EBSS requires valid token probabilities for beam selection.")
                        del top_indices

                        if batched_cache is not None:
                            # One forward for all retained beams.  Selecting the
                            # parent rows in place is the cache equivalent of
                            # HF beam search's reorder step and replaces the
                            # per-child ``deepcopy``.
                            parent_indices = [
                                flat_index // vocab_size for flat_index in flat_indices
                            ]
                            tokens = [
                                flat_index % vocab_size for flat_index in flat_indices
                            ]
                            reorder_indices = torch.tensor(
                                parent_indices,
                                dtype=torch.long,
                                device=device,
                            )
                            if reorder_api == "batch":
                                batched_cache.batch_select_indices(reorder_indices)
                            else:
                                # Hybrid caches (Mamba / GatedDeltaNet +
                                # attention, conv-state LFM2-MoE) have no
                                # `batch_select_indices` on their linear
                                # layers, but every layer implements the
                                # universal beam-search reorder (#6303).
                                batched_cache.reorder_cache(reorder_indices)
                            observer.begin_forward()
                            output = model(
                                input_ids=torch.tensor(
                                    tokens, dtype=torch.long, device=device
                                ).unsqueeze(1),
                                use_cache=True,
                                cache=batched_cache,
                            )
                            del reorder_indices
                            child_cache = getattr(output, "cache", None)
                            if child_cache is None:
                                raise ValueError(
                                    "EBSS incremental forward returned no `cache`."
                                )
                            child_usage = observer.end_forward_split()
                            child_logits = output.logits
                            del output
                            selected_meta = []
                            for row, flat_index in enumerate(flat_indices):
                                parent_index, token = divmod(flat_index, vocab_size)
                                parent = candidates[parent_index]
                                token_log_prob = float(parent.log_probs[token].item())
                                row_usage = {
                                    key: counts[row]
                                    for key, counts in child_usage.items()
                                }
                                selected_meta.append(
                                    (
                                        parent.tokens + [token],
                                        parent.log_prob_sum + token_log_prob,
                                        _merge_usage(
                                            parent.usage,
                                            row_usage,
                                            observer.num_experts,
                                        ),
                                    )
                                )
                            del parent, candidates
                            next_candidates = []
                            for row, (tokens, log_prob_sum, usage) in enumerate(
                                selected_meta
                            ):
                                next_candidates.append(
                                    _Candidate(
                                        tokens=tokens,
                                        log_prob_sum=log_prob_sum,
                                        usage=usage,
                                        cache=None,
                                        log_probs=torch.log_softmax(
                                            child_logits[row, -1][:vocab_size].to(
                                                dtype=torch.float32
                                            ),
                                            dim=-1,
                                        ),
                                    )
                                )
                            del selected_meta, child_logits
                            candidates = next_candidates
                            batched_cache = child_cache
                            if _cache_reorder_api(child_cache) != reorder_api:
                                # The batched path stores ``cache=None`` on every
                                # candidate, so it cannot hand over to the
                                # per-candidate path: that path would deepcopy
                                # ``parent.cache`` and forward with
                                # ``cache=None``, silently dropping
                                # the prompt. A cache that changes reorder
                                # capability mid-generation is a model bug we
                                # must surface, not paper over.
                                raise ValueError(
                                    "EBSS batched beam step cannot continue: the model's "
                                    f"cache changed reorder support mid-generation "
                                    f"({reorder_api!r} -> {_cache_reorder_api(child_cache)!r}) "
                                    f"for {type(child_cache).__name__}."
                                )
                            continue

                        selected_meta = []
                        for flat_index in flat_indices:
                            parent_index, token = divmod(flat_index, vocab_size)
                            parent = candidates[parent_index]
                            token_log_prob = float(parent.log_probs[token].item())
                            selected_meta.append(
                                (
                                    parent.tokens + [token],
                                    parent.log_prob_sum + token_log_prob,
                                    parent.usage,
                                    parent.cache,
                                )
                            )
                        del parent, candidates

                        next_candidates: List[_Candidate] = []
                        for tokens, log_prob_sum, usage, parent_cache in selected_meta:
                            child_cache = copy.deepcopy(parent_cache)
                            observer.begin_forward()
                            output = model(
                                input_ids=torch.tensor(
                                    [[tokens[-1]]], dtype=torch.long, device=device
                                ),
                                use_cache=True,
                                cache=child_cache,
                            )
                            child_cache = getattr(output, "cache", None)
                            if child_cache is None:
                                raise ValueError(
                                    "EBSS incremental forward returned no `cache`."
                                )
                            child_usage = observer.end_forward()
                            child_logits = output.logits[0, -1]
                            del output
                            next_candidates.append(
                                _Candidate(
                                    tokens=tokens,
                                    log_prob_sum=log_prob_sum,
                                    usage=_merge_usage(
                                        usage, child_usage, observer.num_experts
                                    ),
                                    cache=child_cache,
                                    log_probs=torch.log_softmax(
                                        child_logits[:vocab_size].to(
                                            dtype=torch.float32
                                        ),
                                        dim=-1,
                                    ),
                                )
                            )
                            del child_logits
                        del selected_meta
                        candidates = next_candidates

                    def final_score(candidate: _Candidate) -> float:
                        sigma = _expert_balance(candidate.usage, observer.num_experts)
                        return (
                            -candidate.log_prob_sum / float(len(candidate.tokens))
                            + sigma / float(config.temperature)
                        )

                    best = min(candidates, key=final_score)
                    sentences.append(list(best.tokens))
                    if progress is not None:
                        progress(sentence_index + 1, int(config.num_sentences))
    finally:
        for module, was_training in training_modes:
            if module.training != was_training:
                module.train(was_training)

    log.info(
        "MoEQuant EBSS: generated %d sentences of %d tokens (width=%d, temperature=%.3f, seed=%d).",
        len(sentences),
        int(config.seq_len),
        int(config.width),
        float(config.temperature),
        int(config.seed),
    )
    return sentences
