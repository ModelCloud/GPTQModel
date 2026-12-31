# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Per-weight diagonal Fisher collection for SqueezeLLM."""

from __future__ import annotations

import shutil
import tempfile
import weakref
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
from torch.nn.functional import cross_entropy

from gptqmodel_torch.conv1d import Conv1D

from ..utils.logger import setup_logger
from ..utils.safe import safetensors_load_file, safetensors_save_file
from ..utils.torch import as_torch_device, tf32_high_precision_guard


log = setup_logger()

# The collector caps resident FP32 accumulators at this budget. Projections are
# replayed in groups; completed group fishers spill to private temporary files
# and are hydrated one at a time by the processor.
DEFAULT_FISHER_ACCUMULATOR_BYTES = 1024**3
_FLOAT32_BYTES = torch.finfo(torch.float32).bits // 8


class SqueezeLLMGradientError(ValueError):
    """Explicit SqueezeLLM calibration or Fisher-collection error."""


def _remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


class SqueezeLLMFisherStore(MutableMapping[str, torch.Tensor]):
    """Read-on-demand Fisher mapping backed by private safetensors files."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._paths: Dict[str, Path] = {}
        self._shapes: Dict[str, tuple[int, int]] = {}
        self._next_index = 0
        self._finalizer = weakref.finalize(self, _remove_tree, root)

    @classmethod
    def create(cls, storage_dir=None) -> "SqueezeLLMFisherStore":
        parent = None
        if storage_dir is not None:
            parent = Path(storage_dir).expanduser().resolve()
            parent.mkdir(parents=True, exist_ok=True)
        root = Path(
            tempfile.mkdtemp(prefix="squeezellm-fishers-", dir=parent)
        )
        return cls(root)

    def put(self, name: str, fisher: torch.Tensor) -> None:
        if not isinstance(name, str) or not name:
            raise SqueezeLLMGradientError("SqueezeLLM Fisher name must be a non-empty string.")
        if name in self._paths:
            raise SqueezeLLMGradientError(f"SqueezeLLM Fisher for `{name}` was stored twice.")
        if not isinstance(fisher, torch.Tensor) or fisher.ndim != 2:
            raise SqueezeLLMGradientError(
                f"SqueezeLLM Fisher for `{name}` must be a 2-D tensor."
            )
        if fisher.device.type != "cpu" or fisher.dtype != torch.float32:
            raise SqueezeLLMGradientError(
                f"SqueezeLLM Fisher for `{name}` must be a CPU FP32 tensor."
            )
        path = self._root / f"fisher-{self._next_index:06d}.safetensors"
        safetensors_save_file({"fisher": fisher.contiguous()}, path)
        self._paths[name] = path
        self._shapes[name] = tuple(int(size) for size in fisher.shape)
        self._next_index += 1

    def __getitem__(self, name: str) -> torch.Tensor:
        path = self._paths[name]
        tensors = safetensors_load_file(str(path), device="cpu")
        if set(tensors) != {"fisher"}:
            raise SqueezeLLMGradientError(
                f"SqueezeLLM Fisher storage for `{name}` has unexpected tensors."
            )
        fisher = tensors["fisher"]
        if (
            not isinstance(fisher, torch.Tensor)
            or tuple(fisher.shape) != self._shapes[name]
            or fisher.dtype != torch.float32
        ):
            raise SqueezeLLMGradientError(
                f"SqueezeLLM Fisher storage for `{name}` has invalid geometry."
            )
        return fisher

    def __setitem__(self, name: str, value: torch.Tensor) -> None:
        if name in self._paths:
            self.__delitem__(name)
        self.put(name, value)

    def __delitem__(self, name: str) -> None:
        path = self._paths.pop(name)
        self._shapes.pop(name)
        path.unlink(missing_ok=True)

    def __iter__(self) -> Iterator[str]:
        return iter(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __contains__(self, name: object) -> bool:
        return name in self._paths

    def clear(self) -> None:
        self._paths.clear()
        self._shapes.clear()
        _remove_tree(self._root)
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None

    def __repr__(self) -> str:
        return f"SqueezeLLMFisherStore({list(self._paths)!r})"


def _projection_dims(module: nn.Module, name: str) -> tuple[int, int]:
    """Return logical ``(out_features, in_features)`` for a projection."""

    if isinstance(module, nn.Linear):
        out_features, in_features = module.out_features, module.in_features
        expected_shape = (out_features, in_features)
    elif isinstance(module, Conv1D):
        out_features, in_features = module.nf, module.nx
        expected_shape = (in_features, out_features)
    else:
        raise SqueezeLLMGradientError(
            f"SqueezeLLM requires a torch.nn.Linear or Conv1D projection at `{name}`, got {type(module).__name__}."
        )

    weight = getattr(module, "weight", None)
    if not torch.is_tensor(weight) or tuple(weight.shape) != expected_shape:
        got = tuple(weight.shape) if torch.is_tensor(weight) else type(weight).__name__
        raise SqueezeLLMGradientError(
            f"SqueezeLLM projection `{name}` has an unexpected weight shape: expected {expected_shape}, got {got}."
        )
    return out_features, in_features


def _strip_sequence(
    ids: torch.Tensor,
    mask: Optional[torch.Tensor],
) -> torch.Tensor:
    ids = ids.reshape(-1)
    if mask is None:
        return ids
    keep = mask.reshape(-1).bool()
    if keep.numel() != ids.numel():
        raise SqueezeLLMGradientError("SqueezeLLM attention_mask must have the same length as input_ids.")
    return ids[keep]


def _graph_has_checkpoint(node) -> bool:
    """Return whether a loss graph contains a reentrant checkpoint node."""

    seen = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if "Checkpoint" in type(current).__name__:
            return True
        for next_node, _ in getattr(current, "next_functions", ()):
            if next_node is not None and id(next_node) not in seen:
                stack.append(next_node)
    return False


def _accumulate_fisher_gradients(
    accumulators: Dict[str, torch.Tensor],
    observed: set,
    name: str,
    pairs,
    dims: Dict[str, tuple[int, int]],
) -> None:
    """Square one sequence's summed weight gradient and add it to ``name``."""

    out_features, in_features = dims[name]
    total = None
    for input_tensor, output_gradient in pairs:
        if output_gradient is None:
            continue
        if input_tensor.shape[:-1] != output_gradient.shape[:-1]:
            raise SqueezeLLMGradientError(
                f"SqueezeLLM projection `{name}` input and output leading shapes differ."
            )
        if input_tensor.shape[-1] != in_features or output_gradient.shape[-1] != out_features:
            raise SqueezeLLMGradientError(
                f"SqueezeLLM projection `{name}` dimensions do not match the captured input/output gradients."
            )
        rows = input_tensor.shape[:-1]
        row_count = 1
        for size in rows:
            row_count *= int(size)
        x = input_tensor.reshape(row_count, in_features).to(dtype=torch.float32)
        g = output_gradient.reshape(row_count, out_features).to(dtype=torch.float32)
        contribution = g.transpose(0, 1) @ x
        if total is None:
            total = contribution
        else:
            total.add_(contribution)

    if total is None:
        return
    squared = total.square_()
    # Finiteness is validated once per Fisher after all sequences are summed;
    # checking every intermediate plane forces a device sync per projection.
    accumulators[name].add_(squared.to(device="cpu", dtype=torch.float32))
    observed.add(name)


def _collect_group_fishers(
    model: nn.Module,
    projections: Dict[str, nn.Module],
    dims: Dict[str, tuple[int, int]],
    batches: Iterable[dict],
    *,
    device,
    excluded_set: set,
) -> Dict[str, torch.Tensor]:
    """Replay calibration batches for one bounded group of projections."""

    names = list(projections)
    try:
        embeddings = model.get_input_embeddings()
    except AttributeError as exc:
        raise SqueezeLLMGradientError("SqueezeLLM Fisher calibration requires model.get_input_embeddings().") from exc
    if embeddings is None:
        raise SqueezeLLMGradientError("SqueezeLLM Fisher calibration requires model.get_input_embeddings().")

    parameters = list(model.parameters())
    requires_grad = [parameter.requires_grad for parameter in parameters]
    training_modes = [(module, module.training) for module in model.modules()]
    forward_handles = []
    accumulators = {
        name: torch.zeros(
            dims[name][0],
            dims[name][1],
            dtype=torch.float32,
            device="cpu",
        )
        for name in names
    }
    observed = set()
    captures = {name: [] for name in names}
    # A single-call projection can release its captured input and gradient as
    # soon as the output hook fires.  Reentrant checkpointing can append a
    # capture during backward, so the loss graph disables this path.
    eager_release = [False]
    sequences = 0

    try:
        model.eval()
        model.requires_grad_(False)

        def make_projection_hook(name: str):
            def hook(_module, args, output):
                if not args or not torch.is_tensor(args[0]):
                    raise SqueezeLLMGradientError(f"SqueezeLLM projection `{name}` did not receive a tensor input.")
                if not torch.is_tensor(output):
                    raise SqueezeLLMGradientError(f"SqueezeLLM projection `{name}` produced a non-tensor output.")
                entry = [args[0].detach(), None]
                captures[name].append(entry)

                def save_gradient(gradient):
                    entry[1] = gradient.detach()
                    if eager_release[0] and len(captures[name]) == 1:
                        input_tensor, output_gradient = entry[0], entry[1]
                        entry[0] = None
                        entry[1] = None
                        _accumulate_fisher_gradients(
                            accumulators,
                            observed,
                            name,
                            ((input_tensor, output_gradient),),
                            dims,
                        )

                # Frozen weights and detached inputs leave no graph for this projection.
                if not output.requires_grad:
                    output.requires_grad_(True)
                output.register_hook(save_gradient)

            return hook

        for name, module in projections.items():
            forward_handles.append(module.register_forward_hook(make_projection_hook(name)))

        def require_embedding_grad(_module, _args, output):
            if not torch.is_tensor(output):
                raise SqueezeLLMGradientError("SqueezeLLM embedding output must be a tensor.")
            if not output.requires_grad:
                try:
                    output.requires_grad_(True)
                except RuntimeError as exc:
                    raise SqueezeLLMGradientError(
                        "SqueezeLLM could not mark the embedding output as requiring grad."
                    ) from exc
            return output

        forward_handles.append(embeddings.register_forward_hook(require_embedding_grad))

        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.autocast(device_type=device.type, enabled=False),
            tf32_high_precision_guard(),
        ):
            for batch in batches:
                try:
                    ids = batch["input_ids"]
                except (KeyError, TypeError) as exc:
                    raise SqueezeLLMGradientError("SqueezeLLM calibration batches require `input_ids`.") from exc
                try:
                    mask = batch.get("attention_mask")
                except AttributeError:
                    mask = None
                if not torch.is_tensor(ids):
                    ids = torch.as_tensor(ids, dtype=torch.long)
                ids = ids.to(device=device)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                if ids.ndim != 2:
                    raise SqueezeLLMGradientError("SqueezeLLM input_ids must have shape [batch, tokens] or [tokens].")
                if ids.shape[0] == 0:
                    raise SqueezeLLMGradientError("SqueezeLLM Fisher calibration received an empty batch.")
                if mask is not None:
                    if not torch.is_tensor(mask):
                        mask = torch.as_tensor(mask)
                    mask = mask.to(device=device)
                    if mask.ndim == 1:
                        mask = mask.unsqueeze(0)
                    if mask.ndim != 2 or mask.shape != ids.shape:
                        raise SqueezeLLMGradientError("SqueezeLLM attention_mask must match input_ids shape.")

                row_ids = ids.split(1)
                row_masks = mask.split(1) if mask is not None else [None] * len(row_ids)
                for row_ids_i, row_mask in zip(row_ids, row_masks, strict=True):
                    tokens = _strip_sequence(
                        row_ids_i[0],
                        None if row_mask is None else row_mask[0],
                    )
                    if tokens.numel() < 2:
                        raise SqueezeLLMGradientError(
                            "SqueezeLLM Fisher calibration requires at least two tokens per sequence."
                        )
                    tokens = tokens.to(device=device, dtype=torch.long)

                    targets = tokens[1:]
                    keep = torch.ones_like(targets, dtype=torch.bool)
                    for token_id in excluded_set:
                        keep &= targets != token_id
                    if not bool(keep.any()):
                        continue

                    for capture in captures.values():
                        capture.clear()

                    output = model(input_ids=tokens[None, :], use_cache=False)
                    logits = getattr(output, "logits", None)
                    if not torch.is_tensor(logits) or logits.ndim != 3:
                        raise SqueezeLLMGradientError(
                            "SqueezeLLM Fisher calibration requires causal-LM logits "
                            "with shape [batch, tokens, vocab]."
                        )
                    if logits.shape[0] != 1 or logits.shape[1] != tokens.numel():
                        raise SqueezeLLMGradientError("SqueezeLLM Fisher logits do not match the input sequence.")

                    shift_logits = logits[:, :-1, :]
                    kept_logits = shift_logits.reshape(-1, shift_logits.shape[-1])[keep]
                    kept_targets = targets[keep]
                    loss = cross_entropy(
                        kept_logits.float(),
                        kept_targets,
                        reduction="mean",
                    )
                    if not bool(torch.isfinite(loss).all()):
                        raise SqueezeLLMGradientError("SqueezeLLM Fisher loss is non-finite.")
                    if not loss.requires_grad:
                        raise SqueezeLLMGradientError("SqueezeLLM Fisher loss does not require grad.")
                    eager_release[0] = not _graph_has_checkpoint(loss.grad_fn)
                    loss.backward()
                    del output, logits, shift_logits, kept_logits, loss

                    for name in names:
                        pending = [
                            (entry[0], entry[1])
                            for entry in captures[name]
                            if entry[0] is not None and entry[1] is not None
                        ]
                        if not pending:
                            continue
                        _accumulate_fisher_gradients(
                            accumulators, observed, name, pending, dims
                        )
                        for entry in captures[name]:
                            entry[0] = None
                            entry[1] = None

                    for capture in captures.values():
                        capture.clear()
                    sequences += 1
                    if sequences % 16 == 0:
                        log.info(f"SqueezeLLM: collected Fisher estimates for {sequences} sequences")

        if sequences == 0:
            raise SqueezeLLMGradientError("SqueezeLLM Fisher collection requires at least one nonempty sequence.")

        fishers = {}
        for name in names:
            if name not in observed:
                raise SqueezeLLMGradientError(f"SqueezeLLM Fisher for `{name}` was never observed during calibration.")
            fisher = accumulators[name].div_(sequences)
            if not bool(torch.isfinite(fisher).all()):
                raise SqueezeLLMGradientError(f"SqueezeLLM Fisher for `{name}` is non-finite.")
            if bool((fisher < 0).any()):
                raise SqueezeLLMGradientError(f"SqueezeLLM Fisher for `{name}` contains a negative entry.")
            fishers[name] = fisher
        return fishers
    finally:
        for handle in forward_handles:
            handle.remove()
        for parameter, old in zip(parameters, requires_grad, strict=True):
            parameter.requires_grad_(old)
        for module, was_training in training_modes:
            module.training = was_training


def _partition_fisher_groups(
    names: list[str],
    dims: Dict[str, tuple[int, int]],
    budget: int,
) -> list[list[str]]:
    sizes = {
        name: dims[name][0] * dims[name][1] * _FLOAT32_BYTES
        for name in names
    }
    largest_name = max(names, key=sizes.__getitem__)
    if budget < sizes[largest_name]:
        raise SqueezeLLMGradientError(
            f"SqueezeLLM Fisher accumulator budget ({budget} bytes) is smaller than "
            f"the largest projection `{largest_name}` accumulator ({sizes[largest_name]} bytes)."
        )
    groups: list[list[str]] = []
    current: list[str] = []
    used = 0
    for name in names:
        size = sizes[name]
        if current and used + size > budget:
            groups.append(current)
            current = []
            used = 0
        current.append(name)
        used += size
    if current:
        groups.append(current)
    return groups


@torch.inference_mode(False)
def collect_squeezellm_fishers(
    model: nn.Module,
    projections: Dict[str, nn.Module],
    batches: Iterable[dict],
    *,
    device,
    exclude_token_ids: Optional[Iterable[int]] = None,
    accumulator_budget_bytes: Optional[int] = DEFAULT_FISHER_ACCUMULATOR_BYTES,
    storage_dir=None,
) -> MutableMapping[str, torch.Tensor]:
    """Collect mean per-weight squared gradients for SqueezeLLM projections.

    Each stripped calibration sequence contributes one shifted causal-LM
    cross-entropy backward pass. For every projection, the sequence's full
    weight gradient ``g^T x`` is formed from its captured input and output
    gradient, squared in FP32, and accumulated on CPU. Each projection is then
    divided by the number of sequences that contributed a loss. An unrouted
    projection contributes a zero gradient for that sequence.

    Projections are replayed in groups whose FP32 accumulators fit within
    ``accumulator_budget_bytes``. Completed groups spill to private temporary
    safetensors files and hydrate one at a time; ``None`` keeps all accumulators
    in memory.
    """

    if not projections:
        raise SqueezeLLMGradientError("SqueezeLLM Fisher collection requires at least one projection.")

    dims = {name: _projection_dims(module, name) for name, module in projections.items()}
    names = list(projections)

    try:
        excluded = tuple(int(token_id) for token_id in exclude_token_ids) if exclude_token_ids is not None else ()
    except (TypeError, ValueError) as exc:
        raise SqueezeLLMGradientError(
            "SqueezeLLM exclude_token_ids must be an iterable of integer token IDs."
        ) from exc
    excluded_set = set(excluded)
    device = as_torch_device(device)

    if accumulator_budget_bytes is not None:
        if (
            isinstance(accumulator_budget_bytes, bool)
            or not isinstance(accumulator_budget_bytes, int)
            or accumulator_budget_bytes <= 0
        ):
            raise SqueezeLLMGradientError(
                "SqueezeLLM accumulator budget must be a positive integer byte count."
            )
    total_bytes = sum(
        dims[name][0] * dims[name][1] * _FLOAT32_BYTES
        for name in names
    )
    if accumulator_budget_bytes is None or total_bytes <= accumulator_budget_bytes:
        return _collect_group_fishers(
            model,
            projections,
            dims,
            batches,
            device=device,
            excluded_set=excluded_set,
        )

    groups = _partition_fisher_groups(names, dims, accumulator_budget_bytes)
    replay_batches = list(batches)
    store = SqueezeLLMFisherStore.create(storage_dir)
    try:
        for group_names in groups:
            group_projections = {
                name: projections[name] for name in group_names
            }
            group_dims = {name: dims[name] for name in group_names}
            fishers = _collect_group_fishers(
                model,
                group_projections,
                group_dims,
                replay_batches,
                device=device,
                excluded_set=excluded_set,
            )
            for name in group_names:
                store.put(name, fishers.pop(name))
        return store
    except BaseException:
        store.clear()
        raise


@torch.inference_mode(False)
def collect_model_squeezellm_fishers(
    qmodel,
    batches,
    *,
    exclude_token_ids=None,
) -> MutableMapping[str, torch.Tensor]:
    """Collect SqueezeLLM Fisher estimates for every quantizable projection."""

    from ..utils.model import get_layers_with_prefixes, has_cpu_offload_hooks
    from ..utils.offload import materialize_remaining_meta_modules

    model, config = qmodel.model, qmodel.quantize_config
    if has_cpu_offload_hooks(model):
        raise SqueezeLLMGradientError(
            "SqueezeLLM Fisher calibration does not support CPU-offload dispatch "
            "hooks; load the model with its weights materialized."
        )
    subsets = qmodel.simple_layer_modules(getattr(model, "config", None), config)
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
                _projection_dims(projection, name)
                projections[name] = projection
    if config.lm_head and config.dynamic_get(layer_name=qmodel.lm_head) is not False:
        lm_head = model.get_submodule(qmodel.lm_head)
        _projection_dims(lm_head, qmodel.lm_head)
        projections[qmodel.lm_head] = lm_head
    if not projections:
        raise SqueezeLLMGradientError("SqueezeLLM Fisher calibration found no projections to quantize.")

    device = as_torch_device(config.device)
    materialize_remaining_meta_modules(qmodel)
    original_device = getattr(model, "device", None)
    if original_device is None:
        tensor = next(model.parameters(), None)
        if tensor is None:
            tensor = next(model.buffers(), None)
        original_device = tensor.device if tensor is not None else torch.device("cpu")
    try:
        model.to(device)
        budget = getattr(config, "fisher_accumulator_bytes", None)
        if budget is None:
            budget = DEFAULT_FISHER_ACCUMULATOR_BYTES
        return collect_squeezellm_fishers(
            model,
            projections,
            batches,
            device=device,
            exclude_token_ids=exclude_token_ids,
            accumulator_budget_bytes=budget,
            storage_dir=getattr(config, "offload_to_disk_path", None),
        )
    finally:
        model.to(original_device)


__all__ = [
    "DEFAULT_FISHER_ACCUMULATOR_BYTES",
    "SqueezeLLMFisherStore",
    "SqueezeLLMGradientError",
    "collect_squeezellm_fishers",
    "collect_model_squeezellm_fishers",
]
