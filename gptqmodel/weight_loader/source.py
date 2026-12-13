# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


"""``CheckpointSource``: materialize a meta shell from its checkpoint.

The owner object GPT-QModel keeps for a checkpoint-backed (meta) model:

* :class:`~.session.CheckpointSession`: the shard map and targeted reads;
* :class:`~.translate.CheckpointTranslator`: runtime name -> :class:`~.plan.TensorPlan`;
* the operations callers need: :meth:`CheckpointSource.materialize_submodule`
  (publish-before-swap #5088, dtype follows the shell slot, packed owners
  skipped), :meth:`CheckpointSource.materialize_direct_meta_tensors`,
  :meth:`CheckpointSource.sync_all_meta`, raw tensors for the floatx / MX
  decoder (:meth:`CheckpointSource.checkpoint_tensors_for_submodule`),
  :meth:`CheckpointSource.has_checkpoint_tensor`,
  :meth:`CheckpointSource.checkpoint_source_aliases` and the no-placement
  checks, all under one instance lock.

Every tensor is read through a targeted mmap that maps only its bytes and is
released with the tensor, so a layer's checkpoint memory leaves with the layer:
the job LazyTurtle's whole-shard handles, staging copies and release
bookkeeping used to do."""


from __future__ import annotations

import copy
import os
import threading
import weakref
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from ..utils.logger import setup_logger
from ..utils.model import get_module_name, get_module_parent
from ..utils.p2p import safe_move_to
from ..utils.structure import _build_module_init_template
from ..utils.tied_weights import retie_tied_weights, snapshot_tied_weights_keys, tensors_equal_in_chunks
from ..utils.torch import as_torch_device
from .plan import (
    TensorPlan,
    _LazyCheckpointAssembly,
    checkpoint_shard_or_raise,
    execute,
    materialization_issue_message,
    slice_fused_mx_checkpoint_tensor,
    transform_checkpoint_tensor,
)
from .reader import safe_open
from .session import CheckpointSession
from .translate import CheckpointTranslator


__all__ = [
    "CheckpointSource",
    "materialize_all_meta_from_source",
    "materialize_direct_meta_from_source",
    "materialize_submodule_from_source",
]

log = setup_logger()


def _ensure_target_storage_on_device_(param: torch.nn.Parameter, device: torch.device) -> torch.nn.Parameter:
    """Make sure `param`'s storage is on `device` without using set_ across devices."""
    # meta -> allocate fresh on device
    if getattr(param, "is_meta", False) or param.device.type == "meta":
        return torch.nn.Parameter(torch.empty_like(param, device=device), requires_grad=False)
    # already on device -> keep
    if param.device == device:
        return param
    # CPU or wrong GPU -> rebind data storage on target device
    # Allocate new storage on the target device; a direct peer copy on an
    # asymmetric ROCm link can segfault, so use the direction-aware helper.
    param.data = safe_move_to(param.data, device, copy=True)  # keeps Parameter identity
    return param


def _publish_checkpoint_param_(
    *,
    target_submodule: torch.nn.Module,
    rel_name: str,
    target_param: torch.nn.Parameter,
    source: torch.Tensor,
    tensor_device: torch.device,
    non_blocking: bool,
) -> torch.nn.Parameter:
    """Fill a materialized parameter before publishing it on the module.

    A lazy shell owns meta parameters. Installing freshly allocated storage on
    the module and copying the checkpoint values in a second step leaves
    ``torch.empty`` memory behind when an interrupt lands between the two.
    Run-exit recovery uses ``is_meta`` as its only "not loaded" test, so that
    module is then treated as materialized and the in-session model forwards
    with uninitialized weights (#5088).

    Build and fill the replacement first; only then swap it onto the module.
    An interrupt during the copy leaves the old meta parameter in place, which
    the existing recovery already re-materializes.
    """

    replacement = _ensure_target_storage_on_device_(target_param, tensor_device)
    if source.dtype != replacement.dtype:
        source = source.to(dtype=replacement.dtype)
    replacement.detach().copy_(
        source, non_blocking=(non_blocking and source.is_pinned())
    )
    if replacement is not target_param:
        t_parent, leaf = get_module_parent(target_submodule, rel_name)
        setattr(t_parent, leaf, replacement)
    return replacement


def _is_meta_tensor(t: torch.Tensor) -> bool:
    return bool(getattr(t, "is_meta", False)) or (hasattr(t, "device") and t.device.type == "meta")


def _skipped_submodule_paths(
    submodule: nn.Module,
    skip_module_types: tuple[type, ...],
) -> tuple[str, ...]:
    """Return the relative paths of submodules whose tensors must not be aliased."""

    if not skip_module_types:
        return ()
    return tuple(
        name
        for name, candidate in submodule.named_modules()
        if isinstance(candidate, skip_module_types)
    )


def _is_skipped_tensor_path(rel_name: str, skipped_module_paths: tuple[str, ...]) -> bool:
    """Return whether a relative tensor name is owned by a skipped submodule."""

    if not skipped_module_paths:
        return False
    owner_path, _, _ = rel_name.rpartition(".")
    return any(
        owner_path == skipped or owner_path.startswith(f"{skipped}.")
        for skipped in skipped_module_paths
    )


class CheckpointSource:
    """Checkpoint-backed materializer for a meta shell (see module docs)."""

    def __init__(
        self,
        *,
        session: CheckpointSession,
        config: Any,
        model_init_kwargs: Optional[Dict[str, Any]] = None,
        module_tree: Optional[Any] = None,
        hf_conversion_map_reversed: Optional[Any] = None,
        target_model: Optional[nn.Module] = None,
        checkpoint_aliases: Tuple[Tuple[str, str], ...] = (),
        zero_pad_row_suffixes: Tuple[str, ...] = (),
    ) -> None:
        self.config = copy.deepcopy(config)
        self._model_init_kwargs = dict(model_init_kwargs or {})
        self.session = session
        self.translator = CheckpointTranslator(
            session=session,
            config=self.config,
            module_tree=module_tree,
            hf_conversion_map_reversed=hf_conversion_map_reversed,
            target_model=target_model,
            checkpoint_aliases=checkpoint_aliases,
            zero_pad_row_suffixes=zero_pad_row_suffixes,
        )
        # Initialized before the tie snapshot below, which compares checkpoint
        # tensors under this lock. Initializing it afterwards made the comparison
        # raise `AttributeError`, which the defensive wrapper swallowed as
        # "unknown" -- so a distinct `lm_head` was never refuted (#4799, #4973).
        self._lock = threading.RLock()
        # Resolve tying once from the decoder config and the checkpoint itself.
        # `materialize_submodule` re-applies this snapshot instead of calling
        # `tie_weights()`, which would recompute from the wrapper config and
        # replace a checkpoint's distinct `lm_head` with the embedding (#4799).
        if target_model is not None:
            self.tied_weights_keys = snapshot_tied_weights_keys(
                target_model,
                checkpoint_has_tensor=self._checkpoint_has_parameter,
                checkpoint_tensors_equal=self._checkpoint_parameters_equal,
            )
            self.translator.tied_weights_keys = self.tied_weights_keys
        # Keep the same placement exclusions declared by the Transformers model.
        no_placement_params = getattr(target_model, "_no_placement_params", ())
        self._no_placement_params = tuple(
            pattern for pattern in (no_placement_params or ()) if isinstance(pattern, str) and pattern
        )
        self._native_fp32_names = weakref.WeakKeyDictionary()

    @classmethod
    def from_checkpoint(
        cls,
        *,
        model_local_path: Optional[str],
        config: Any,
        model_init_kwargs: Optional[Dict[str, Any]] = None,
        module_tree: Optional[Any] = None,
        hf_conversion_map_reversed: Optional[Any] = None,
        target_model: Optional[nn.Module] = None,
        checkpoint_aliases: Tuple[Tuple[str, str], ...] = (),
        zero_pad_row_suffixes: Tuple[str, ...] = (),
    ) -> Optional["CheckpointSource"]:
        """Open a local checkpoint directory as a source; ``None`` when there is no directory."""

        if not model_local_path or not os.path.isdir(model_local_path):
            return None
        try:
            return cls(
                session=CheckpointSession(model_local_path),
                config=config,
                model_init_kwargs=model_init_kwargs,
                module_tree=module_tree,
                hf_conversion_map_reversed=hf_conversion_map_reversed,
                target_model=target_model,
                checkpoint_aliases=checkpoint_aliases,
                zero_pad_row_suffixes=zero_pad_row_suffixes,
            )
        except Exception as exc:
            # Every caller treats `None` as a hard failure ("can't open model
            # path ... for offload_to_disk"), so swallowing the construction
            # error only replaced the real cause with a misleading one. Surface
            # it with the path and the original exception chained.
            raise RuntimeError(
                f"CheckpointSource: cannot open `{model_local_path}` as a checkpoint source: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

    @property
    def root(self) -> str:
        return self.session.root

    @property
    def weight_map(self) -> Dict[str, str]:
        return self.session.weight_map

    def resolve_tensor_source(self, module_path: str, rel_name: str):
        """``(checkpoint name, expert_index, split_index, split_dim)`` for a runtime tensor."""

        return self.translator._resolve_checkpoint_tensor_source(module_path, rel_name)

    def resolve_module_path(self, module_path: str) -> str:
        return self.translator._resolve_checkpoint_module_path(module_path)

    def _prepare_native_fp32_slots(self, target_model, target_submodule, module_path, *, recurse=True):
        from ..nn_modules.qlinear import BaseQuantLinear
        from ..utils.model import _native_fp32_checkpoint_names

        names = self._native_fp32_names.get(target_model)
        if names is None:
            if not (getattr(target_model, "_keep_in_fp32_modules", None)
                    or getattr(target_model, "_keep_in_fp32_modules_strict", None)):
                self._native_fp32_names[target_model] = frozenset()
                return
            dtype = self._model_init_kwargs.get("dtype", self._model_init_kwargs.get("torch_dtype"))
            if dtype in (None, "auto"):
                dtype = getattr(target_model, "dtype", None)
                if dtype is None:
                    dtype = next((value.dtype for value in target_model.parameters() if value.is_floating_point()), None)
            names = frozenset(_native_fp32_checkpoint_names(target_model, dtype))
            self._native_fp32_names[target_model] = names
        if not names:
            return

        # Resolve the root's policy once, but check current owners after packed
        # modules replace dense linears. Packed payloads retain their own ABI.
        modules = target_submodule.named_modules() if recurse else [("", target_submodule)]
        for relative, module in modules:
            prefix = ".".join(part for part in (module_path, relative) if part)
            slots = {**module._parameters, **module._buffers}
            selected = [(name, value) for name, value in slots.items()
                        if (f"{prefix}.{name}" if prefix else name) in names
                        and isinstance(value, torch.Tensor) and value.is_floating_point()]
            if not selected:
                continue
            ancestors = [target_model]
            if prefix:
                ancestors.extend(target_model.get_submodule(".".join(prefix.split(".")[:end]))
                                 for end in range(1, len(prefix.split(".")) + 1))
            if any(isinstance(owner, BaseQuantLinear) or getattr(owner, "MODEL_DTYPE_BUFFERS", None) is not None
                   for owner in ancestors):
                continue
            for name, value in selected:
                if value.dtype != torch.float32:
                    converted = value.to(dtype=torch.float32)
                    if name in module._parameters:
                        converted = nn.Parameter(converted, requires_grad=value.requires_grad)
                        converted.__dict__.update(value.__dict__)
                        module.register_parameter(name, converted)
                    else:
                        persistent = name not in module._non_persistent_buffers_set
                        module.register_buffer(name, converted, persistent=persistent)

    def materialize_submodule(
        self,
        *,
        target_model: torch.nn.Module,
        target_submodule: torch.nn.Module,
        device: torch.device,
        non_blocking: bool = False,
        module_path: Optional[str] = None,
        recurse: bool = True,
        tie_weights: bool = True,
        show_progress: bool = True,
        skip_module_types: tuple[type, ...] = (),
    ) -> torch.nn.Module:
        module_path = get_module_name(target_model, target_submodule, module_path, allow_root=False)

        # Build only the ancestor chain plus the descendant subtree for the target
        # module. _resolve_prefer_transposed_hint only needs these entries, so a full
        # target_model.named_modules() scan is avoided on every materialize call.
        modules_by_name: Optional[Dict[str, torch.nn.Module]] = None
        if module_path is not None:
            modules_by_name = {"": target_model}
            parts = module_path.split(".")
            for i in range(len(parts)):
                prefix = ".".join(parts[: i + 1])
                try:
                    modules_by_name[prefix] = target_model.get_submodule(prefix)
                except (AttributeError, IndexError, KeyError):
                    break
            modules_by_name[module_path] = target_submodule
            if recurse:
                for subname, submod in target_submodule.named_modules():
                    full_name = ".".join(part for part in (module_path, subname) if part)
                    modules_by_name[full_name] = submod
        elif recurse:
            modules_by_name = dict(target_model.named_modules())

        with self._lock:
            loaded_entries = self._copy_checkpoint_tensors_into_submodule(
                target_model=target_model,
                target_submodule=target_submodule,
                module_path=module_path,
                device=device,
                recurse=recurse,
                non_blocking=non_blocking,
                modules_by_name=modules_by_name,
                show_progress=show_progress,
                skip_module_types=skip_module_types,
            )
        if tie_weights and loaded_entries > 0 and hasattr(target_model, "tie_weights"):
            # Re-apply the pairs this checkpoint really ties. Calling
            # `tie_weights()` here recomputes the mapping from the wrapper
            # config and ties an untied `lm_head` to the embedding (#4799).
            retie_tied_weights(target_model)
        return target_submodule

    def _checkpoint_has_parameter(self, parameter_name: str) -> Optional[bool]:
        """Return whether the checkpoint stores one runtime parameter name."""

        if "." not in parameter_name:
            return None
        module_path, rel_name = parameter_name.rsplit(".", 1)
        try:
            source_name, expert_index, split_index, split_dim = self.translator._resolve_checkpoint_tensor_source(
                module_path, rel_name
            )
        except Exception:  # pragma: no cover - defensive: exotic alias tables
            return None
        if expert_index is not None or split_index is not None or split_dim is not None:
            # A fused/sliced source is not a plain parameter of this module.
            return None
        return source_name is not None

    def _checkpoint_parameters_equal(
        self,
        target_name: str,
        source_name: str,
    ) -> Optional[bool]:
        """Compare two runtime parameter names in the checkpoint, if both exist.

        A checkpoint that stores a separate `lm_head.weight` with values
        different from the embedding carries a real head; tying it would replace
        that head. Values are compared in row chunks so a large vocabulary does
        not have to be materialized twice.
        """

        if "." not in target_name or "." not in source_name:
            return None
        target_module, target_rel = target_name.rsplit(".", 1)
        source_module, source_rel = source_name.rsplit(".", 1)
        try:
            target_checkpoint, target_expert, target_split, target_dim = self.translator._resolve_checkpoint_tensor_source(
                target_module, target_rel
            )
            source_checkpoint, source_expert, source_split, source_dim = self.translator._resolve_checkpoint_tensor_source(
                source_module, source_rel
            )
        except Exception:  # pragma: no cover - defensive: exotic alias tables
            return None
        if (
            target_checkpoint is None
            or source_checkpoint is None
            or target_expert is not None
            or source_expert is not None
            or target_split is not None
            or source_split is not None
            or target_dim is not None
            or source_dim is not None
        ):
            return None
        target_shard = self.session.weight_map.get(target_checkpoint)
        source_shard = self.session.weight_map.get(source_checkpoint)
        if target_shard is None or source_shard is None:
            return None
        try:
            with safe_open(
                self.session.shard_path(target_shard),
                framework="pt",
                device="cpu",
            ) as target_handle, safe_open(
                self.session.shard_path(source_shard),
                framework="pt",
                device="cpu",
            ) as source_handle:
                return tensors_equal_in_chunks(
                    target_handle.get_slice(target_checkpoint),
                    source_handle.get_slice(source_checkpoint),
                )
        except Exception:  # pragma: no cover - defensive: unreadable shard
            return None

    def has_checkpoint_tensor(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        rel_name: str = "weight",
        module_path: Optional[str] = None,
    ) -> bool:
        """Return whether the checkpoint owns `rel_name` for one shell submodule.

        This resolves the same runtime-to-checkpoint aliases as the
        materializers but never loads a tensor, so callers can decide whether a
        lazily loaded module has an independent source weight at all. A tied
        embedding model omits `lm_head.weight` from the checkpoint, which is
        exactly the case the shell cannot discover through parameter identity.
        """

        path = get_module_name(target_model, target_submodule, module_path, allow_root=False)
        with self._lock:
            source_name, _expert_index, _split_index, _split_dim = (
                self.translator._resolve_checkpoint_tensor_source(path, rel_name)
            )
            return source_name is not None

    def checkpoint_tensors_for_submodule(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        recurse: bool = False,
        module_path: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Load checkpoint tensors for one shell submodule without mutating it."""

        path = get_module_name(target_model, target_submodule, module_path, allow_root=False)
        with self._lock:
            tensors = self._load_checkpoint_tensors_for_module_path(
                module_path=path,
                recurse=recurse,
            )

            # Floatx checkpoints commonly keep a packed ``weight`` and its
            # scale as direct leaves of the source projection. When the HF
            # shell renames that projection (for example DeepSeek-V4
            # ``gate_proj`` -> ``w1``), resolving only the runtime module
            # prefix yields no tensors even though per-parameter resolution
            # succeeds. Resolve the raw source weight explicitly so the auto
            # decoder sees the packed representation.
            if "weight" not in tensors:
                self._load_fused_mx_weight_tensors(path, tensors)
            if "weight" not in tensors:
                source_name, expert_index, split_index, split_dim = self.translator._resolve_checkpoint_tensor_source(
                    path,
                    "weight",
                )
                if (
                    source_name is not None
                    and expert_index is None
                    and split_index is None
                    and split_dim is None
                ):
                    raw_names = [source_name]
                    if source_name.endswith(".weight"):
                        source_prefix = source_name[:-len(".weight")]
                        for suffix in (
                            "scale",
                            "scale_inv",
                            "scale_2",
                            "weight_scale",
                            "weight_scale_inv",
                            "weight_scale_2",
                        ):
                            candidate = f"{source_prefix}.{suffix}"
                            if candidate in self.session.weight_map:
                                raw_names.append(candidate)

                    grouped_names: Dict[str, list[str]] = {}
                    for raw_name in raw_names:
                        shard = self.session.weight_map.get(raw_name)
                        if shard is not None:
                            grouped_names.setdefault(shard, []).append(raw_name)

                    for shard, names in grouped_names.items():
                        shard_path = self.session.shard_path(shard)
                        with safe_open(shard_path, framework="pt", device="cpu") as handler:
                            for raw_name in names:
                                if raw_name == source_name:
                                    tensors["weight"] = handler.get_tensor(raw_name)
                                    continue
                                leaf_name = raw_name.rsplit(".", 1)[-1]
                                tensors[leaf_name] = handler.get_tensor(raw_name)
                elif source_name is not None:
                    # Defused experts have no direct checkpoint prefix. Reuse
                    # the ordinary materializer's fused slicing/transpose rules
                    # when reloading a dense source for an inline tier upgrade.
                    shard_path = self.session.shard_path(self.session.weight_map[source_name])
                    with safe_open(shard_path, framework="pt", device="cpu") as handler:
                        raw_weight = handler.get_tensor(source_name)
                        if not raw_weight.is_floating_point() or raw_weight.element_size() < 2:
                            raise RuntimeError(
                                f"Fused quantization source requires dense weights: {source_name}"
                            )
                        weight = transform_checkpoint_tensor(
                            raw_weight,
                            expert_index=expert_index,
                            split_index=split_index,
                            split_dim=split_dim,
                            expected_shape=tuple(target_submodule.weight.shape),
                            prefer_transposed=self.translator._resolve_prefer_transposed_hint(
                                target_model=target_model,
                                module_path=path,
                                rel_name="weight",
                                modules_by_name={
                                    prefix: target_model.get_submodule(prefix)
                                    for prefix in (
                                        ".".join(path.split(".")[:count])
                                        for count in range(1, len(path.split(".")) + 1)
                                    )
                                },
                            ),
                        )
                        if weight is None:
                            raise RuntimeError(
                                f"Fused quantization source shape mismatch: {source_name} -> {path}"
                            )
                        tensors["weight"] = weight.clone()

            # A defused expert bias lives on the fused checkpoint projection
            # (``gate_up_proj_bias`` / ``down_proj_bias``) rather than under the
            # per-expert module prefix, so resolve it like the fused weight.
            if (
                "bias" not in tensors
                and getattr(target_submodule, "bias", None) is not None
            ):
                source_name, expert_index, split_index, split_dim = (
                    self.translator._resolve_checkpoint_tensor_source(path, "bias")
                )
                if source_name is not None:
                    with safe_open(
                        self.session.shard_path(self.session.weight_map[source_name]),
                        framework="pt",
                        device="cpu",
                    ) as handler:
                        raw_bias = handler.get_tensor(source_name)
                    bias = transform_checkpoint_tensor(
                        raw_bias,
                        expert_index=expert_index,
                        split_index=split_index,
                        split_dim=split_dim,
                        expected_shape=tuple(target_submodule.bias.shape),
                    )
                    if bias is None:
                        raise RuntimeError(
                            f"Fused quantization source shape mismatch: "
                            f"{source_name} -> {path}.bias"
                        )
                    tensors["bias"] = bias

            # Normalize the direct ``.scale`` spelling used by native
            # DeepSeek-V4 checkpoints to the names consumed by GPTQModel's
            # generic floatx decoder. Preserve the source spelling too for
            # provenance/debug reports.
            companion_aliases = {
                "scale": "weight_scale",
                "scale_inv": "weight_scale_inv",
                "scale_2": "weight_scale_2",
            }
            for source_leaf, decoder_leaf in companion_aliases.items():
                if source_leaf in tensors and decoder_leaf not in tensors:
                    tensors[decoder_leaf] = tensors[source_leaf]

            return tensors

    def checkpoint_source_aliases(self, runtime_name: str) -> tuple[str, ...]:
        """Return every source-checkpoint spelling of one runtime tensor name.

        Exposes the same runtime -> checkpoint alias chain the materializers use
        (declared renamings, the reversed Hugging Face conversion map,
        base-model-prefix variants and one-to-one converter aliases) so a caller
        can decide whether a source index entry belongs to the loaded model
        without loading it (#5029).
        """

        if not isinstance(runtime_name, str) or not runtime_name:
            return ()
        with self._lock:
            return tuple(self.translator._all_runtime_to_checkpoint_candidates(runtime_name))

    def sync_all_meta(
        self,
        *,
        shell_model: nn.Module,
        require_class_match: bool = True,
        verify_shapes: bool = True,
        tie_after: bool = True,
        skip_module_types: tuple[type, ...] = (),
    ) -> int:
        del require_class_match, verify_shapes

        materialized = 0
        param_cache: Dict[tuple[str, torch.dtype, bool], nn.Parameter] = {}
        buffer_cache: Dict[tuple[str, torch.dtype], torch.Tensor] = {}
        modules = list(shell_model.named_modules())
        progress = log.pb(range(len(modules))).manual().set(show_left_steps=False)
        progress.title(f"Syncing lazy checkpoint writes ({len(modules)} modules)")
        progress.subtitle("Preparing module writes")
        progress.draw(force=True)
        # Large MoE shells can contain tens of thousands of leaf modules. A
        # pair of logbar redraws for every leaf makes Docker JSON logging the
        # dominant cost even though most packed shells have no native META
        # tensor to restore. Keep roughly 200 visible checkpoints while still
        # visiting and validating every module.
        progress_interval = max(1, len(modules) // 200)

        try:
            with self._lock, torch.inference_mode():
                self._prepare_native_fp32_slots(shell_model, shell_model, "")
                for idx, (qname, shell_sub) in enumerate(modules):
                    if isinstance(shell_sub, skip_module_types):
                        continue
                    module_label = qname or "<root>"
                    draw_progress = (
                        idx % progress_interval == 0
                        or idx + 1 == len(modules)
                    )
                    if draw_progress:
                        progress.current_iter_step = idx
                        progress.subtitle(
                            f"Writing {module_label} ({idx + 1}/{len(modules)})"
                        )
                        progress.draw()
                    synced = self._materialize_direct_meta_tensors(
                        shell_sub=shell_sub,
                        module_path=qname,
                        param_cache=param_cache,
                        buffer_cache=buffer_cache,
                    )
                    materialized += synced
                    if draw_progress:
                        progress.current_iter_step = idx + 1
                        progress.subtitle(
                            f"Wrote {module_label} (+{synced}, total {materialized})"
                        )
                        progress.draw()
        finally:
            progress.close()

        if tie_after and hasattr(shell_model, "tie_weights"):
            try:
                # Re-apply only the pairs the checkpoint really ties; a
                # composite wrapper's default flag must not replace a distinct
                # `lm_head` (#4799).
                retie_tied_weights(shell_model)
                log.info("Module: Re-tied embedding weights on shell model after lazy sync")
            except Exception as exc:
                log.info(f"Module: tie_weights failed: {exc}")

        log.info("Module: Total direct tensors materialized from lazy checkpoint source: %s", materialized)
        return materialized

    def materialize_direct_meta_tensors(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        device: Optional[torch.device] = None,
        module_path: Optional[str] = None,
    ):
        """Materialize only direct meta params/buffers for one shell submodule."""

        if device is not None:
            device = as_torch_device(device)
            if device.type == "meta":
                raise ValueError("materialize_direct_meta_tensors() does not support meta target devices.")

        path = get_module_name(target_model, target_submodule, module_path, allow_root=False)
        with self._lock, torch.inference_mode():
            self._prepare_native_fp32_slots(target_model, target_submodule, path, recurse=False)
            self._materialize_direct_meta_tensors(
                shell_sub=target_submodule,
                module_path=path,
                param_cache={},
                buffer_cache={},
                device=device,
            )
            direct_buffers = dict(target_submodule.named_buffers(recurse=False))
            nonpersistent = getattr(
                target_submodule,
                "_non_persistent_buffers_set",
                set(),
            )
            # Non-persistent buffers are absent from the checkpoint, so the
            # recursive path rebuilds them from a constructor template whenever
            # they are meta or not on the requested device. Match that here
            # instead of only rebuilding meta tensors.
            restore_device = device
            if restore_device is None:
                # A materialized direct parameter anchors this module's
                # execution device before any init-only buffer does.
                resolved = next(
                    (
                        param.device
                        for param in target_submodule.parameters(recurse=False)
                        if not _is_meta_tensor(param)
                    ),
                    None,
                )
                if resolved is None:
                    resolved = next(
                        (
                            buffer.device
                            for buffer in direct_buffers.values()
                            if not _is_meta_tensor(buffer)
                        ),
                        None,
                    )
                restore_device = resolved if resolved is not None else torch.device("cpu")
            missing_nonpersistent_buffers = [
                (name, name)
                for name, buffer in direct_buffers.items()
                if name in nonpersistent
                and (_is_meta_tensor(buffer) or buffer.device != restore_device)
            ]
            if missing_nonpersistent_buffers:
                self._restore_missing_nonpersistent_buffers(
                    target_model=target_model,
                    target_submodule=target_submodule,
                    t_bufs=direct_buffers,
                    missing_nonpersistent_buffers=missing_nonpersistent_buffers,
                    device=restore_device,
                )
            return target_submodule

    def _materialization_device_for_tensor(
        self,
        module_path: str,
        rel_name: str,
        default_device: torch.device,
    ) -> torch.device:
        """Prevent layer materialization from moving an excluded tensor off CPU."""

        if self.is_no_placement_tensor(module_path, rel_name):
            return torch.device("cpu")
        return as_torch_device(default_device)

    def is_no_placement_tensor(self, module_path: str, rel_name: str) -> bool:
        """Check Transformers' accelerator placement exclusions."""

        full_name = self.translator._join_tensor_name(module_path, rel_name)
        for pattern in self._no_placement_params:
            if full_name == pattern or full_name.endswith(f".{pattern}"):
                return True
        return False

    def _load_fused_mx_weight_tensors(
        self,
        module_path: str,
        tensors: Dict[str, torch.Tensor],
    ) -> bool:
        """Fill ``tensors`` from a defused expert's fused MXFP4 blocks/scales.

        HF GPT-OSS checkpoints store each fused expert projection as
        ``<leaf>_blocks`` (E2M1 nibbles grouped in 16-byte/32-value blocks) and
        ``<leaf>_scales`` (E8M0), not as a dense ``<leaf>`` tensor. A defused
        per-expert linear has no checkpoint prefix of its own, so the generic
        materializer cannot find its weight and the module stays on meta.
        Resolve the fused source, select the expert (and gate/up half), and
        present the packed bytes and scales in the layout the generic FP4
        decoder consumes.
        """

        combined_name = self.translator._join_tensor_name(module_path, "weight")
        for fused_name, expert_index, split_index, split_dim in self.translator._fused_checkpoint_requests(
            combined_name
        ):
            candidates = [fused_name]
            for alias in self.translator._all_runtime_to_checkpoint_candidates(fused_name):
                if alias not in candidates:
                    candidates.append(alias)
            for candidate in tuple(candidates):
                for alias in self.translator._module_tree_name_aliases(candidate):
                    if alias not in candidates:
                        candidates.append(alias)
            for candidate in candidates:
                blocks_name = f"{candidate}_blocks"
                scales_name = f"{candidate}_scales"
                if (
                    blocks_name not in self.session.weight_map
                    or scales_name not in self.session.weight_map
                ):
                    continue
                raw_tensors: Dict[str, torch.Tensor] = {}
                local_expert_index = None if expert_index is None else 0
                names_by_shard: Dict[str, list[str]] = {}
                for name in (blocks_name, scales_name):
                    names_by_shard.setdefault(self.session.weight_map[name], []).append(
                        name
                    )
                for shard, names in names_by_shard.items():
                    with safe_open(
                        self.session.shard_path(shard),
                        framework="pt",
                        device="cpu",
                    ) as handler:
                        for name in names:
                            if expert_index is None:
                                raw_tensors[name] = handler.get_tensor(name)
                                continue
                            source = handler.get_slice(name)
                            shape = source.get_shape()
                            if not shape or expert_index >= shape[0]:
                                raise RuntimeError(
                                    f"Fused MXFP4 quantization source shape mismatch: {name} -> {module_path}"
                                )
                            raw_tensors[name] = source[expert_index:expert_index + 1]
                raw_blocks = raw_tensors[blocks_name]
                raw_scales = raw_tensors[scales_name]
                blocks = slice_fused_mx_checkpoint_tensor(
                    raw_blocks,
                    expert_index=local_expert_index,
                    split_index=split_index,
                    split_dim=split_dim,
                )
                scales = slice_fused_mx_checkpoint_tensor(
                    raw_scales,
                    expert_index=local_expert_index,
                    split_index=split_index,
                    split_dim=split_dim,
                )
                if blocks is None or scales is None or blocks.ndim < 2:
                    raise RuntimeError(
                        f"Fused MXFP4 quantization source shape mismatch: "
                        f"{blocks_name} -> {module_path}"
                    )
                # MX blocks carry 16 bytes (32 values) per block column; the
                # generic FP4 decoder consumes the packed 2-D bytes.
                tensors["weight"] = blocks.reshape(blocks.shape[0], -1)
                tensors["weight_scale"] = scales
                return True
        return False

    def _load_checkpoint_tensors_for_module_path(
        self,
        *,
        module_path: str,
        recurse: bool,
    ) -> Dict[str, torch.Tensor]:
        """Return raw checkpoint tensors keyed by submodule-relative names."""

        resolved_module_path = self.translator._resolve_checkpoint_module_path(module_path)
        prefix = f"{resolved_module_path}."
        grouped_names: Dict[str, list[tuple[str, str]]] = {}
        for full_name, shard in self.session.weight_map.items():
            if not full_name.startswith(prefix):
                continue

            rel_name = full_name[len(prefix):]
            if not rel_name:
                continue
            if not recurse and "." in rel_name:
                continue

            grouped_names.setdefault(shard, []).append((rel_name, full_name))

        tensors: Dict[str, torch.Tensor] = {}
        for shard, names in grouped_names.items():
            shard_path = self.session.shard_path(shard)
            with safe_open(shard_path, framework="pt", device="cpu") as handler:
                for rel_name, full_name in names:
                    tensors[rel_name] = handler.get_tensor(full_name)
        return tensors

    def _decode_mimo_checkpoint_tensor(
        self,
        full_name: str,
        tensor: torch.Tensor,
        *,
        target_dtype: Optional[torch.dtype],
    ) -> torch.Tensor:
        """Decode MiMo storage before shape checks and dense shell copies."""

        from ..utils.mimo import decode_mimo_weight, is_mimo_encoded_weight

        if not is_mimo_encoded_weight(self.config, full_name, tensor):
            return tensor

        def lookup(name: str) -> Optional[torch.Tensor]:
            shard = self.session.weight_map.get(name)
            if shard is None:
                return None
            source_path = os.path.join(self.session.root, shard)
            with safe_open(source_path, framework="pt", device="cpu") as handler:
                return handler.get_tensor(name)

        return decode_mimo_weight(
            self.config,
            full_name,
            tensor,
            lookup,
            target_dtype=target_dtype,
        )

    def _checkpoint_shard_or_raise(self, full_name: str, **context) -> str:
        """Return the shard holding `full_name`, or raise the shared missing-shard error."""

        return checkpoint_shard_or_raise(self.session, full_name, **context)
    def _read_concat_checkpoint_source(
        self,
        full_names: list[str],
        concat_dim: int | _LazyCheckpointAssembly,
        *,
        phase: str,
        kind: str,
        module_path: str,
        rel_name: str,
        target_shape: Optional[tuple[int, ...]],
        target_dtype: Optional[torch.dtype],
    ) -> torch.Tensor:
        """Read, decode and assemble every checkpoint part of one concatenated target tensor."""

        return execute(TensorPlan(
            sources=tuple(full_names),
            assembly=concat_dim,
            phase=phase,
            kind=kind,
            module_path=module_path,
            rel_name=rel_name,
            target_shape=target_shape,
            target_dtype=target_dtype,
            zero_pad_row_suffixes=self.translator._zero_pad_row_suffixes,
            decode=self._decode_mimo_checkpoint_tensor,
        ), self.session)
    def _read_transformed_checkpoint_tensor(
        self,
        full_name: str,
        *,
        phase: str,
        kind: str,
        module_path: str,
        rel_name: str,
        target_shape: Optional[tuple[int, ...]],
        target_dtype: Optional[torch.dtype],
        expert_index: Optional[int],
        split_index: Optional[int],
        split_dim: Optional[int],
        prefer_transposed: Optional[bool],
    ) -> torch.Tensor:
        """Read one checkpoint tensor and reshape it into the target layout."""

        return execute(TensorPlan(
            sources=(full_name,),
            phase=phase,
            kind=kind,
            module_path=module_path,
            rel_name=rel_name,
            target_shape=target_shape,
            target_dtype=target_dtype,
            expert_index=expert_index,
            split_index=split_index,
            split_dim=split_dim,
            prefer_transposed=prefer_transposed,
            decode=self._decode_mimo_checkpoint_tensor,
        ), self.session)
    def _copy_checkpoint_tensors_into_submodule(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        module_path: str,
        device: torch.device,
        recurse: bool,
        non_blocking: bool,
        modules_by_name: Optional[Dict[str, nn.Module]] = None,
        show_progress: bool = True,
        skip_module_types: tuple[type, ...] = (),
    ) -> int:
        """Materialize checkpoint tensors into a shell submodule and rebuild missing init-only buffers."""

        self._prepare_native_fp32_slots(target_model, target_submodule, module_path, recurse=recurse)
        t_params = dict(target_submodule.named_parameters(recurse=recurse))
        t_bufs = dict(target_submodule.named_buffers(recurse=recurse))
        # `skip_module_types` names module classes that own a packed
        # quantization payload rather than a dense checkpoint tensor (for
        # example a `weight` buffer holding FP8 codes). Materializing those
        # leaves by checkpoint name would replace the packed payload with the
        # source tensor, so they are left exactly as their owner holds them.
        skipped_module_paths = _skipped_submodule_paths(target_submodule, skip_module_types)
        if modules_by_name is None:
            # Fall back to a full model scan when the caller has not supplied a
            # targeted ancestor+descendant map.
            modules_by_name = dict(target_model.named_modules())
        missing_nonpersistent_buffers: list[tuple[str, str]] = []

        grouped_names: Dict[str, list[tuple[str, str, str, Optional[int], Optional[int], Optional[int]]]] = {}
        concat_entries: list[tuple[str, str, list[str], int | _LazyCheckpointAssembly]] = []
        for rel_name in t_params:
            if _is_skipped_tensor_path(rel_name, skipped_module_paths):
                continue
            concat_source = self.translator._resolve_concat_checkpoint_tensor_sources(module_path, rel_name)
            if concat_source is not None:
                full_names, concat_dim = concat_source
                concat_entries.append(("param", rel_name, full_names, concat_dim))
                continue

            full_name, expert_index, split_index, split_dim = self.translator._resolve_checkpoint_tensor_source(module_path, rel_name)
            if full_name is None:
                continue
            shard = self._checkpoint_shard_or_raise(
                full_name,
                phase="submodule materialization",
                kind="param",
                module_path=module_path,
                rel_name=rel_name,
                target_shape=tuple(t_params[rel_name].shape),
                expert_index=expert_index,
                split_index=split_index,
                split_dim=split_dim,
            )
            grouped_names.setdefault(shard, []).append(("param", rel_name, full_name, expert_index, split_index, split_dim))

        for rel_name, target_buffer in list(t_bufs.items()):
            if _is_skipped_tensor_path(rel_name, skipped_module_paths):
                continue
            concat_source = self.translator._resolve_concat_checkpoint_tensor_sources(module_path, rel_name)
            if concat_source is not None:
                full_names, concat_dim = concat_source
                concat_entries.append(("buffer", rel_name, full_names, concat_dim))
                continue

            full_name, expert_index, split_index, split_dim = self.translator._resolve_checkpoint_tensor_source(module_path, rel_name)
            if full_name is None:
                full_name = self.translator._resolve_checkpoint_tensor_name(module_path, rel_name)
                expert_index = None
                split_index = None
                split_dim = None
            shard = self.session.weight_map.get(full_name)
            if shard is None:
                t_parent, leaf = get_module_parent(target_submodule, rel_name)
                non_persistent = leaf in getattr(t_parent, "_non_persistent_buffers_set", set())
                if non_persistent:
                    if (
                        getattr(target_buffer, "is_meta", False)
                        or target_buffer.device.type == "meta"
                        or target_buffer.device != device
                    ):
                        missing_nonpersistent_buffers.append((rel_name, leaf))
                    continue
                if getattr(target_buffer, "is_meta", False) or target_buffer.device.type == "meta":
                    if leaf in getattr(t_parent, "_buffers", {}):
                        del t_parent._buffers[leaf]
                continue
            grouped_names.setdefault(shard, []).append(("buffer", rel_name, full_name, expert_index, split_index, split_dim))

        total_entries = sum(len(entries) for entries in grouped_names.values()) + len(concat_entries)
        progress = None
        loaded_entries = 0
        if total_entries and show_progress:
            progress = log.pb(range(total_entries)).manual().set(show_left_steps=False)
            module_label = module_path or "<root>"
            progress.title(f"Loading checkpoint tensors ({total_entries})")
            progress.subtitle(f"{module_label}: 0/{total_entries}")
            progress.draw(force=True)

        try:
            with torch.inference_mode():
                for kind, rel_name, full_names, concat_dim in concat_entries:
                    if progress is not None:
                        progress.current_iter_step = loaded_entries
                        progress.subtitle(f"{rel_name}: {loaded_entries + 1}/{total_entries}")
                        progress.draw()

                    target_tensor = t_params.get(rel_name) if kind == "param" else t_bufs.get(rel_name)
                    tensor = self._read_concat_checkpoint_source(
                        full_names,
                        concat_dim,
                        phase="submodule materialization",
                        kind=kind,
                        module_path=module_path,
                        rel_name=rel_name,
                        target_shape=tuple(target_tensor.shape) if target_tensor is not None else None,
                        target_dtype=target_tensor.dtype if target_tensor is not None else None,
                    )

                    if kind == "param":
                        tensor_device = self._materialization_device_for_tensor(module_path, rel_name, device)
                        target_param = t_params.get(rel_name)
                        if target_param is None:
                            raise RuntimeError(
                                materialization_issue_message(
                                    phase="submodule materialization",
                                    kind=kind,
                                    module_path=module_path,
                                    rel_name=rel_name,
                                    reason="target tensor disappeared before materialization",
                                    full_name=", ".join(full_names),
                                    source_shape=tuple(tensor.shape),
                                )
                            )
                        _publish_checkpoint_param_(
                            target_submodule=target_submodule,
                            rel_name=rel_name,
                            target_param=target_param,
                            source=tensor.detach(),
                            tensor_device=tensor_device,
                            non_blocking=non_blocking,
                        )
                    else:
                        target_buffer = t_bufs.get(rel_name)
                        t_parent, leaf = get_module_parent(target_submodule, rel_name)
                        persistent = leaf not in getattr(t_parent, "_non_persistent_buffers_set", set())
                        source = tensor.detach()
                        if target_buffer is None:
                            new_buffer = safe_move_to(source, device)
                            t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                            t_bufs[rel_name] = new_buffer
                        elif getattr(target_buffer, "is_meta", False) or target_buffer.device.type == "meta":
                            new_buffer = torch.empty_like(target_buffer, device=device)
                            new_buffer.copy_(
                                source.to(dtype=new_buffer.dtype),
                                non_blocking=(non_blocking and source.is_pinned()),
                            )
                            t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                            t_bufs[rel_name] = new_buffer
                        else:
                            if source.dtype != target_buffer.dtype:
                                source = source.to(dtype=target_buffer.dtype)
                            target_buffer.copy_(source, non_blocking=(non_blocking and source.is_pinned()))

                    loaded_entries += 1
                    if progress is not None:
                        progress.current_iter_step = loaded_entries
                        progress.draw()

                for shard, entries in grouped_names.items():
                    for kind, rel_name, full_name, expert_index, split_index, split_dim in entries:
                        if progress is not None:
                            progress.current_iter_step = loaded_entries
                            progress.subtitle(f"{rel_name}: {loaded_entries + 1}/{total_entries}")
                            progress.draw()
                        target_tensor = t_params.get(rel_name) if kind == "param" else t_bufs.get(rel_name)
                        # Raises on a shape mismatch only when the target exists; a
                        # vanished param target is reported below.
                        tensor = self._read_transformed_checkpoint_tensor(
                            full_name,
                            phase="submodule materialization",
                            kind=kind,
                            module_path=module_path,
                            rel_name=rel_name,
                            target_shape=tuple(target_tensor.shape) if target_tensor is not None else None,
                            target_dtype=target_tensor.dtype if target_tensor is not None else None,
                            expert_index=expert_index,
                            split_index=split_index,
                            split_dim=split_dim,
                            prefer_transposed=self.translator._resolve_prefer_transposed_hint(
                                target_model=target_model,
                                module_path=module_path,
                                rel_name=rel_name,
                                modules_by_name=modules_by_name,
                            ),
                        )
                        if kind == "param":
                            tensor_device = self._materialization_device_for_tensor(module_path, rel_name, device)
                            target_param = t_params.get(rel_name)
                            if target_param is None:
                                raise RuntimeError(materialization_issue_message(
                                    phase="submodule materialization",
                                    kind=kind,
                                    module_path=module_path,
                                    rel_name=rel_name,
                                    reason="target tensor disappeared before materialization",
                                    full_name=full_name,
                                    source_shape=tuple(tensor.shape),
                                    expert_index=expert_index,
                                    split_index=split_index,
                                    split_dim=split_dim,
                                ))
                            _publish_checkpoint_param_(
                                target_submodule=target_submodule,
                                rel_name=rel_name,
                                target_param=target_param,
                                source=tensor.detach(),
                                tensor_device=tensor_device,
                                non_blocking=non_blocking,
                            )
                        else:
                            target_buffer = t_bufs.get(rel_name)
                            t_parent, leaf = get_module_parent(target_submodule, rel_name)
                            persistent = leaf not in getattr(t_parent, "_non_persistent_buffers_set", set())

                            source = tensor.detach()
                            if target_buffer is None:
                                new_buffer = safe_move_to(source, device)
                                t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                                t_bufs[rel_name] = new_buffer
                            elif (
                                getattr(target_buffer, "is_meta", False)
                                or target_buffer.device.type == "meta"
                                or target_buffer.device != device
                            ):
                                new_buffer = torch.empty_like(target_buffer, device=device)
                                new_buffer.copy_(
                                    source.to(dtype=new_buffer.dtype),
                                    non_blocking=(non_blocking and source.is_pinned()),
                                )
                                t_parent.register_buffer(leaf, new_buffer, persistent=persistent)
                                t_bufs[rel_name] = new_buffer
                            else:
                                if source.dtype != target_buffer.dtype:
                                    source = source.to(dtype=target_buffer.dtype)
                                target_buffer.copy_(source, non_blocking=(non_blocking and source.is_pinned()))

                        loaded_entries += 1
                        if progress is not None:
                            progress.current_iter_step = loaded_entries
                            progress.draw()
        finally:
            if progress is not None:
                progress.close()

        self._restore_missing_nonpersistent_buffers(
            target_model=target_model,
            target_submodule=target_submodule,
            t_bufs=t_bufs,
            missing_nonpersistent_buffers=missing_nonpersistent_buffers,
            device=device,
        )
        return loaded_entries

    def _build_nonpersistent_buffer_template(
        self,
        *,
        owner_module: nn.Module,
        target_model: nn.Module,
    ) -> Optional[nn.Module]:
        """Construct a CPU template module for init-only buffers missing from checkpoint shards."""

        return _build_module_init_template(
            owner_module,
            fallback_config=self.config,
            target_model=target_model,
        )

    def _restore_missing_nonpersistent_buffers(
        self,
        *,
        target_model: nn.Module,
        target_submodule: nn.Module,
        t_bufs: Dict[str, torch.Tensor],
        missing_nonpersistent_buffers: list[tuple[str, str]],
        device: torch.device,
    ) -> None:
        """Restore constructor-owned buffers that are intentionally absent from checkpoints."""

        owner_templates: Dict[str, Optional[nn.Module]] = {}
        for rel_name, leaf in missing_nonpersistent_buffers:
            parent_rel_path, _, _ = rel_name.rpartition(".")
            owner_module = target_submodule if not parent_rel_path else dict(target_submodule.named_modules()).get(parent_rel_path)
            if owner_module is None:
                continue

            current_buffer = t_bufs.get(rel_name)
            if (
                current_buffer is not None
                and not getattr(current_buffer, "is_meta", False)
                and current_buffer.device.type != "meta"
            ):
                source_buffer = current_buffer.detach()
            else:
                if parent_rel_path not in owner_templates:
                    owner_templates[parent_rel_path] = self._build_nonpersistent_buffer_template(
                        owner_module=owner_module,
                        target_model=target_model,
                    )
                template = owner_templates[parent_rel_path]
                if template is None:
                    continue
                source_buffer = dict(template.named_buffers(recurse=False)).get(leaf)
                if source_buffer is None:
                    continue
                source_buffer = source_buffer.detach()

            target_dtype = source_buffer.dtype if current_buffer is None else current_buffer.dtype
            materialized = safe_move_to(source_buffer, device, dtype=target_dtype)
            owner_module.register_buffer(leaf, materialized, persistent=False)
            t_bufs[rel_name] = materialized

    def _materialize_direct_meta_tensors(
        self,
        *,
        shell_sub: nn.Module,
        module_path: str,
        param_cache: Dict[
            tuple[str, Optional[int], Optional[int], Optional[int | _LazyCheckpointAssembly], torch.dtype, bool],
            nn.Parameter,
        ],
        buffer_cache: Dict[
            tuple[str, Optional[int], Optional[int], Optional[int | _LazyCheckpointAssembly], torch.dtype],
            torch.Tensor,
        ],
        device: Optional[torch.device] = None,
    ) -> int:
        synced = 0

        # Params sync before buffers; each kind's names are listed when its pass starts.
        with torch.inference_mode():
            for kind, named_tensors, cache in (
                ("param", shell_sub.named_parameters, param_cache),
                ("buffer", shell_sub.named_buffers, buffer_cache),
            ):
                for name, shell_tensor in list(named_tensors(recurse=False)):
                    if not _is_meta_tensor(shell_tensor):
                        continue

                    target_shape = tuple(shell_tensor.shape)
                    concat_source = self.translator._resolve_concat_checkpoint_tensor_sources(module_path, name)
                    if concat_source is not None:
                        full_names, concat_dim = concat_source
                        source = self._read_concat_checkpoint_source(
                            full_names,
                            concat_dim,
                            phase="direct-meta sync",
                            kind=kind,
                            module_path=module_path,
                            rel_name=name,
                            target_shape=target_shape,
                            target_dtype=shell_tensor.dtype,
                        )
                        cache_key = (",".join(full_names), None, None, concat_dim, shell_tensor.dtype)
                    else:
                        full_name, expert_index, split_index, split_dim = self.translator._resolve_checkpoint_tensor_source(
                            module_path, name
                        )
                        if full_name is None:
                            continue
                        # Raises the shared missing-shard error before any read.
                        self._checkpoint_shard_or_raise(
                            full_name,
                            phase="direct-meta sync",
                            kind=kind,
                            module_path=module_path,
                            rel_name=name,
                            target_shape=target_shape,
                            expert_index=expert_index,
                            split_index=split_index,
                            split_dim=split_dim,
                        )
                        source = self._read_transformed_checkpoint_tensor(
                            full_name,
                            phase="direct-meta sync",
                            kind=kind,
                            module_path=module_path,
                            rel_name=name,
                            target_shape=target_shape,
                            target_dtype=shell_tensor.dtype,
                            expert_index=expert_index,
                            split_index=split_index,
                            split_dim=split_dim,
                            prefer_transposed=getattr(shell_sub, "is_transposed", None),
                        )
                        cache_key = (full_name, expert_index, split_index, split_dim, shell_tensor.dtype)

                    if kind == "param":
                        cache_key += (shell_tensor.requires_grad,)
                    new_tensor = cache.get(cache_key)
                    if new_tensor is None:
                        new_tensor = source.to(device=device, dtype=shell_tensor.dtype).clone()
                        if kind == "param":
                            new_tensor = nn.Parameter(new_tensor, requires_grad=shell_tensor.requires_grad)
                        cache[cache_key] = new_tensor

                    if kind == "param":
                        shell_sub.register_parameter(name, new_tensor)
                    else:
                        persistent = name not in getattr(shell_sub, "_non_persistent_buffers_set", set())
                        shell_sub.register_buffer(name, new_tensor, persistent=persistent)
                    synced += 1

        return synced


def materialize_submodule_from_source(
    target_model: torch.nn.Module,
    checkpoint_source: "CheckpointSource",
    target_submodule: torch.nn.Module,
    device: torch.device,
    non_blocking: bool = False,
    module_path: Optional[str] = None,
    tie_weights: bool = True,
    skip_module_types: tuple[type, ...] = (),
) -> torch.nn.Module:
    # The checkpoint source supports materialization from checkpoint storage into CPU or accelerator devices.
    # A model may intentionally defer tie_weights() until both a capture branch
    # and its checkpoint-owner branch have been materialized.
    assert device not in [None, torch.device("meta")]
    if not hasattr(checkpoint_source, "materialize_submodule"):
        raise TypeError(
            f"Expected CheckpointSource, got `{type(checkpoint_source).__name__}`."
        )

    return checkpoint_source.materialize_submodule(
        target_model=target_model,
        target_submodule=target_submodule,
        device=device,
        non_blocking=non_blocking,
        module_path=module_path,
        tie_weights=tie_weights,
        **({"skip_module_types": skip_module_types} if skip_module_types else {}),
    )


def materialize_direct_meta_from_source(
    target_model: torch.nn.Module,
    checkpoint_source: "CheckpointSource",
    target_submodule: torch.nn.Module,
    *,
    device: Optional[torch.device] = None,
    module_path: Optional[str] = None,
):
    """Materialize only direct meta params/buffers for one shell submodule."""

    if not hasattr(checkpoint_source, "materialize_direct_meta_tensors"):
        raise TypeError(
            f"Expected CheckpointSource, got `{type(checkpoint_source).__name__}`."
        )

    return checkpoint_source.materialize_direct_meta_tensors(
        target_model=target_model,
        target_submodule=target_submodule,
        device=device,
        module_path=module_path,
    )


def materialize_all_meta_from_source(
    shell_model: nn.Module,
    checkpoint_source: Optional["CheckpointSource"],
    *,
    require_class_match: bool = True,
    verify_shapes: bool = True,
    tie_after: bool = True,
    skip_module_types: tuple[type, ...] = (),
) -> int:
    """
    Materialize any remaining direct meta tensors in `shell_model` from the checkpoint source.
    """
    if checkpoint_source is None:
        return 0

    if not hasattr(checkpoint_source, "sync_all_meta"):
        raise TypeError(
            f"Expected CheckpointSource, got `{type(checkpoint_source).__name__}`."
        )
    return checkpoint_source.sync_all_meta(
        shell_model=shell_model,
        require_class_match=require_class_match,
        verify_shapes=verify_shapes,
        tie_after=tie_after,
        **({"skip_module_types": skip_module_types} if skip_module_types else {}),
    )
