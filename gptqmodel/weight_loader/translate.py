# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


"""``CheckpointTranslator``: runtime tensor name -> checkpoint source plan.

The naming rules that map a GPT-QModel runtime tensor (after defusion, module
tree aliases and Transformers v5 key conversion) back to the tensors a
checkpoint actually stores. This is LazyTurtle's resolution logic, moved here
from the existing loader: the precedence of :meth:`CheckpointTranslator._resolve_checkpoint_tensor_source`
(explicit one-to-one keys, converter maps, ERNIE text/vision experts, direct keys, fused experts, full-path
fused, tie-partner fallback #5399), reversed HF conversion maps and scoped
renamings, module_tree MoE aliases, definition-declared checkpoint aliases,
Chunk / Interleave converters, concat / MergeModulelist assemblies and
zero-padded rows. It reads no tensor data: only the session's shard map.
:meth:`CheckpointTranslator.plan_tensor` returns a :class:`~.plan.TensorPlan`
that :func:`~.plan.execute` runs."""


from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import pcre
import torch
from torch import nn

from ..models.module_plan import iter_variants, split_aliases
from ..utils.logger import setup_logger
from .plan import (
    TensorPlan,
    _CheckpointTranspose,
    _LazyCheckpointAssembly,
    _SizedSplit,
    _SplitDimWithInterleave,
)


__all__ = ["CheckpointTranslator"]

log = setup_logger()


@dataclass(frozen=True)
class _MoEAliasSpec:
    """MoE alias groups derived entirely from the model definition's `module_tree`."""

    runtime_root_path: tuple[str, ...]
    root_alias_paths: tuple[tuple[str, ...], ...]
    runtime_experts_path: tuple[str, ...]
    expert_alias_paths: tuple[tuple[str, ...], ...]
    runtime_leaf_groups: tuple[tuple[str, ...], ...]
    leaf_alias_groups: tuple[tuple[tuple[str, ...], ...], ...]


@dataclass
class _LazyWeightRenaming:
    """Lightweight 1:1 renaming rule that mirrors `transformers.WeightRenaming` matching semantics."""

    source_patterns: list[str] | str
    target_patterns: list[str] | str
    # Applied to a digit captured by the target pattern when the rule is used
    # in reverse (runtime -> checkpoint), where a checkpoint list can be offset
    # from the runtime layer index (e.g. Inkling 2 Mini's attention-residual
    # queries start at layer 1).
    index_offset: int = 0
    # Transformers scopes a submodule's conversion map to that submodule:
    # `scope_prefix` is the module path with one root `base_model_prefix`
    # removed, and a rule only applies to keys below that prefix. The prefix is
    # re-attached to the renamed key.
    scope_prefix: Optional[str] = None
    base_model_prefix: Optional[str] = None

    def __post_init__(self) -> None:
        self.source_patterns = self._coerce_patterns(self.source_patterns)
        self.target_patterns = self._coerce_patterns(self.target_patterns)
        if len(self.source_patterns) != 1 or len(self.target_patterns) != 1:
            raise ValueError("_LazyWeightRenaming expects exactly one source and one target pattern.")

    @staticmethod
    def _coerce_patterns(patterns: list[str] | tuple[str, ...] | str | None) -> list[str]:
        if isinstance(patterns, str):
            return [patterns]
        if isinstance(patterns, (list, tuple)):
            return [pattern for pattern in patterns if isinstance(pattern, str)]
        return []

    @staticmethod
    def _extract_capturing_groups(pattern: str) -> list[str]:
        groups: list[str] = []
        stack: list[tuple[int, bool]] = []
        escaped = False
        in_char_class = False

        for index, ch in enumerate(pattern):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if ch == "[" and not in_char_class:
                in_char_class = True
                continue
            if ch == "]" and in_char_class:
                in_char_class = False
                continue
            if in_char_class:
                continue

            if ch == "(":
                is_capturing = not (index + 1 < len(pattern) and pattern[index + 1] == "?")
                stack.append((index, is_capturing))
                continue

            if ch == ")" and stack:
                start, is_capturing = stack.pop()
                if is_capturing:
                    groups.append(pattern[start : index + 1])

        return groups

    @classmethod
    def _process_target_pattern(cls, pattern: str) -> tuple[str, list[str]]:
        # Mirror HF reverse-mapping prep: strip anchors/lookarounds, then turn
        # capturing groups into reusable backreference placeholders.
        pattern = pattern.removeprefix("^")
        pattern = pattern.removesuffix("$")
        pattern = pcre.sub(r"\(\?.+?\)?\)", "", pattern)
        pattern = pattern.replace(r"\.", ".")

        captured_groups = cls._extract_capturing_groups(pattern)
        for group_index, captured_group in enumerate(captured_groups, start=1):
            pattern = pattern.replace(captured_group, fr"\{group_index}", 1)

        return pattern, captured_groups

    @staticmethod
    def _process_source_pattern(source_pattern: str, target_pattern: str) -> str:
        if target_pattern.startswith("^"):
            source_pattern = f"^{source_pattern}" if not source_pattern.startswith("^") else source_pattern
        if target_pattern.endswith("$"):
            source_pattern = f"{source_pattern}$" if not source_pattern.endswith("$") else source_pattern
        return source_pattern

    def _prepared_patterns(self) -> tuple[list[str], list[str], pcre.Pattern]:
        # Derive the regex lazily so the object only stores the original
        # source/target patterns, not cached match state.
        processed_targets: list[str] = []
        target_capturing_groups: list[list[str]] = []
        for pattern in self.target_patterns:
            processed_pattern, captured_groups = self._process_target_pattern(pattern)
            processed_targets.append(processed_pattern)
            target_capturing_groups.append(captured_groups)

        unique_capturing_groups = {
            tuple(captured_groups)
            for captured_groups in target_capturing_groups
            if captured_groups
        }
        if len(unique_capturing_groups) > 1:
            raise ValueError(
                f"Multiple different capturing groups found in target_patterns: {unique_capturing_groups}. "
                f"All target patterns must use the same capturing group pattern."
            )
        unique_capturing_groups_seq = list(unique_capturing_groups.pop()) if unique_capturing_groups else []

        processed_sources: list[str] = []
        for i, pattern in enumerate(self.source_patterns):
            processed_pattern = pattern
            backrefs = {int(match) for match in pcre.findall(r"\\(\d+)", processed_pattern)}
            if backrefs:
                if not unique_capturing_groups_seq:
                    raise ValueError(
                        f"Source pattern '{pattern}' contains \\1 backreference, but no capturing groups "
                        f"found in target_patterns."
                    )
                max_index = max(backrefs)
                if max_index > len(unique_capturing_groups_seq):
                    raise ValueError(
                        f"Source pattern '{pattern}' references \\{max_index}, but target_patterns only "
                        f"define {len(unique_capturing_groups_seq)} capturing group(s)."
                    )
                for group_index, captured_group in enumerate(unique_capturing_groups_seq, start=1):
                    processed_pattern = processed_pattern.replace(fr"\{group_index}", captured_group)
            processed_pattern = self._process_source_pattern(processed_pattern, self.target_patterns[i])
            processed_sources.append(processed_pattern)

        branches = []
        for i, source_pattern in enumerate(processed_sources):
            group_name = f"g{i}"
            pattern = source_pattern.replace(".*.", r"\..*\.")
            branches.append(f"(?P<{group_name}>{pattern})")
        compiled_sources = pcre.compile("|".join(branches))

        return processed_sources, processed_targets, compiled_sources

    def _shift_group(self, value: str) -> str:
        if self.index_offset and value.isdigit():
            return str(int(value) + self.index_offset)
        return value

    def rename_source_key(self, source_key: str) -> tuple[str, str | None]:
        key_to_match = source_key
        prefix: Optional[str] = None
        if self.scope_prefix is not None:
            scope_prefix = f"{self.scope_prefix}." if self.scope_prefix else ""
            base_model_prefix = f"{self.base_model_prefix}." if self.base_model_prefix else ""
            if base_model_prefix + scope_prefix and source_key.startswith(base_model_prefix + scope_prefix):
                prefix = base_model_prefix + scope_prefix
            elif source_key.startswith(scope_prefix):
                prefix = scope_prefix
            else:
                return source_key, None
            key_to_match = source_key.removeprefix(prefix)

        _, processed_targets, compiled_sources = self._prepared_patterns()
        match_object = compiled_sources.search(key_to_match)
        if match_object is None:
            return source_key, None

        matching_group_name = next(name for name, val in match_object.groupdict().items() if val is not None)
        source_pattern_that_matched = self.source_patterns[int(matching_group_name[1:])]
        replacement = processed_targets[0]
        if pcre.search(r"\\\d", replacement):
            group_start = compiled_sources.groupindex[matching_group_name]
            max_group_index = len(match_object.groups())
            replacement = pcre.sub(
                r"\\(\d+)",
                lambda m: self._shift_group(
                    match_object.group(group_start + int(m.group(1)))
                    if (group_start + int(m.group(1))) <= max_group_index
                    and match_object.group(group_start + int(m.group(1))) is not None
                    else m.group(0)
                ),
                replacement,
            )
        renamed_key = key_to_match.replace(match_object.group(0), replacement, 1)
        if prefix is not None:
            renamed_key = prefix + renamed_key
        return renamed_key, source_pattern_that_matched


@dataclass
class _LazyWeightConverter:
    """Runtime->checkpoint key hints for HF `WeightConverter` entries.

    The checkpoint source only materializes the tensors needed by the current shell module,
    so it cannot run HF's full many-key conversion pipeline eagerly. This stores
    enough metadata to resolve direct converted tensors and ERNIE split expert
    leaves back to their checkpoint sources.
    """

    source_patterns: list[str] | str
    target_patterns: list[str] | str
    operations: list[Any]

    def __post_init__(self) -> None:
        self.source_patterns = _LazyWeightRenaming._coerce_patterns(self.source_patterns)
        self.target_patterns = _LazyWeightRenaming._coerce_patterns(self.target_patterns)
        self.operations = list(self.operations or [])

    @property
    def operation_names(self) -> tuple[str, ...]:
        return tuple(type(operation).__name__ for operation in self.operations)

    @property
    def is_ernie_text_vision_experts(self) -> bool:
        # This ERNIE op is many-to-many; it needs expert-index math instead of a
        # direct string rewrite.
        return "ErnieFuseAndSplitTextVisionExperts" in self.operation_names

    def iter_direct_renamings(self) -> Iterable[_LazyWeightRenaming]:
        if not self.operations:
            return

        if len(self.source_patterns) == 1 and len(self.target_patterns) == 1:
            yield _LazyWeightRenaming(self.source_patterns[0], self.target_patterns[0])
            return

        if len(self.source_patterns) == len(self.target_patterns):
            for source_pattern, target_pattern in zip(self.source_patterns, self.target_patterns):
                yield _LazyWeightRenaming(source_pattern, target_pattern)


def _tie_partners(tied: Optional[Dict[str, str]], name: str) -> tuple:
    """Runtime names tied to ``name`` in either direction, as ``a.b`` pairs."""

    if not isinstance(tied, dict) or "." not in name:
        return ()
    partners = []
    source = tied.get(name)
    if isinstance(source, str):
        partners.append(source)
    partners.extend(
        target
        for target, tied_source in tied.items()
        if tied_source == name and isinstance(target, str)
    )
    return tuple(partner for partner in partners if "." in partner)


class CheckpointTranslator:
    """Resolve runtime tensor names against one checkpoint's shard map (see module docs)."""

    def __init__(
        self,
        *,
        session,
        config: Any,
        module_tree: Optional[Any] = None,
        hf_conversion_map_reversed: Optional[Any] = None,
        target_model: Optional[nn.Module] = None,
        checkpoint_aliases: Tuple[Tuple[str, str], ...] = (),
        zero_pad_row_suffixes: Tuple[str, ...] = (),
        checkpoint_key_for_load: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.session = session
        self.config = config
        # Definition-declared (`BaseQModel.lazy_checkpoint_aliases`) regex rewrites
        # tried on every runtime->checkpoint candidate, and tensor-name suffixes
        # whose shorter checkpoint tables are zero-padded to the shell's rows.
        self._checkpoint_aliases = tuple((pcre.compile(pattern), repl) for pattern, repl in checkpoint_aliases)
        self._zero_pad_row_suffixes = tuple(zero_pad_row_suffixes)
        # A definition can supply a one-to-one key map for its release. Index
        # the names once so each expert lookup can skip speculative rewrites.
        self._direct_source_keys = {}
        if checkpoint_key_for_load is not None:
            for source in session.weight_map:
                runtime = checkpoint_key_for_load(source)
                if runtime == source:
                    continue
                previous = self._direct_source_keys.setdefault(runtime, source)
                if previous != source and runtime not in session.weight_map:
                    raise ValueError(f"Checkpoint keys {previous!r} and {source!r} both map to {runtime!r}.")

        # Lazy checkpoint name resolution must come from model-definition truth.
        self._module_tree = copy.deepcopy(module_tree)
        self._module_tree_layer_prefixes, self._moe_alias_specs = self._build_moe_alias_specs(self._module_tree)
        # Resolve runtime->checkpoint aliases once up front so per-tensor
        # lookups can apply the same mapping order as HF loading.
        conversion_aliases = (
            hf_conversion_map_reversed
            if hf_conversion_map_reversed is not None
            else self.infer_hf_conversion_map_reversed(target_model=target_model)
        )
        self._base_model_prefix = getattr(target_model, "base_model_prefix", None)
        if not isinstance(self._base_model_prefix, str) or not self._base_model_prefix:
            self._base_model_prefix = None
        # Canonical runtime leaves (`token_embedding`, `q`, `up`, ...) are
        # resolved back to their published checkpoint spellings through the
        # same alias tables the load/save boundaries use.
        self._target_model = target_model
        alias_items = self._normalize_runtime_to_checkpoint_renamings(conversion_aliases)
        self._runtime_to_checkpoint_renamings = tuple(alias_items)
        self._runtime_to_checkpoint_converters = self._normalize_runtime_to_checkpoint_converters(conversion_aliases)
        # Split sizes come from the original shell. Packing replaces these parameters later.
        has_sized_splits = any("Split" in converter.operation_names for converter in self._runtime_to_checkpoint_converters)
        self._split_target_shapes = (
            {name: tuple(parameter.shape) for name, parameter in target_model.named_parameters()}
            if target_model is not None and has_sized_splits else {}
        )
        # The checkpoint's tie snapshot. CheckpointSource fills it after the
        # snapshot is taken; until then the tie-partner fallback is inert (#5399).
        self.tied_weights_keys = None

    @property
    def _weight_map(self) -> Dict[str, str]:
        return self.session.weight_map

    def plan_tensor(
        self,
        module_path: str,
        rel_name: str,
        *,
        phase: str,
        kind: str,
        target_shape: Optional[tuple[int, ...]] = None,
        target_dtype: Optional[torch.dtype] = None,
        prefer_transposed: Optional[bool] = None,
        decode=None,
    ) -> Optional[TensorPlan]:
        """The :class:`TensorPlan` that builds ``module_path.rel_name``, or ``None`` if unmapped."""

        context = {
            "phase": phase,
            "kind": kind,
            "module_path": module_path,
            "rel_name": rel_name,
            "target_shape": target_shape,
            "target_dtype": target_dtype,
            "zero_pad_row_suffixes": self._zero_pad_row_suffixes,
            "decode": decode,
        }
        concat_source = self._resolve_concat_checkpoint_tensor_sources(module_path, rel_name)
        if concat_source is not None:
            full_names, concat_dim = concat_source
            return TensorPlan(sources=tuple(full_names), assembly=concat_dim, **context)
        full_name, expert_index, split_index, split_dim = self._resolve_checkpoint_tensor_source(module_path, rel_name)
        if full_name is None:
            return None
        return TensorPlan(
            sources=(full_name,),
            expert_index=expert_index,
            split_index=split_index,
            split_dim=split_dim,
            prefer_transposed=prefer_transposed,
            **context,
        )

    @staticmethod
    def _join_tensor_name(module_path: str, rel_name: str) -> str:
        if not module_path:
            return rel_name
        if not rel_name:
            return module_path
        return f"{module_path}.{rel_name}"

    @staticmethod
    def _coerce_patterns(patterns: Any) -> list[str]:
        if isinstance(patterns, str):
            return [patterns]
        if isinstance(patterns, (list, tuple)):
            return [pattern for pattern in patterns if isinstance(pattern, str)]
        return []

    @classmethod
    def _extract_weight_renaming_patterns(cls, entry: Any) -> Optional[tuple[str, str]]:
        operations = getattr(entry, "operations", None)
        if operations:
            # The translator only needs reversible key renames here, not tensor ops.
            return None

        source_patterns = getattr(entry, "_original_source_patterns", getattr(entry, "source_patterns", None))
        target_patterns = getattr(entry, "_original_target_patterns", getattr(entry, "target_patterns", None))
        source_patterns = cls._coerce_patterns(source_patterns)
        target_patterns = cls._coerce_patterns(target_patterns)
        if len(source_patterns) != 1 or len(target_patterns) != 1:
            return None
        return source_patterns[0], target_patterns[0]

    @classmethod
    def _extract_weight_converter_patterns(cls, entry: Any) -> Optional[tuple[list[str], list[str], list[Any]]]:
        operations = getattr(entry, "operations", None)
        if not operations:
            return None

        source_patterns = getattr(entry, "_original_source_patterns", getattr(entry, "source_patterns", None))
        target_patterns = getattr(entry, "_original_target_patterns", getattr(entry, "target_patterns", None))
        source_patterns = cls._coerce_patterns(source_patterns)
        target_patterns = cls._coerce_patterns(target_patterns)
        if not source_patterns or not target_patterns:
            return None
        return source_patterns, target_patterns, list(operations)

    @classmethod
    def _normalize_runtime_to_checkpoint_renamings(cls, raw_aliases: Optional[Any]) -> tuple[_LazyWeightRenaming, ...]:
        renamings: list[_LazyWeightRenaming] = []
        if raw_aliases is None:
            return ()

        if isinstance(raw_aliases, dict):
            # Backward compatibility for older runtime->checkpoint prefix maps.
            for runtime_prefix, checkpoint_prefix in raw_aliases.items():
                if not isinstance(runtime_prefix, str) or not isinstance(checkpoint_prefix, str):
                    continue
                runtime_prefix = runtime_prefix.strip(".")
                checkpoint_prefix = checkpoint_prefix.strip(".")
                if not runtime_prefix:
                    continue
                renamings.append(_LazyWeightRenaming(runtime_prefix, checkpoint_prefix))
            return tuple(renamings)

        if not isinstance(raw_aliases, (list, tuple)):
            return ()

        for entry in raw_aliases:
            patterns = cls._extract_weight_renaming_patterns(entry)
            if patterns is None:
                continue
            # New path: consume reversed WeightRenaming-style entries directly.
            runtime_pattern, checkpoint_pattern = patterns
            renamings.append(
                _LazyWeightRenaming(
                    runtime_pattern,
                    checkpoint_pattern,
                    index_offset=int(getattr(entry, "index_offset", 0) or 0),
                    scope_prefix=getattr(entry, "scope_prefix", None),
                    base_model_prefix=getattr(entry, "base_model_prefix", None),
                )
            )

        return tuple(renamings)

    @classmethod
    def _normalize_runtime_to_checkpoint_converters(cls, raw_aliases: Optional[Any]) -> tuple[_LazyWeightConverter, ...]:
        converters: list[_LazyWeightConverter] = []
        if raw_aliases is None or isinstance(raw_aliases, dict) or not isinstance(raw_aliases, (list, tuple)):
            return ()

        for entry in raw_aliases:
            if isinstance(entry, _LazyWeightConverter):
                converters.append(entry)
                continue

            patterns = cls._extract_weight_converter_patterns(entry)
            if patterns is None:
                continue
            runtime_patterns, checkpoint_patterns, operations = patterns
            converters.append(_LazyWeightConverter(runtime_patterns, checkpoint_patterns, operations))

        return tuple(converters)

    @classmethod
    def _iter_hf_conversion_pairs(cls, conversion_mapping: Optional[Any]) -> Iterable[tuple[str, str]]:
        if isinstance(conversion_mapping, dict):
            for checkpoint_pattern, runtime_prefix in conversion_mapping.items():
                if isinstance(checkpoint_pattern, str) and isinstance(runtime_prefix, str):
                    yield checkpoint_pattern, runtime_prefix
            return

        if not isinstance(conversion_mapping, (list, tuple)):
            return

        for entry in conversion_mapping:
            patterns = cls._extract_weight_renaming_patterns(entry)
            if patterns is not None:
                yield patterns

    @classmethod
    def reverse_hf_conversion_map(cls, conversion_mapping: Optional[Any]) -> Optional[list[_LazyWeightRenaming | _LazyWeightConverter]]:
        """Invert HF checkpoint conversion entries for checkpoint name lookup."""
        reversed_map: list[_LazyWeightRenaming | _LazyWeightConverter] = []
        if isinstance(conversion_mapping, dict):
            for checkpoint_pattern, runtime_prefix in cls._iter_hf_conversion_pairs(conversion_mapping):
                reversed_map.append(_LazyWeightRenaming(runtime_prefix, checkpoint_pattern))
            return reversed_map or None

        if not isinstance(conversion_mapping, (list, tuple)):
            return None

        for entry in conversion_mapping:
            converter_patterns = cls._extract_weight_converter_patterns(entry)
            if converter_patterns is not None:
                checkpoint_patterns, runtime_patterns, operations = converter_patterns
                reversed_map.append(_LazyWeightConverter(runtime_patterns, checkpoint_patterns, operations))
                continue

            renaming_patterns = cls._extract_weight_renaming_patterns(entry)
            if renaming_patterns is None:
                continue
            checkpoint_pattern, runtime_prefix = renaming_patterns
            reversed_map.append(
                _LazyWeightRenaming(
                    runtime_prefix,
                    checkpoint_pattern,
                    index_offset=-int(getattr(entry, "offset", 0) or 0),
                    scope_prefix=getattr(entry, "scope_prefix", None),
                    base_model_prefix=getattr(entry, "base_model_prefix", None),
                )
            )
        return reversed_map or None

    @classmethod
    def convert_hf_checkpoint_key(
        cls,
        key: str,
        conversion_mapping: Optional[Any],
        *,
        to_runtime: bool = False,
    ) -> str:
        """Apply one reversible key rename from a model's HF conversion map."""
        if to_runtime:
            conversion_mapping = cls.reverse_hf_conversion_map(conversion_mapping)

        for renaming in cls._normalize_runtime_to_checkpoint_renamings(conversion_mapping):
            converted, _ = renaming.rename_source_key(key)
            if converted != key:
                return converted
        return key

    @classmethod
    def _hf_conversion_lookup_keys(
        cls,
        *,
        target_model: Optional[nn.Module] = None,
        model_type: Optional[str] = None,
    ) -> tuple[str, ...]:
        """Ordered keys for the transformers checkpoint-conversion registry.

        Transformers registers some mappings under the config ``model_type`` and
        others under the model class name (for example ``GPTNeoXForCausalLM``
        owns the ``embed_out.`` -> ``lm_head.`` rename). Config ``architectures``
        carries the same class names for checkpoints that were saved with them.
        """
        config = getattr(target_model, "config", None)
        # An explicit definition alias wins, then the config ``model_type``.
        # Some Transformers 5.22 maps are registered under the class name only
        # (for example GPT-NeoX), so the model class and ``config.architectures``
        # are queried as additional keys.
        candidates: list[Any] = [model_type, getattr(config, "model_type", None)]
        if target_model is not None:
            candidates.append(type(target_model).__name__)
        architectures = getattr(config, "architectures", None)
        if isinstance(architectures, (list, tuple)):
            candidates.extend(architectures)

        keys: list[str] = []
        for candidate in candidates:
            if isinstance(candidate, str) and candidate and candidate not in keys:
                keys.append(candidate)
        return tuple(keys)

    @classmethod
    def infer_hf_conversion_map_reversed(
        cls,
        *,
        target_model: Optional[nn.Module] = None,
        model_type: Optional[str] = None,
    ) -> Optional[Any]:
        lookup_keys = cls._hf_conversion_lookup_keys(target_model=target_model, model_type=model_type)
        get_checkpoint_conversion_mapping = None
        try:
            conversion_mapping_module = import_module("gptqmodel.models.ports.runtime.conversion_mapping")
        except Exception:
            conversion_mapping_module = None
        if conversion_mapping_module is not None:
            get_checkpoint_conversion_mapping = getattr(
                conversion_mapping_module,
                "get_checkpoint_conversion_mapping",
                None,
            )
        if not callable(get_checkpoint_conversion_mapping):
            get_checkpoint_conversion_mapping = None

        root_lookup_key = None
        reversed_map = cls.reverse_hf_conversion_map(getattr(target_model, "_checkpoint_conversion_mapping", None))
        if reversed_map is None and lookup_keys and get_checkpoint_conversion_mapping is not None:
            for lookup_key in lookup_keys:
                reversed_map = cls.reverse_hf_conversion_map(get_checkpoint_conversion_mapping(lookup_key))
                if reversed_map is not None:
                    root_lookup_key = lookup_key
                    break

        if target_model is None:
            return reversed_map
        scoped = cls._scoped_submodule_renamings(
            target_model,
            get_checkpoint_conversion_mapping,
            root_lookup_key=root_lookup_key,
        )
        if scoped:
            # Submodule-scoped rules rewrite runtime names first; the top-level
            # rules then map the result to the checkpoint namespace.
            reversed_map = scoped + list(reversed_map or ())
        return reversed_map

    @classmethod
    def _scoped_submodule_renamings(
        cls,
        target_model: nn.Module,
        get_checkpoint_conversion_mapping,
        *,
        root_lookup_key: Optional[str] = None,
    ) -> list[_LazyWeightRenaming]:
        """Reverse the conversion maps Transformers applies inside nested submodules.

        Transformers' ``get_model_conversion_mapping`` looks up every
        ``PreTrainedModel`` submodule by class name first and then by its
        ``config.model_type``, and scopes the resulting transforms to that
        submodule (for example the ``lfm3`` map rewrites
        ``self_attn.gate_proj`` inside ``model.language_model`` and the
        ``lfm3_vl_vision`` map rewrites ``patchifier``/``q_layernorm`` inside
        ``model.vision_tower``). The translator must resolve checkpoint names the
        same way or those weights stay on the meta device.

        Each rule keeps the submodule prefix on the renamed key and applies the
        map's pattern to the remainder, mirroring
        ``WeightTransform._scoped_match``. Only 1:1 renames are scoped;
        The translator cannot replay tensor operations per key.
        """

        if get_checkpoint_conversion_mapping is None or not isinstance(target_model, nn.Module):
            return []

        base_model_prefix = getattr(target_model, "base_model_prefix", None)
        if not isinstance(base_model_prefix, str):
            base_model_prefix = ""

        seen_identifiers: dict[str, list[str]] = defaultdict(list)
        if root_lookup_key:
            # The root model's map is applied unscoped by
            # `infer_hf_conversion_map_reversed`; mark the identifier it was
            # found under so nested modules do not duplicate the same rules.
            seen_identifiers[root_lookup_key].append("")
        root_class = type(target_model).__name__
        renamings: list[_LazyWeightRenaming] = []

        for module_name, submodule in target_model.named_modules():
            class_name = type(submodule).__name__
            if not module_name or class_name == root_class:
                continue
            config = getattr(submodule, "config", None)
            model_type = getattr(config, "model_type", None) if config is not None else None

            def claimed(identifier: str) -> bool:
                # An ancestor's unscoped transforms already cover this subtree.
                return any(
                    seen == "" or module_name.startswith(seen + ".")
                    for seen in seen_identifiers[identifier]
                )

            if claimed(class_name):
                continue
            conversions = get_checkpoint_conversion_mapping(class_name)
            found_via_class = conversions is not None
            if not found_via_class:
                # Class-specific maps take priority; only deduplicate
                # `model_type` hits the way Transformers does.
                if model_type and claimed(model_type):
                    continue
                if model_type is not None:
                    conversions = get_checkpoint_conversion_mapping(model_type)
            if conversions is None:
                continue

            scope_prefix = module_name.removeprefix(base_model_prefix) if base_model_prefix else module_name
            scope_prefix = scope_prefix.removeprefix(".")
            for entry in conversions:
                patterns = cls._extract_weight_renaming_patterns(entry)
                if patterns is None:
                    continue
                checkpoint_pattern, runtime_pattern = patterns
                renamings.append(
                    _LazyWeightRenaming(
                        runtime_pattern,
                        checkpoint_pattern,
                        index_offset=-int(getattr(entry, "offset", 0) or 0),
                        scope_prefix=scope_prefix,
                        base_model_prefix=base_model_prefix or None,
                    )
                )
            seen_identifiers[class_name].append(module_name)
            if not found_via_class and model_type:
                seen_identifiers[model_type].append(module_name)

        return renamings

    @staticmethod
    def _expand_path_aliases(path_aliases: tuple[tuple[str, ...], ...]) -> tuple[tuple[str, ...], ...]:
        """Expand a sequence of aliased path segments into every concrete path variant."""

        paths: list[tuple[str, ...]] = [()]
        for segment_aliases in path_aliases:
            next_paths: list[tuple[str, ...]] = []
            for prefix in paths:
                for alias in segment_aliases:
                    candidate = prefix + (alias,)
                    if candidate not in next_paths:
                        next_paths.append(candidate)
            paths = next_paths
        return tuple(paths)

    @classmethod
    def _build_moe_alias_specs(cls, module_tree: Optional[Any]) -> tuple[tuple[tuple[str, ...], ...], tuple[_MoEAliasSpec, ...]]:
        """Extract runtime/checkpoint MoE aliases directly from the model definition's `module_tree`."""

        if not isinstance(module_tree, list):
            return (), ()

        layer_prefixes: list[tuple[str, ...]] = []
        specs: list[_MoEAliasSpec] = []
        seen_specs: set[
            tuple[
                tuple[str, ...],
                tuple[tuple[str, ...], ...],
                tuple[str, ...],
                tuple[tuple[str, ...], ...],
                tuple[tuple[tuple[str, ...], ...], ...],
            ]
        ] = set()

        def walk(node: Any, path: tuple[Any, ...], moe_root: Optional[tuple[tuple[str, ...], ...]]) -> None:
            if isinstance(node, dict):
                for raw_key, value in node.items():
                    if raw_key == "#":
                        walk(value, path + ("#",), moe_root)
                        continue
                    if not isinstance(raw_key, str):
                        continue
                    aliases, flags = split_aliases(raw_key)
                    next_path = path + (tuple(aliases),)
                    next_moe_root = next_path if "moe" in flags and moe_root is None else moe_root
                    walk(value, next_path, next_moe_root)
                return

            if isinstance(node, (tuple, list)) and all(isinstance(item, str) for item in node):
                if moe_root is None or "#" not in path:
                    return

                placeholder_index = path.index("#")
                experts_path_aliases = tuple(path[:placeholder_index])
                grouped: Dict[int, list[tuple[str, ...]]] = {}
                for raw_leaf in node:
                    leaf_aliases, flags = split_aliases(raw_leaf)
                    leaf_aliases = tuple(leaf_aliases)
                    group_index = 0
                    for flag in flags:
                        if flag.isdigit():
                            group_index = int(flag)
                            break
                    grouped.setdefault(group_index, []).append(leaf_aliases)

                if not grouped:
                    return

                leaf_alias_groups = tuple(tuple(grouped[group]) for group in sorted(grouped))
                runtime_root_path = tuple(segment[0] for segment in moe_root)
                runtime_experts_path = tuple(segment[0] for segment in experts_path_aliases)
                runtime_leaf_groups = tuple(
                    tuple(leaf_aliases[0] for leaf_aliases in group)
                    for group in leaf_alias_groups
                )
                root_alias_paths = cls._expand_path_aliases(moe_root)
                expert_alias_paths = cls._expand_path_aliases(experts_path_aliases)
                spec_key = (
                    runtime_root_path,
                    root_alias_paths,
                    runtime_experts_path,
                    expert_alias_paths,
                    leaf_alias_groups,
                )
                if spec_key in seen_specs:
                    return
                seen_specs.add(spec_key)
                specs.append(
                    _MoEAliasSpec(
                        runtime_root_path=runtime_root_path,
                        root_alias_paths=root_alias_paths,
                        runtime_experts_path=runtime_experts_path,
                        expert_alias_paths=expert_alias_paths,
                        runtime_leaf_groups=runtime_leaf_groups,
                        leaf_alias_groups=leaf_alias_groups,
                    )
                )
                return

            if isinstance(node, (tuple, list)):
                for item in node:
                    walk(item, path, moe_root)

        # The list guard above keeps frozen (tuple) trees out of this walker.
        for tree_variant in iter_variants(module_tree):
            layer_prefix: list[str] = []
            for item in tree_variant:
                if item == "#":
                    break
                if isinstance(item, str):
                    layer_prefix.append(item.split(":", 1)[0])
            if layer_prefix:
                prefix_tuple = tuple(layer_prefix)
                if prefix_tuple not in layer_prefixes:
                    layer_prefixes.append(prefix_tuple)

            found_hash = False
            for item in tree_variant:
                if item == "#":
                    found_hash = True
                    continue
                if not found_hash:
                    continue
                walk(item, (), None)

        return tuple(layer_prefixes), tuple(specs)

    def _split_layer_relative_path(self, name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return `(layer_prefix_with_index, relative_parts)` for a runtime or checkpoint tensor path."""

        parts = tuple(part for part in name.split(".") if part)
        prefixes = getattr(self, "_module_tree_layer_prefixes", ()) or ()
        for prefix in prefixes:
            if not prefix:
                continue
            max_start = len(parts) - len(prefix)
            for start in range(max_start + 1):
                end = start + len(prefix)
                if parts[start:end] != prefix:
                    continue
                if end >= len(parts) or not parts[end].isdigit():
                    continue
                return parts[start : end + 1], parts[end + 1 :]
        return (), parts

    def _module_tree_name_aliases(self, name: str) -> list[str]:
        """Generate checkpoint-name candidates from MoE aliases declared in `module_tree`."""

        if not self._moe_alias_specs or not name:
            return []

        layer_head, rel_parts = self._split_layer_relative_path(name)
        if not rel_parts:
            return []

        aliases: list[str] = []
        seen = {name}

        for spec in self._moe_alias_specs:
            if tuple(rel_parts[: len(spec.runtime_root_path)]) == spec.runtime_root_path:
                tail = rel_parts[len(spec.runtime_root_path) :]
                for root_alias in spec.root_alias_paths:
                    alias = ".".join(layer_head + root_alias + tail)
                    if alias not in seen:
                        seen.add(alias)
                        aliases.append(alias)

            if len(rel_parts) < len(spec.runtime_experts_path) + 2:
                continue
            if tuple(rel_parts[: len(spec.runtime_experts_path)]) != spec.runtime_experts_path:
                continue

            expert_index = rel_parts[len(spec.runtime_experts_path)]
            runtime_leaf = rel_parts[len(spec.runtime_experts_path) + 1]
            if not expert_index.isdigit():
                continue

            for group_index, runtime_group in enumerate(spec.runtime_leaf_groups):
                if runtime_leaf not in runtime_group:
                    continue
                leaf_index = runtime_group.index(runtime_leaf)
                tail = rel_parts[len(spec.runtime_experts_path) + 2 :]
                for expert_alias_path in spec.expert_alias_paths:
                    for leaf_alias in spec.leaf_alias_groups[group_index][leaf_index]:
                        alias = ".".join(layer_head + expert_alias_path + (expert_index, leaf_alias) + tail)
                        if alias not in seen:
                            seen.add(alias)
                            aliases.append(alias)
                break

        return aliases

    @staticmethod
    def _candidate_module_paths(module_path: str, *, allow_empty: bool = False) -> list[str]:
        """Return progressively stripped module path aliases for checkpoint lookup."""

        if not module_path:
            return [""]

        parts = module_path.split(".")
        candidates: list[str] = []
        for drop_count in range(len(parts) + 1):
            candidate = ".".join(parts[drop_count:])
            if not candidate and not allow_empty:
                continue
            if candidate in candidates:
                continue
            candidates.append(candidate)
        return candidates

    def _runtime_to_checkpoint_alias_candidates(self, name: str) -> list[str]:
        """Return `name` plus the result of applying runtime->checkpoint renamings once.

        This handles model families whose execution shell layout does not match
        the serialized checkpoint layout. For example, Qwen2-VL runs with
        `model.language_model.layers.0...` in memory while the checkpoint stores
        the same tensors as `model.layers.0...`.
        """

        if not name:
            return [name]

        candidates: list[str] = []
        seen: set[str] = set()
        base_prefix = self._base_model_prefix
        applied_renamings: dict[str, frozenset[int]] = {}

        def add(candidate: str) -> None:
            if candidate and candidate not in seen:
                seen.add(candidate)
                candidates.append(candidate)

        def add_with_base_prefix_variants(candidate: str, applied: frozenset[int]) -> None:
            add(candidate)
            applied_renamings.setdefault(candidate, applied)
            if not base_prefix:
                return
            prefix = f"{base_prefix}."
            if candidate.startswith(prefix):
                stripped = candidate[len(prefix):]
                add(stripped)
                applied_renamings.setdefault(stripped, applied)
            else:
                prefixed = f"{prefix}{candidate}"
                add(prefixed)
                applied_renamings.setdefault(prefixed, applied)

        # Start with the runtime name as-is plus its base-prefix variant so
        # rules authored in bare namespaces (e.g. `layers.*`) can still match
        # shell paths rooted at `model.layers.*`, and vice versa.
        add_with_base_prefix_variants(name, frozenset())

        # Canonical runtime leaves are the modeling contract; the checkpoint may
        # still spell them the released way (`token_embedding` -> `embed_tokens`,
        # `q` -> `q_proj`, `up` -> `up_proj`). Expand those spellings here so a
        # lazy shell materializes the tensor instead of leaving it on `meta`.
        from gptqmodel_torch.attention_keys import attention_checkpoint_key_candidates
        from gptqmodel_torch.checkpoint_keys import checkpoint_leaf_candidates, moe_router_checkpoint_candidates

        for candidate in tuple(candidates):
            for aliased in attention_checkpoint_key_candidates(candidate):
                add(aliased)
            for aliased in moe_router_checkpoint_candidates(candidate):
                add(aliased)
            for aliased in checkpoint_leaf_candidates(candidate, self._target_model):
                add(aliased)

        # Apply the reversed HF renaming chain once in both directions:
        # 1) declared order
        # 2) reverse order
        #
        # Some model families (e.g. DeepSeek-V4) build a runtime key through
        # multiple forward renamings where a generic rule runs before a more
        # specific one. Inversion must therefore also try the opposite order
        # to recover checkpoint keys reliably.
        initial_candidates = list(candidates)
        renaming_indices = {
            id(renaming): index for index, renaming in enumerate(self._runtime_to_checkpoint_renamings)
        }

        def apply_chain(
            name_in: str,
            renamings: list[_LazyWeightRenaming],
            applied: frozenset[int],
        ) -> None:
            states: list[str] = [name_in]
            seen_states: set[str] = {name_in}
            add_with_base_prefix_variants(name_in, applied)
            for renaming in renamings:
                index = renaming_indices[id(renaming)]
                current_states = list(states)
                for state in current_states:
                    state_applied = applied_renamings.get(state, applied)
                    if index in state_applied:
                        continue
                    renamed, _ = renaming.rename_source_key(state)
                    if renamed == state or renamed in seen_states:
                        continue
                    seen_states.add(renamed)
                    states.append(renamed)
                    add_with_base_prefix_variants(renamed, state_applied | {index})

        forward_chain = list(self._runtime_to_checkpoint_renamings)
        reverse_chain = list(reversed(self._runtime_to_checkpoint_renamings))
        for candidate in initial_candidates:
            applied = applied_renamings.get(candidate, frozenset())
            apply_chain(candidate, forward_chain, applied)
            apply_chain(candidate, reverse_chain, applied)

        # Definition-declared rewrites (e.g. Qwen4 root PLE tables, the composed
        # DeepSeek-V4 indexer projection) that the conversion map cannot express.
        aliased_candidates: list[tuple[str, frozenset[int]]] = []
        for candidate in tuple(candidates):
            applied = applied_renamings.get(candidate, frozenset())
            for pattern, repl in self._checkpoint_aliases:
                aliased = pattern.sub(repl, candidate, count=1)
                if aliased == candidate:
                    continue
                add(aliased)
                applied_renamings.setdefault(aliased, applied)
                entry = (aliased, applied)
                if entry not in aliased_candidates:
                    aliased_candidates.append(entry)

        # A definition may rename a runtime container (e.g. Granite's
        # ``mlp`` -> ``block_sparse_moe``) before the framework conversion map
        # applies. Feed those rewritten names back through the chain so
        # runtime->checkpoint converters that still spell the released
        # container also resolve. Renamings already applied to the source
        # candidate are skipped so a self-overlapping rule (e.g.
        # ``language_model`` -> ``language_model.model``) is not re-applied.
        for candidate, applied in aliased_candidates:
            apply_chain(candidate, forward_chain, applied)
            apply_chain(candidate, reverse_chain, applied)

        # Definition-specific conversions take precedence over generic aliases.
        # Keep the unconverted container aliases ahead of their new conversion
        # results so existing checkpoint key selection stays stable.
        from gptqmodel_torch.checkpoint_keys import checkpoint_container_candidates

        container_aliases: list[tuple[str, frozenset[int]]] = []
        for candidate in tuple(candidates):
            applied = applied_renamings.get(candidate, frozenset())
            for aliased in checkpoint_container_candidates(candidate):
                if aliased in seen:
                    continue
                add(aliased)
                applied_renamings[aliased] = applied
                container_aliases.append((aliased, applied))

        # Nemotron Omni's `attention.o_proj` -> `attn.proj` is one conversion
        # that only matches once the released container spelling is available.
        for candidate, applied in container_aliases:
            apply_chain(candidate, forward_chain, applied)
            apply_chain(candidate, reverse_chain, applied)
        return candidates

    def _converter_direct_alias_candidates(self, name: str) -> list[str]:
        if not name:
            return []

        candidates: list[str] = []
        for converter in self._runtime_to_checkpoint_converters:
            if converter.is_ernie_text_vision_experts:
                continue
            for renaming in converter.iter_direct_renamings():
                renamed, _ = renaming.rename_source_key(name)
                if renamed != name and renamed not in candidates:
                    candidates.append(renamed)
        return candidates

    def _all_runtime_to_checkpoint_candidates(self, name: str) -> list[str]:
        candidates = self._runtime_to_checkpoint_alias_candidates(name)
        for candidate in tuple(candidates):
            # Include aliases derived from simple WeightConverter entries
            # such as Transpose-backed one-to-one gate renames.
            for converted in self._converter_direct_alias_candidates(candidate):
                if converted not in candidates:
                    candidates.append(converted)
                for aliased in self._runtime_to_checkpoint_alias_candidates(converted):
                    if aliased not in candidates:
                        candidates.append(aliased)
        return candidates

    @staticmethod
    def _fused_checkpoint_requests(
        runtime_name: str,
    ) -> list[tuple[str, Optional[int], Optional[int], Optional[int]]]:
        """Describe fused checkpoint tensors that could back one runtime tensor name.

        Each entry is `(fused_name, expert_index, split_index, split_dim)`.
        `fused_name` is expressed relative to the provided `runtime_name`.
        """

        parts = runtime_name.split(".")
        # JetMoE stores each bank of routed query/output and feed-forward
        # projections as a single [experts, output, input] checkpoint tensor.
        if (len(parts) >= 4 and parts[-4] in {"input_linear", "output_linear"}
                and parts[-3].isdigit() and parts[-2:] == ["linear", "weight"]):
            return [(".".join([*parts[:-3], "weight"]), int(parts[-3]), None, None)]

        for expert_pos, part in enumerate(parts):
            if part != "experts" or expert_pos + 3 >= len(parts):
                continue
            if not parts[expert_pos + 1].isdigit():
                continue

            expert_index = int(parts[expert_pos + 1])
            proj_name = parts[expert_pos + 2]
            tensor_name = parts[expert_pos + 3]

            fused_leaf = None
            split_index = None
            split_dim = None

            if proj_name in {"gate_proj", "up_proj", "gate", "up"}:
                split_index = 0 if proj_name in {"gate_proj", "gate"} else 1
                if tensor_name == "weight":
                    fused_leaf = "gate_up_proj"
                    split_dim = 1
                elif tensor_name == "bias":
                    fused_leaf = "gate_up_proj_bias"
                    split_dim = 0
            elif proj_name in {"down_proj", "down"}:
                if tensor_name == "weight":
                    fused_leaf = "down_proj"
                elif tensor_name == "bias":
                    fused_leaf = "down_proj_bias"

            if fused_leaf is None:
                return []

            fused_parts = parts[: expert_pos + 1] + [fused_leaf]
            candidates = [(".".join(fused_parts), expert_index, split_index, split_dim)]
            if proj_name in {"gate_proj", "up_proj", "gate", "up"}:
                separate_proj = {"gate": "gate_proj", "up": "up_proj"}.get(proj_name, proj_name)
                separate_leaf = separate_proj if tensor_name == "weight" else f"{separate_proj}_bias"
                separate_parts = parts[: expert_pos + 1] + [separate_leaf]
                candidates.append((".".join(separate_parts), expert_index, None, None))
                # Nemotron-H and other canonical ports publish the fused bank
                # under the canonical leaf (`experts.up`, `experts.gate`), not
                # the released `*_proj` spelling. Offer that bank as another
                # per-expert source so a defused `experts.<i>.up` Linear does
                # not stay on the meta device.
                canonical_proj = {"gate_proj": "gate", "up_proj": "up"}.get(proj_name, proj_name)
                fused_bank_leaf = canonical_proj if tensor_name == "weight" else f"{canonical_proj}_bias"
                fused_bank_parts = parts[: expert_pos + 1] + [fused_bank_leaf]
                candidates.append((".".join(fused_bank_parts), expert_index, None, None))
            elif proj_name in {"down_proj", "down"}:
                # LFM2-MoE publishes the fused routed bank as ``experts.down``
                # while most families spell it ``experts.down_proj``.
                separate_leaf = "down" if tensor_name == "weight" else "down_bias"
                separate_parts = parts[: expert_pos + 1] + [separate_leaf]
                candidates.append((".".join(separate_parts), expert_index, None, None))
            return candidates

        if len(parts) < 2:
            return []

        proj_name = parts[-2]
        tensor_name = parts[-1]
        if proj_name not in {"gate_proj", "up_proj", "gate", "up"} or tensor_name not in {"weight", "bias"}:
            return []

        fused_parts = list(parts)
        fused_parts[-2] = "gate_up_proj"
        split_index = 0 if proj_name in {"gate_proj", "gate"} else 1
        return [(".".join(fused_parts), None, split_index, 0)]

    def _checkpoint_tensor_candidates(self, module_path: str, rel_name: str) -> list[str]:
        """Generate checkpoint key candidates for a runtime tensor without fused fallback semantics."""

        candidates: list[str] = []
        seen: set[str] = set()

        def add_candidate(candidate_name: str) -> None:
            # Keep module-tree aliases attached to the fully resolved tensor key.
            # Some HF mappings rewrite nested relative names (for example
            # `spatial_linear.ln` -> `spatial_linear.3`), so alias expansion has
            # to happen after `module_path` and `rel_name` are joined.
            if candidate_name not in seen:
                seen.add(candidate_name)
                candidates.append(candidate_name)
            for alias in self._module_tree_name_aliases(candidate_name):
                if alias in seen:
                    continue
                seen.add(alias)
                candidates.append(alias)

        for candidate_path in self._candidate_module_paths(module_path, allow_empty=True):
            for aliased_path in self._all_runtime_to_checkpoint_candidates(candidate_path):
                candidate_name = self._join_tensor_name(aliased_path, rel_name)
                for aliased_name in self._all_runtime_to_checkpoint_candidates(candidate_name):
                    add_candidate(aliased_name)

        return candidates

    @staticmethod
    def _resolve_fused_tensor_metadata_from_resolved_name(
        *,
        runtime_name: str,
        checkpoint_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        """Recover fused split metadata when aliasing already resolved a leaf to its checkpoint tensor."""

        for fused_name, expert_index, split_index, split_dim in CheckpointTranslator._fused_checkpoint_requests(runtime_name):
            if checkpoint_name == fused_name or checkpoint_name.endswith(f".{fused_name}"):
                return checkpoint_name, expert_index, split_index, split_dim
        return None, None, None, None

    def _resolve_checkpoint_module_path(self, module_path: str) -> str:
        """Resolve a shell module path to the checkpoint path when wrappers add extra roots."""

        if self._direct_source_keys:
            if self.session.has_prefix(f"{module_path}."):
                return module_path
            source = self._direct_source_keys.get(f"{module_path}.weight")
            if source is not None:
                return source.rsplit(".", 1)[0]
        candidates = self._runtime_to_checkpoint_alias_candidates(module_path)
        for aliased in tuple(candidates):
            # Apply declared runtime->checkpoint aliases before the generic
            # prefix-stripping fallback so nested shell paths such as
            # `model.language_model.layers.0` can correctly resolve to
            # checkpoint paths like `model.layers.0`.
            candidates.extend(self._module_tree_name_aliases(aliased))
            for candidate_path in self._candidate_module_paths(aliased):
                candidates.extend(self._runtime_to_checkpoint_alias_candidates(candidate_path))

        seen: set[str] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            prefix = f"{candidate}."
            if self.session.has_prefix(prefix):
                return candidate
        return module_path

    def _resolve_checkpoint_tensor_name(self, module_path: str, rel_name: str) -> str:
        """Resolve a tensor name against checkpoint paths declared by `module_tree` and shell path prefixes."""

        full_name = self._join_tensor_name(module_path, rel_name)
        for candidate in self._checkpoint_tensor_candidates(module_path, rel_name):
            # `_resolve_checkpoint_tensor_name()` is intentionally limited to
            # direct checkpoint keys; fused tensors are source-level fallbacks.
            if candidate in self._weight_map and self._resolve_fused_tensor_metadata_from_resolved_name(
                runtime_name=full_name,
                checkpoint_name=candidate,
            )[0] is None:
                return candidate
        return full_name

    def _checkpoint_indices_for_wildcard_pattern(self, wildcard_name: str) -> list[int]:
        aliases = self._all_runtime_to_checkpoint_candidates(wildcard_name)
        indices: set[int] = set()
        for alias in aliases:
            # HF expert mappings use one `*` for the expert index.
            pattern = "^" + pcre.escape(alias).replace(r"\*", r"(\d+)") + "$"
            compiled = pcre.compile(pattern)
            for checkpoint_name in self._weight_map:
                match = compiled.match(checkpoint_name)
                if match is not None:
                    indices.add(int(match.group(1)))
        return sorted(indices)

    def _resolve_ernie_text_vision_expert_tensor_name(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        combined_name = self._join_tensor_name(module_path, rel_name)
        # The vendored ERNIE-VL decoder names its per-modality routers
        # `router`, while the released conversion map still spells the
        # per-modality score-correction statics under `gate`
        # (`text_moe.gate.moe_statics`). Retry the conversion with the
        # released spelling so the statics do not stay on meta.
        if ".router.moe_statics." in combined_name:
            released = combined_name.replace(".router.moe_statics.", ".gate.moe_statics.")
            released_module, _, released_rel = released.rpartition(".")
            if released_module:
                resolved = self._resolve_converter_tensor_source(released_module, released_rel)
                if resolved[0] is not None:
                    return resolved
        for converter in self._runtime_to_checkpoint_converters:
            if not converter.is_ernie_text_vision_experts:
                continue

            target_count = len(converter.source_patterns)
            if target_count == 0:
                continue

            for modality_index, runtime_pattern in enumerate(converter.source_patterns):
                marker = ".experts."
                if marker not in runtime_pattern:
                    continue
                modality_prefix = runtime_pattern.split(marker, 1)[0]
                runtime_marker = f"{modality_prefix}.experts."
                marker_index = combined_name.find(runtime_marker)
                if marker_index < 0:
                    continue

                prefix = combined_name[:marker_index]
                suffix = combined_name[marker_index + len(runtime_marker):]
                expert_index_text, sep, leaf_name = suffix.partition(".")
                if not sep or not expert_index_text.isdigit():
                    continue

                runtime_expert_index = int(expert_index_text)
                source_pattern = None
                # The canonical runtime leaves are `gate`/`up`/`down`; older
                # shells used the released `gate_proj`/`up_proj`/`down_proj`
                # spelling. Accept both so the fused expert tensors resolve.
                leaf = leaf_name.partition(".")[0]
                released_leaf = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}.get(
                    leaf, leaf
                )
                if released_leaf in ("gate_proj", "up_proj", "down_proj"):
                    source_pattern = next(
                        (
                            pattern
                            for pattern in converter.target_patterns
                            if f".{released_leaf}." in pattern
                        ),
                        None,
                    )
                if source_pattern is None or "*" not in source_pattern:
                    continue

                wildcard_name = f"{prefix}{source_pattern}"
                source_indices = self._checkpoint_indices_for_wildcard_pattern(wildcard_name)
                if not source_indices:
                    continue

                # HF splits the original expert list into text and vision halves
                # before fusing gate/up. Map the runtime modality-local index
                # back to the original checkpoint expert index.
                chunk_size = (len(source_indices) + target_count - 1) // target_count
                source_position = modality_index * chunk_size + runtime_expert_index
                if source_position >= len(source_indices):
                    continue

                checkpoint_expert_index = source_indices[source_position]
                checkpoint_name = f"{prefix}{source_pattern.replace('*', str(checkpoint_expert_index))}"
                for candidate in self._all_runtime_to_checkpoint_candidates(checkpoint_name):
                    if candidate in self._weight_map:
                        return candidate, None, None, None

        return None, None, None, None

    def _resolve_converter_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        if not self._runtime_to_checkpoint_converters:
            return None, None, None, None

        combined_name = self._join_tensor_name(module_path, rel_name)

        # Match both canonical and released names before applying any converter
        # so the matched operation retains its transpose or slice metadata.
        runtime_candidates: list[tuple[str, Optional[int], Optional[int], Optional[int]]] = [
            (name, None, None, None)
            for name in self._runtime_to_checkpoint_alias_candidates(combined_name)
        ]
        # Converter patterns may reference a fused name even when the shell is
        # defused. Keep the expert and split indices with the fused candidate.
        for fused_rel_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(rel_name):
            fused_name = self._join_tensor_name(module_path, fused_rel_name)
            fused_candidate = (fused_name, expert_index, split_index, split_dim)
            if fused_candidate not in runtime_candidates:
                runtime_candidates.append(fused_candidate)

        # A definition-declared container alias can rename the runtime path
        # before the framework conversion map matches it.
        aliased_runtime_candidates: list[tuple[str, Optional[int], Optional[int], Optional[int]]] = []
        for runtime_name, fused_expert_index, fused_split_index, fused_split_dim in runtime_candidates:
            for pattern, repl in self._checkpoint_aliases:
                aliased = pattern.sub(repl, runtime_name, count=1)
                if aliased == runtime_name:
                    continue
                candidate = (aliased, fused_expert_index, fused_split_index, fused_split_dim)
                if candidate not in runtime_candidates and candidate not in aliased_runtime_candidates:
                    aliased_runtime_candidates.append(candidate)
        runtime_candidates.extend(aliased_runtime_candidates)
        # The expert index may be part of module_path, so inspect the full tensor name too.
        for fused_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(combined_name):
            fused_candidate = (fused_name, expert_index, split_index, split_dim)
            if fused_candidate not in runtime_candidates:
                runtime_candidates.append(fused_candidate)

        for converter in self._runtime_to_checkpoint_converters:
            if converter.is_ernie_text_vision_experts:
                continue

            for source_index, runtime_pattern in enumerate(converter.source_patterns):
                for runtime_name, fused_expert_index, fused_split_index, fused_split_dim in runtime_candidates:
                    selected_source_index = source_index
                    if len(converter.target_patterns) == 1:
                        checkpoint_pattern = converter.target_patterns[0]
                    elif (
                        len(converter.source_patterns) == 1
                        and fused_split_index is not None
                        and fused_split_index < len(converter.target_patterns)
                    ):
                        # Reversed merge+concat style mappings (e.g. DeepSeek-V4
                        # w1/w3 -> gate_up_proj) expose one runtime fused source
                        # pattern and multiple checkpoint targets. Use the defused
                        # split index (gate=0, up=1) to pick the right checkpoint
                        # pattern for the current leaf tensor.
                        selected_source_index = fused_split_index
                        checkpoint_pattern = converter.target_patterns[fused_split_index]
                    elif source_index < len(converter.target_patterns):
                        checkpoint_pattern = converter.target_patterns[source_index]
                    else:
                        continue

                    renamed, matched_pattern = _LazyWeightRenaming(
                        runtime_pattern,
                        checkpoint_pattern,
                    ).rename_source_key(runtime_name)
                    if matched_pattern is None or renamed == runtime_name:
                        continue

                    split_index = None
                    split_dim = None
                    resolved_expert_index = None
                    if len(converter.target_patterns) == 1:
                        # One checkpoint tensor can hold every expert and both gate/up projections.
                        resolved_expert_index = fused_expert_index
                        split_index = fused_split_index
                        split_dim = fused_split_dim

                    # A declared physical transpose has precedence over shape
                    # heuristics only for this matched checkpoint spelling.
                    if (converter.operation_names == ("Transpose",) and len(converter.source_patterns) == 1
                            and len(converter.target_patterns) == 1 and resolved_expert_index is None
                            and split_index is None):
                        op = converter.operations[0]
                        split_dim = _CheckpointTranspose(op.dim0, op.dim1, getattr(op, "check_dims", False))

                    if "Split" in converter.operation_names:
                        op = next(op for op in converter.operations if type(op).__name__ == "Split")
                        siblings = [
                            _LazyWeightRenaming(runtime_pattern, pattern).rename_source_key(runtime_name)[0]
                            for pattern in converter.source_patterns
                        ]
                        if any(name not in self._split_target_shapes for name in siblings):
                            continue
                        sizes = tuple(self._split_target_shapes[name][op.dim] for name in siblings)
                        split_index = selected_source_index
                        split_dim = _SizedSplit(op.dim, sizes)

                    chunk_operation = next(
                        (
                            operation
                            for operation in converter.operations
                            if type(operation).__name__ == "Chunk"
                        ),
                        None,
                    )
                    if chunk_operation is not None and len(converter.source_patterns) > 1:
                        # Chunk converters share one checkpoint tensor across
                        # multiple runtime tensors; preserve the selected slice.
                        split_index = selected_source_index
                        split_dim = getattr(chunk_operation, "dim", 0)

                    interleave_operation = next(
                        (
                            operation
                            for operation in converter.operations
                            if type(operation).__name__ == "Interleave"
                        ),
                        None,
                    )
                    if interleave_operation is not None and split_dim is not None:
                        # Inkling deinterleaves w13 before selecting the gate/up slice.
                        split_dim = _SplitDimWithInterleave(
                            split_dim,
                            interleave_dim=getattr(interleave_operation, "dim", 0),
                            interleave_inverse=bool(getattr(interleave_operation, "inverse", False)),
                        )

                    renamed_variants = [renamed]
                    if "*" in renamed and fused_expert_index is not None:
                        renamed_variants.insert(0, renamed.replace("*", str(fused_expert_index), 1))
                        # The expert index is encoded in the checkpoint key, not
                        # stored as the leading axis of the checkpoint tensor.
                        resolved_expert_index = None

                    for renamed_variant in renamed_variants:
                        for candidate in self._runtime_to_checkpoint_alias_candidates(renamed_variant):
                            if self._resolve_fused_tensor_metadata_from_resolved_name(
                                runtime_name=runtime_name,
                                checkpoint_name=candidate,
                            )[0] is not None:
                                continue
                            if candidate in self._weight_map:
                                return candidate, resolved_expert_index, split_index, split_dim

        return None, None, None, None

    def _resolve_concat_checkpoint_tensor_sources(
        self,
        module_path: str,
        rel_name: str,
    ) -> Optional[tuple[list[str], int | _LazyCheckpointAssembly]]:
        """Resolve one fused runtime tensor backed by several split checkpoint tensors."""

        combined_name = self._join_tensor_name(module_path, rel_name)

        for converter in self._runtime_to_checkpoint_converters:
            operation_names = converter.operation_names
            if "Concatenate" not in operation_names and "MergeModulelist" not in operation_names:
                continue
            if len(converter.source_patterns) != 1:
                continue

            runtime_pattern = converter.source_patterns[0]
            if _LazyWeightRenaming(runtime_pattern, runtime_pattern).rename_source_key(combined_name)[1] is None:
                continue

            merge_operation = next(
                (
                    operation
                    for operation in converter.operations
                    if type(operation).__name__ == "MergeModulelist"
                ),
                None,
            )
            if merge_operation is not None:
                # MergeModulelist first stacks each wildcard source pattern by
                # expert index. A following Concatenate then joins those
                # stacked projection groups, e.g. w1/w3 -> gate_up_proj.
                source_groups: list[list[str]] = []
                for checkpoint_pattern in converter.target_patterns:
                    renamed, matched_pattern = _LazyWeightRenaming(
                        runtime_pattern,
                        checkpoint_pattern,
                    ).rename_source_key(combined_name)
                    if matched_pattern is None or renamed == combined_name or "*" not in renamed:
                        source_groups = []
                        break

                    source_indices = self._checkpoint_indices_for_wildcard_pattern(renamed)
                    if not source_indices:
                        source_groups = []
                        break

                    resolved_group: list[str] = []
                    for source_index in source_indices:
                        source_name = renamed.replace("*", str(source_index), 1)
                        resolved_name = next(
                            (
                                candidate
                                for candidate in self._all_runtime_to_checkpoint_candidates(source_name)
                                if candidate in self._weight_map
                            ),
                            None,
                        )
                        if resolved_name is None:
                            resolved_group = []
                            break
                        resolved_group.append(resolved_name)

                    if not resolved_group:
                        source_groups = []
                        break
                    source_groups.append(resolved_group)

                if source_groups:
                    group_size = len(source_groups[0])
                    if all(len(group) == group_size for group in source_groups):
                        flattened_names: list[str] = []
                        groups: list[tuple[int, ...]] = []
                        for group in source_groups:
                            start = len(flattened_names)
                            flattened_names.extend(group)
                            groups.append(tuple(range(start, len(flattened_names))))

                        concat_operation = next(
                            (
                                operation
                                for operation in converter.operations
                                if type(operation).__name__ == "Concatenate"
                            ),
                            None,
                        )
                        return flattened_names, _LazyCheckpointAssembly(
                            groups=tuple(groups),
                            merge_dim=getattr(merge_operation, "dim", 0),
                            concat_dim=(
                                getattr(concat_operation, "dim", 0)
                                if concat_operation is not None
                                else None
                            ),
                        )

                if "Concatenate" not in operation_names:
                    continue

            concat_operation = next(
                operation
                for operation in converter.operations
                if type(operation).__name__ == "Concatenate"
            )
            checkpoint_patterns = list(converter.target_patterns)
            num_shards_attribute = getattr(concat_operation, "num_shards_attribute", None)
            if len(checkpoint_patterns) == 1 and "*" in checkpoint_patterns[0] and num_shards_attribute:
                # Qwen4-Exp stores one PLE embedding as config-counted shard names.
                text_config = self.config
                get_text_config = getattr(text_config, "get_text_config", None)
                if callable(get_text_config):
                    text_config = get_text_config()
                else:
                    text_config = getattr(text_config, "text_config", text_config)
                num_shards = getattr(text_config, num_shards_attribute, None)
                if not isinstance(num_shards, int) or num_shards <= 0:
                    continue
                checkpoint_patterns = [
                    checkpoint_patterns[0].replace("*", str(index))
                    for index in range(num_shards)
                ]
            elif len(checkpoint_patterns) < 2:
                continue

            checkpoint_names = []
            for checkpoint_pattern in checkpoint_patterns:
                renamed, matched_pattern = _LazyWeightRenaming(
                    runtime_pattern,
                    checkpoint_pattern,
                ).rename_source_key(combined_name)
                if matched_pattern is None or renamed == combined_name:
                    checkpoint_names = []
                    break

                resolved_name = None
                for candidate in self._runtime_to_checkpoint_alias_candidates(renamed):
                    if candidate in self._weight_map:
                        resolved_name = candidate
                        break
                if resolved_name is None:
                    checkpoint_names = []
                    break
                checkpoint_names.append(resolved_name)

            if len(checkpoint_names) != len(checkpoint_patterns):
                continue

            concat_dim = getattr(concat_operation, "dim", 0)
            return checkpoint_names, concat_dim

        return None

    def _resolve_direct_checkpoint_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        # Reuse direct-name resolution so alias handling stays in one place.
        full_name = self._resolve_checkpoint_tensor_name(module_path, rel_name)
        if full_name in self._weight_map:
            return full_name, None, None, None
        return None, None, None, None

    def _resolve_fused_checkpoint_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        # Fused fallback is separate from direct key lookup because a runtime
        # leaf like `gate_proj.weight` should keep its own logical name.
        combined_name = self._join_tensor_name(module_path, rel_name)
        is_transposed, is_concatenated = self._fused_expert_layout_hint(combined_name)
        for fused_rel_name, expert_index, split_index, split_dim in self._fused_checkpoint_requests(rel_name):
            if split_index is not None:
                if is_transposed and fused_rel_name.endswith("gate_up_proj"):
                    # Transposed banks store (experts, in_features, out_features).
                    split_dim = 2
                if is_concatenated is False and fused_rel_name.endswith(
                    ("gate_up_proj", "gate_up_proj_bias")
                ):
                    # Interleaved banks are [gate_0, up_0, gate_1, up_1, ...];
                    # deinterleave before selecting the gate/up half.
                    split_dim = _SplitDimWithInterleave(
                        split_dim,
                        interleave_dim=split_dim,
                        interleave_inverse=False,
                    )
            for candidate_path in self._candidate_module_paths(module_path, allow_empty=True):
                # Text-only shells can run under `model.layers.*` while their
                # checkpoint still stores fused experts under
                # `model.language_model.layers.*`. Apply the same runtime->
                # checkpoint alias expansion here that direct tensor lookups use,
                # otherwise defused expert leaves stay on meta because
                # `gate_proj/up_proj/down_proj` never find the fused source.
                for aliased_path in self._all_runtime_to_checkpoint_candidates(candidate_path):
                    candidate_name = self._join_tensor_name(aliased_path, fused_rel_name)
                    fused_candidates = self._all_runtime_to_checkpoint_candidates(candidate_name)
                    for fused_candidate in tuple(fused_candidates):
                        for alias in self._module_tree_name_aliases(fused_candidate):
                            if alias not in fused_candidates:
                                fused_candidates.append(alias)
                    for fused_candidate in fused_candidates:
                        if fused_candidate in self._weight_map:
                            return fused_candidate, expert_index, split_index, split_dim
        return None, None, None, None

    def _fused_expert_layout_hint(self, tensor_name: str) -> tuple[Optional[bool], Optional[bool]]:
        """Return ``(is_transposed, is_concatenated)`` from the owning experts module.

        The shell keeps the layout flags on the experts container, not on the
        per-expert leaf Linear. Walk up the runtime path until a module declares
        either flag, matching the same owner lookup used for transpose hints.
        """

        model = getattr(self, "_target_model", None)
        if model is None:
            return None, None

        parts = tensor_name.split(".")
        while parts and parts[-1] in {"weight", "bias"}:
            parts.pop()
        for end in range(len(parts), 0, -1):
            path = ".".join(parts[:end])
            try:
                module = model.get_submodule(path)
            except AttributeError:
                continue
            if hasattr(module, "is_transposed") or hasattr(module, "is_concatenated"):
                return (
                    getattr(module, "is_transposed", None),
                    getattr(module, "is_concatenated", None),
                )
        return None, None

    @staticmethod
    def _resolve_prefer_transposed_hint(
        *,
        target_model: nn.Module,
        module_path: str,
        rel_name: str,
        modules_by_name: Dict[str, nn.Module],
    ) -> Optional[bool]:
        rel_parent, _, _leaf = rel_name.rpartition(".")
        current_path = module_path
        if rel_parent:
            current_path = CheckpointTranslator._join_tensor_name(module_path, rel_parent)

        # Expert containers usually expose `is_transposed`; leaf Linear modules do not.
        # Walk upward until we find the nearest owner that carries the layout hint.
        while True:
            owner = target_model if not current_path else modules_by_name.get(current_path)
            if owner is not None and hasattr(owner, "is_transposed"):
                value = getattr(owner, "is_transposed")
                if isinstance(value, bool):
                    return value

            if not current_path:
                break
            current_path = current_path.rpartition(".")[0]

        return None

    def _resolve_checkpoint_tensor_source(
        self,
        module_path: str,
        rel_name: str,
    ) -> tuple[Optional[str], Optional[int], Optional[int], Optional[int]]:
        """Resolve a target tensor name to its checkpoint source and optional fused split index."""

        combined_name = self._join_tensor_name(module_path, rel_name)
        if self._direct_source_keys:
            if combined_name in self._weight_map:
                return combined_name, None, None, None
            direct_key = self._direct_source_keys.get(combined_name)
            if direct_key is not None:
                return direct_key, None, None, None

        # Keep the resolution order explicit: converter-specific mappings first,
        # then plain direct keys, then structural fused fallbacks.
        resolved = self._resolve_converter_tensor_source(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        resolved = self._resolve_ernie_text_vision_expert_tensor_name(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        resolved = self._resolve_direct_checkpoint_tensor_source(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        resolved = self._resolve_fused_checkpoint_tensor_source(module_path, rel_name)
        if resolved[0] is not None:
            return resolved

        # Direct-meta rematerialization often visits a leaf Linear whose relative name is
        # just `weight` / `bias`. Retry resolution with the full module path so leaf-only
        # materialization can still map back to fused expert checkpoint tensors.
        resolved = self._resolve_fused_checkpoint_tensor_source("", combined_name)
        if resolved[0] is not None:
            return resolved

        # A tied checkpoint may store the shared tensor under only one member of
        # the pair. Fall back to the partner of a declared tie, in either
        # direction, so the member the checkpoint omits is materialized from the
        # one it stores instead of staying on meta (#5399). The snapshot is
        # still being resolved on the first pass, so `tied_weights_keys` is unset
        # and this lookup is inert then.
        tied = getattr(self, "tied_weights_keys", None)
        for partner in _tie_partners(tied, combined_name):
            partner_module, partner_rel = partner.rsplit(".", 1)
            resolved = self._resolve_direct_checkpoint_tensor_source(
                partner_module, partner_rel
            )
            if resolved[0] is not None:
                return resolved
        return resolved
