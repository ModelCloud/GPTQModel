# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import json
import ntpath
import os
import re
import threading
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Mapping, Optional

import torch
from transformers import (  # Auto*/CONFIG_MAPPING: unsupported-model config/support probes only
    CONFIG_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    PreTrainedConfig,
    PreTrainedModel,
)
from transformers.initialization import no_init_weights
from transformers.utils import cached_file

from ..utils.logger import setup_logger
from ..utils.security import RemoteCodeSecurityError, require_remote_code_permission, safety_checks_bypassed
from ..weight_loader import init_empty_weights
from .artifact_security import validate_chat_template, validate_template_files
from .checkpoint_paths import assert_source_read_allowed, validate_relative_checkpoint_path


__all__ = [
    "no_init_weights",
    "suspend_hf_weight_init",
    "assert_loaded_model_state",
    "get_hf_config_dtype",
    "normalize_torch_dtype_kwarg",
    "has_native_transformers_causallm_support",
    "is_transformers_native_config_type",
    "get_config_selection_kwargs",
    "get_hf_gguf_load_kwargs",
    "CheckpointSelection",
    "INTERNAL_CHECKPOINT_SELECTION_KWARG",
    "normalize_checkpoint_subfolder",
    "normalize_model_id_or_path_for_hf_gguf",
    "ensure_qwen_drive_registered",
    "resolve_trust_remote_code",
    "set_hf_config_dtype",
    "load_hf_tokenizer",
    "load_explicit_tokenizer",
    "tokenizer_is_usable",
    "load_model_config",
    "load_tokenizer",
]

log = setup_logger()
_TRUST_REMOTE_CODE_OVERRIDE_WARNED: set[tuple[str, str, str]] = set()
_MISSING = object()
INTERNAL_HF_GGUF_FILE_KWARG = "_gptqmodel_hf_gguf_file"
# Internal hand-off between the public entry points and the model definitions:
# the public loader resolves the selection once and the definition reuses it.
INTERNAL_CHECKPOINT_SELECTION_KWARG = "_gptqmodel_checkpoint_selection"
# Hub credentials are transport state. They stay in memory for the calls that
# need them, but are never copied into the selection record a wrapper retains.
_CHECKPOINT_TRANSPORT_KWARGS = ("token", "use_auth_token")
_DENSE_MODEL_FILE_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")

_QWEN_DRIVE_MODEL_TYPE = "qwen_drive"
_QWEN_DRIVE_INSTALL_HINT = (
    "Qwen-Drive checkpoints require the official `qwen_drive` package. "
    "Install it from `https://github.com/QwenLM/Qwen-Drive-1.0` "
    "(or make that repository's `src` directory importable) "
    "before loading this model."
)


def _local_config_model_type(model_id_or_path: Optional[str]) -> Optional[str]:
    """Read a local model type without invoking Transformers' AutoConfig."""

    if not model_id_or_path or not os.path.isdir(model_id_or_path):
        return None

    config_path = os.path.join(model_id_or_path, "config.json")
    if not os.path.isfile(config_path):
        return None

    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, TypeError, ValueError):
        return None

    model_type = config.get("model_type") if isinstance(config, dict) else None
    return str(model_type).lower() if model_type is not None else None


def ensure_qwen_drive_registered(model_id_or_path: Optional[str] = None) -> bool:
    """Register legacy Qwen-Drive only when no package-owned loader exists.

    Package ownership must bypass the optional official package in every
    caller, including native probes and writer shell reconstruction. The
    fallback retains actionable errors for legacy externally registered
    definitions without importing an unrelated planning stack.
    """

    from ..models.local import local_model_loader

    # Package ownership precedes the legacy optional registration hook in
    # config loading, native probing and writer reconstruction alike.
    if local_model_loader(_QWEN_DRIVE_MODEL_TYPE) is not None:
        return False

    local_model_type = _local_config_model_type(model_id_or_path)
    if local_model_type != _QWEN_DRIVE_MODEL_TYPE:
        return False

    try:
        import qwen_drive  # noqa: F401
    except ImportError as exc:
        raise ImportError(_QWEN_DRIVE_INSTALL_HINT) from exc

    return True


def get_hf_config_dtype(config: Any) -> Optional[torch.dtype]:
    dtype = getattr(config, "dtype", _MISSING)
    if dtype is _MISSING:
        dtype = getattr(config, "torch_dtype", None)
    elif dtype is None:
        # Transformers 5.14 exposes `torch_dtype` as a deprecated property that
        # warns even when only read. Preserve genuinely stored legacy metadata
        # without touching that alias on modern configs.
        dtype = getattr(config, "__dict__", {}).get("torch_dtype")

    if dtype is None:
        return None

    if isinstance(dtype, torch.dtype):
        return dtype

    # If provided as a string (e.g., "float16" or "torch.bfloat16"), resolve it
    # via the torch namespace. The loader accepts the same prefixed spelling.
    if isinstance(dtype, str):
        name = dtype.strip().removeprefix("torch.")
        try:
            resolved = getattr(torch, name)
        except AttributeError:
            raise ValueError(f"Invalid dtype string: {dtype}")
        if not isinstance(resolved, torch.dtype):
            raise ValueError(f"Invalid dtype string: {dtype}")
        return resolved

    raise ValueError(f"dtype must be torch.dtype or str, but got {dtype} (type={type(dtype)})")


def set_hf_config_dtype(config: Any, dtype: torch.dtype) -> None:
    current_dtype = get_hf_config_dtype(config)
    if current_dtype == dtype:
        return

    try:
        setattr(config, "dtype", dtype)
    except Exception:
        if getattr(config, "torch_dtype", None) != dtype:
            setattr(config, "torch_dtype", dtype)


def normalize_torch_dtype_kwarg(
    kwargs: dict[str, Any],
    *,
    api_name: str,
    explicit_dtype: Any = _MISSING,
) -> Any:
    def _resolve_dtype(value: Any) -> Any:
        if value is _MISSING or value is None:
            return value
        if isinstance(value, str):
            if value.strip().lower() == "auto":
                return "auto"
        if isinstance(value, torch.dtype):
            return value
        if isinstance(value, str):
            name = value.strip().removeprefix("torch.")
            resolved = getattr(torch, name, None)
            if isinstance(resolved, torch.dtype):
                return resolved
            raise ValueError(f"Invalid dtype string: {value}")
        raise ValueError(
            f"dtype must be torch.dtype, str, None, or 'auto', got {value!r}"
        )

    current_dtype = explicit_dtype
    if explicit_dtype is _MISSING:
        current_dtype = kwargs.pop("dtype", _MISSING)

    torch_dtype = kwargs.pop("torch_dtype", _MISSING)
    current_dtype = _resolve_dtype(current_dtype)
    torch_dtype = _resolve_dtype(torch_dtype)
    if torch_dtype is _MISSING:
        if explicit_dtype is _MISSING and current_dtype is not _MISSING:
            kwargs["dtype"] = current_dtype
        return current_dtype

    log.warn.once(f"{api_name}: `torch_dtype` is deprecated; use `dtype` instead.")

    if current_dtype is _MISSING or current_dtype is None or current_dtype == "auto":
        current_dtype = torch_dtype
    elif current_dtype != torch_dtype:
        raise ValueError(
            f"{api_name}: received both `dtype` and deprecated `torch_dtype` with different values. "
            "Please pass only `dtype`."
        )

    if explicit_dtype is _MISSING:
        kwargs["dtype"] = current_dtype
    return current_dtype


_HF_INIT_LOCK = threading.RLock()
_HF_INIT_DEPTH = 0
_HF_INIT_SUSPENSION = None


def _install_init_suspension():
    """Enter transformers' public ``no_init_weights`` guard for the outer scope.

    GPT-QModel never replaces torch or transformers callables itself.
    ``no_init_weights`` is transformers' own framework context: it silences the
    ``torch.nn.init`` initializers and ``PreTrainedModel.init_weights`` and
    restores them on exit. It is not re-entrant across threads, so it is kept
    entered for the whole outermost scope: re-entering it per caller is what
    makes overlapping entries lose the originals.
    """

    no_init = no_init_weights()
    no_init.__enter__()
    return no_init


def _restore_init_suspension(no_init):
    no_init.__exit__(None, None, None)


@contextmanager
def suspend_hf_weight_init():
    """Disable HF/torch parameter init until the last overlapping entry exits.

    ``transformers``' ``no_init_weights`` swaps process-wide initializers and
    ``PreTrainedModel.init_weights`` for the duration of its scope, so
    overlapping entries are reference counted: the first entry enters it, later
    entries only increment the depth, and the last exit leaves it. Without the
    count the first caller to leave restored the real initializers while
    another thread was still building its model, and the second exit then
    restored the no-op stubs, disabling weight init for the rest of the process
    (issue #4129).
    """

    global _HF_INIT_DEPTH, _HF_INIT_SUSPENSION

    with _HF_INIT_LOCK:
        if _HF_INIT_DEPTH == 0:
            _HF_INIT_SUSPENSION = _install_init_suspension()
        _HF_INIT_DEPTH += 1
    try:
        yield
    finally:
        with _HF_INIT_LOCK:
            _HF_INIT_DEPTH -= 1
            if _HF_INIT_DEPTH == 0:
                originals, _HF_INIT_SUSPENSION = _HF_INIT_SUSPENSION, None
                _restore_init_suspension(originals)


_KEEP_IN_FP32_ATTRS = ("_keep_in_fp32_modules", "_keep_in_fp32_modules_strict")


def _iter_keep_in_fp32_declarations(model, attrs=_KEEP_IN_FP32_ATTRS):
    """Yield the keep-in-fp32 patterns a model declares on itself or a child.

    ``PreTrainedModel.post_init`` already unions child declarations onto the
    top-level model, but walking submodules keeps the guard correct for models
    built without that step.

    ``attrs`` narrows the walk to one declaration class. ``_strict`` entries
    stay fp32 for every half dtype; the non-strict ones only for fp16.
    """

    seen = set()
    modules = getattr(model, "modules", None)
    for module in (modules() if callable(modules) else (model,)):
        for attr in attrs:
            declared = getattr(module, attr, None)
            if not declared:
                continue
            if isinstance(declared, str):
                declared = (declared,)
            for name in declared:
                if isinstance(name, str) and name not in seen:
                    seen.add(name)
                    yield name


def _compile_keep_in_fp32_matcher(model, attrs=_KEEP_IN_FP32_ATTRS):
    """Compile the model's fp32-pinned parameter patterns, transformers-style.

    transformers 5.22 matches every ``_keep_in_fp32_modules`` and
    ``_keep_in_fp32_modules_strict`` entry with ``re.search`` against the full
    parameter key, expanding ``*`` to ``.*``
    (``core_model_loading.build_glob_alternation``). In practice those entries
    are module substrings such as ``gate.weight`` or ``wo``; the regex/glob
    behaviour is preserved for wildcard declarations.
    """

    patterns = [
        re.compile(name.replace("*", ".*"))
        for name in _iter_keep_in_fp32_declarations(model, attrs=attrs)
    ]
    if not patterns:
        return None

    def matches(name: str) -> bool:
        return any(pattern.search(name) is not None for pattern in patterns)

    return matches


def _checkpoint_exact_dtype_parameter_names(model) -> set[str]:
    """Return the fully qualified names of checkpoint-owned kernel storage."""

    names: set[str] = set()
    named_modules = getattr(model, "named_modules", None)
    if named_modules is None:
        return names
    for module_name, module in named_modules():
        declared = getattr(module, "CHECKPOINT_EXACT_DTYPE_PARAMETERS", ())
        prefix = f"{module_name}." if module_name else ""
        names.update(f"{prefix}{name}" for name in declared)
    return names


def assert_loaded_model_state(
    model,
    *,
    api_name: str,
    default_dtype_before: Optional[torch.dtype] = None,
    expected_dtype: Optional[torch.dtype] = None,
    require_uniform_dtype: bool = False,
    require_materialized: bool = True,
) -> None:
    """Fail loudly when a load left the process or the model in a mixed state.

    transformers' ``from_pretrained`` saves, sets and restores the process-wide
    default dtype and builds parameters through meta-device and no-init
    contexts. When two loads overlap, a model can come back with mixed
    fp16/fp32 parameters, a tied weight left on the meta device, or the process
    default dtype stuck at the load dtype (issue #4129). A silently mixed model
    is worse than a slow, serialized load, so the loaders call this after every
    build and raise instead of returning the corrupted model.

    ``require_materialized`` and the dtype checks are skipped for the
    ``offload_to_disk`` meta shell, which is intentionally meta until its
    ``CheckpointSource`` materializes each layer. Objects without
    ``named_parameters`` (the MLX runtime model) only get the default-dtype
    check.

    transformers deliberately keeps the modules listed in
    ``_keep_in_fp32_modules`` / ``_keep_in_fp32_modules_strict`` in float32
    inside a half-precision model, so parameters matched by those declarations
    are excluded from both dtype checks *while they are float32*: that is the
    dtype transformers' ``_get_dtype_plan`` pins them to. A declared module left
    in any other dtype is still reported. Pinned parameters are still checked
    for materialization, and undeclared mixed dtypes still fail (issue #4170).

    A model whose constructor allocates a parameter in fp32 on purpose (the
    Hymba port's ``mamba.A_log``) declares it in ``_keep_in_fp32_modules_strict``
    so transformers keeps it fp32 and this guard exempts it through the same
    declaration (issue #4888).

    Parameters declared in ``CHECKPOINT_EXACT_DTYPE_PARAMETERS`` keep their
    checkpoint dtype and must still be materialized.
    """

    problems = []

    if default_dtype_before is not None:
        # A construction window in another thread temporarily sets the process
        # default dtype. Reading it here would report a change this load did not
        # make (#5421). The writer excludes every construction window, so wait
        # for them and compare the settled value.
        from .torch import model_global_state_lock

        with model_global_state_lock():
            default_dtype_after = torch.get_default_dtype()
        if default_dtype_after != default_dtype_before:
            problems.append(
                "torch.get_default_dtype() changed from "
                f"{default_dtype_before} to {default_dtype_after}"
            )

    named_parameters = getattr(model, "named_parameters", None)
    if named_parameters is not None and (
        require_materialized or require_uniform_dtype or expected_dtype is not None
    ):
        keep_in_fp32 = _compile_keep_in_fp32_matcher(model)
        storage_parameters = _checkpoint_exact_dtype_parameter_names(model)
        dtypes = Counter()
        meta = []
        for name, parameter in named_parameters():
            is_storage = name in storage_parameters
            if not parameter.is_floating_point() and not is_storage:
                continue
            if parameter.is_meta:
                meta.append(name)
                continue
            if is_storage:
                continue
            if (
                parameter.dtype is torch.float32
                and keep_in_fp32 is not None
                and keep_in_fp32(name)
            ):
                continue
            dtypes[parameter.dtype] += 1

        if require_materialized and meta:
            problems.append(
                f"{len(meta)} parameter(s) stayed on the meta device, "
                f"e.g. {meta[:3]}"
            )
        if expected_dtype is not None:
            wrong = {str(dtype): count for dtype, count in dtypes.items() if dtype != expected_dtype}
            if wrong:
                problems.append(
                    f"floating parameters are not all {expected_dtype}: {wrong}"
                )
        elif require_uniform_dtype and len(dtypes) > 1:
            problems.append(
                "floating parameters have mixed dtypes: "
                + str({str(dtype): count for dtype, count in dtypes.items()})
            )

    if problems:
        raise RuntimeError(
            f"{api_name}: model load left a corrupted state: " + "; ".join(problems)
        )


def _raise_public_gguf_file_arg_error(api_name: str) -> None:
    raise TypeError(
        f"{api_name} does not accept `gguf_file`. Pass the GGUF checkpoint as `model_id_or_path`, "
        "or pass a model directory / repo containing a single GGUF file."
    )


def get_hf_gguf_load_kwargs(kwargs: dict[str, Any]) -> dict[str, str]:
    gguf_file = kwargs.get(INTERNAL_HF_GGUF_FILE_KWARG)
    if gguf_file is None:
        return {}
    return {"gguf_file": gguf_file}


# Options that decide *which* config file a load reads. Model-type detection and
# the checkpoint loader must agree on all of them: otherwise dispatch can
# inspect the repository root or the default revision while the loader targets a
# nested directory or another revision.
CONFIG_SELECTION_KWARGS = (
    "subfolder",
    "revision",
    "cache_dir",
    "local_files_only",
    # A private or gated repository needs the same credential for the config
    # read as the weights download. Leaving `token` out made model-type
    # detection fail on a repository that `snapshot_download` could open
    # (#5007).
    "token",
    "use_auth_token",
    "force_download",
    "resume_download",
    "proxies",
    "_commit_hash",
)


def get_config_selection_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return the config-selection options the caller actually supplied.

    ``None`` is skipped so an unset option keeps the ``AutoConfig`` default
    instead of being forced to ``None``; explicit ``False``/``""`` values are
    preserved because they are meaningful (``subfolder=""`` means the root).
    ``subfolder`` is validated here so every public entry point rejects an
    escaping path before it reaches the filesystem or the Hub.
    """

    selected = {name: kwargs[name] for name in CONFIG_SELECTION_KWARGS if kwargs.get(name) is not None}
    if "subfolder" in selected:
        selected["subfolder"] = normalize_checkpoint_subfolder(selected["subfolder"])
    return selected


def normalize_checkpoint_subfolder(subfolder: Optional[str]) -> str:
    """Validate a repo-relative ``subfolder`` and return its canonical spelling.

    A ``subfolder`` names a directory *inside* the checkpoint or Hub repository,
    so it may only narrow the base path. Absolute paths, Windows drive letters,
    backslash separators, and ``.``/``..`` segments are rejected instead of
    being normalized away, because silently escaping the checkpoint would make
    the quantize config, the weights, the tokenizer, and the adapter manifest
    resolve against different roots.

    Returns ``""`` when the checkpoint root itself is requested.
    """

    if subfolder is None:
        return ""
    text = str(subfolder)
    if text in ("", "."):
        return ""
    if "\\" in text or os.path.isabs(text) or ntpath.isabs(text) or ntpath.splitdrive(text)[0]:
        raise ValueError(
            f"`subfolder` must be a relative path inside the checkpoint, got `{text}`."
        )
    parts = [part for part in text.split("/") if part]
    if not parts:
        return ""
    if any(part in (".", "..") for part in parts):
        raise ValueError(
            f"`subfolder` must not contain `.` or `..` segments, got `{text}`."
        )
    return "/".join(parts)


def resolve_checkpoint_subfolder(base: Any, subfolder: Optional[str]) -> str:
    """Resolve a repo-relative ``subfolder`` under a local checkpoint root.

    See :func:`normalize_checkpoint_subfolder` for the accepted syntax. A
    resolved path that leaves the checkpoint through a symlink is rejected.
    """

    base_path = os.fspath(base)
    canonical = normalize_checkpoint_subfolder(subfolder)
    if not canonical:
        return base_path

    joined = os.path.join(base_path, *canonical.split("/"))
    if os.path.isdir(base_path) and os.path.exists(joined):
        base_real = os.path.realpath(base_path)
        try:
            inside = os.path.commonpath([base_real, os.path.realpath(joined)]) == base_real
        except ValueError:
            inside = False
        if not inside:
            raise ValueError(
                f"`subfolder` must stay inside the checkpoint directory, got `{canonical}`."
            )
    return joined


@dataclass(frozen=True)
class CheckpointSelection:
    """One immutable checkpoint selection shared by every load consumer.

    A load selects exactly one checkpoint, not a repository from which each
    consumer may pick a different one. The record keeps the original source
    (a Hub id or the caller's local root), the normalized ``subfolder``, the
    requested ``revision`` and the lookup policy that decides whether a file
    may come from the network. It deliberately separates two views:

    * :attr:`hub_kwargs` is the original source plus the selection kwargs that
      Hub/Transformers calls expect. ``subfolder`` and ``revision`` remain
      separate arguments there.
    * :attr:`local_path` is the selected directory once the source has been
      materialized. Filesystem-only readers must use it and must not receive
      ``subfolder`` as well.

    Transport credentials (``token``/``use_auth_token``) are kept in memory for
    Hub calls but are excluded from :attr:`persisted_kwargs` and from the
    dataclass representation, so a wrapper that retains the record does not
    persist them.
    """

    source: Any
    selection_kwargs: Mapping[str, Any]
    transport_kwargs: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False
    )
    local_root: Optional[str] = None
    local_path: Optional[str] = None

    @classmethod
    def from_kwargs(
        cls,
        source: Any,
        kwargs: dict[str, Any],
        *,
        extra_kwargs: Optional[dict[str, Any]] = None,
    ) -> "CheckpointSelection":
        """Build a selection from caller kwargs, validating the subfolder.

        ``get_config_selection_kwargs`` remains the single validation and
        normalization point for every public entry point.
        """

        selected = get_config_selection_kwargs(kwargs)
        if extra_kwargs:
            selected.update(
                {
                    name: value
                    for name, value in extra_kwargs.items()
                    if value is not None
                }
            )
        return cls._from_selection_kwargs(source, selected)

    @classmethod
    def from_selection_kwargs(
        cls, source: Any, selection_kwargs: dict[str, Any]
    ) -> "CheckpointSelection":
        """Build a selection from already-normalized config kwargs.

        Used by loaders that received a hand-off record or that already built
        the merged config/GGUF selection.
        """

        selected = {
            name: value
            for name, value in selection_kwargs.items()
            if value is not None
        }
        if "subfolder" in selected:
            selected["subfolder"] = normalize_checkpoint_subfolder(
                selected["subfolder"]
            )
        return cls._from_selection_kwargs(source, selected)

    @classmethod
    def _from_selection_kwargs(
        cls, source: Any, selected: dict[str, Any]
    ) -> "CheckpointSelection":
        transport = {
            name: selected.pop(name)
            for name in _CHECKPOINT_TRANSPORT_KWARGS
            if name in selected
        }
        return cls(
            source=source,
            selection_kwargs=MappingProxyType(copy.deepcopy(selected)),
            transport_kwargs=MappingProxyType(copy.deepcopy(transport)),
        )

    @property
    def subfolder(self) -> str:
        return self.selection_kwargs.get("subfolder", "")

    @property
    def revision(self) -> Optional[str]:
        return self.selection_kwargs.get("revision")

    @property
    def lookup_policy(self) -> Mapping[str, Any]:
        """Cache/offline/transport policy for probing the selected checkpoint."""

        return MappingProxyType(
            copy.deepcopy(
                {
                    name: value
                    for name, value in self.selection_kwargs.items()
                    if name not in ("subfolder", "revision")
                }
            )
        )

    @property
    def hub_kwargs(self) -> dict[str, Any]:
        """View 1: the original source plus selection kwargs for Hub calls."""

        return copy.deepcopy({**self.selection_kwargs, **self.transport_kwargs})

    @property
    def persisted_kwargs(self) -> dict[str, Any]:
        """Selection kwargs safe to retain on a wrapper (no credentials)."""

        return copy.deepcopy(dict(self.selection_kwargs))

    @property
    def local_kwargs(self) -> dict[str, Any]:
        """Selection kwargs valid alongside :attr:`local_path`.

        ``subfolder`` is intentionally absent: the path already names the
        selected directory, and forwarding both would let a consumer re-apply
        the selection (or fall back to the parent) a second time.
        """

        return copy.deepcopy(
            {
                name: value
                for name, value in self.hub_kwargs.items()
                if name != "subfolder"
            }
        )

    @property
    def is_local(self) -> bool:
        return self.local_path is not None

    def materialize(self, local_root: Any) -> "CheckpointSelection":
        """Attach the selected local directory for filesystem-only consumers."""

        root = os.fspath(local_root)
        return replace(
            self,
            local_root=root,
            local_path=resolve_checkpoint_subfolder(root, self.subfolder),
        )

    def require_local_path(self) -> str:
        if self.local_path is None:
            raise RuntimeError(
                f"checkpoint selection `{self.source}` has not been materialized"
            )
        return self.local_path


def _normalize_repo_file_paths(file_names) -> list[str]:
    return [str(file_name).replace("\\", "/") for file_name in file_names]


def _infer_single_gguf_file(file_names) -> Optional[str]:
    normalized_files = _normalize_repo_file_paths(file_names)
    gguf_files = sorted(file_name for file_name in normalized_files if file_name.lower().endswith(".gguf"))
    if len(gguf_files) != 1:
        return None

    dense_files = [
        file_name
        for file_name in normalized_files
        if file_name.lower().endswith(_DENSE_MODEL_FILE_EXTENSIONS)
    ]
    if dense_files:
        return None

    return gguf_files[0]


def _iter_local_repo_files(root_dir: str) -> list[str]:
    repo_files = []
    for current_root, _dirs, files in os.walk(root_dir):
        for file_name in files:
            full_path = os.path.join(current_root, file_name)
            repo_files.append(os.path.relpath(full_path, root_dir).replace(os.sep, "/"))
    return repo_files


def _resolve_hf_gguf_artifact(model_id_or_path: str, selection: dict) -> Optional[tuple[str, str]]:
    if os.path.isfile(model_id_or_path) and model_id_or_path.lower().endswith(".gguf"):
        model_root = os.path.dirname(os.path.abspath(model_id_or_path))
        return model_root, os.path.basename(model_id_or_path)

    if os.path.isabs(model_id_or_path) and not os.path.isdir(model_id_or_path):
        return None
    subfolder = selection.get("subfolder", "")
    if os.path.isdir(model_id_or_path):
        root = resolve_checkpoint_subfolder(model_id_or_path, subfolder)
        if os.path.isfile(os.path.join(root, "model.safetensors")):
            return None
        files = _iter_local_repo_files(root)
    else:
        from huggingface_hub import constants as hub_constants

        from . import hub

        revision = selection.get("_commit_hash") or selection.get("revision")
        token = selection.get("token", selection.get("use_auth_token"))
        try:
            if hub_constants.HF_HUB_OFFLINE or selection.get("local_files_only"):
                from huggingface_hub.errors import IncompleteSnapshotError

                try:
                    snapshot = hub.snapshot_download(
                        model_id_or_path, revision=revision, token=token, cache_dir=selection.get("cache_dir"),
                        local_files_only=True,
                    )
                except IncompleteSnapshotError as exc:
                    snapshot = exc.snapshot_path
                files = _iter_local_repo_files(resolve_checkpoint_subfolder(snapshot, subfolder))
            else:
                files = hub.list_repo_files(repo_id=model_id_or_path, revision=revision, token=token)
                if subfolder:
                    prefix = subfolder + "/"
                    files = [name[len(prefix):] for name in files if name.startswith(prefix)]
        except (OSError, ValueError):
            # Repo discovery is optional. The actual config/file resolution
            # reports missing, inaccessible and offline checkpoints.
            return None

    filename = _infer_single_gguf_file(files)
    if filename is None:
        return None
    return os.path.normpath(model_id_or_path), filename


def normalize_model_id_or_path_for_hf_gguf(
    model_id_or_path: Optional[str],
    kwargs: dict[str, Any],
    *,
    api_name: str,
) -> Optional[str]:
    if INTERNAL_HF_GGUF_FILE_KWARG in kwargs:
        return model_id_or_path

    if kwargs.pop("gguf_file", None) is not None:
        _raise_public_gguf_file_arg_error(api_name)

    if model_id_or_path is None:
        return None

    resolved = _resolve_hf_gguf_artifact(str(model_id_or_path), get_config_selection_kwargs(kwargs))
    if resolved is None:
        return model_id_or_path

    normalized_model_id_or_path, gguf_file = resolved
    kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = gguf_file
    return normalized_model_id_or_path


def _detect_native_transformers_causallm_support(model_id_or_path: str, **config_selection_kwargs) -> tuple[bool, Optional[str], Optional[str]]:
    # Qwen-Drive's top-level config is registered by the optional official
    # package, so it must be imported before Transformers first sees config.json.
    ensure_qwen_drive_registered(model_id_or_path)
    config_load_kwargs: dict[str, Any] = dict(config_selection_kwargs)
    gguf_file = config_load_kwargs.pop("gguf_file", None)
    if gguf_file is not None:
        config_load_kwargs[INTERNAL_HF_GGUF_FILE_KWARG] = gguf_file
    normalized_model_id_or_path = normalize_model_id_or_path_for_hf_gguf(
        model_id_or_path,
        config_load_kwargs,
        api_name="_detect_native_transformers_causallm_support",
    )
    selected = {**get_config_selection_kwargs(config_selection_kwargs), **get_hf_gguf_load_kwargs(config_load_kwargs)}
    _validate_selected_gguf(normalized_model_id_or_path, selected)
    try:
        config = AutoConfig.from_pretrained(
            normalized_model_id_or_path,
            trust_remote_code=False,
            **selected,
        )
    except Exception as exc:
        log.debug("HF: native transformers support check failed for `%s`: %s", normalized_model_id_or_path, exc)
        return False, None, None

    model_type = getattr(config, "model_type", None)
    try:
        model_cls = AutoModelForCausalLM._model_mapping[type(config)]
    except Exception as exc:
        log.debug(
            "HF: config `%s` for `%s` has no native AutoModelForCausalLM mapping: %s",
            type(config).__name__,
            normalized_model_id_or_path,
            exc,
        )
        return False, model_type, None

    return True, model_type, getattr(model_cls, "__name__", str(model_cls))


def _validate_selected_gguf(model_id_or_path, kwargs):
    filename = kwargs.get("gguf_file")
    if filename is None:
        return
    from .internal_gguf import validate_gguf_file

    validate_relative_checkpoint_path(filename, kind="GGUF filename")
    selection = get_config_selection_kwargs(kwargs)
    if os.path.isdir(model_id_or_path):
        root = resolve_checkpoint_subfolder(model_id_or_path, selection.get("subfolder"))
        path = os.path.join(root, filename)
        assert_source_read_allowed(root, path, kind="GGUF checkpoint")
    else:
        if "use_auth_token" in selection:
            selection.setdefault("token", selection.pop("use_auth_token"))
        path = cached_file(model_id_or_path, filename, **selection)
        # All later reads from this Hub source must see the inspected revision.
        from transformers.utils.hub import extract_commit_hash

        commit = extract_commit_hash(path, None)
        if commit:
            kwargs["revision"] = commit
    validate_gguf_file(path)


def load_model_config(model_id_or_path, *, trust_remote_code: bool = False, **kwargs):
    """Read config data first, then select package-owned or native config code.

    Preserve revision/subfolder/auth kwargs for both the data probe and final
    load. A model port opts in through its definition's LocalModelLoader.
    """
    from ..models.local import local_model_loader_for_config

    _validate_selected_gguf(model_id_or_path, kwargs)
    payload, _ = PreTrainedConfig.get_config_dict(model_id_or_path, **kwargs)
    # Historical decision checkpoints declare the backbone in config.json. Only their
    # task metadata distinguishes them from ordinary text or multimodal checkpoints.
    if kwargs.get("gguf_file") is None and payload.get("model_type") in {
        "gemma4", "qwen2", "qwen3_5", "qwen3_5_moe", "qwen3_5_text",
    }:
        from ..models.ports.jev import legacy_config

        decision = legacy_config(model_id_or_path, payload, get_config_selection_kwargs(kwargs))
        if decision is not None:
            return decision
    loader = local_model_loader_for_config(payload)
    if loader is not None:
        return loader.load_config(model_id_or_path, **kwargs)
    ensure_qwen_drive_registered(model_id_or_path)
    config_selection_kwargs = get_config_selection_kwargs(kwargs)
    # GGUF metadata is the selected config. The trust preflight must inspect
    # the same file, including when an unrelated config.json is also present.
    if kwargs.get("gguf_file") is not None:
        config_selection_kwargs["gguf_file"] = kwargs["gguf_file"]
    trust_remote_code = resolve_trust_remote_code(
        model_id_or_path, trust_remote_code=trust_remote_code, **config_selection_kwargs
    )
    return AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=trust_remote_code, **kwargs)


def resolve_trust_remote_code(model_id_or_path: Optional[str], *, trust_remote_code: bool, **config_load_kwargs) -> bool:
    # Disabling Python requires no metadata, network access or registration.
    # The config loader owns malformed/missing asset diagnostics and retries.
    if not trust_remote_code:
        return False

    from ..models.local import local_model_loader_for_config

    if model_id_or_path:
        _validate_selected_gguf(model_id_or_path, config_load_kwargs)
        payload, _ = PreTrainedConfig.get_config_dict(model_id_or_path, **config_load_kwargs)
        if local_model_loader_for_config(payload) is not None:
            return False
    if not model_id_or_path:
        return require_remote_code_permission(trust_remote_code)

    ensure_qwen_drive_registered(model_id_or_path)
    native_supported, model_type, model_cls_name = _detect_native_transformers_causallm_support(str(model_id_or_path), **config_load_kwargs)
    if not native_supported:
        # Multimodal definitions use auto classes other than causal LM. Inspect
        # their declared loader before considering any checkpoint Python.
        from ..models.auto import MODEL_MAP_CASEFOLD

        definition = MODEL_MAP_CASEFOLD.get(str(payload.get("model_type", "")).lower())
        if has_native_transformers_model_support(model_id_or_path, getattr(definition, "loader", None), **config_load_kwargs):
            return False
        return require_remote_code_permission(trust_remote_code)

    warning_key = (str(model_id_or_path), model_type or "unknown", model_cls_name or "unknown")
    if warning_key not in _TRUST_REMOTE_CODE_OVERRIDE_WARNED:
        log.warning(
            "HF: overriding trust_remote_code=True to False for `%s` because model_type `%s` is integrated in installed transformers as `%s`.",
            model_id_or_path,
            model_type or "unknown",
            model_cls_name or "unknown",
        )
        _TRUST_REMOTE_CODE_OVERRIDE_WARNED.add(warning_key)

    return False


def has_native_transformers_model_support(model_id_or_path, loader, **config_load_kwargs) -> bool:
    """Probe the definition's declared native auto class, including multimodal models."""
    from ..models.local import LocalModelLoader

    if isinstance(loader, LocalModelLoader):
        return True
    try:
        config = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=False, **config_load_kwargs)
        return type(config) in loader._model_mapping
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return False


def has_native_transformers_causallm_support(model_id_or_path: Optional[str]) -> bool:
    if not model_id_or_path:
        return False

    native_supported, _, _ = _detect_native_transformers_causallm_support(str(model_id_or_path))
    return native_supported


def is_transformers_native_config_type(model_type: Optional[str]) -> bool:
    """Whether installed Transformers resolves ``model_type`` itself.

    A package-owned port may serve a model type that Transformers does not
    register (MiniCPM-V, InternVL-Chat, ...). Such an export must keep its
    released ``auto_map`` and checkpoint Python files so ``AutoConfig`` can
    still resolve it (issue #6134). Only a natively registered type can drop
    them and load from the installed Transformers code.
    """

    if not model_type:
        return False

    # ``CONFIG_MAPPING`` is Transformers' framework config registry, exported at
    # the package top level (``configuration_auto.__all__``). Membership reads
    # the lazy mapping's keys without importing a model-family module.
    # ``AutoConfig.for_model`` is the only public constructor API, but it
    # instantiates the config (importing that family's module) and registered
    # types such as ``nougat``/``gemma4_assistant`` fail construction with
    # default kwargs, so it cannot answer this membership question.
    return str(model_type) in CONFIG_MAPPING


def load_tokenizer(tokenizer_or_path, *, model_config: Any = None, **kwargs):
    warnings.warn(
        "gptqmodel.utils.hf.load_tokenizer() is deprecated; use Tokenicer.load(..., model_config=...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return load_hf_tokenizer(tokenizer_or_path, model_config=model_config, return_tokenicer=True, **kwargs)


_REMOTE_ONLY_TOKENIZER_WARNED: set[tuple[str, str]] = set()


def _remote_only_tokenizer_message(model_type: str) -> str:
    return (
        f"`{model_type}` checkpoints ship a customized tokenizer that exists only as checkpoint Python "
        "(tokenizer_config.json auto_map). Loading it is unsafe and requires both trust_remote_code=True "
        "and GPTQ_BYPASS_SAFETY_CHECKS=1. The model itself always uses GPT-QModel's package-owned implementation."
    )


def _warn_remote_only_tokenizer(model_type: str, tokenizer_path) -> None:
    key = (model_type, os.fspath(tokenizer_path))
    if key not in _REMOTE_ONLY_TOKENIZER_WARNED:
        _REMOTE_ONLY_TOKENIZER_WARNED.add(key)
        log.warning(_remote_only_tokenizer_message(model_type))


_VENDORED_TOKENIZER_PREFIX = "gptqmodel.models.ports.native."


def _register_vendored_tokenizer(tokenizer) -> None:
    """Tell Tokenicer a vendored 5.23 tokenizer class is Transformers' own class.

    Tokenicer gates normalization (SentencePiece handling for
    ``LlamaTokenizer``, serialized ``tokenizer.json`` preference) on the
    Transformers class. A class in ``gptqmodel.models.ports.native`` is an exact
    copy of ``transformers.<same name>``, so declare that equivalence explicitly
    instead of handing Tokenicer a ``transformers.models`` class.
    """

    from .._tokenicer_import import register_transformers_equivalent

    tokenizer_class = type(tokenizer)
    if (getattr(tokenizer_class, "__module__", "") or "").startswith(_VENDORED_TOKENIZER_PREFIX):
        register_transformers_equivalent(tokenizer_class)


def _load_package_tokenizer(path, model_config, *, prefer_serialized_tokenizer=True, **kwargs):
    """Construct a definition's tokenizer with a package-selected class.

    Used for definitions whose loader names no tokenizer class. The class comes
    from ``NativeTokenizer`` (Transformers 5.23 AutoTokenizer selection, but a
    checkpoint-declared name resolves only to vendored/framework classes), so
    ``tokenizer_class="BertTokenizer"`` cannot reach ``transformers.models``.
    The load-time steps Tokenicer applies on its own path-loading branch
    (prepared kwargs, native ERNIE-VL loading, ``fix_mistral_regex`` default,
    serialized ``tokenizer.json`` preference) are applied here identically so
    token ids do not change; Tokenicer then normalizes the instance.
    """

    from tokenicer import Tokenicer
    from tokenicer.ernie_vl import load_ernie_vl

    from ..models.ports.native.auto import NativeTokenizer

    kwargs.pop("trust_remote_code", None)
    kwargs.pop("code_revision", None)
    load_kwargs = Tokenicer.prepare_load_kwargs(path, **kwargs)
    config = model_config if isinstance(model_config, PreTrainedConfig) else None
    native_ernie = load_ernie_vl(path, config=config, **load_kwargs)
    if native_ernie is not None:
        return native_ernie
    text_config = Tokenicer._resolve_text_model_config(config)
    text_model_type = getattr(text_config, "model_type", None)
    if isinstance(text_model_type, str) and text_model_type:
        regex_fix = text_model_type == "laguna" or text_model_type.startswith(
            ("mistral", "ministral", "mixtral", "voxtral", "pixtral")
        )
    else:
        regex_fix = True
    load_kwargs.setdefault("fix_mistral_regex", regex_fix)
    from tokenicer.legacy import load_legacy_tokenizer
    from transformers.tokenization_utils_tokenizers import TokenizersBackend

    provider = NativeTokenizer.tokenizer_class(path, model_type=getattr(config, "model_type", None), config=config, **load_kwargs)
    if provider is TokenizersBackend:
        legacy = load_legacy_tokenizer(path, model_config=config, **load_kwargs)
        if legacy is not None:
            return legacy
    tokenizer = provider.from_pretrained(path, **load_kwargs)
    _register_vendored_tokenizer(tokenizer)
    return Tokenicer._resolve_serialized_tokenizer(
        path, tokenizer, load_kwargs, prefer_serialized_tokenizer=prefer_serialized_tokenizer
    )


# A real text tokenizer can encode ordinary prose. The probes deliberately avoid
# special tokens so a tokenizer that only knows BOS/EOS cannot pass on them.
_TOKENIZER_TEXT_PROBES = (
    "The capital of France is Paris.",
    "hello world",
)
# A usable tokenizer's vocabulary tracks the embedding rows. Embeddings may be
# padded (Llama-3: 128256 rows for 128000 tokens) and a tiny model may
# legitimately have a tiny vocabulary, so the comparison is a ratio, never an
# absolute token count. A vocabulary this far below the embedding is only
# rejected when every token is special: that is the empty tokenizer Transformers
# 5 builds for a checkpoint with no tokenizer files (#6361).
_TOKENIZER_MIN_VOCAB_RATIO = 10
_TOKENIZER_ASSET_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
)
_TOKENIZER_SPECIAL_FIELDS = (
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "pad_token",
    "bos_token",
    "eos_token",
)


def _resolve_text_model_config(model_config: Any) -> Any:
    """Return the text config for a (possibly multimodal) model config."""

    if model_config is None:
        return None
    try:
        from tokenicer import Tokenicer

        return Tokenicer._resolve_text_model_config(model_config)
    except Exception:
        return model_config


def _model_config_vocab_size(model_config: Any) -> Optional[int]:
    text_config = _resolve_text_model_config(model_config)
    if text_config is None:
        return None
    vocab_size = getattr(text_config, "vocab_size", None)
    if isinstance(vocab_size, bool):
        return None
    if isinstance(vocab_size, int):
        return vocab_size if vocab_size > 0 else None
    try:
        resolved = int(vocab_size)
    except (TypeError, ValueError):
        return None
    return resolved if resolved > 0 else None


def _tokenizer_probe_ids(tokenizer, text: str) -> Optional[list[int]]:
    """Encode ``text`` with a tokenizer, tolerating both HF entry points."""

    encoded = None
    try:
        encoded = tokenizer(text, add_special_tokens=False)
    except Exception:
        encoded = None
    ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else None
    if ids is None:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except Exception:
            return None
    if ids is None:
        return None
    try:
        resolved = [int(token_id) for token_id in ids]
    except (TypeError, ValueError):
        # A custom tokenizer may return a one-row batch; unwrap it once.
        try:
            first = ids[0]
        except (TypeError, IndexError, KeyError):
            return None
        if not isinstance(first, (list, tuple)):
            return None
        try:
            resolved = [int(token_id) for token_id in first]
        except (TypeError, ValueError):
            return None
    return resolved


def _tokenizer_encodes_text(tokenizer) -> bool:
    """Whether the tokenizer turns ordinary prose into real text tokens."""

    for text in _TOKENIZER_TEXT_PROBES:
        ids = _tokenizer_probe_ids(tokenizer, text)
        if not ids:
            continue
        for token_id in ids:
            try:
                piece = tokenizer.decode([token_id])
            except Exception:
                # We got ids and cannot prove they are whitespace, so do not
                # reject a tokenizer merely because its decoder is unusual.
                return True
            if isinstance(piece, str) and piece.strip():
                return True
    return False


def _tokenizer_has_only_special_tokens(tokenizer) -> bool:
    try:
        vocab = tokenizer.get_vocab()
    except Exception:
        return False
    if not isinstance(vocab, Mapping) or not vocab:
        return False
    special_tokens = {
        token for token in (getattr(tokenizer, "all_special_tokens", None) or ())
        if isinstance(token, str)
    }
    if not special_tokens:
        return False
    return all(token in special_tokens for token in vocab)


def tokenizer_is_usable(tokenizer, model_config: Any = None) -> bool:
    """Whether ``tokenizer`` can tokenize text for ``model_config``.

    Transformers 5 no longer raises for a checkpoint directory without
    tokenizer files; it silently builds a one-token tokenizer that encodes
    every string to ``[]``. Such a tokenizer cannot drive calibration or
    generation and must be treated exactly like a missing tokenizer (#6361).
    """

    if tokenizer is None:
        return False
    try:
        tokenizer_size = len(tokenizer)
    except Exception:
        # An object without a vocabulary size is not a tokenizer this check can
        # judge (a test double, for example); leave its contract alone.
        return True
    # One token is the empty-tokenizer signature, not a vocabulary-size floor:
    # a legitimate model whose vocabulary is in the tens stays well above it.
    if tokenizer_size <= 1:
        return False
    if not _tokenizer_encodes_text(tokenizer):
        return False
    config_vocab_size = _model_config_vocab_size(model_config)
    if (
        config_vocab_size is not None
        and tokenizer_size * _TOKENIZER_MIN_VOCAB_RATIO < config_vocab_size
        and _tokenizer_has_only_special_tokens(tokenizer)
    ):
        return False
    return True


def _snapshot_config_special_tokens(model_config: Any):
    text_config = _resolve_text_model_config(model_config)
    if text_config is None:
        return None
    return text_config, {
        name: getattr(text_config, name, _MISSING) for name in _TOKENIZER_SPECIAL_FIELDS
    }


def _restore_config_special_tokens(snapshot) -> None:
    """Undo the pad/bos/eos alignment Tokenicer applied to a config."""

    if snapshot is None:
        return
    text_config, values = snapshot
    for name, value in values.items():
        if value is _MISSING:
            try:
                delattr(text_config, name)
            except AttributeError:
                pass
        else:
            try:
                setattr(text_config, name, value)
            except Exception:
                pass


def _align_config_pad_token(model_config: Any, pad_token_id: Optional[int]) -> None:
    if pad_token_id is None:
        return
    text_config = _resolve_text_model_config(model_config)
    if text_config is None:
        return
    if getattr(text_config, "pad_token_id", None) != pad_token_id:
        text_config.pad_token_id = pad_token_id


def _missing_tokenizer_message(
        tokenizer_or_path,
        model_config: Any = None,
        *,
        tokenizer: Any = None,
) -> str:
    """Actionable error for an unusable (usually missing) tokenizer."""

    is_path = isinstance(tokenizer_or_path, (str, os.PathLike))
    source = os.fspath(tokenizer_or_path) if is_path else type(tokenizer_or_path).__name__
    tokenizer_files_present = False
    if is_path and os.path.isdir(source):
        location = os.path.abspath(source)
        tokenizer_files_present = any(
            os.path.isfile(os.path.join(location, name)) for name in _TOKENIZER_ASSET_FILES
        )
        if tokenizer_files_present:
            problem = f"The tokenizer in `{location}` is unusable: it cannot encode ordinary text"
        else:
            problem = (
                f"Tokenizer files are missing from `{location}`: expected `tokenizer.json`, "
                "`tokenizer_config.json`, or `vocab.json` (plus the vocabulary files they reference)"
            )
    elif is_path:
        problem = (
            f"No usable tokenizer could be loaded from `{source}`; its `tokenizer.json`, "
            "`tokenizer_config.json`, or `vocab.json` is missing or unreadable"
        )
    else:
        problem = (
            f"The tokenizer supplied via `tokenizer=` (a `{type(tokenizer_or_path).__name__}`) "
            "is unusable"
        )
    details = []
    if tokenizer is not None:
        try:
            details.append(f"{len(tokenizer)} token(s)")
        except Exception:
            pass
    config_vocab_size = _model_config_vocab_size(model_config)
    if config_vocab_size is not None:
        details.append(f"model `vocab_size={config_vocab_size}`")
    if details:
        problem += f" (loaded tokenizer: {', '.join(details)})"
    if tokenizer_files_present:
        return (
            f"{problem}. The loaded tokenizer produced no text tokens, so calibration would "
            "see empty rows and `generate()` would fail. Save a working tokenizer next to the "
            "model, or pass one explicitly: "
            "`GPTQModel.load(..., tokenizer=AutoTokenizer.from_pretrained(<source>))` or "
            "`quantize(..., tokenizer=...)`."
        )
    return (
        f"{problem}. Transformers 5 silently builds a one-token tokenizer when a checkpoint "
        "ships no tokenizer files; it encodes every calibration row to no tokens, makes "
        "`generate()` fail, and would overwrite the model's pad token. Save the tokenizer next "
        "to the model, or pass a real tokenizer explicitly: "
        "`GPTQModel.load(..., tokenizer=AutoTokenizer.from_pretrained(<source>))` or "
        "`quantize(..., tokenizer=...)`."
    )


def _preferred_pad_tokens(tokenizer) -> Optional[list]:
    """Pad candidates taken from the supplied tokenizer itself."""

    try:
        tokenizer_size = len(tokenizer)
    except Exception:
        tokenizer_size = None
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_token_id, int) and tokenizer_size is not None and 0 <= pad_token_id < tokenizer_size:
        return [pad_token_id]
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, list):
        eos_token_id = eos_token_id[0] if eos_token_id else None
    if isinstance(eos_token_id, int) and tokenizer_size is not None and 0 <= eos_token_id < tokenizer_size:
        return [eos_token_id]
    pad_token = getattr(tokenizer, "pad_token", None)
    if isinstance(pad_token, str) and pad_token:
        return [pad_token]
    return None


def load_explicit_tokenizer(
        tokenizer,
        *,
        model_config: Any = None,
        trust_remote_code: bool = False,
        **kwargs,
):
    """Wrap a caller-supplied tokenizer and repair the model's pad token.

    The tokenizer's own pad/eos metadata is authoritative. Re-deriving the pad
    token from ``model_config.pad_token_id`` is what produced ``pad_token: "!"``
    / ``pad_token_id: 0`` after an empty tokenizer had already written ``0``
    into the config (#6361).
    """

    from tokenicer import Tokenicer
    from transformers import PreTrainedTokenizerBase

    if isinstance(tokenizer, Tokenicer):
        tokenizer = tokenizer.tokenizer
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise ValueError(
            "Unsupported `tokenizer` type: Expected `PreTrainedTokenizerBase`, "
            f"actual = `{type(tokenizer)}`."
        )
    validate_chat_template(getattr(tokenizer, "chat_template", None), "explicit tokenizer")
    if model_config is not None and not tokenizer_is_usable(tokenizer, model_config):
        raise ValueError(_missing_tokenizer_message(tokenizer, model_config, tokenizer=tokenizer))

    # An explicit caller preference wins; otherwise the supplied tokenizer's
    # own pad/eos metadata decides.
    pad_tokens = kwargs.pop("pad_tokens", None)
    if pad_tokens is None:
        pad_tokens = _preferred_pad_tokens(tokenizer)
    snapshot = _snapshot_config_special_tokens(model_config)
    try:
        tokenicer = Tokenicer.load(
            tokenizer,
            model_config=model_config,
            trust_remote_code=trust_remote_code,
            pad_tokens=pad_tokens,
            **kwargs,
        )
        validate_chat_template(getattr(tokenicer.tokenizer, "chat_template", None), "normalized tokenizer")
    except Exception:
        _restore_config_special_tokens(snapshot)
        raise
    _align_config_pad_token(model_config, getattr(tokenicer, "pad_token_id", None))
    return tokenicer


def load_hf_tokenizer(
        tokenizer_or_path,
        *,
        model_config: Any = None,
        trust_remote_code: bool = False,
        return_tokenicer: bool = False,
        **kwargs,
):
    from tokenicer import Tokenicer

    from ..models.local import local_model_loader

    source = tokenizer_or_path
    model_type = str(getattr(model_config, "model_type", None) or "").lower()
    loader = local_model_loader(model_type)
    checkpoint_path = isinstance(tokenizer_or_path, (str, os.PathLike))
    # Some package-owned models were released with a tokenizer that exists only
    # as checkpoint Python. The model stays package-owned; the tokenizer alone
    # may use checkpoint code under the same two-flag consent as any other.
    remote_tokenizer = bool(
        loader is not None and checkpoint_path and model_type in loader.remote_tokenizer_model_types
    )
    if remote_tokenizer:
        _warn_remote_only_tokenizer(model_type, tokenizer_or_path)
    # Native tokenizers can load even if a caller supplied the trust flag.
    # Keep the request separate from permission so a remote-only tokenizer
    # can report the missing consent without enabling Python to detect it.
    requested_remote_code = bool(trust_remote_code and checkpoint_path and (loader is None or remote_tokenizer))
    trust_remote_code = requested_remote_code and safety_checks_bypassed()
    tokenicer_option_names = {"normalize_sentencepiece"}
    if loader is not None:
        for key, value in loader.tokenicer_options:
            kwargs.setdefault(key, value)
            tokenicer_option_names.add(key)
    if checkpoint_path:
        tokenizer_or_path = os.fspath(tokenizer_or_path)
        _validate_selected_gguf(tokenizer_or_path, kwargs)
        if os.path.isdir(tokenizer_or_path):
            validate_template_files(resolve_checkpoint_subfolder(tokenizer_or_path, kwargs.get("subfolder")))
        # Class selection belongs to the package for every definition, including
        # when two checkpoints declare the same tokenizer class name. Tokenicer
        # receives the owned instance and remains the normalization owner.
        tokenizer_kwargs = {
            key: value for key, value in kwargs.items()
            if key not in {"config", "strict", "pad_tokens", "prefer_serialized_tokenizer"}
            and key not in tokenicer_option_names
        }
        if loader is not None and loader.tokenizer_class is not None:
            tokenizer_or_path = loader.load_tokenizer(tokenizer_or_path, **tokenizer_kwargs)
        elif loader is not None and not remote_tokenizer:
            tokenizer_or_path = _load_package_tokenizer(
                tokenizer_or_path,
                model_config,
                prefer_serialized_tokenizer=kwargs.get("prefer_serialized_tokenizer", True),
                **tokenizer_kwargs,
            )
    _register_vendored_tokenizer(tokenizer_or_path)
    if isinstance(model_config, PreTrainedConfig):
        # Tokenicer's model_config controls normalization; AutoTokenizer uses
        # the separate `config` argument for class selection. Reuse the config
        # already selected by our policy so tokenizer initialization cannot
        # import checkpoint AutoConfig code behind a definition-owned port.
        kwargs["config"] = model_config
    config_snapshot = _snapshot_config_special_tokens(model_config)
    try:
        from transformers import PreTrainedTokenizerBase

        if not checkpoint_path and isinstance(tokenizer_or_path, PreTrainedTokenizerBase):
            # An explicit tokenizer must repair the model's pad token from its
            # own metadata: the config may still carry the stale id an earlier
            # unusable tokenizer wrote (#6361).
            tokenicer = load_explicit_tokenizer(
                tokenizer_or_path,
                model_config=model_config,
                trust_remote_code=trust_remote_code,
                **kwargs,
            )
        else:
            tokenicer = Tokenicer.load(
                tokenizer_or_path,
                model_config=model_config,
                trust_remote_code=trust_remote_code,
                **kwargs,
            )
    except ValueError as exc:
        # Tokenicer and Transformers both include this option in their
        # remote-code-required errors and expose no dedicated exception type.
        if requested_remote_code and not trust_remote_code and "`trust_remote_code=True`" in str(exc):
            require_remote_code_permission(requested_remote_code)
        if remote_tokenizer and not trust_remote_code and "trust_remote_code" in str(exc):
            raise RemoteCodeSecurityError(_remote_only_tokenizer_message(model_type)) from exc
        raise
    try:
        validate_chat_template(getattr(tokenicer.tokenizer, "chat_template", None), "loaded tokenizer")
    except ValueError:
        _restore_config_special_tokens(config_snapshot)
        raise
    if model_config is not None and not tokenizer_is_usable(tokenicer.tokenizer, model_config):
        # Tokenicer aligns the config pad token while loading. An unusable
        # tokenizer must not leave that id behind (token 0 is ``"!"`` in the
        # real Qwen2.5 vocabulary, not a pad token).
        _restore_config_special_tokens(config_snapshot)
        raise ValueError(_missing_tokenizer_message(source, model_config, tokenizer=tokenicer.tokenizer))
    # Internal model loads retain the normalized wrapper through construction.
    # Direct callers keep the native-tokenizer return contract by default.
    return tokenicer if return_tokenicer else tokenicer.tokenizer



def _sampling_fields_request_sampling(cfg: GenerationConfig) -> bool:
    """Whether sampling-only fields contradict an explicitly greedy config.

    Transformers refuses to save a config that sets these fields while
    ``do_sample`` is ``False``. The checkpoint's fields are authoritative, so
    this is used only to repair that specific contradiction.
    """
    if getattr(cfg, "temperature", None) is not None and cfg.temperature != 1.0:
        return True
    if getattr(cfg, "top_p", None) is not None and cfg.top_p != 1.0:
        return True
    if getattr(cfg, "min_p", None) is not None:
        return True
    if getattr(cfg, "typical_p", None) is not None and cfg.typical_p != 1.0:
        return True
    # contrastive search uses top_k
    if (
        getattr(cfg, "top_k", None) is not None
        and cfg.top_k != 50
        and getattr(cfg, "penalty_alpha", None) is None
    ):
        return True
    if getattr(cfg, "epsilon_cutoff", None) is not None and cfg.epsilon_cutoff != 0.0:
        return True
    if getattr(cfg, "eta_cutoff", None) is not None and cfg.eta_cutoff != 0.0:
        return True
    return False


def _sanitize_generation_config(cfg: GenerationConfig, *, drop_sampling_fields: bool = False) -> bool:
    changed = False
    if cfg is None:
        return changed

    # `do_sample` is owned by the checkpoint: never force sampling on. An
    # absent value means the transformers default (greedy), and an explicit
    # value must survive load/save unchanged. The only repair is an explicitly
    # greedy config whose own sampling fields contradict it, which transformers
    # rejects when saving.
    if getattr(cfg, "do_sample", None) is False and _sampling_fields_request_sampling(cfg):
        cfg.do_sample = True
        changed = True
        log.info("Model: Auto-Fixed `generation_config` by setting `do_sample=True`.")

    return changed


def _read_generation_config_payload(path: str) -> Optional[dict]:
    """Read the raw ``generation_config.json`` without normalizing its values."""
    try:
        config_path = cached_file(path, "generation_config.json")
    except Exception:
        return None

    try:
        with open(config_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
    except (OSError, TypeError, ValueError):
        return None

    return data if isinstance(data, dict) else None


def _load_sanitized_generation_config(path: str) -> Optional[GenerationConfig]:
    declared = _read_generation_config_payload(path)
    try:
        if declared is None:
            # No readable payload, so there is no declared `do_sample` to
            # preserve. Let transformers resolve the defaults.
            cfg = GenerationConfig.from_pretrained(pretrained_model_name=path)
        else:
            # Load with `do_sample=True` so transformers does not warn that the
            # file's sampling fields are invalid, then restore the declared
            # value. The file remains authoritative.
            cfg = GenerationConfig.from_pretrained(pretrained_model_name=path, do_sample=True)
            cfg.do_sample = declared.get("do_sample") if "do_sample" in declared else None
    except Exception:
        log.debug("generation config %s could not be loaded; falling back to defaults", path, exc_info=True)
        return None

    _sanitize_generation_config(cfg, drop_sampling_fields=False)
    return cfg


def _declares_generation_pad_token(path: str) -> bool:
    """Whether ``generation_config.json`` declares its own ``pad_token_id``.

    An explicit ``null`` counts as declared: it means "this checkpoint has no
    pad token", which is a different statement from the key being absent. That
    distinction is what #6402 needs, because the model's derived id must not
    overwrite either form.
    """

    declared = _read_generation_config_payload(path)
    return isinstance(declared, dict) and "pad_token_id" in declared


def align_generation_config_pad_token(model: PreTrainedModel, tokenizer) -> bool:
    """Make a caller-supplied tokenizer own the model's generation pad id.

    ``autofix_hf_model_config`` preserves a ``pad_token_id`` that the
    checkpoint's ``generation_config.json`` declares, because that file is the
    checkpoint's generation policy (#6402). A caller-supplied tokenizer is the
    documented repair for a checkpoint whose own tokenizer was empty or
    unusable (#6361), so its pad id must win over the stale value that the
    unusable tokenizer wrote.

    Only the loader knows whether the caller supplied a tokenizer, so it calls
    this after construction. Returns whether the id changed.
    """

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    generation_config = getattr(model, "generation_config", None)
    if pad_token_id is None or generation_config is None:
        return False
    if getattr(generation_config, "pad_token_id", None) == pad_token_id:
        return False
    generation_config.pad_token_id = pad_token_id
    return True


# TODO FIXME! Pre-quantized use AutoModelForCausalLM.from_pretrained() but post-quantized use AutoModelForCausalLM.from_config()
def autofix_hf_model_config(model: PreTrainedModel, path: str = None):
    if model.can_generate():
        # Specialized generation implementations (for example DiffusionGemma)
        # attach a GenerationConfig subclass with structured, model-specific
        # fields. Reconstructing it as the generic GenerationConfig destroys
        # those fields (notably sampler_config), and AR-only sanitization is not
        # applicable to their generate() implementation.
        if type(model.generation_config) is not GenerationConfig:
            log.info(
                "Model: Preserving specialized `generation_config` type `%s`.",
                type(model.generation_config).__name__,
            )
            return

        # sync config first
        if path:
            log.info(f"Model: Loaded `generation_config`: {model.generation_config}")
            try:
                cfg = _load_sanitized_generation_config(path)
                if cfg is None:
                    cfg = GenerationConfig.from_pretrained(pretrained_model_name=path)
                    _sanitize_generation_config(cfg, drop_sampling_fields=False)
                if cfg != model.generation_config:
                    # ``generation_config.json`` is the checkpoint's own
                    # generation policy, so a pad id it declares -- including
                    # an explicit ``null`` -- survives the load (#6402). Only a
                    # file that declares no pad id inherits the model's derived
                    # one. An explicit caller-supplied tokenizer overrides the
                    # file afterwards through ``align_generation_config_pad_token``
                    # (#6361), which is a caller decision this function cannot
                    # observe.
                    if not _declares_generation_pad_token(path) and hasattr(
                        model.generation_config, "pad_token_id"
                    ):
                        cfg.pad_token_id = model.generation_config.pad_token_id

                    model.generation_config = cfg
                    log.info(
                        "Model: Auto-fixed `generation_config` mismatch between model and `generation_config.json`.")
                    log.info(f"Model: Updated `generation_config`: {model.generation_config}")
                else:
                    pass
                    # logger.info(f"Model: loaded `generation_config` matching `generation_config.json`.")
            except Exception:
                log.info("Model: `generation_config.json` not found. Skipped checking.")

        # print(f"Before autofix_hf_model_config: {model.generation_config}")
        autofix_hf_generation_config(model.generation_config)
        # print(f"After autofix_hf_model_config: {model.generation_config}")


def autofix_hf_generation_config(cfg: GenerationConfig):
    _sanitize_generation_config(cfg, drop_sampling_fields=False)


def _generation_config_payload_contradicts_greedy(data: dict) -> bool:
    """JSON-payload counterpart of ``_sampling_fields_request_sampling``."""
    if data.get("do_sample") is not False:
        return False

    temperature = data.get("temperature")
    if temperature is not None and temperature != 1.0:
        return True
    top_p = data.get("top_p")
    if top_p is not None and top_p != 1.0:
        return True
    if data.get("min_p") is not None:
        return True
    typical_p = data.get("typical_p")
    if typical_p is not None and typical_p != 1.0:
        return True
    top_k = data.get("top_k")
    if top_k is not None and top_k != 50 and data.get("penalty_alpha") is None:
        return True
    epsilon_cutoff = data.get("epsilon_cutoff")
    if epsilon_cutoff is not None and epsilon_cutoff != 0.0:
        return True
    eta_cutoff = data.get("eta_cutoff")
    if eta_cutoff is not None and eta_cutoff != 0.0:
        return True
    return False


def sanitize_generation_config_file(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
    except FileNotFoundError:
        return False
    except (OSError, TypeError, ValueError):
        return False

    if not isinstance(data, dict):
        return False

    # Preserve the checkpoint's declared `do_sample`; never add or force it.
    # Only an explicit greedy declaration contradicted by its own sampling
    # fields is repaired, because transformers rejects that payload on save.
    if not _generation_config_payload_contradicts_greedy(data):
        return False

    data["do_sample"] = True
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)
    return True


def _shell_fp32_pin_attrs(dtype: Optional[torch.dtype]) -> tuple[str, ...]:
    """Declarations the shell must honor for a ``dtype`` build.

    ``_keep_in_fp32_modules_strict`` is the only declaration transformers pins
    for both fp16 and bf16. The non-strict ``_keep_in_fp32_modules`` list is
    fp16-only, and several families use it as a "skip from FP8 conversion"
    marker rather than a dtype contract (DeepseekV4 lists bf16 compressor
    projections there). Widening those in the shell would change the fp16
    quantize layout, so the shell keeps its previous fp16 behaviour; a
    half build pins the strict declaration only.
    """

    if dtype in (torch.float16, torch.bfloat16):
        return ("_keep_in_fp32_modules_strict",)
    return ()


def pin_keep_in_fp32_shell_tensors(model, *, dtype: Optional[torch.dtype]) -> int:
    """Keep the tensors transformers pins to fp32 at fp32 in a meta shell.

    ``from_config(dtype=...)`` runs the constructor under the requested dtype,
    so a module that registers a parameter or buffer without an explicit dtype
    (``DeepseekV3TopkRouter.e_score_correction_bias``) gets that half dtype.
    ``CheckpointSource`` materializes each leaf from the shell slot's dtype, so the
    narrowed slot rounds the checkpoint value on the way in and the saved
    checkpoint then stores the half dtype -- which also stops the #5157 reload
    restore from firing (issue #5203). Pinning the shell slots to fp32 here
    makes ``offload_to_disk`` agree with a direct half-precision load, where
    transformers already keeps these tensors fp32.

    Only dtype is changed: meta storage stays meta, and parameter objects are
    kept so tied weights remain tied.
    """

    attrs = _shell_fp32_pin_attrs(dtype)
    if not attrs:
        return 0
    matcher = _compile_keep_in_fp32_matcher(model, attrs=attrs)
    if matcher is None:
        return 0

    pinned = 0
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for parameter_name, parameter in module._parameters.items():
            if (
                parameter is None
                or not parameter.is_floating_point()
                or parameter.dtype is torch.float32
                or not matcher(f"{prefix}{parameter_name}")
            ):
                continue
            parameter.data = parameter.data.float()
            pinned += 1
        for buffer_name, buffer in module._buffers.items():
            if (
                buffer is None
                or not buffer.is_floating_point()
                or buffer.dtype is torch.float32
                or not matcher(f"{prefix}{buffer_name}")
            ):
                continue
            module._buffers[buffer_name] = buffer.float()
            pinned += 1
    return pinned


# load hf model with empty tensors on meta device (zero tensor memory usage)
def build_shell_model(
    loader,
    config: Any,
    trust_remote_code: bool = False,
    **model_init_kwargs,
):
    """
    Instantiate the HF architecture with all parameters and buffers on 'meta' (no CPU RAM).
    Preserves the full module topology (Linear/MLP/Attention/etc.).

    Args:
        model_id_or_path: Hugging Face model ID or local path.
        trust_remote_code: Allow loading custom model classes.
    """
    init_kwargs = model_init_kwargs.copy()
    from ..models.local import LocalModelLoader

    if isinstance(loader, LocalModelLoader):
        trust_remote_code = False
    else:
        require_remote_code_permission(trust_remote_code)

    init_kwargs.pop("_fast_init", None)

    # All nn.Parameters and buffers are created on 'meta' and initializers are skipped.
    pb = log.spinner(title="Model loading...", interval=0.1)
    try:
        with init_empty_weights(include_buffers=True):
            shell = loader.from_config(
                config,
                trust_remote_code=trust_remote_code,
                **init_kwargs,
            )
    finally:
        pb.close()

    shell_dtype = init_kwargs.get("dtype", init_kwargs.get("torch_dtype"))
    if isinstance(shell_dtype, str):
        shell_dtype = getattr(torch, shell_dtype.strip().removeprefix("torch."), None)
    if not isinstance(shell_dtype, torch.dtype):
        shell_dtype = get_hf_config_dtype(config)
    pinned = (
        pin_keep_in_fp32_shell_tensors(shell, dtype=shell_dtype)
        if isinstance(shell, torch.nn.Module)
        else 0
    )
    if pinned:
        log.debug(
            "Model: pinned %s keep-in-fp32 shell tensor(s) to fp32 (build dtype %s)",
            pinned,
            shell_dtype,
        )

    return shell
