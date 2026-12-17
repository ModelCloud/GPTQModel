# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned checkpoint Python helpers.

The module owns both saving checkpoint Python beside an export and loading a
class from a local or Hub-hosted dynamic module. Callers remain responsible for
the ``trust_remote_code`` and ``GPTQ_BYPASS_SAFETY_CHECKS`` gate before calling
into the dynamic-module loader.
"""

from __future__ import annotations

import filecmp
import hashlib
import importlib.util
import keyword
import os
import shutil
import sys
import threading
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import pcre
from huggingface_hub import constants

from .hub import cached_file, extract_commit_hash, resolve_revision
from .logger import setup_logger


log = setup_logger()

# This is the shared Hugging Face dynamic-module namespace, not a Transformers
# import: ``transformers.dynamic_module_utils`` owns the directory name and
# import prefix under ``HF_MODULES_CACHE``. Keeping it means refreshed modules
# share the on-disk cache, ``sys.modules`` entries and ``__module__`` paths with
# subsequent ``trust_remote_code`` loads. Renaming it would orphan existing
# caches, split module identity between loaders, and break the legacy shim
# recovery that recognizes ``transformers_modules`` paths.
_DYNAMIC_MODULE_NAME = "transformers_modules"
_DYNAMIC_MODULE_LOCK = threading.Lock()


class ClassReference(NamedTuple):
    """A parsed ``[repo--]module.Class`` dynamic-module reference."""

    repo_id: str
    module_file: str
    class_name: str
    code_revision: str | None


def _sanitize_module_name(name: str) -> str:
    """Turn a repo or path component into a safe Python module component."""
    sanitized = name.replace(".", "_dot_").replace("-", "_hyphen_")
    if sanitized and sanitized[0].isdigit():
        sanitized = f"_{sanitized}"
    if not sanitized or not sanitized.isidentifier() or keyword.iskeyword(sanitized):
        sanitized = "".join(
            char if char.isalnum() or char == "_" else "_" for char in sanitized
        ) or "_"
        if sanitized[0].isdigit() or keyword.iskeyword(sanitized):
            sanitized = f"_{sanitized}"
    return sanitized


def _validate_module_file(module_file: str) -> str:
    path = PurePosixPath(module_file.replace("\\", "/"))
    if (
        path.is_absolute()
        or not path.parts
        or any(part in ("", ".", "..") for part in path.parts)
    ):
        raise ValueError(f"Invalid dynamic module file path: {module_file!r}")
    return path.as_posix()


def parse_class_reference(
    class_reference: str,
    pretrained_model_name_or_path: str | os.PathLike,
    *,
    revision: str | None = None,
    code_revision: str | None = None,
) -> ClassReference:
    """Parse ``module.Class`` or ``repo--module.Class`` references.

    A repository override in the reference selects where the module is loaded
    from. ``revision`` is used for code only when that repository is the model
    repository and ``code_revision`` was not given explicitly.
    """
    if not isinstance(class_reference, str) or not class_reference.strip():
        raise ValueError("class_reference must be a non-empty string")
    class_reference = class_reference.strip()
    model_repo = str(pretrained_model_name_or_path)

    if "--" in class_reference:
        parts = class_reference.split("--")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(f"Invalid dynamic module reference: {class_reference!r}")
        repo_id, class_reference = parts
    else:
        repo_id = model_repo

    module_ref, dot, class_name = class_reference.rpartition(".")
    if not dot or not module_ref or not class_name:
        raise ValueError(
            f"Dynamic module reference must be 'module.Class': {class_reference!r}"
        )
    if not class_name.isidentifier():
        raise ValueError(
            f"Dynamic module class name is not a valid identifier: {class_name!r}"
        )
    module_file = (
        module_ref if module_ref.endswith(".py") else f"{module_ref}.py"
    )
    module_file = _validate_module_file(module_file)

    if code_revision is None and repo_id == model_repo:
        code_revision = revision
    return ClassReference(repo_id, module_file, class_name, code_revision)


def _hf_modules_cache() -> Path:
    configured = os.getenv("HF_MODULES_CACHE")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path(constants.HF_HOME) / "modules").expanduser().resolve()


def _init_hf_modules() -> Path:
    cache_root = _hf_modules_cache()
    cache_root.mkdir(parents=True, exist_ok=True)
    if str(cache_root) not in sys.path:
        sys.path.append(str(cache_root))
    init_path = cache_root / "__init__.py"
    if not init_path.exists():
        init_path.touch()
        importlib.invalidate_caches()
    return cache_root


def _ensure_package_dir(cache_root: Path, directory: Path) -> None:
    directory = directory.resolve()
    cache_root = cache_root.resolve()
    if directory != cache_root and cache_root not in directory.parents:
        raise ValueError(f"Dynamic module directory escapes cache: {directory}")

    changed = False
    current = directory
    while True:
        current.mkdir(parents=True, exist_ok=True)
        init_path = current / "__init__.py"
        if not init_path.exists():
            init_path.touch()
            changed = True
        if current == cache_root:
            break
        current = current.parent
    if changed:
        importlib.invalidate_caches()


def _copy_file_if_changed(source: Path, target: Path) -> bool:
    if target.is_file() and filecmp.cmp(source, target, shallow=False):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    importlib.invalidate_caches()
    return True


def _relative_source_name(path: Path, model_root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(model_root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _compute_local_source_files_hash(
    model_root: Path, resolved_module_file: Path
) -> str:
    model_root = model_root.resolve()
    files = [resolved_module_file.resolve()]
    files.extend(
        Path(source).resolve()
        for source in get_relative_import_files(resolved_module_file)
    )
    digest = hashlib.sha256()
    for name, path in sorted(
        (_relative_source_name(path, model_root), path) for path in files
    ):
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _materialize_remote_module(
    repo_id: str,
    module_file: str,
    submodule_path: Path,
    cache_root: Path,
    *,
    visited: set[str],
    cache_dir: str | os.PathLike | None,
    force_download: bool,
    proxies: dict[str, str] | None,
    token: bool | str | None,
    revision,
    local_files_only: bool,
    repo_type: str | None,
    cached_file_fn=None,
) -> None:
    cached_file_fn = cached_file_fn or cached_file
    module_file = _validate_module_file(module_file)
    if module_file in visited:
        return
    visited.add(module_file)

    resolved_module_file = cached_file_fn(
        repo_id,
        module_file,
        cache_dir=cache_dir,
        force_download=force_download,
        proxies=proxies,
        token=token,
        revision=revision,
        local_files_only=local_files_only,
        repo_type=repo_type,
    )
    if resolved_module_file is None:
        raise OSError(f"Could not locate {module_file} in {repo_id}.")

    target = submodule_path / module_file
    _ensure_package_dir(cache_root, target.parent)
    _copy_file_if_changed(Path(resolved_module_file), target)

    for needed in get_relative_imports(resolved_module_file):
        needed_file = (
            (PurePosixPath(module_file).parent / needed).as_posix() + ".py"
        )
        _materialize_remote_module(
            repo_id,
            needed_file,
            submodule_path,
            cache_root,
            visited=visited,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            token=token,
            revision=revision,
            local_files_only=local_files_only,
            repo_type=repo_type,
            cached_file_fn=cached_file_fn,
        )


def _module_content_hash(module_file: Path, cache_root: Path) -> str:
    files = [module_file]
    files.extend(Path(path) for path in get_relative_import_files(module_file))
    digest = hashlib.sha256()
    for path in sorted(set(files), key=lambda item: item.as_posix()):
        try:
            relative = path.resolve().relative_to(cache_root.resolve()).as_posix()
        except ValueError:
            relative = path.as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _get_class_in_module(
    class_name: str,
    module_path: Path,
    cache_root: Path,
    *,
    force_reload: bool,
) -> type:
    relative = module_path.resolve().relative_to(cache_root.resolve())
    module_name = ".".join(relative.with_suffix("").parts)
    module_file = cache_root / relative

    with _DYNAMIC_MODULE_LOCK:
        if force_reload:
            sys.modules.pop(module_name, None)
            importlib.invalidate_caches()
        spec = importlib.util.spec_from_file_location(module_name, module_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load dynamic module {module_file}")
        module = sys.modules.get(module_name)
        if module is None:
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
        module_hash = _module_content_hash(module_file, cache_root)
        if getattr(module, "__gptqmodel_module_hash__", None) != module_hash:
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(module_name, None)
                raise
            module.__gptqmodel_module_hash__ = module_hash
        return getattr(module, class_name)


def get_class_from_dynamic_module(
    class_reference: str,
    pretrained_model_name_or_path: str | os.PathLike,
    *,
    cache_dir: str | os.PathLike | None = None,
    force_download: bool = False,
    proxies: dict[str, str] | None = None,
    token: bool | str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
    repo_type: str | None = None,
    code_revision: str | None = None,
    _cached_file=None,
    _resolve_revision=None,
) -> type:
    """Load a class from a checkpoint Python module.

    This is the package-owned replacement for the Transformers dynamic-module
    loader used by legacy ``trust_remote_code`` retries. It resolves files via
    :mod:`gptqmodel_torch.hub` and materializes them under the Hugging Face
    modules cache so subsequent ``trust_remote_code`` loads see the refreshed
    files. Calling this function executes checkpoint Python; the caller must
    enforce the ``trust_remote_code`` and safety-bypass policy first.
    """
    cached_file_fn = _cached_file or cached_file
    resolve_revision_fn = _resolve_revision or resolve_revision
    reference = parse_class_reference(
        class_reference,
        pretrained_model_name_or_path,
        revision=revision,
        code_revision=code_revision,
    )
    cache_root = _init_hf_modules()
    repo_id = reference.repo_id
    module_file = reference.module_file

    if os.path.isdir(repo_id):
        model_root = Path(repo_id).expanduser().resolve()
        resolved_module_file = cached_file_fn(
            repo_id,
            module_file,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            token=token,
            revision=reference.code_revision,
            local_files_only=local_files_only,
            repo_type=repo_type,
        )
        if resolved_module_file is None:
            raise OSError(f"Could not locate {module_file} in {repo_id}.")

        resolved_path = Path(resolved_module_file).resolve()
        local_hash = _compute_local_source_files_hash(model_root, resolved_path)
        local_name = _sanitize_module_name(os.path.basename(os.path.normpath(repo_id)))
        submodule = (
            os.path.join(local_name, local_hash) if local_name else local_hash
        )
        submodule_path = cache_root / _DYNAMIC_MODULE_NAME / submodule

        target = submodule_path / module_file
        _ensure_package_dir(cache_root, target.parent)
        _copy_file_if_changed(resolved_path, target)
        for source_file in get_relative_import_files(resolved_path):
            source_path = Path(source_file).resolve()
            try:
                relative = source_path.relative_to(model_root)
            except ValueError:
                continue
            relative_file = _validate_module_file(relative.as_posix())
            target = submodule_path / relative_file
            _ensure_package_dir(cache_root, target.parent)
            _copy_file_if_changed(source_path, target)
    else:
        resolved_revision = resolve_revision_fn(
            repo_id,
            reference.code_revision,
            repo_type=repo_type,
            token=token,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )
        resolved_module_file = cached_file_fn(
            repo_id,
            module_file,
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            token=token,
            revision=resolved_revision,
            local_files_only=local_files_only,
            repo_type=repo_type,
        )
        if resolved_module_file is None:
            raise OSError(f"Could not locate {module_file} in {repo_id}.")

        commit_hash = extract_commit_hash(str(resolved_module_file), None)
        if commit_hash is None:
            commit_hash = getattr(resolved_revision, "resolved", None)
        if commit_hash is None:
            commit_hash = str(resolved_revision) if resolved_revision is not None else "main"
        commit_hash = str(commit_hash).replace("/", "_").replace(os.path.sep, "_")

        repo_parts = [
            _sanitize_module_name(part) for part in repo_id.split("/") if part
        ]
        submodule_path = (
            cache_root / _DYNAMIC_MODULE_NAME / Path(*repo_parts) / commit_hash
        )
        _materialize_remote_module(
            repo_id,
            module_file,
            submodule_path,
            cache_root,
            visited=set(),
            cache_dir=cache_dir,
            force_download=force_download,
            proxies=proxies,
            token=token,
            revision=resolved_revision,
            local_files_only=local_files_only,
            repo_type=repo_type,
            cached_file_fn=cached_file_fn,
        )

    return _get_class_in_module(
        reference.class_name,
        submodule_path / module_file,
        cache_root,
        force_reload=force_download,
    )


def get_relative_imports(module_file: str | os.PathLike) -> list[str]:
    """Return the relative modules imported by ``module_file``."""
    with open(module_file, encoding="utf-8") as handle:
        content = handle.read()

    relative_imports = pcre.findall(
        r"^\s*import\s+\.(\S+)\s*$", content, pcre.MULTILINE
    )
    relative_imports += pcre.findall(
        r"^\s*from\s+\.(\S+)\s+import", content, pcre.MULTILINE
    )
    return list(set(relative_imports))


def get_relative_import_files(module_file: str | os.PathLike) -> list[str]:
    """Return every module file reachable through relative imports."""
    no_change = False
    files_to_check = [module_file]
    all_relative_imports: list[str] = []

    while not no_change:
        new_imports: list[str] = []
        for file_name in files_to_check:
            new_imports.extend(get_relative_imports(file_name))

        module_path = Path(module_file).parent
        new_import_files = [f"{str(module_path / name)}.py" for name in new_imports]
        files_to_check = [name for name in new_import_files if name not in all_relative_imports]

        no_change = len(files_to_check) == 0
        all_relative_imports.extend(files_to_check)

    return all_relative_imports


def custom_object_save(
    obj: Any, folder: str | os.PathLike, config: dict | None = None
) -> list[str] | None:
    """Save the module defining ``obj`` and its relative imports into ``folder``.

    When ``config`` is supplied, register the class under its ``_auto_class``
    entry in ``config.auto_map``.
    """
    if obj.__module__ == "__main__":
        log.warning(
            "We can't save the code defining %s in %s as it's been defined in __main__. "
            "You should put this code in a separate module so we can include it in the saved folder "
            "and make it easier to share via the Hub.",
            obj,
            folder,
        )
        return None

    def _set_auto_map_in_config(_config):
        module_name = obj.__class__.__module__
        last_module = module_name.split(".")[-1]
        full_name = f"{last_module}.{obj.__class__.__name__}"
        if "Tokenizer" in full_name:
            slow_tokenizer_class = None
            fast_tokenizer_class = None
            if obj.__class__.__name__.endswith("Fast"):
                fast_tokenizer_class = f"{last_module}.{obj.__class__.__name__}"
                slow_tokenizer = getattr(obj, "slow_tokenizer_class", None)
                if slow_tokenizer is not None:
                    slow_tok_module_name = slow_tokenizer.__module__
                    last_slow_tok_module = slow_tok_module_name.split(".")[-1]
                    slow_tokenizer_class = (
                        f"{last_slow_tok_module}.{slow_tokenizer.__name__}"
                    )
            else:
                slow_tokenizer_class = f"{last_module}.{obj.__class__.__name__}"
            full_name = (slow_tokenizer_class, fast_tokenizer_class)

        if isinstance(_config, dict):
            auto_map = _config.get("auto_map", {})
            auto_map[obj._auto_class] = full_name
            _config["auto_map"] = auto_map
        elif getattr(_config, "auto_map", None) is not None:
            _config.auto_map[obj._auto_class] = full_name
        else:
            _config.auto_map = {obj._auto_class: full_name}

    if isinstance(config, (list, tuple)):
        for cfg in config:
            _set_auto_map_in_config(cfg)
    elif config is not None:
        _set_auto_map_in_config(config)

    result = []
    object_file = sys.modules[obj.__module__].__file__
    dest_file = Path(folder) / Path(object_file).name
    shutil.copyfile(object_file, dest_file)
    result.append(dest_file)

    for needed_file in get_relative_import_files(object_file):
        dest_file = Path(folder) / Path(needed_file).name
        shutil.copyfile(needed_file, dest_file)
        result.append(dest_file)

    return result
