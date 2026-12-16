# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Package-owned Hugging Face Hub file resolution.

Modeling, processing and checkpoint code resolve Hub assets through this
module. It uses ``huggingface_hub`` directly so no framework hub or logging
module is imported.
"""

from __future__ import annotations

import errno
import os
import sys
from pathlib import Path
from uuid import uuid4

import huggingface_hub
import pcre
import torch
from huggingface_hub import (
    _CACHED_NO_EXIST,
    ResolvedRevision,
    constants,
    hf_hub_download,
    hf_hub_url,
    is_offline_mode,
    snapshot_download,
    try_to_load_from_cache,
)
from huggingface_hub.utils import (
    EntryNotFoundError,
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    build_hf_headers,
    disable_progress_bars,
    get_session,
    hf_raise_for_status,
    httpx,
)

from ..version import __version__
from .logger import setup_logger


log = setup_logger()

_SESSION_ID = uuid4().hex
_COMMIT_HASH = pcre.compile(r"[0-9a-f]{40}")
_SNAPSHOT_COMMIT = pcre.compile(r"snapshots/([^/]+)/")

create_repo = huggingface_hub.create_repo
list_repo_tree = huggingface_hub.list_repo_tree
snapshot_download = snapshot_download

CHAT_TEMPLATE_FILE = "chat_template.jinja"
CHAT_TEMPLATE_DIR = "additional_chat_templates"

# Reuse the shared Hugging Face Hub client exposed by huggingface_hub.
_HF_API = list_repo_tree.__self__


def list_repo_files(*args, **kwargs):
    return _HF_API.list_repo_files(*args, **kwargs)


def model_info(*args, **kwargs):
    return _HF_API.model_info(*args, **kwargs)


def repo_info(*args, **kwargs):
    return _HF_API.repo_info(*args, **kwargs)


def disable_progress_bar() -> None:
    """Disable the Hub progress bars in this process."""
    disable_progress_bars()


def list_repo_templates(
    repo_id: str,
    *,
    local_files_only: bool,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
) -> list[str]:
    """List additional chat-template files from a repo or its local cache."""
    if not local_files_only:
        try:
            return [
                entry.path.removeprefix(f"{CHAT_TEMPLATE_DIR}/")
                for entry in _HF_API.list_repo_tree(
                    repo_id=repo_id,
                    revision=revision,
                    path_in_repo=CHAT_TEMPLATE_DIR,
                    recursive=False,
                    token=token,
                )
                if entry.path.endswith(".jinja")
            ]
        except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError):
            raise
        except (HfHubHTTPError, OfflineModeIsEnabled, httpx.NetworkError):
            pass

    try:
        snapshot_dir = _HF_API.snapshot_download(
            repo_id=repo_id, revision=revision, cache_dir=cache_dir, local_files_only=True
        )
    except LocalEntryNotFoundError:
        return []
    templates_dir = Path(snapshot_dir, CHAT_TEMPLATE_DIR)
    if not templates_dir.is_dir():
        return []
    return [entry.stem for entry in templates_dir.iterdir() if entry.is_file() and entry.name.endswith(".jinja")]


def _http_user_agent(user_agent=None) -> str:
    ua = f"gptqmodel/{__version__}; python/{sys.version.split()[0]}; session_id/{_SESSION_ID}"
    try:
        ua += f"; torch/{torch.__version__}"
    except Exception:
        pass
    if isinstance(user_agent, dict):
        ua += "; " + "; ".join(f"{key}/{value}" for key, value in user_agent.items())
    elif isinstance(user_agent, str):
        ua += "; " + user_agent
    return ua


def extract_commit_hash(resolved_file: str | None, commit_hash: str | None) -> str | None:
    """Extract the commit hash from a resolved snapshot cache path."""
    if resolved_file is None or commit_hash is not None:
        return commit_hash
    resolved_file = str(Path(resolved_file).as_posix())
    match = _SNAPSHOT_COMMIT.search(resolved_file)
    if match is None:
        return None
    commit_hash = match.group(1)
    return commit_hash if _COMMIT_HASH.match(commit_hash) else None


def _pinned_commit_hash(revision: str | None) -> str | None:
    if isinstance(revision, ResolvedRevision):
        return revision.resolved
    if revision is not None and _COMMIT_HASH.match(revision):
        return revision
    return None


def resolve_revision(
    path_or_repo_id,
    revision=None,
    *,
    repo_type=None,
    token=None,
    local_files_only: bool = False,
    cache_dir=None,
):
    """Best-effort resolution of a mutable revision to an immutable commit."""
    if path_or_repo_id is None or os.path.exists(path_or_repo_id):
        return revision
    try:
        return _HF_API.resolve_revision(
            str(path_or_repo_id),
            repo_type=repo_type,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only or is_offline_mode(),
            token=token,
        )
    except Exception:
        log.debug(
            "Could not resolve revision %s of %s.", revision, path_or_repo_id, exc_info=True
        )
        return revision


def _get_cache_file_to_return(
    path_or_repo_id: str,
    full_filename: str,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    repo_type: str | None = None,
):
    resolved_file = try_to_load_from_cache(
        path_or_repo_id,
        full_filename,
        cache_dir=cache_dir,
        revision=revision,
        repo_type=repo_type,
    )
    if resolved_file is not None and resolved_file != _CACHED_NO_EXIST:
        return resolved_file
    return None


def cached_file(path_or_repo_id, filename: str, **kwargs) -> str | None:
    """Locate a single file in a local folder or Hub repository."""
    files = cached_files(path_or_repo_id=path_or_repo_id, filenames=[filename], **kwargs)
    return files[0] if files is not None else files


def cached_files(
    path_or_repo_id,
    filenames: list[str],
    cache_dir=None,
    force_download: bool = False,
    proxies=None,
    token=None,
    revision: str | None = None,
    local_files_only: bool = False,
    subfolder: str = "",
    repo_type: str | None = None,
    user_agent=None,
    _raise_exceptions_for_gated_repo: bool = True,
    _raise_exceptions_for_missing_entries: bool = True,
    _raise_exceptions_for_connection_errors: bool = True,
    tqdm_class=None,
    **deprecated_kwargs,
) -> list[str] | None:
    """Locate one or more files in a local folder or Hub repository."""
    if is_offline_mode() and not local_files_only:
        log.info("Offline mode: forcing local_files_only=True")
        local_files_only = True
    if subfolder is None:
        subfolder = ""

    full_filenames = [os.path.join(subfolder, file) for file in filenames]
    path_or_repo_id = str(path_or_repo_id)
    existing_files = []
    for filename in full_filenames:
        if os.path.isdir(path_or_repo_id):
            resolved_file = os.path.join(path_or_repo_id, filename)
            if not os.path.isfile(resolved_file):
                if _raise_exceptions_for_missing_entries and filename != os.path.join(
                    subfolder, "config.json"
                ):
                    revision_ = "main" if revision is None else revision
                    raise OSError(
                        f"{path_or_repo_id} does not appear to have a file named {filename}. Checkout "
                        f"'https://huggingface.co/{path_or_repo_id}/tree/{revision_}' for available files."
                    )
                else:
                    continue
            existing_files.append(resolved_file)

    if os.path.isdir(path_or_repo_id):
        return existing_files if existing_files else None

    if cache_dir is None:
        cache_dir = constants.HF_HUB_CACHE
    if isinstance(cache_dir, Path):
        cache_dir = str(cache_dir)

    def finalize(resolved_files: list[str | None]) -> list[str] | None:
        if any(file is None for file in resolved_files) and _raise_exceptions_for_missing_entries:
            missing_entries = [
                original
                for original, resolved in zip(full_filenames, resolved_files)
                if resolved is None
            ]
            if len(resolved_files) == 1 and missing_entries[0] == os.path.join(
                subfolder, "config.json"
            ):
                return None
            revision_ = "main" if revision is None else revision
            msg = (
                f"a file named {missing_entries[0]}"
                if len(missing_entries) == 1
                else f"files named {(*missing_entries,)}"
            )
            raise OSError(
                f"{path_or_repo_id} does not appear to have {msg}. Checkout "
                f"'https://huggingface.co/{path_or_repo_id}/tree/{revision_}' for available files."
            )

        resolved_files = [file for file in resolved_files if file is not None]
        return None if len(resolved_files) == 0 else resolved_files

    commit_hash = _pinned_commit_hash(revision)
    existing_files = []
    file_counter = 0
    if commit_hash is not None and not force_download:
        for filename in full_filenames:
            resolved_file = try_to_load_from_cache(
                path_or_repo_id,
                filename,
                cache_dir=cache_dir,
                revision=commit_hash,
                repo_type=repo_type,
            )
            if resolved_file is not None:
                file_counter += 1
                existing_files.append(
                    None if resolved_file is _CACHED_NO_EXIST else resolved_file
                )

    if file_counter == len(full_filenames):
        return finalize(existing_files)

    user_agent = _http_user_agent(user_agent)
    try:
        if len(full_filenames) == 1:
            hf_hub_download(
                path_or_repo_id,
                filenames[0],
                subfolder=None if len(subfolder) == 0 else subfolder,
                repo_type=repo_type,
                revision=revision,
                cache_dir=cache_dir,
                user_agent=user_agent,
                force_download=force_download,
                proxies=proxies,
                token=token,
                local_files_only=local_files_only,
                tqdm_class=tqdm_class,
            )
        else:
            snapshot_download(
                path_or_repo_id,
                allow_patterns=full_filenames,
                repo_type=repo_type,
                revision=revision,
                cache_dir=cache_dir,
                user_agent=user_agent,
                force_download=force_download,
                proxies=proxies,
                token=token,
                local_files_only=local_files_only,
                tqdm_class=tqdm_class,
            )
    except Exception as e:
        if isinstance(e, RepositoryNotFoundError) and not isinstance(e, GatedRepoError):
            raise OSError(
                f"{path_or_repo_id} is not a local folder and is not a valid model identifier "
                "listed on 'https://huggingface.co/models'\nIf this is a private repository, make sure to pass a token "
                "having permission to this repo either by logging in with `hf auth login` or by passing "
                "`token=<your_token>`"
            ) from e
        elif isinstance(e, RevisionNotFoundError):
            raise OSError(
                f"{revision} is not a valid git identifier (branch name, tag name or commit id) that exists "
                f"for this model name. Check the model page at "
                f"'https://huggingface.co/{path_or_repo_id}' for available revisions."
            ) from e
        elif isinstance(e, PermissionError):
            raise OSError(
                f"PermissionError at {e.filename} when downloading {path_or_repo_id}. "
                "Check cache directory permissions. Common causes: 1) another user is downloading the same model (please wait); "
                "2) a previous download was canceled and the lock file needs manual removal."
            ) from e
        elif isinstance(e, OSError) and e.errno == errno.EROFS:
            raise
        elif isinstance(e, ValueError):
            raise OSError(f"{e}") from e

        resolved_files = [
            _get_cache_file_to_return(
                path_or_repo_id, filename, cache_dir, commit_hash or revision, repo_type
            )
            for filename in full_filenames
        ]
        if all(file is not None for file in resolved_files):
            return resolved_files

        if isinstance(e, GatedRepoError):
            if not _raise_exceptions_for_gated_repo:
                return None
            raise OSError(
                "You are trying to access a gated repo.\nMake sure to have access to it at "
                f"https://huggingface.co/{path_or_repo_id}.\n{str(e)}"
            ) from e
        elif isinstance(e, LocalEntryNotFoundError):
            if not _raise_exceptions_for_connection_errors:
                return None
            elif _raise_exceptions_for_missing_entries:
                raise OSError(
                    f"We couldn't connect to '{constants.ENDPOINT}' to load the files, and couldn't find them in the"
                    " cached files.\nCheck your internet connection or see how to run the library in offline mode at"
                    " 'https://huggingface.co/docs/transformers/installation#offline-mode'."
                ) from e
        elif isinstance(e, HfHubHTTPError) and not isinstance(e, EntryNotFoundError):
            if not _raise_exceptions_for_connection_errors:
                return None
            raise OSError(
                f"There was a specific connection error when trying to load {path_or_repo_id}:\n{e}"
            ) from e
        elif not isinstance(e, EntryNotFoundError):
            raise e

    resolved_files = [
        _get_cache_file_to_return(
            path_or_repo_id, filename, cache_dir, commit_hash or revision
        )
        for filename in full_filenames
    ]
    return finalize(resolved_files)


def has_file(
    path_or_repo,
    filename: str,
    revision: str | None = None,
    proxies=None,
    token=None,
    *,
    local_files_only: bool = False,
    cache_dir: str | Path | None = None,
    repo_type: str | None = None,
    **deprecated_kwargs,
):
    """Check whether a local folder or Hub repository contains ``filename``."""
    if os.path.isdir(path_or_repo):
        return os.path.isfile(os.path.join(path_or_repo, filename))

    cached_path = try_to_load_from_cache(
        repo_id=path_or_repo,
        filename=filename,
        revision=revision,
        repo_type=repo_type,
        cache_dir=cache_dir,
    )
    has_file_in_cache = isinstance(cached_path, str)

    if local_files_only:
        return has_file_in_cache

    try:
        response = get_session().head(
            hf_hub_url(path_or_repo, filename=filename, revision=revision, repo_type=repo_type),
            headers=build_hf_headers(token=token, user_agent=_http_user_agent()),
            follow_redirects=False,
            timeout=10,
        )
    except httpx.ProxyError:
        raise
    except (httpx.ConnectError, httpx.TimeoutException, OfflineModeIsEnabled):
        return has_file_in_cache

    try:
        hf_raise_for_status(response)
        return True
    except GatedRepoError as e:
        log.error(e)
        raise OSError(
            f"{path_or_repo} is a gated repository. Make sure to request access at "
            f"https://huggingface.co/{path_or_repo} and pass a token having permission to this repo either by "
            "logging in with `hf auth login` or by passing `token=<your_token>`."
        ) from e
    except RepositoryNotFoundError as e:
        log.error(e)
        raise OSError(
            f"{path_or_repo} is not a local folder or a valid repository name on 'https://hf.co'."
        ) from e
    except RevisionNotFoundError as e:
        log.error(e)
        raise OSError(
            f"{revision} is not a valid git identifier (branch name, tag name or commit id) that exists for this "
            f"model name. Check the model page at 'https://huggingface.co/{path_or_repo}' for available revisions."
        ) from e
    except EntryNotFoundError:
        return False
    except HfHubHTTPError:
        return has_file_in_cache
