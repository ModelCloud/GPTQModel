# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Public checkpoint controls and translation to internal loader options."""

from dataclasses import dataclass, fields
from os import PathLike


@dataclass(frozen=True, kw_only=True)
class HubConfig:
    """Select a checkpoint and control Hub staging. Credentials belong in auth=."""

    revision: str | None = None
    subfolder: str | None = None
    cache_dir: str | PathLike | None = None
    offline: bool = False
    force: bool = False
    local_dir: str | PathLike | None = None
    max_workers: int | None = None
    etag_timeout: int | None = None
    endpoint: str | None = None
    repo_type: str | None = None
    allow_patterns: str | list[str] | None = None
    ignore_patterns: str | list[str] | None = None

    def __post_init__(self):
        if type(self.offline) is not bool or type(self.force) is not bool:
            raise TypeError("HubConfig.offline and force must be bool")
        if self.offline and self.force:
            raise ValueError("HubConfig cannot force a download while offline")
        for name in ("max_workers", "etag_timeout"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"HubConfig.{name} must be a positive integer")

    def _options(self):
        return {
            key: value for key, name in HUB_FIELDS.items()
            if (value := getattr(self, name)) is not None and value is not False
        }


@dataclass(frozen=True, kw_only=True)
class RemoteCodeConfig:
    """Request model and tokenizer code independently. Existing safety checks still apply."""

    model: bool = False
    tokenizer: bool = False
    revision: str | None = None

    def __post_init__(self):
        if type(self.model) is not bool or type(self.tokenizer) is not bool:
            raise TypeError("RemoteCodeConfig.model and tokenizer must be bool")
        if self.revision is not None and not isinstance(self.revision, str):
            raise TypeError("RemoteCodeConfig.revision must be a string")


_HUB_NAMES = {"offline": "local_files_only", "force": "force_download"}
HUB_FIELDS = {_HUB_NAMES.get(f.name, f.name): f.name for f in fields(HubConfig)}
_REMOVED = {
    **{key: f"hub=HubConfig({name}=...)" for key, name in HUB_FIELDS.items()},
    "trust_remote_code": "remote=RemoteCodeConfig(model=..., tokenizer=...)",
    "tokenizer_trust_remote_code": "remote=RemoteCodeConfig(tokenizer=...)",
    "code_revision": "remote=RemoteCodeConfig(revision=...)",
    "offload_dir": "placement=Placement(rules, offload_dir=...)",
    "_commit_hash": "hub=HubConfig(revision=...)",
    **dict.fromkeys((
        "resume_download", "proxies", "_fast_init", "low_cpu_mem_usage", "weights_only",
        "use_safetensors", "dry_run", "headers", "user_agent", "library_name", "library_version",
        "tqdm_class", "repo_id", "_gptqmodel_gguf_file", "_gptqmodel_checkpoint_selection",
    ), None),
}


def apply_load_controls(kwargs, hub, remote):
    """Reject legacy keywords before translating validated public controls."""
    for key in kwargs:
        if key in _REMOVED:
            hint = _REMOVED[key]
            suffix = f" Use `{hint}`." if hint else ""
            raise TypeError(f"GPTQModel.load: `{key}` was removed.{suffix}")
    if hub is not None:
        if not isinstance(hub, HubConfig):
            raise TypeError("hub must be a HubConfig or None")
        kwargs.update(hub._options())
    if remote is None:
        remote = RemoteCodeConfig()
    if not isinstance(remote, RemoteCodeConfig):
        raise TypeError("remote must be a RemoteCodeConfig or None")
    if remote.revision is not None:
        kwargs["code_revision"] = remote.revision
    kwargs["tokenizer_trust_remote_code"] = remote.tokenizer
    return remote.model
