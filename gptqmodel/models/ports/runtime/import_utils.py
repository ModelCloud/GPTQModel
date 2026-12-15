# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned optional-dependency checks for the modeling ports.

Ports used the framework's availability helpers to guard optional imports.
These checks only inspect the installed environment, so the package owns them
and modeling code no longer imports ``transformers.utils.import_utils``.
"""

from __future__ import annotations

import functools
import importlib
import importlib.metadata
import importlib.util
from functools import lru_cache

from packaging.version import InvalidVersion, Version


_MISTRAL_COMMON_MIN_VERSION = "1.11.5"


def _package_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _package_version(name: str) -> str | None:
    if not _package_available(name):
        return None
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        try:
            return getattr(importlib.import_module(name), "__version__", None)
        except ImportError:
            return None


@lru_cache
def transformers_version() -> str:
    """Return the installed Transformers version for config-format cutoffs."""

    version = _package_version("transformers")
    if version is None:
        raise RuntimeError("Transformers is not installed")
    return version


@lru_cache
def _torch_version() -> Version | None:
    raw = _package_version("torch")
    if raw is None:
        return None
    try:
        return Version(raw)
    except InvalidVersion:
        return None


@lru_cache
def is_torch_available() -> bool:
    version = _torch_version()
    return version is not None and version >= Version("2.6.0")


@lru_cache
def is_vision_available() -> bool:
    try:
        import PIL.Image  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache
def is_torchvision_available() -> bool:
    return is_vision_available() and is_torch_available() and _package_available("torchvision")


@lru_cache
def is_torchvision_v2_available() -> bool:
    return is_torchvision_available()


@lru_cache
def is_torch_xpu_available(check_device: bool = False) -> bool:
    if not is_torch_available():
        return False
    import torch

    if check_device:
        try:
            _ = torch.xpu.device_count()
            return torch.xpu.is_available()
        except RuntimeError:
            return False
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def _current_accelerator_type() -> str | None:
    try:
        import torch

        device = torch.accelerator.current_accelerator()
    except (AttributeError, RuntimeError):
        return None
    return None if device is None else device.type


@lru_cache
def is_torch_flex_attn_available() -> bool:
    return is_torch_available() and _current_accelerator_type() != "tpu"


@lru_cache
def is_flash_attn_2_available() -> bool:
    """Whether a supported flash-attn 2 package is installed on an accelerator."""
    if not _package_available("flash_attn"):
        return False
    version = _package_version("flash_attn")
    if version is None:
        return False
    try:
        if Version(version) < Version("2.3.3"):
            return False
    except InvalidVersion:
        return False
    import torch

    for backend in ("cuda", "mlu", "musa"):
        device = getattr(torch, backend, None)
        is_available = getattr(device, "is_available", None)
        if callable(is_available) and is_available():
            return True
    return False


def is_torchdynamo_exporting() -> bool:
    try:
        import torch

        return torch.compiler.is_exporting()
    except Exception:
        return False


def _compare_torch(library_version: str, accept_dev: bool) -> tuple[Version, Version] | None:
    if not is_torch_available():
        return None
    current = _torch_version()
    if current is None:
        return None
    if accept_dev:
        current = Version(current.base_version)
    return current, Version(library_version)


@lru_cache
def is_torch_greater_or_equal(library_version: str, accept_dev: bool = False) -> bool:
    compared = _compare_torch(library_version, accept_dev)
    return False if compared is None else compared[0] >= compared[1]


@lru_cache
def is_torch_less_or_equal(library_version: str, accept_dev: bool = False) -> bool:
    compared = _compare_torch(library_version, accept_dev)
    return False if compared is None else compared[0] <= compared[1]


@lru_cache
def is_timm_available() -> bool:
    return (
        is_vision_available()
        and is_torchvision_available()
        and is_torch_available()
        and _package_available("timm")
    )


@lru_cache
def is_mistral_common_available(min_version: str = _MISTRAL_COMMON_MIN_VERSION) -> bool:
    raw = _package_version("mistral_common")
    if raw is None or not is_vision_available():
        return False
    try:
        return Version(raw) >= Version(min_version)
    except InvalidVersion:
        return False


@lru_cache
def is_num2words_available() -> bool:
    return _package_available("num2words")


@lru_cache
def is_soundfile_available() -> bool:
    return _package_available("soundfile")


@lru_cache
def is_torchaudio_available() -> bool:
    return _package_available("torchaudio")


_BACKEND_MESSAGES = {
    "torch": (
        "{0} requires PyTorch >= 2.6, but PyTorch was not found or an older version is installed.\n"
        "Please install or upgrade PyTorch by following the instructions on the installation page:\n"
        "https://pytorch.org/get-started/locally/\n"
        "Please note that you may need to restart your runtime after installation.\n"
    ),
    "vision": (
        "{0} requires the PIL library but it was not found in your environment. You can install it with pip:\n"
        "`pip install pillow`. Please note that you may need to restart your runtime after installation.\n"
    ),
    "torchvision": (
        "{0} requires the Torchvision library but it was not found in your environment. Check out the instructions on the\n"
        "installation page: https://pytorch.org/get-started/locally/ and follow the ones that match your environment.\n"
        "Please note that you may need to restart your runtime after installation.\n"
    ),
    "timm": (
        "{0} requires the timm library but it was not found in your environment. You can install it with pip:\n"
        "`pip install timm`. Please note that you may need to restart your runtime after installation.\n"
    ),
    "mistral-common": (
        "{0} requires the mistral-common library but it was not found in your environment. "
        "You can install it with pip: `pip install mistral-common`. "
        "Please note that you may need to restart your runtime after installation.\n"
    ),
    "sentencepiece": (
        "{0} requires the SentencePiece library but it was not found in your environment. Check out the instructions on the\n"
        "installation page of its repo: https://github.com/google/sentencepiece#installation and follow the ones\n"
        "that match your environment. Please note that you may need to restart your runtime after installation.\n"
    ),
    "torchaudio": (
        "{0} requires the torchaudio library but it was not found in your environment. Please install it and restart your\n"
        "runtime.\n"
    ),
}

_BACKENDS = {
    "torch": is_torch_available,
    "vision": is_vision_available,
    "torchvision": is_torchvision_available,
    "timm": is_timm_available,
    "mistral-common": is_mistral_common_available,
    "sentencepiece": lambda: _package_available("sentencepiece"),
    "torchaudio": is_torchaudio_available,
}


def requires_backends(obj, backends) -> None:
    if not isinstance(backends, (list, tuple)):
        backends = [backends]

    name = obj.__name__ if hasattr(obj, "__name__") else obj.__class__.__name__
    failed = []
    for backend in backends:
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend: {backend}")
        if not _BACKENDS[backend]():
            failed.append(_BACKEND_MESSAGES[backend].format(name))

    if failed:
        raise ImportError("".join(failed))


def requires(*, backends=()):
    if not isinstance(backends, (tuple, list)):
        raise TypeError("Backends should be a tuple or list.")
    backends = tuple(backends)
    for backend in backends:
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend: {backend}")

    def inner_fn(fun):
        if isinstance(fun, type):
            fun.__backends = backends
            return fun

        @functools.wraps(fun)
        def wrapper(*args, **kwargs):
            requires_backends(fun, backends)
            return fun(*args, **kwargs)

        wrapper.__backends = backends
        return wrapper

    return inner_fn


__all__ = [
    "is_flash_attn_2_available",
    "is_mistral_common_available",
    "is_num2words_available",
    "is_soundfile_available",
    "is_timm_available",
    "is_torch_available",
    "is_torch_flex_attn_available",
    "is_torch_greater_or_equal",
    "is_torch_less_or_equal",
    "is_torch_xpu_available",
    "is_torchaudio_available",
    "is_torchdynamo_exporting",
    "is_torchvision_available",
    "is_torchvision_v2_available",
    "transformers_version",
    "is_vision_available",
    "requires",
    "requires_backends",
]
