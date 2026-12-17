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
from typing import Literal

from packaging.version import InvalidVersion, Version

from .logging import get_logger


logger = get_logger(__name__)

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


#: Config-format ABI this package targets when Transformers is absent.
SUPPORTED_TRANSFORMERS_VERSION = "5.26.0"


@lru_cache
def config_format_version() -> str:
    """Transformers version used to select versioned checkpoint config files.

    Package-owned config loading works without Transformers installed, so it
    falls back to the Transformers ABI the package targets.
    """

    try:
        return transformers_version()
    except RuntimeError:
        return SUPPORTED_TRANSFORMERS_VERSION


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
def is_mlx_available() -> bool:
    return _package_available("mlx")


@lru_cache
def is_torch_available() -> bool:
    version = _torch_version()
    return version is not None and version >= Version("2.6.0")


@lru_cache
def is_torch_distributed_available() -> bool:
    if not is_torch_available():
        return False
    import torch

    return torch.distributed.is_available()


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
def is_av_available() -> bool:
    return _package_available("av")


@lru_cache
def is_cv2_available() -> bool:
    return _package_available("cv2")


@lru_cache
def is_decord_available() -> bool:
    return _package_available("decord")


@lru_cache
def is_yt_dlp_available() -> bool:
    return _package_available("yt_dlp")


@lru_cache
def is_torchvision_v2_available() -> bool:
    return is_torchvision_available()


@lru_cache
def is_rocm_platform() -> bool:
    if is_torch_available():
        import torch

        return getattr(torch, "version").hip is not None
    return False


@lru_cache
def is_torchvision_greater_or_equal(library_version: str) -> bool:
    if not is_torchvision_available():
        return False
    current = _package_version("torchvision")
    if current is None:
        return False
    try:
        return Version(current) >= Version(library_version)
    except InvalidVersion:
        return False


@lru_cache
def is_torchcodec_available() -> bool:
    return _package_available("torchcodec")


@lru_cache
def is_torchcodec_greater_or_equal(library_version: str) -> bool:
    if not is_torchcodec_available():
        return False
    current = _package_version("torchcodec")
    if current is None:
        return False
    try:
        return Version(current) >= Version(library_version)
    except InvalidVersion:
        return False


@lru_cache
def is_torchcodec_usable(decode: Literal["image", "audio", "video"]) -> bool:
    if not is_torchcodec_available():
        return False

    try:
        import torchcodec
    except Exception as error:
        while error.__cause__ is not None:
            error = error.__cause__
        logger.warning_once(
            f"torchcodec is installed but failed to load ({error}), so it will not be used. Check its requirements "
            "(e.g. a build matching the installed torch): see "
            "https://github.com/meta-pytorch/torchcodec#installing-torchcodec."
        )
        return False

    if decode != "image" and is_torchcodec_greater_or_equal("0.16") and torchcodec.ffmpeg_major_version is None:
        logger.warning_once(
            "torchcodec loaded but could not load FFmpeg, so it will not be used to decode audio or video. Install a "
            "supported FFmpeg: https://github.com/meta-pytorch/torchcodec#installing-torchcodec."
        )
        return False
    return True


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


_FLASH_ATTN_KERNEL_FALLBACK = {
    2: "kernels-community/flash-attn2",
    3: "kernels-community/vllm-flash-attn3",
    4: "kernels-community/flash-attn4",
}


def _flash_attn_kernel_fallback_available(fa_version: int) -> bool:
    repo_id = _FLASH_ATTN_KERNEL_FALLBACK.get(fa_version)
    if repo_id is None or not _package_available("kernels"):
        return False
    try:
        from kernels import get_kernel

        get_kernel(repo_id)
    except Exception:
        return False
    return True


@lru_cache
def is_flash_attn_2_available(kernels_fallback_ok: bool = False) -> bool:
    """Whether a supported flash-attn 2 package is installed on an accelerator."""
    available = False
    if _package_available("flash_attn"):
        version = _package_version("flash_attn")
        if version is not None:
            try:
                if Version(version) >= Version("2.3.3"):
                    import torch

                    for backend in ("cuda", "mlu", "musa"):
                        device = getattr(torch, backend, None)
                        is_available = getattr(device, "is_available", None)
                        if callable(is_available) and is_available():
                            available = True
                            break
            except InvalidVersion:
                available = False
    return available or (kernels_fallback_ok and _flash_attn_kernel_fallback_available(2))


@lru_cache
def is_flash_attn_3_available(kernels_fallback_ok: bool = False) -> bool:
    """Whether FlashAttention 3 is installed on a CUDA accelerator."""
    available = False
    if _package_available("flash_attn_interface"):
        import torch

        available = torch.cuda.is_available()
    return available or (kernels_fallback_ok and _flash_attn_kernel_fallback_available(3))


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
def is_hqq_available(min_version: str = "0.2.1") -> bool:
    raw = _package_version("hqq")
    if raw is None:
        return False
    try:
        return Version(raw) >= Version(min_version)
    except InvalidVersion:
        return False


@lru_cache
def is_optimum_quanto_available() -> bool:
    return _package_available("optimum") and _package_available("optimum.quanto")


@lru_cache
def is_quanto_greater(library_version: str, accept_dev: bool = False) -> bool:
    if not is_optimum_quanto_available():
        return False
    raw = _package_version("optimum.quanto")
    if raw is None:
        return False
    try:
        current = Version(raw)
        if accept_dev:
            current = Version(current.base_version)
        return current > Version(library_version)
    except InvalidVersion:
        return False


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


@lru_cache
def is_protobuf_available() -> bool:
    return _package_available("google") and _package_available("google.protobuf")


@lru_cache
def is_tokenizers_available() -> bool:
    return _package_available("tokenizers")


@lru_cache
def is_jinja_available() -> bool:
    return _package_available("jinja2")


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
    "torchcodec": (
        "{0} requires the torchcodec library but it was not found in your environment. Please install it and restart your\n"
        "runtime.\n"
    ),
    "yt_dlp": (
        "{0} requires the yt_dlp library but it was not found in your environment. Please install it and restart your\n"
        "runtime.\n"
    ),
    "av": (
        "{0} requires the PyAV library but it was not found in your environment. Please install it and restart your\n"
        "runtime.\n"
    ),
    "cv2": (
        "{0} requires the OpenCV library but it was not found in your environment. Please install it and restart your\n"
        "runtime.\n"
    ),
    "decord": (
        "{0} requires the Decord library but it was not found in your environment. Please install it and restart your\n"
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
    "torchcodec": is_torchcodec_available,
    "yt_dlp": is_yt_dlp_available,
    "av": is_av_available,
    "cv2": is_cv2_available,
    "decord": is_decord_available,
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
    "is_av_available",
    "is_cv2_available",
    "is_decord_available",
    "is_flash_attn_2_available",
    "is_flash_attn_3_available",
    "is_hqq_available",
    "is_jinja_available",
    "is_mistral_common_available",
    "is_mlx_available",
    "is_num2words_available",
    "is_optimum_quanto_available",
    "is_protobuf_available",
    "is_quanto_greater",
    "is_rocm_platform",
    "is_soundfile_available",
    "is_timm_available",
    "is_tokenizers_available",
    "is_torch_available",
    "is_torch_distributed_available",
    "is_torch_flex_attn_available",
    "is_torch_greater_or_equal",
    "is_torch_less_or_equal",
    "is_torchcodec_available",
    "is_torchcodec_greater_or_equal",
    "is_torchcodec_usable",
    "is_torch_xpu_available",
    "is_torchaudio_available",
    "is_torchdynamo_exporting",
    "is_torchvision_available",
    "is_torchvision_greater_or_equal",
    "is_torchvision_v2_available",
    "is_yt_dlp_available",
    "config_format_version",
    "transformers_version",
    "is_vision_available",
    "requires",
    "requires_backends",
]
