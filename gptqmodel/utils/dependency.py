# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Version guards for optional runtime dependencies."""

from __future__ import annotations

from types import ModuleType

from packaging.version import InvalidVersion, Version


_MIN_TIMM_VERSION = Version("1.0.22")


def require_timm_version() -> ModuleType:
    """Load timm and enforce the media extra's floor before using its vision APIs."""

    requirement = f"timm>={_MIN_TIMM_VERSION}"
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            f"GPT-QModel media ports require {requirement}. "
            "Install with `pip install 'gptqmodel[media]'` using a torchvision build "
            "compatible with your PyTorch installation."
        ) from exc

    installed = getattr(timm, "__version__", None)
    try:
        if Version(str(installed)) >= _MIN_TIMM_VERSION:
            return timm
    except InvalidVersion:
        found = f"the imported timm reports an invalid or missing version ({installed!r})"
    else:
        found = f"timm {installed} is installed"
    raise ImportError(
        f"GPT-QModel media ports require {requirement}, but {found}. "
        f"Upgrade with `pip install --upgrade '{requirement}'` or reinstall with "
        "`pip install --upgrade 'gptqmodel[media]'`."
    )
