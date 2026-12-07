# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Version guards for optional runtime dependencies."""

from __future__ import annotations

from packaging.version import InvalidVersion, Version


def require_timm_version(minimum: str = "1.0.22") -> None:
    """Reject ``timm`` releases that cannot build a ViT on the meta device.

    ``timm`` 1.0.20 and older compute the drop-path rates with ``Tensor.item()``
    while constructing a vision transformer. Under ``build_shell_model``'s
    ``init_empty_weights`` that raises ``RuntimeError: Tensor.item() cannot be
    called on meta tensors`` before any checkpoint tensor is read. 1.0.21 moved
    the calculation to ``calculate_drop_path_rates``. The ``media`` extra
    already declares 1.0.22 as its floor; this guard enforces it.
    """

    import timm

    installed = getattr(timm, "__version__", None)
    if installed is None:
        return
    try:
        if Version(installed) >= Version(minimum):
            return
    except InvalidVersion:
        return
    raise ImportError(
        f"GPT-QModel media ports require timm>={minimum}, but timm {installed} is installed. "
        f"Upgrade with `pip install --upgrade 'timm>={minimum}'` or reinstall "
        "`pip install --upgrade 'gptqmodel[media]'`."
    )
