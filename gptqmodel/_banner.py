# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path


def build_startup_banner(
    ascii_logo: str,
    *,
    gptqmodel_version: str,
    transformers_version: str | None = None,
    torch_version: str,
) -> str:
    version_rows = [
        ("GPT-QModel", gptqmodel_version),
    ]
    if transformers_version:
        version_rows.append(("Transformers", transformers_version))
    version_rows.append(("Torch", torch_version))

    label_width = max(len(label) for label, _ in version_rows)
    formatted_rows = [
        f"{label:<{label_width}} : {value}" for label, value in version_rows
    ]

    return "\n".join([ascii_logo.rstrip("\n"), *formatted_rows])


def _get_git_commit():
    """Return the ``+<commit>`` banner suffix, or "" when it is unknown."""
    from gptqmodel._build_info import resolve_commit

    commit = resolve_commit(Path(__file__).resolve().parent)
    return f"+{commit}" if commit else ""


def get_startup_banner(
    ascii_logo: str,
    *,
    gptqmodel_version: str,
    transformers_version: str | None = None,
    torch_version: str,
) -> str:
    return build_startup_banner(
        ascii_logo,
        gptqmodel_version=f"{gptqmodel_version}{_get_git_commit()}",
        transformers_version=transformers_version,
        torch_version=torch_version,
    )
