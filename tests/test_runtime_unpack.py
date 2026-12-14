# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The ports take ``Unpack`` from the runtime package, not the framework."""

import subprocess
import typing
from pathlib import Path

from gptqmodel.models.ports.runtime import Unpack


def test_unpack_is_typing_unpack():
    assert Unpack is typing.Unpack


def test_no_modeling_module_imports_unpack_from_the_framework():
    """Modeling code must take ``Unpack`` from the package.

    The vendored image/video processors still import it from the framework: they
    are generated files covered by recorded vendor patches, so migrating them is
    a separate, patch-recording change.
    """
    result = subprocess.run(
        ["git", "grep", "-l", "from transformers.processing_utils import .*Unpack", "--", "gptqmodel"],
        capture_output=True,
        text=True,
    )
    offenders = [
        line
        for line in result.stdout.splitlines()
        if Path(line.split(":", 1)[0]).name.startswith("modeling_")
    ]
    assert not offenders, offenders


def test_unpack_is_usable_as_a_typing_construct():
    class _Kwargs(typing.TypedDict, total=False):
        hidden: int

    def forward(**kwargs: Unpack[_Kwargs]) -> dict:
        return kwargs

    assert forward(hidden=1) == {"hidden": 1}
