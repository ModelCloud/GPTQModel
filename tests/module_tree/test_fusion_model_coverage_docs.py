# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The checked-in fusion coverage page must match its generator."""

from pathlib import Path

from scripts.generate_fusion_coverage import DOC, render


def test_fusion_model_coverage_matches_generator():
    assert DOC.read_text() == render(), (
        f"{DOC.relative_to(Path.cwd()) if DOC.is_relative_to(Path.cwd()) else DOC} is stale; "
        "run scripts/generate_fusion_coverage.py"
    )
