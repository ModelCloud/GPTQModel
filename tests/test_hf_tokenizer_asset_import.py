# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from pathlib import Path


def test_hf_tokenizer_assets_import_without_transformers():
    script = """
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise AssertionError(f"Transformers import attempted: {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())
from gptqmodel_torch.tokenization import _hf_assets
assert callable(_hf_assets.load_provider)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
