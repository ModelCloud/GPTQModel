# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The Transformers guard seams are no-ops when Transformers is unavailable."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path


_REPO = Path(__file__).resolve().parents[1]


def _run_without_transformers(program: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_REPO), env.get("PYTHONPATH")]))
    blocker = """
import importlib.abc
import sys


class _BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None


sys.meta_path.insert(0, _BlockTransformers())
"""
    return subprocess.run(
        [sys.executable, "-c", blocker + "\n" + textwrap.dedent(program)],
        cwd=str(_REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_accelerate_isolation_is_noop_without_transformers():
    result = _run_without_transformers(
        """
        import sys

        import gptqmodel
        from gptqmodel import _accelerate_isolation as isolation

        assert not isolation.is_installed()
        isolation.install()
        isolation.install()
        assert not isolation.is_installed()
        assert not any(
            type(finder).__name__ == "_TransformersImportFinder"
            for finder in sys.meta_path
        )

        with isolation.isolated():
            assert isolation.is_isolated()
        assert not isolation.is_isolated()

        @isolation.isolate
        def scoped():
            return isolation.is_isolated()

        assert scoped()
        assert not isolation.is_isolated()
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("ISOLATION_NOOP_OK")
        """
    )
    assert result.returncode == 0 and "ISOLATION_NOOP_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_construction_guards_are_noop_without_transformers():
    result = _run_without_transformers(
        """
        import sys

        import gptqmodel
        from gptqmodel.utils import torch as torch_utils

        assert not torch_utils.model_global_state_dtype_guard_installed()
        assert not torch_utils.model_global_state_init_context_guard_installed()

        torch_utils.install_model_global_state_dtype_guard()
        torch_utils._install_local_torch_dtype_guard()
        torch_utils._install_init_context_guard()
        torch_utils._install_class_wide_patch_guards()

        assert not torch_utils.model_global_state_dtype_guard_installed()
        assert not torch_utils.model_global_state_init_context_guard_installed()
        assert not any(
            name == "transformers" or name.startswith("transformers.")
            for name in sys.modules
        )
        print("CONSTRUCTION_GUARDS_NOOP_OK")
        """
    )
    assert result.returncode == 0 and "CONSTRUCTION_GUARDS_NOOP_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
