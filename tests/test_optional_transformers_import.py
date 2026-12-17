# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package imports and exposes basic APIs without Transformers installed."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def _write_package_owned_config(path: Path) -> Path:
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "brumby",
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "chunk_size": 3,
            }
        )
    )
    return path


def _run(program: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program)],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_gptqmodel_imports_without_transformers():
    result = _run(
        """
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {fullname}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        import gptqmodel
        from gptqmodel import BaseQuantizeConfig, GPTQConfig, GPTQModel
        from gptqmodel._accelerate_isolation import is_installed
        from gptqmodel.models.ports.runtime import (
            ContinuousBatchingConfig,
            PreTrainedTokenizerBase,
            PythonBackend,
            TokenizersBackend,
        )

        assert not is_installed()
        assert GPTQConfig(bits=4, group_size=128).bits == 4
        assert BaseQuantizeConfig is not None and GPTQModel is not None
        assert issubclass(PythonBackend, PreTrainedTokenizerBase)
        assert issubclass(TokenizersBackend, PreTrainedTokenizerBase)
        assert ContinuousBatchingConfig is not None
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("WITHOUT_TRANSFORMERS_OK")
        """
    )
    assert result.returncode == 0 and "WITHOUT_TRANSFORMERS_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_accelerate_isolation_installs_when_transformers_is_available():
    result = _run(
        """
        import gptqmodel
        import transformers.utils as tf_utils
        from gptqmodel import _accelerate_isolation as isolation

        assert isolation.is_installed()
        assert tf_utils.is_accelerate_available.__module__ == "gptqmodel._accelerate_isolation"

        isolation.install()  # idempotent
        assert isolation.is_installed()
        with isolation.isolated():
            assert isolation.is_isolated()
        print("ISOLATION_INSTALLED_OK")
        """
    )
    assert result.returncode == 0 and "ISOLATION_INSTALLED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_native_transformers_probes_degrade_without_transformers(tmp_path):
    checkpoint = _write_package_owned_config(tmp_path / "brumby")
    result = _run(
        f"""
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.models.local import local_model_loader
        from gptqmodel.utils import hf

        assert hf.is_transformers_native_config_type("llama") is False
        assert hf.is_transformers_native_config_type("minicpmv") is False
        assert hf._detect_native_transformers_causallm_support({str(checkpoint)!r}) == (
            False,
            "brumby",
            None,
        )
        assert hf.has_native_transformers_causallm_support({str(checkpoint)!r}) is False
        assert hf.has_native_transformers_model_support(
            {str(checkpoint)!r}, local_model_loader("brumby")
        ) is True
        assert hf.has_native_transformers_model_support({str(checkpoint)!r}, object()) is False
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("PROBES_DEGRADED_OK")
        """
    )
    assert result.returncode == 0 and "PROBES_DEGRADED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )


def test_package_owned_config_loads_without_transformers(tmp_path):
    checkpoint = _write_package_owned_config(tmp_path / "brumby")
    result = _run(
        f"""
        import importlib.abc
        import sys

        class BlockTransformers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "transformers" or fullname.startswith("transformers."):
                    raise ImportError(f"blocked {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTransformers())

        from gptqmodel.utils.hf import load_model_config, resolve_trust_remote_code

        assert resolve_trust_remote_code({str(checkpoint)!r}, trust_remote_code=True) is False
        config = load_model_config({str(checkpoint)!r})
        assert type(config).__name__ == "BrumbyConfig"
        assert config.model_type == "brumby"
        assert not any(
            name == "transformers" or name.startswith("transformers.") for name in sys.modules
        )
        print("PACKAGE_CONFIG_LOADED_OK")
        """
    )
    assert result.returncode == 0 and "PACKAGE_CONFIG_LOADED_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
