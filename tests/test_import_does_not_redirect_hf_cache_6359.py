# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Regression for #6359: ``import gptqmodel`` must not move the HF cache.

``tokenicer>=0.0.21`` ``os.environ.setdefault``s ``HF_HOME``,
``HF_HUB_CACHE``, ``TRANSFORMERS_CACHE`` and ``HF_MODULES_CACHE`` to
``/tmp/tokenicer_hf_home`` when its package is imported, and
``gptqmodel/models/base.py`` imports it. ``datasets`` then prepares datasets
under ``/tmp`` (failing with ``HF_HUB_OFFLINE=1``), and every child process
inherits the redirected hub cache and token path.

Every case runs in a fresh interpreter because the mutation is process-global.
``HOME`` is redirected to a temporary directory and the inherited HF variables
are scrubbed, so the assertions compare against the interpreter's own
pre-import ``huggingface_hub.constants`` defaults rather than the host cache.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = [pytest.mark.cpu]

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENICER_HF_HOME = Path("/tmp/tokenicer_hf_home")
HF_CACHE_ENV_VARS = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_MODULES_CACHE")
# Legacy aliases and the derived cache variables change the defaults that the
# assertions reconstruct, so the probe must not inherit them either.
SCRUBBED_ENV_VARS = (
    *HF_CACHE_ENV_VARS,
    "XDG_CACHE_HOME",
    "HUGGINGFACE_HUB_CACHE",
    "HUGGINGFACE_ASSETS_CACHE",
    "HF_DATASETS_CACHE",
    "HF_TOKEN",
    "HF_TOKEN_PATH",
)

_PROBE = r"""
import json
import os
import subprocess
import sys
from pathlib import Path

VARS = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_MODULES_CACHE")


def snapshot():
    return {name: os.environ.get(name) for name in VARS}


# Import the constants first: this is what the interpreter would use without
# GPT-QModel, and it keeps the expected values independent of the fix.
import huggingface_hub.constants as hf_constants

before = snapshot()
hf_home_before = str(hf_constants.HF_HOME)
hub_cache_before = str(hf_constants.HF_HUB_CACHE)
token_path_before = str(hf_constants.HF_TOKEN_PATH)

import gptqmodel  # noqa: F401 - the import under test

after = snapshot()
from gptqmodel.models.ports.native.llama.tokenization_llama import LlamaTokenizer
from gptqmodel.utils.hf import load_hf_tokenizer
from tokenicer.equivalence import transformers_class_name

tokenizer = LlamaTokenizer(vocab={"<unk>": 0, "<s>": 1, "</s>": 2, "x": 3}, merges=[], add_prefix_space=False)
loaded = load_hf_tokenizer(tokenizer)
assert transformers_class_name(type(loaded)) == "LlamaTokenizer"
assert loaded("x", add_special_tokens=False).input_ids == [3]
after_tokenizer = snapshot()

from datashoal import hub as datashoal_hub

child_code = '''
import json
import os
import huggingface_hub.constants as constants

print(json.dumps({
    "env": {name: os.environ.get(name) for name in %r},
    "hub_cache": str(constants.HF_HUB_CACHE),
    "token_path": str(constants.HF_TOKEN_PATH),
}))
''' % (VARS,)

child = subprocess.run([sys.executable, "-c", child_code], capture_output=True, text=True)

Path(sys.argv[1]).write_text(json.dumps({
    "before": before,
    "after": after,
    "after_tokenizer": after_tokenizer,
    "hf_home_before": hf_home_before,
    "hub_cache_before": hub_cache_before,
    "token_path_before": token_path_before,
    "parent_hub_cache_after": str(hf_constants.HF_HUB_CACHE),
    "datasets_cache": str(Path(os.environ.get("HF_DATASETS_CACHE", datashoal_hub._home() / "datasets"))),
    "child": json.loads(child.stdout) if child.returncode == 0 else None,
    "child_rc": child.returncode,
    "child_stderr": child.stderr[-2000:],
}))
"""

# A tokenicer that reproduces 0.0.21's import-time mutation and then fails. The
# restore must run in ``finally``; otherwise the redirect leaks even though the
# import itself failed.
_FAILING_TOKENICER = r"""
import os

os.environ.setdefault("HF_HOME", "/tmp/tokenicer_hf_home")
os.environ.setdefault("HF_HUB_CACHE", "/tmp/tokenicer_hf_home/hub")
os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/tokenicer_hf_home/hub")
os.environ.setdefault("HF_MODULES_CACHE", "/tmp/tokenicer_hf_home/modules")
raise ImportError("simulated tokenicer import failure")
"""

_FAILING_IMPORT_PROBE = r"""
import json
import os
import sys
from pathlib import Path

VARS = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_MODULES_CACHE")

try:
    import gptqmodel  # noqa: F401
except ImportError as exc:
    error = str(exc)
else:
    error = None

Path(sys.argv[1]).write_text(json.dumps({
    "error": error,
    "after": {name: os.environ.get(name) for name in VARS},
}))
"""


def _probe_env(home: Path, **overrides: str) -> dict[str, str]:
    env = {name: value for name, value in os.environ.items() if name not in SCRUBBED_ENV_VARS}
    env.update(
        {
            "HOME": str(home),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }
    )
    env.update(overrides)
    pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + pythonpath if pythonpath else "")
    return env


def _run_probe(tmp_path: Path, code: str, env: dict[str, str], name: str) -> dict:
    result_file = tmp_path / f"{name}.json"
    proc = subprocess.run(
        [sys.executable, "-c", code, str(result_file)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result_file.exists(), (
        f"probe did not produce a result (rc={proc.returncode})\n"
        f"stdout tail:\n{proc.stdout[-4000:]}\nstderr tail:\n{proc.stderr[-4000:]}"
    )
    return json.loads(result_file.read_text())


def _assert_not_tokenicer_tmp(path: str) -> None:
    assert not Path(path).is_relative_to(TOKENICER_HF_HOME), f"{path} points into {TOKENICER_HF_HOME}"


def test_import_leaves_unset_hf_cache_variables_unset(tmp_path):
    payload = _run_probe(tmp_path, _PROBE, _probe_env(tmp_path / "home"), "unset")

    assert payload["before"] == dict.fromkeys(HF_CACHE_ENV_VARS)
    assert payload["after"] == dict.fromkeys(HF_CACHE_ENV_VARS)
    assert payload["after_tokenizer"] == payload["before"]
    # The constants read before the import stay the caller's constants.
    assert payload["parent_hub_cache_after"] == payload["hub_cache_before"]


def test_explicit_hf_home_is_preserved(tmp_path):
    custom_home = tmp_path / "custom-hf-home"
    payload = _run_probe(
        tmp_path, _PROBE, _probe_env(tmp_path / "home", HF_HOME=str(custom_home)), "explicit-home"
    )

    assert payload["after"] == {"HF_HOME": str(custom_home), "HF_HUB_CACHE": None,
                                "TRANSFORMERS_CACHE": None, "HF_MODULES_CACHE": None}
    assert payload["after_tokenizer"] == payload["before"]
    assert Path(payload["datasets_cache"]) == custom_home / "datasets"


def test_explicit_hf_hub_cache_is_preserved_while_derived_variables_are_removed(tmp_path):
    custom_hub = tmp_path / "custom-hub"
    payload = _run_probe(
        tmp_path, _PROBE, _probe_env(tmp_path / "home", HF_HUB_CACHE=str(custom_hub)), "explicit-hub"
    )

    assert payload["after"] == {"HF_HOME": None, "HF_HUB_CACHE": str(custom_hub),
                                "TRANSFORMERS_CACHE": None, "HF_MODULES_CACHE": None}
    assert payload["after_tokenizer"] == payload["before"]
    assert Path(payload["datasets_cache"]) == Path(payload["hf_home_before"]) / "datasets"


def test_child_process_inherits_the_callers_cache_and_token_path(tmp_path):
    payload = _run_probe(tmp_path, _PROBE, _probe_env(tmp_path / "home"), "child")

    assert payload["child_rc"] == 0, payload["child_stderr"]
    child = payload["child"]
    assert child["env"] == payload["after"] == dict.fromkeys(HF_CACHE_ENV_VARS)
    assert child["hub_cache"] == payload["hub_cache_before"]
    assert child["token_path"] == payload["token_path_before"]
    assert not child["hub_cache"].startswith(str(TOKENICER_HF_HOME))
    assert not child["token_path"].startswith(str(TOKENICER_HF_HOME))


def test_datasets_cache_is_not_redirected_into_tmp(tmp_path):
    payload = _run_probe(tmp_path, _PROBE, _probe_env(tmp_path / "home"), "datasets")

    datasets_cache = payload["datasets_cache"]
    assert Path(datasets_cache) == Path(payload["hf_home_before"]) / "datasets"
    _assert_not_tokenicer_tmp(datasets_cache)


def test_failed_tokenicer_import_does_not_leak_the_redirect(tmp_path):
    fake_package = tmp_path / "fake" / "tokenicer"
    fake_package.mkdir(parents=True)
    (fake_package / "__init__.py").write_text(_FAILING_TOKENICER)

    env = _probe_env(tmp_path / "home")
    env["PYTHONPATH"] = str(fake_package.parent) + os.pathsep + env["PYTHONPATH"]
    payload = _run_probe(tmp_path, _FAILING_IMPORT_PROBE, env, "failed-import")

    assert payload["error"] == "simulated tokenicer import failure"
    assert payload["after"] == dict.fromkeys(HF_CACHE_ENV_VARS)
