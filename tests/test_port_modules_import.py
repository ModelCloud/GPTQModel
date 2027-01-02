# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every module under `gptqmodel.models.ports` and `gptqmodel_torch` imports.

A port module that cannot be imported breaks every caller that reaches it, yet
nothing else notices: a loader resolves only its own classes, and a re-export
shim may have no in-repo caller at all. Three such breaks shipped together:
a shim re-exporting a helper that had moved to Tokenicer, vendored processors
reading `PILImageResampling` in a class body behind an `is_vision_available()`
guard, and processor class defaults on a `None` enum.

A module may fail only on a missing optional dependency: a
`ModuleNotFoundError` for a package from an optional extra that is really not
installed, or an `ImportError` that carries the `pip install 'gptqmodel[...]'`
hint. Anything else (a missing name, `AttributeError`, `NameError`) fails.

CUDA-only modules (NVRTC kernels) need `cuda.bindings`, which no extra
declares: the CUDA builds of torch depend on `cuda-bindings`, the CPU builds do
not. Those modules may fail on a missing `cuda` only when the installed torch
does not declare it; a CUDA torch without it is a broken install and fails.
"""

import os
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("gptqmodel.models.ports", "gptqmodel_torch")

# Import root -> (extra, distribution). Each must be optional, never core.
OPTIONAL_IMPORT_ROOTS = {
    "PIL": ("media", "pillow"),
    "torchvision": ("media", "torchvision"),
    "einops": ("media", "einops"),
    "mlx": ("mlx", "mlx"),
}
# Import root -> distribution that the CUDA builds of torch require.
TORCH_BUILD_IMPORT_ROOTS = {
    "cuda": "cuda-bindings",
}
MEDIA_ROOTS = ",".join(root for root, (extra, _dist) in OPTIONAL_IMPORT_ROOTS.items() if extra == "media")

_SCAN = """
import importlib
import importlib.abc
import importlib.util
import pkgutil
import sys

blocked = {name for name in sys.argv[1].split(",") if name}
optional = set(sys.argv[2].split(","))
packages = sys.argv[3].split(",")
torch_build = dict(item.split("=", 1) for item in sys.argv[4].split(",") if item)

if blocked:
    original_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            return None
        return original_find_spec(name, *args, **kwargs)

    class Missing(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split(".")[0]
            if root in blocked:
                raise ModuleNotFoundError(f"No module named {root!r}", name=root)

    importlib.util.find_spec = find_spec
    sys.meta_path.insert(0, Missing())


def absent(root):
    return root in blocked or importlib.util.find_spec(root) is None


def torch_requires(dist):
    from importlib.metadata import requires

    from packaging.requirements import Requirement

    for line in requires("torch") or []:
        req = Requirement(line)
        if req.name.lower() == dist and (req.marker is None or req.marker.evaluate({"extra": ""})):
            return True
    return False


def allowed_missing(root):
    if root in optional:
        return absent(root)
    if root in torch_build:
        return absent(root) and not torch_requires(torch_build[root])
    return False


count, failures = 0, []
for package in packages:
    module = importlib.import_module(package)
    for info in pkgutil.walk_packages(module.__path__, package + ".", onerror=lambda name: None):
        count += 1
        try:
            importlib.import_module(info.name)
        except ModuleNotFoundError as exc:
            root = (exc.name or "").split(".")[0]
            if not allowed_missing(root):
                failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
        except ImportError as exc:
            if "pip install 'gptqmodel[" not in str(exc):
                failures.append(f"{info.name}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            failures.append(f"{info.name}: {type(exc).__name__}: {exc}")

assert count > 2000, count
assert not failures, "\\n".join(failures)
"""


def test_optional_import_roots_are_optional_extras():
    core = {
        Requirement(line.strip()).name.lower()
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    for root, (extra, dist) in OPTIONAL_IMPORT_ROOTS.items():
        assert dist not in core, f"{dist} ({root}) is a core requirement; it cannot be an allowed import failure"
        declared = {Requirement(item).name.lower() for item in extras[extra]}
        assert dist in declared, f"{dist} ({root}) is not declared in the `{extra}` extra"


def _scan(blocked):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    return subprocess.run(
        [
            sys.executable, "-s", "-c", textwrap.dedent(_SCAN), blocked, ",".join(OPTIONAL_IMPORT_ROOTS),
            ",".join(PACKAGES), ",".join(f"{root}={dist}" for root, dist in TORCH_BUILD_IMPORT_ROOTS.items()),
        ],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=600,
    )


def _torch_requires(dist):
    from importlib.metadata import requires

    for line in requires("torch") or []:
        req = Requirement(line)
        if req.name.lower() == dist and (req.marker is None or req.marker.evaluate({"extra": ""})):
            return True
    return False


@pytest.mark.parametrize("blocked", ["", MEDIA_ROOTS, "triton", "timm"],
                         ids=["installed", "without-media", "without-triton", "without-timm"])
def test_every_port_module_imports(blocked):
    result = _scan(blocked)
    assert result.returncode == 0, result.stderr[-6000:]


def test_cuda_torch_without_cuda_bindings_is_reported():
    # The `cuda` allowance covers CPU torch builds only. A CUDA torch declares
    # `cuda-bindings`, so its absence there is a broken install and must fail.
    if not _torch_requires("cuda-bindings"):
        pytest.skip("this torch build does not declare cuda-bindings")
    result = _scan("cuda")
    assert result.returncode != 0
    assert "gptqmodel_torch._nvrtc: ModuleNotFoundError" in result.stderr, result.stderr[-3000:]
