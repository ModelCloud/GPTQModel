# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#6380: optional extras must resolve against the core Torch floor.

`torch>=2.15.0` ships CUDA 13.2 and pins the NVIDIA runtime wheels through
`cuda-toolkit[...]==13.2.2`. `[marlin-cuda]` used to require newer NVIDIA
wheels, so `gptqmodel[marlin-cuda]` was unsatisfiable. `[bitblas]` offered
0.1.0.post1, whose bundled TVM links `libnvrtc.so.12`, so it installed but
could not import on a CUDA 13-only host.

This guard replays the resolver decision offline against Torch 2.15.0's
published CUDA pins. `uv pip compile --torch-backend cu132 --extra
marlin-cuda` is the live check.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version


REPO_ROOT = Path(__file__).resolve().parents[1]

# torch 2.15.0 (`cu132`) pins these through `cuda-toolkit[...]==13.2.2`.
TORCH_215_CUDA_PINS = {
    "nvidia-cublas": "13.4.1.3",
    "nvidia-cuda-runtime": "13.2.86",
    "nvidia-cusparse": "12.7.10.12",
    "nvidia-cusolver": "12.2.0.11",
}

# The declarations this issue reported. The guard must reject them, otherwise
# it cannot detect the defect it was written for.
PRE_FIX_MARLIN_CUDA = [
    "nvidia-cuda-runtime>=13.4.92",
    "nvidia-cublas>=13.8.1.7",
    "nvidia-cusparse>=12.8.6.72",
    "nvidia-cusolver>=12.3.5.3",
]


def optional_dependencies():
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["project"]["optional-dependencies"]


def floors_accept_torch_pins(requirements):
    """True when every declared NVIDIA floor accepts Torch 2.15's pinned version."""

    floors = {}
    for raw in requirements:
        requirement = Requirement(raw)
        floors[requirement.name] = requirement.specifier
    if set(floors) != set(TORCH_215_CUDA_PINS):
        return False
    return all(
        specifier.contains(Version(TORCH_215_CUDA_PINS[name]), prereleases=True)
        for name, specifier in floors.items()
    )


def test_marlin_cuda_floors_accept_torch_215_pins():
    assert floors_accept_torch_pins(optional_dependencies()["marlin-cuda"])


def test_marlin_cuda_guard_rejects_the_pre_fix_floors():
    assert not floors_accept_torch_pins(PRE_FIX_MARLIN_CUDA)


def test_bitblas_extra_is_withdrawn():
    # No BitBLAS release supports the CUDA 13 runtime that torch>=2.15 ships.
    assert "bitblas" not in optional_dependencies()


def test_bitblas_hint_reports_the_import_failure(monkeypatch):
    from gptqmodel.nn_modules.qlinear import bitblas as bitblas_module

    monkeypatch.setattr(
        bitblas_module,
        "_BITBLAS_PROBE_REASON",
        "`import bitblas` failed: OSError: libnvrtc.so.12: cannot open shared object file",
    )

    reason = bitblas_module.bitblas_unavailable_reason()

    assert "libnvrtc.so.12" in reason
    assert "pip install bitblas" not in reason
    assert "withdrawn" in reason


def test_bitblas_hint_does_not_advertise_an_install():
    from gptqmodel.nn_modules.qlinear import bitblas as bitblas_module

    assert "pip install bitblas" not in bitblas_module.BITBLAS_INSTALL_HINT
    assert "CUDA 13" in bitblas_module.BITBLAS_INSTALL_HINT


def test_support_matrix_does_not_list_bitblas_for_linux_nvidia():
    text = (REPO_ROOT / "docs" / "support-matrix.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| 🐧 Linux | NVIDIA GPU")]
    assert rows
    assert all("BitBLAS" not in row for row in rows)
