# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The Paro benchmark helpers must import on hosts without Triton.

``gptqmodel.utils.paro_benchmark`` also owns CPU-only helpers
(``make_paro_config``, calibration tokenization). It used to import
``ParoTritonLinear`` at module scope, so on a CPU-only host every importer,
including the Paro unit tests, crashed with ``No module named 'triton'``.
"""

import subprocess
import sys
import time

import pytest


# The child imports ``gptqmodel`` (torch + transformers), which needs ~765 MiB
# peak RSS and 7-13 s on an idle host. Under ``pytest -n 8`` eight of these can
# run concurrently, so this bound is a safety net against a hung child rather
# than a performance assertion.
_CHILD_TIMEOUT_S = 600


def test_paro_benchmark_imports_when_triton_is_unavailable():
    # ``sys.modules[name] = None`` makes ``import name`` raise ImportError,
    # which reproduces a Triton-less host even where Triton is installed.
    code = (
        "import sys\n"
        "sys.modules['triton'] = None\n"
        "sys.modules['triton.language'] = None\n"
        "from gptqmodel.utils.paro_benchmark import make_paro_config, _tokenize_calibration_sample\n"
        "assert callable(make_paro_config) and callable(_tokenize_calibration_sample)\n"
    )
    started = time.monotonic()
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=_CHILD_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"importing gptqmodel.utils.paro_benchmark did not finish within "
            f"{_CHILD_TIMEOUT_S}s; this is a hung child, not a Triton problem\n{exc}"
        )
    elapsed = time.monotonic() - started
    if result.returncode == 0:
        return
    if result.returncode < 0:
        # Killed by a signal, so the child never got to report anything: a bare
        # ``assert returncode == 0`` here prints an empty message. The common
        # cause in a parallel job is SIGKILL from the OOM killer, because the
        # torch import needs ~765 MiB per child.
        pytest.fail(
            f"import child was killed by signal {-result.returncode} after "
            f"{elapsed:.1f}s, before it could report a Triton error. This is an "
            f"environment failure (likely the OOM killer under parallel test "
            f"execution), not a defect in gptqmodel.utils.paro_benchmark.\n"
            f"stderr:\n{result.stderr[-4000:]}"
        )
    pytest.fail(
        f"import child exited with {result.returncode} after {elapsed:.1f}s\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
