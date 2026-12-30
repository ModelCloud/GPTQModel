# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Loading model definitions must not initialize optional kernel modules."""

import os
import subprocess
import sys
from pathlib import Path


def test_model_registration_defers_triton_backends():
    # Torch can independently load Triton for its own compiler.
    code = """
import sys
import gptqmodel
from gptqmodel.models.ports.inkling2_loop import experts
from gptqmodel.models.ports.jet_nemotron import modeling_jet_nemotron
from gptqmodel.utils import engram

eager = set(sys.modules).intersection({
    "gptqmodel.utils.triton_jit",
    "gptqmodel.utils.sealkv_cuda",
    "gptqmodel.utils.nvfp4_triton",
})
assert not eager, sorted(eager)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
