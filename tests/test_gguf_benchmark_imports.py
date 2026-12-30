# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path


def test_gguf_cpu_benchmarks_skip_triton():
    script = """
import sys
import torch
sys.modules["gptqmodel.nn_modules.qlinear.gguf_triton"] = None
from scripts import benchmark_gguf_cpp_vs_torch as cpp
from scripts import benchmark_gguf_fused_ab as fused

case = cpp.BenchCase("cpu", "q4_k_m", 256, 32, 2)
cpp._build_modules(case, cuda=False)
fused._run_case(fused.BenchCase("cpu", "q4_k_m", 256, 32, 2),
                dtype=torch.float32, device="cpu", trials=1, warmup=0, include_triton=True)
"""
    subprocess.run(
        [sys.executable, "-c", script], check=True,
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
