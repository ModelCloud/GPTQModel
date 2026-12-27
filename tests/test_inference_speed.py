# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# -- end do not touch
import pytest  # noqa: E402
import torch  # noqa: E402
from inference_speed import InferenceSpeed  # noqa: E402
from parameterized import parameterized  # noqa: E402

from gptqmodel.nn_modules.qlinear import bitblas as bitblas_module  # noqa: E402
from gptqmodel.utils import BACKEND  # noqa: E402
from tests.accelerator_gates import requires_nvidia_cuda  # noqa: E402


'''
NATIVE_MODEL_ID = /monster/data/model/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortext-v1
BITBLAS_NATIVE_MODEL_ID = /monster/data/model/opt-125M-autoround-lm_head-false-symTrue
GPU: 4090

(InferenceSpeed.NATIVE_MODEL_ID, BACKEND.MARLIN, 748),
(InferenceSpeed.NATIVE_MODEL_ID, BACKEND.CUDA, 493),
(InferenceSpeed.NATIVE_MODEL_ID, BACKEND.EXLLAMA_V2, 775),
(InferenceSpeed.NATIVE_MODEL_ID, BACKEND.TRITON, 296),
(InferenceSpeed.NATIVE_MODEL_ID, BACKEND.TORCH, 295),
(InferenceSpeed.BITBLAS_NATIVE_MODEL_ID, BACKEND.BITBLAS, 1474),
'''

pytestmark = [
    pytest.mark.model,
    pytest.mark.slow,
    # Every case drives ``device="cuda"``, so a CPU-only host cannot run any of
    # them. Without this the suite fails instead of skipping under
    # ``CUDA_VISIBLE_DEVICES=""`` (the rest of the model suite gates properly).
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="inference-speed baselines require a CUDA device",
    ),
]

class TestInferenceSpeed(InferenceSpeed):

    @parameterized.expand(
        [
            (InferenceSpeed.NATIVE_MODEL_ID, BACKEND.MARLIN, 286.74, False, False),
            (InferenceSpeed.NATIVE_MODEL_ID, BACKEND.TORCH, 259.00, False, False),  # 4090/A100 max expectation within the current 75%-125% pass band
            # (InferenceSpeed.NATIVE_MODEL_ID, BACKEND.TORCH, 53, False, False),
            (InferenceSpeed.NATIVE_MODEL_ID, BACKEND.EXLLAMA_V2, 290.60, False, False),
            (InferenceSpeed.NATIVE_MODEL_ID, BACKEND.TRITON, 239.58, False, False),
            (InferenceSpeed.BITBLAS_NATIVE_MODEL_ID, BACKEND.BITBLAS, 2167.38, False, False), # Second time running bitblas, there is cache
        ]
    )
    def test_inference_speed(self, model_path, backend, tokens_per_second, optimize, fullgraph):
        if backend == BACKEND.MARLIN and not requires_nvidia_cuda():
            pytest.skip("Marlin has no ROCm kernel")
        if backend == BACKEND.BITBLAS and not bitblas_module.BITBLAS_AVAILABLE:
            pytest.skip("BitBLAS backend is not available")
        # There are differences between the results of the first and second runs of bitblas
        # (there is a cache when running bitblas for the second time),
        # so only the results of the second run of bitblas are asserted.
        # The first run of bitblas only prints relevant information
        self.inference(model_path=model_path, backend=backend, tokens_per_second=tokens_per_second, optimize=optimize, fullgraph=fullgraph, warmup_runs=1, device="cuda")
