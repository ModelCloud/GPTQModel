# Copyright 2025 ModelCloud
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# -- end do not touch

from models.model_test import ModelTest  # noqa: E402
from parameterized import parameterized  # noqa: E402

from gptqmodel import BACKEND, GPTQModel, PlacementConfig, RemoteAdapter  # noqa: E402
from gptqmodel.adapter.adapter import Lora  # noqa: E402
from tests.accelerator_gates import requires_nvidia_cuda  # noqa: E402


class Test(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/sliuau-llama3.2-1b-4bit-group128"
    lora_path = "/monster/data/model/sliuau-llama3.2-1b-4bit-group128/llama3.2-1b-4bit-group128-eora-rank128-arc" #"sliuau/llama3.2-1b-4bit-group128-eora_test-rank128-arc/blob/main/adapter_model.safetensors" #"sliuau/llama3.2-1b-4bit-group128-eora_test-rank128-arc"

    EVAL_TASKS = {
        "arc_challenge": {
            "acc": {"value": 0.3567, "floor_pct": 0.36},
            "acc_norm": {"value": 0.3805, "floor_pct": 0.36},
        },
    }

    @classmethod
    def setUpClass(cls):
        cls.adapter = Lora(path=cls.lora_path, rank=128)

    @parameterized.expand([
        # BACKEND.EXLLAMA_V2V,
        #BACKEND.TORCH,
        # BACKEND.CUDA,
        # BACKEND.EXLLAMA_V2,
        BACKEND.MARLIN,
        # # (BACKEND.TORCH_FUSED), <-- not tested yet
        # # (BACKEND.BITBLAS, <-- not tested yet
    ])
    def test_load(self, backend: BACKEND):
        if backend == BACKEND.MARLIN and not requires_nvidia_cuda():
            self.skipTest("Marlin has no ROCm kernel")
        model = GPTQModel.load(
            self.NATIVE_MODEL_ID,
            adapter=self.adapter,
            backend=backend,
            placement=PlacementConfig(plan="accel"),
        )

        # print(model)
        result = self.generate_stable_with_limit(
            model,
            model.tokenizer,
            "The capital city of France is named",
        )
        print(f"Result: {result}")
        self.assertIn("paris", result.lower())

    @parameterized.expand([
        BACKEND.MARLIN,
    ])
    def test_download(self, backend: BACKEND):
        if backend == BACKEND.MARLIN and not requires_nvidia_cuda():
            self.skipTest("Marlin has no ROCm kernel")
        adapter = Lora(path="sliuau/llama3.2-1b-4bit-group128-eora-rank128-arc", rank=128)

        model = GPTQModel.load(
            self.NATIVE_MODEL_ID,
            adapter=RemoteAdapter(
                adapter,
                revision="afb7b878f927bac8e8e517e9c2d4e1bfe7c45844",
                sha256="2d55a486c4044f260926bbb83d8a7720d33e5a16506474c32fb81943a9095bde",
            ),
            backend=backend,
            placement=PlacementConfig(plan="accel"),
        )

        result = self.generate_stable_with_limit(
            model,
            model.tokenizer,
            "The capital city of France is named",
            min_new_tokens=128,
            max_new_tokens=128,
        )
        print(f"Result: {result}")
        self.assertIn("paris", result.lower())
        if "paris" not in result.lower() and "built" not in result.lower():
            raise AssertionError(" `paris` not found in `result`")

    def test_evalution_from_path(self):
        if not requires_nvidia_cuda():
            self.skipTest("this checkpoint loads the CUDA-only Marlin kernel on ROCm")
        adapter = Lora(path=self.lora_path, rank=128)
        task_results = self.evaluate_model(self.NATIVE_MODEL_ID, extra_args={"adapter": adapter.to_dict()}) # "backend":"exllama_v2",
        self.check_results(task_results)

    def test_evalution_from_model(self):
        model = GPTQModel.load(
            self.NATIVE_MODEL_ID,
            adapter=self.adapter,
            # backend=BACKEND.EXLLAMA_V2V,
        )
        task_results = self.evaluate_model(model)
        self.check_results(task_results)
