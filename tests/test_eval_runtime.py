# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# -- end do not touch
import tempfile  # noqa: E402
import unittest  # noqa: E402

# Evaluation runs through the optional Evalution package (tests/eval.py).
from tests.eval_stack import require_eval_stack


require_eval_stack()

from gptqmodel import BACKEND  # noqa: E402
from tests.accelerator_gates import requires_nvidia_cuda  # noqa: E402
from tests.eval import evaluate, format_eval_result_table, get_eval_task_metrics  # noqa: E402


class TestEvalRuntime(unittest.TestCase):

    @classmethod
    def setUpClass(self):
        self.MODEL_ID = "/monster/data/model/Llama-3.2-1B-Instruct-gptqmodel-4bit-vortex-v1"
        self.random_seed = 1234
        self.task = "arc_challenge"

        # self.acc_score = 0.3183
        # self.acc_norm_score = 0.3515


    def test_eval_direct(self):
       with tempfile.TemporaryDirectory() as tmp_dir:
           results = evaluate(
                model_or_id_or_path=self.MODEL_ID,
                apply_chat_template=True,
                output_path=tmp_dir,
                tasks=[self.task],
            )

           print('--------Evalution Eval Result---------')
           print(format_eval_result_table(results))
           print('--------Evalution Result End---------')

           metrics = get_eval_task_metrics(results, self.task)
           acc_norm_score = metrics.get('accuracy,loglikelihood_norm')

           # self.assertGreaterEqual(acc_score, self.acc_score, "acc score does not match expected result")
           # 0.337884 measured on GPU 3 (1172 ARC-Challenge samples) at
           # aff56aa1a, the last main commit before #6473; the same score at
           # d2dfb9385 (5.23 port), 0071b1aa0 (pre-port) and with #6676. The
           # 0.34 gate is 0.15 binomial SE above that score (SE=0.0138); keep
           # a floor 1.3 SE below it so a >5% regression still fails.
           self.assertGreaterEqual(acc_norm_score, 0.3200, "acc_norm score does not match expected result")

    def test_eval_path(self):
       if not requires_nvidia_cuda():
           self.skipTest("ExLlamaV2 GPTQ is CUDA-only")
       with tempfile.TemporaryDirectory() as tmp_dir:
           results = evaluate(
                model_or_id_or_path=self.MODEL_ID,
                backend = BACKEND.EXLLAMA_V2, # for path loading, can override backend
                output_path=tmp_dir,
                tasks=[self.task],
                model_args={
                    "device": "cuda"
                }
            )

           print('--------Evalution Eval Result---------')
           print(format_eval_result_table(results))
           print('--------Evalution Result End---------')

           metrics = get_eval_task_metrics(results, self.task)
           acc_norm_score = metrics.get('accuracy,loglikelihood_norm')

           # self.assertGreaterEqual(acc_score, self.acc_score, "acc score does not match expected result")
           self.assertGreaterEqual(acc_norm_score, 0.3000, "acc_norm score does not match expected result")
