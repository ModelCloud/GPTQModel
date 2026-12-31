# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import os


os.environ["CUDA_VISIBLE_DEVICES"] = ""
# -- end do not touch

import tempfile  # noqa: E402

from models.model_test import ModelTest  # noqa: E402

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, PlacementConfig, QuantizeConfig  # noqa: E402
from gptqmodel.models._const import DEVICE  # noqa: E402


class TestTorchXPU(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/Llama-3.2-1B-Instruct"

    def test(self):
        origin_model = GPTQModel.load(
            self.NATIVE_MODEL_ID,
            quantization=QuantizeConfig(),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device=DEVICE.XPU),
        )
        tokenizer = self.load_tokenizer(self.NATIVE_MODEL_ID)
        calibration_dataset = self.load_dataset(tokenizer, self.DATASET_SIZE)
        origin_model.quantize(CalibrationConfig(dataset=calibration_dataset), backend=BACKEND.TORCH)
        with tempfile.TemporaryDirectory() as tmpdir:
          origin_model.save(tmpdir)

          model = GPTQModel.load(
              tmpdir,
              backend=BACKEND.TORCH,
              placement=PlacementConfig(device=DEVICE.XPU),
          )
          generate_str = self.generate_stable_with_limit(
              model,
              tokenizer,
              "The capital of France is is",
              max_new_tokens=2,
          )

          print(f"generate_str: {generate_str}")

          self.assertIn("paris", generate_str.lower())
