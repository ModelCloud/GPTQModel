# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gptqmodel.utils.dataset_loader import load_dataset


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# -- end do not touch
import models.model_test as model_test_module  # noqa: E402
from models.model_test import ModelTest  # noqa: E402

from gptqmodel import CalibrationConfig, GPTQModel, PlacementConfig, QuantizeConfig  # noqa: E402
from gptqmodel.nn_modules.qlinear import BaseQuantLinear  # noqa: E402


class TestPrequantizedLoadContract(unittest.TestCase):
    """#5325 A7: `quantModel` must not send a config to a quantized checkpoint."""

    @staticmethod
    def _write_config(root: Path, payload: dict) -> str:
        (root / "config.json").write_text(json.dumps(payload))
        return str(root)

    def test_quantize_config_is_omitted_for_a_prequantized_checkpoint(self):
        calls = []

        def fake_load(src, **kwargs):
            calls.append((src, kwargs))
            return SimpleNamespace(
                tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=2),
                quantized=True,
                modality=set(),
                config=SimpleNamespace(model_type="llama", pad_token_id=1, eos_token_id=2),
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint = self._write_config(
                Path(tmp_dir),
                {
                    "model_type": "llama",
                    "architectures": ["LlamaForCausalLM"],
                    "quantization_config": {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": 128,
                        "checkpoint_format": "gptq",
                    },
                },
            )
            assert model_test_module._checkpoint_is_prequantized(
                checkpoint, trust_remote_code=False, load_kwargs={}
            )

            harness = ModelTest()
            with mock.patch.object(
                model_test_module,
                "GPTQModel",
                SimpleNamespace(load=fake_load),
            ):
                model, _, processor = harness.quantModel(checkpoint, need_eval=False)

        assert calls, "GPTQModel.load was never called"
        assert "quantize_config" not in calls[0][1], calls[0][1]
        assert harness._loaded_model_was_prequantized is True
        assert model.quantized is True
        assert processor is None

    def test_dense_checkpoint_is_not_prequantized(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint = self._write_config(
                Path(tmp_dir), {"model_type": "llama"}
            )
            assert not model_test_module._checkpoint_is_prequantized(
                checkpoint, trust_remote_code=False, load_kwargs={}
            )

    def test_legacy_quantize_sidecar_is_prequantized(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            checkpoint = Path(self._write_config(Path(tmp_dir), {"model_type": "llama"}))
            (checkpoint / "quantize_config.json").write_text("{}")
            assert model_test_module._checkpoint_is_prequantized(
                str(checkpoint), trust_remote_code=False, load_kwargs={}
            )


class TestLmHeadLoad(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/TinyLlama-1.1B-intermediate-step-1341k-3T-autoround-lm_head-symFalse"  # "LnL-AI/TinyLlama-1.1B-intermediate-step-1341k-3T-autoround-lm_head-symFalse"
    DEVICE = "cuda:0"
    EVAL_TASKS = {
        "arc_challenge": {
            "acc": {"value": 0.2799, "floor_pct": 0.2},
            "acc_norm": {"value": 0.3046, "floor_pct": 0.2},
        },
    }

    def test_load(self):
        model = GPTQModel.load(self.NATIVE_MODEL_ID, placement=PlacementConfig(device=self.DEVICE))

        # validate lm_head is loaded as quantized layer
        assert isinstance(model.model.lm_head, BaseQuantLinear)

    def test_eval(self):
        self.quantize_and_evaluate()
        # #5325 A7: a pre-quantized NATIVE_MODEL_ID must reach the dedicated
        # eval branch (no caller quantize_config, no post-quant cache), not just
        # pass ARC by some other path.
        assert self._loaded_model_was_prequantized is True
        assert self._prequantized_eval_branch_hits == 1


class TestLmHeadQuant(ModelTest):
    EXPECT_LM_HEAD_LOSS = 0.0005535857

    sample_length = 1024
    samples = 128
    model_id = "/monster/data/model/Qwen1.5-1.8B-Chat"

    @classmethod
    def setUpClass(cls):
        calibration_dataset = load_dataset("json", data_files="/monster/data/model/dataset/c4-train.00000-of-01024.json.gz", split="train").filter(lambda x: len(x["text"]) >= cls.sample_length).select(range(cls.samples))["text"]

        # Truncating sample text to reduce memory usage
        cls.calibration_dataset = [c[:cls.sample_length] for c in calibration_dataset]

    def test_quant_lm_head(self):
        self.EVAL_TASKS = {
            "arc_challenge": {
                "chat_template": True,
                "acc": {"value": 0.3148464163822526, "floor_pct": 0.2},
                "acc_norm": {"value": 0.3310580204778157, "floor_pct": 0.2},
            },
        }

        quant_config = QuantizeConfig(bits=4, group_size=32, lm_head=True)

        model = GPTQModel.load(self.model_id, quantization=quant_config)

        model.quantize(CalibrationConfig(dataset=self.calibration_dataset, batch_size=8))

        self.check_lm_head_loss(model.quant_log)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.tokenizer.save(tmp_dir)
            model.save(tmp_dir)

            del model.tokenizer
            del model

            model = GPTQModel.load(
                tmp_dir,
                placement=PlacementConfig(plan="accel"),
            )

            task_results = self.evaluate_model(model=model,
                                        trust_remote_code=self.TRUST_REMOTE_CODE,
                                        delete_quantized_model=self.DELETE_QUANTIZED_MODEL)
            self.check_results(task_results)
