# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

# -- do not touch
import os


os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# The allocator default belongs to ``gptqmodel/_alloc_conf.py``, which is
# backend-aware and defers to the caller; pinning it here forced
# ``expandable_segments`` on ROCm and overrode the caller (#4821).

# -- end do not touch

import json  # noqa: E402
import logging  # noqa: E402
import tempfile  # noqa: E402

from models.model_test import ModelTest  # noqa: E402
from parameterized import parameterized  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, __version__, get_best_device  # noqa: E402
from gptqmodel.quantization import FORMAT, METHOD, QUANT_CONFIG_FILENAME  # noqa: E402
from gptqmodel.quantization.config import META_FIELD_QUANTIZER, META_QUANTIZER_GPTQMODEL, QuantizeConfig  # noqa: E402
from gptqmodel.utils.dataset_loader import load_dataset  # noqa: E402
from gptqmodel.utils.torch import torch_empty_cache  # noqa: E402


class TestQuantization(ModelTest):

    @classmethod
    def setUpClass(self):
        self.pretrained_model_id = "/monster/data/model/Llama-3.2-1B-Instruct"
        #"/monster/data/model/Qwen2.5-0.5B-Instruct/" "/monster/data/model/Qwen2.5-0.5B-Instruct/" #

        self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_model_id, use_fast=True)

        traindata = load_dataset("json", data_files="/monster/data/model/dataset/c4-train.00000-of-01024.json.gz", split="train")
        self.calibration_dataset = traindata.select(range(1024))


    @parameterized.expand(
        [
            (METHOD.GPTQ, BACKEND.AUTO, False, FORMAT.GPTQ, 8),
            # (QUANT_METHOD.GPTQ, BACKEND.TORCH, False, FORMAT.GPTQ, 4),
            # (QUANT_METHOD.GPTQ, BACKEND.TORCH, False, FORMAT.GPTQ_V2, 4),
            # (QUANT_METHOD.GPTQ, BACKEND.TORCH, True, FORMAT.GPTQ, 4),
            # (QUANT_METHOD.GPTQ, BACKEND.TORCH, True, FORMAT.GPTQ_V2, 4),
            # (QUANT_METHOD.QQQ, BACKEND.AUTO, False, FORMAT.QQQ, 4),
            # (QUANT_METHOD.GPTQ, BACKEND.TORCH, True, FORMAT.GPTQ, 4),
            # (QUANT_METHOD.GPTQ, BACKEND.TRITON, True, FORMAT.GPTQ_V2, 4),
            # (QUANT_METHOD.GPTQ, BACKEND.EXLLAMA_V2, False, FORMAT.GPTQ, 4),
        ]
    )
    def test_quantize(self, method: METHOD, backend: BACKEND, sym: bool, format: FORMAT, bits: int):
        if method == METHOD.GPTQ:
            quantize_config = QuantizeConfig(
                bits=bits,
                group_size=32,
                desc_act=True,
                sym=sym,
                format=format,
                damp_percent=0.05
            )
        elif method == METHOD.QQQ:
            quantize_config = QuantizeConfig(
                bits=bits,
                group_size=128,
                desc_act=False,
                sym=sym,
                format=format,
                damp_percent=0.05,
                quant_method=method,
                mse=2.5,
            )
        else:
            raise ValueError(f"Invalid quantization method: {method}")

        model = GPTQModel.load(
            self.pretrained_model_id,
            quantize_config=quantize_config,
        )
        model.quantize(
            CalibrationConfig(
                dataset=self.calibration_dataset,
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdirname:
            model.save(tmpdirname)

            logging.info(f"Saved config mem: {model.quantize_config}")

            with open(tmpdirname + "/" + QUANT_CONFIG_FILENAME, "r") as f:
                file_dict = json.loads(f.read())

                # make sure the json dict saved to file matches config in memory
                assert model.quantize_config.to_dict() == file_dict
                logging.info(f"Saved config file: {file_dict}")

            model = GPTQModel.load(
                tmpdirname,
                device=get_best_device(backend),
                backend=backend,
            )

            self.assertInference(model)

            logging.info(f"Loaded config: {model.quantize_config}")

            versionable = model.quantize_config.meta_get_versionable(META_FIELD_QUANTIZER)
            assert META_QUANTIZER_GPTQMODEL in [v[0] for v in versionable]
            for producer, _version in versionable:
                if producer == META_QUANTIZER_GPTQMODEL:
                    assert _version == __version__

            del model
            torch_empty_cache()

            # skip compat test with sym=False and v1 since we do meta version safety check
            if not sym and format == FORMAT.GPTQ:
                return

            model = GPTQModel.load(
                tmpdirname,
                device=get_best_device(backend),
            )
            assert isinstance(model.quantize_config, QuantizeConfig)

            del model
            torch_empty_cache()
