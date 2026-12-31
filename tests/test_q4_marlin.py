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
from models.model_test import ModelTest  # noqa: E402
from parameterized import parameterized  # noqa: E402

from gptqmodel import (  # noqa: E402
    BACKEND,
    DtypeConfig,
    GPTQModel,
    PlacementConfig,
    Tokenizer,  # noqa: E402
)
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear  # noqa: E402
from tests.accelerator_gates import requires_nvidia_cuda  # noqa: E402


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="Marlin has no ROCm kernel"
)


class TestQ4Marlin(ModelTest):

    GENERATE_EVAL_SIZE_MAX = 100

    @parameterized.expand(
        [
            # act_order==False, group_size=128
            "/monster/data/model/Llama-2-7B-GPTQ",

            # act_order==True, group_size=128
            "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit",
            # act_order==True, group_size=64
            "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit/gptq-4bit-64g-actorder_True",
            # act_order==True, group_size=32
            "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit/gptq-4bit-32g-actorder_True",

            # # 8-bit, act_order==True, group_size=channelwise
            "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit/gptq-8bit--1g-actorder_True",
            # # 8-bit, act_order==True, group_size=128
            "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit/gptq-8bit-128g-actorder_True",
            # # 8-bit, act_order==True, group_size=32
            "/monster/data/model/TinyLlama-1.1B-Chat-v1.0-GPTQ-4bit/gptq-8bit-32g-actorder_True",

            # # 4-bit, act_order==True, group_size=128
            "/monster/data/model/gemma-1.1-2b-it-GPTQ",
            # quantize by transformers, format is gptq_v2
            "/monster/data/model/Llama-3.2-1B-Instruct-HF-GPTQV2",
        ]
    )
    def test_generation(self, model_id):
        model_q = GPTQModel.load(model_id, placement=PlacementConfig(device="cuda:0"), backend=BACKEND.MARLIN)
        has_marlin = False
        for _, module in model_q.named_modules():
            linear = MarlinLinear
            if isinstance(module, linear):
                has_marlin = True
                break
        self.assertTrue(has_marlin)

        tokenizer = Tokenizer.load(src=model_id)

        self.assertInference(model=model_q, tokenizer=tokenizer, keywords=["french king", "paris", "named after the river", "roman emperor"])

    def test_bias(self):
        # TheBloke/Llama-2-7B-Chat-GPTQ has bias, but they are all zeros, use a checkpoint which really uses bias.
        model_id = "/monster/data/model/starcoderbase-1b-GPTQ"
        try:
            model_q = GPTQModel.load(model_id, placement=PlacementConfig(device="cuda:0"), backend=BACKEND.MARLIN, dtypes=DtypeConfig(compute=torch.bfloat16))
        except ValueError as e:
            raise e

        for _, param in model_q.named_parameters():
            self.assertNotEqual(param.device, torch.device("meta"))

        for _, param in model_q.named_buffers():
            self.assertNotEqual(param.device, torch.device("meta"))

        self.assertTrue(torch.count_nonzero(model_q.model.transformer.h[0].attn.c_proj.bias) > 0)
        self.assertTrue(torch.count_nonzero(model_q.model.transformer.h[0].attn.c_attn.bias) > 0)

        model_id = "/monster/data/model/starcoderbase-1b"
        tokenizer = Tokenizer.load(src=model_id)

        self.assertInference(model=model_q, tokenizer=tokenizer, keywords=["french king", "paris"])
