# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch
from model_test import ModelTest

from gptqmodel import BACKEND
from gptqmodel.nn_modules.qlinear.bitsandbytes import BITSANDBYTES_AVAILABLE, BitsAndBytesLinear
from gptqmodel.quantization import FORMAT, METHOD


class TestLlama3_2_BitsAndBytes(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/Llama-3.2-1B-Instruct"

    EVAL_BATCH_SIZE = 64
    DATASET_CONCAT_SIZE = 2048
    EVAL_TASKS_FAST = {
        "arc_challenge": {
            "chat_template": True,
            "acc": {
                "value": 0.31,
                "floor_pct": 0.04,
                "ceil_pct": 1.0,
            },
            "acc_norm": {
                "value": 0.34,
                "floor_pct": 0.04,
                "ceil_pct": 1.0,
            },
        },
    }
    EVAL_TASKS_SLOW = {
        "gsm8k_platinum_cot": {
            "chat_template": True,
            "acc,num": {
                "value": 0.36,
                "floor_pct": 0.04,
            },
        },
        "mmlu_stem": {
            "chat_template": False,
            "acc": {
                "value": 0.39,
                "floor_pct": 0.04,
            },
        },
        "arc_challenge": {
            "chat_template": True,
            "acc": {
                "value": 0.31,
                "floor_pct": 0.04,
            },
            "acc_norm": {
                "value": 0.34,
                "floor_pct": 0.04,
            },
        },
    }

    METHOD = METHOD.BITSANDBYTES
    FORMAT = FORMAT.BITSANDBYTES
    BITS = 4
    GROUP_SIZE = -1
    LOAD_BACKEND = BACKEND.BITSANDBYTES
    QUANT_BACKEND = BACKEND.BITSANDBYTES
    KERNEL_QUANT = {BitsAndBytesLinear}
    KERNEL_INFERENCE = {BitsAndBytesLinear}
    BNB_BLOCK_SIZE = 64
    BNB_COMPRESS_STATISTICS = False
    # Fast mode quantizes the last layers by default; this test inspects layer 0,
    # so pin the quantized prefix to the first layers instead.
    MODEL_COMPAT_FAST_LAYER_POSITION = "first"


    def test_llama3_2_bitsandbytes(self):
        if not BITSANDBYTES_AVAILABLE:
            self.skipTest("bitsandbytes backend unavailable")
        self.quantize_and_evaluate()

        module = self.model.model.model.layers[0].self_attn.q_proj
        assert isinstance(module, BitsAndBytesLinear)
        # 4-bit BnB stores a packed uint8 payload plus the vendor quant-state
        # buffers; `weight_scb` only exists on the 8-bit INT8 path.
        for name in ("weight", "weight_absmax", "weight_quant_map", "weight_quant_state"):
            assert hasattr(module, name), f"missing `{name}`"
        assert not hasattr(module, "weight_scb")
        elements = module.in_features * module.out_features
        assert tuple(module.weight.shape) == (elements // 2, 1)
        assert module.weight.dtype == torch.uint8
        assert tuple(module.weight_absmax.shape) == (elements // self.BNB_BLOCK_SIZE,)
        assert module.weight_absmax.dtype == torch.float32
        assert tuple(module.weight_quant_map.shape) == (16,)
        assert module.weight_quant_state.dtype == torch.uint8
