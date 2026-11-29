# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import os
import unittest

import torch
from model_test import (
    ModelTest,
    _env_choice,
    _env_flag,
    _env_int,
    _env_optional_flag,
    resolve_attn_implementation,
)

from gptqmodel import BACKEND
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.quantization import FORMAT, METHOD, ParoConfig


def _resolve_save_path(scope_env: str, default: str) -> str:
    """Resolve a scope-specific saved checkpoint path with global fallback."""
    return os.environ.get(
        scope_env,
        os.environ.get("GPTQMODEL_PARO_SAVE_PATH", default),
    )


PARO_EVAL_TASKS_FAST = {
    "gsm8k_platinum_cot": {
        "chat_template": True,
        "evalution_use_model_path": True,
        "evalution_batch_size": "auto",
        "evalution_model_args": {
            "dtype": "bfloat16",
            "attn_implementation": resolve_attn_implementation(),
            "device": "cuda:0",
        },
        "evalution_suite_kwargs": {
            "batch_size": 32,
            "max_new_tokens": 256,
            "stream": True,
        },
        "acc,num": {
            "value": 0.460938,
            "floor_pct": 0.04,
            "ceil_pct": 1.0,
        },
    },
    "arc_challenge": {
        "chat_template": True,
        "acc": {
            "value": 0.3216723549488055,
            "floor_pct": 0.04,
            "ceil_pct": 1.0,
        },
        "acc_norm": {
            "value": 0.3515358361774744,
            "floor_pct": 0.04,
            "ceil_pct": 1.0,
        },
    },
    # "mmlu_stem": {
    #     "chat_template": False,
    #     "acc": {
    #         "value": 0.40120520139549637,
    #         "floor_pct": 0.04,
    #         "ceil_pct": 1.0,
    #     },
    # },
}

PARO_EVAL_TASKS_SLOW = {
    "gsm8k_platinum_cot": {
        "chat_template": True,
        "acc,num": {
            "value": 0.34325889164598844,
            "floor_pct": 0.04,
        },
    },
    "arc_challenge": {
        "chat_template": True,
        "acc": {
            "value": 0.30631399317406144,
            "floor_pct": 0.04,
        },
        "acc_norm": {
            "value": 0.33532423208191126,
            "floor_pct": 0.04,
        },
    },
    # "mmlu_stem": {
    #     "chat_template": False,
    #     "acc": {
    #         "value": 0.3850301300348874,
    #         "floor_pct": 0.04,
    #     },
    # },
}


class BaseLlama3_2ParoOptimizeTest(ModelTest):
    """Shared accuracy-oriented Paro optimize test configuration."""

    __test__ = False

    @classmethod
    def setUpClass(cls):
        # The fast evalution task pins `device: cuda:0`; without CUDA the
        # 1B quantization work only ends in an evalution device error.
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for Paro optimize integration")
        super().setUpClass()

    DELETE_QUANTIZED_MODEL = False
    NATIVE_MODEL_ID = "/monster/data/model/Llama-3.2-1B-Instruct"
    EVAL_BATCH_SIZE = 64
    DATASET_CONCAT_SIZE = 2048
    EVAL_TASKS_FAST = PARO_EVAL_TASKS_FAST
    EVAL_TASKS_SLOW = PARO_EVAL_TASKS_SLOW
    FORMAT = FORMAT.PARO
    METHOD = METHOD.PARO
    SYM = True
    TORCH_DTYPE = torch.bfloat16
    LOAD_BACKEND = BACKEND.PARO
    QUANT_BACKEND = BACKEND.PARO
    KERNEL_QUANT = {ParoLinear}
    KERNEL_INFERENCE = {ParoLinear}
    MODEL_COMPAT_FAST_LAYER_COUNT = 4
    MODEL_COMPAT_FAST_LAYER_POSITION = "last"

    # Accuracy-focused fast-mode defaults: last 4 layers, 2+2 epochs on 4096 train rows.
    PARO_ROTATION_EPOCHS = 2
    PARO_FINETUNE_EPOCHS = 2
    PARO_TRAIN_SAMPLES = 4096
    PARO_SEED = 3141592653

    OPT_SCOPE: str = ""
    TRAIN_ON_NOISY_INPUTS_DEFAULT = False

    @classmethod
    def _scope_prefix(cls) -> str:
        if not cls.OPT_SCOPE:
            raise ValueError(f"{cls.__name__} must define OPT_SCOPE.")
        return cls.OPT_SCOPE.upper()

    @classmethod
    def _opt_train_on_noisy_inputs(cls) -> bool:
        if cls.OPT_SCOPE not in {"layer", "compute_block"}:
            return False
        prefix = cls._scope_prefix()
        return _env_flag(
            f"GPTQMODEL_PARO_{prefix}_TRAIN_ON_NOISY_INPUTS",
            "GPTQMODEL_PARO_TRAIN_ON_NOISY_INPUTS",
            default=cls.TRAIN_ON_NOISY_INPUTS_DEFAULT,
        )

    @classmethod
    def _opt_stage_impl(cls) -> str:
        """Allow stage-runner A/Bs without changing the default model test behavior."""
        prefix = cls._scope_prefix()
        return _env_choice(
            f"GPTQMODEL_PARO_{prefix}_STAGE_IMPL",
            "GPTQMODEL_PARO_STAGE_IMPL",
            default="fast",
        )

    @classmethod
    def _opt_gradient_checkpointing(cls):
        """Allow scoped activation-checkpointing overrides while keeping config defaults meaningful."""
        prefix = cls._scope_prefix()
        return _env_optional_flag(
            f"GPTQMODEL_PARO_{prefix}_GRADIENT_CHECKPOINTING",
            "GPTQMODEL_PARO_GRADIENT_CHECKPOINTING",
        )

    @classmethod
    def _rotation_epochs(cls) -> int:
        prefix = cls._scope_prefix()
        return _env_int(
            f"GPTQMODEL_PARO_{prefix}_ROTATION_EPOCHS",
            "GPTQMODEL_PARO_ROTATION_EPOCHS",
            default=cls.PARO_ROTATION_EPOCHS,
        )

    @classmethod
    def _finetune_epochs(cls) -> int:
        prefix = cls._scope_prefix()
        return _env_int(
            f"GPTQMODEL_PARO_{prefix}_FINETUNE_EPOCHS",
            "GPTQMODEL_PARO_FINETUNE_EPOCHS",
            default=cls.PARO_FINETUNE_EPOCHS,
        )

    @classmethod
    def _train_samples(cls) -> int:
        prefix = cls._scope_prefix()
        return _env_int(
            f"GPTQMODEL_PARO_{prefix}_TRAIN_SAMPLES",
            "GPTQMODEL_PARO_TRAIN_SAMPLES",
            default=cls.PARO_TRAIN_SAMPLES,
        )

    def _build_quantize_config(self):
        return ParoConfig(
            bits=self.BITS,
            method=METHOD.PARO,
            format=FORMAT.PARO,
            opt_scope=self.OPT_SCOPE,
            opt_train_on_noisy_inputs=self._opt_train_on_noisy_inputs(),
            opt_gradient_checkpointing=self._opt_gradient_checkpointing(),
            opt_rotation_epochs=self._rotation_epochs(),
            opt_finetune_epochs=self._finetune_epochs(),
            opt_train_samples=self._train_samples(),
            opt_seed=self.PARO_SEED,
            opt_stage_impl=self._opt_stage_impl(),
            opt_pair_impl="fast",
            opt_quantizer_impl="reference",
            adapter=self.EORA,
            dense_vram_strategy=self.DENSE_VRAM_STRATEGY,
            dense_vram_strategy_devices=self.DENSE_VRAM_STRATEGY_DEVICES,
            moe_vram_strategy=self.MOE_VRAM_STRATEGY,
            moe_vram_strategy_devices=self.MOE_VRAM_STRATEGY_DEVICES,
            dynamic=self.DYNAMIC,
            moe=self.MOE_CONFIG,
            offload_to_disk=self.OFFLOAD_TO_DISK,
        )

    def test_llama3_2_paro(self):
        self.quantize_and_evaluate()
