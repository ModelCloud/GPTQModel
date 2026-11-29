# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch  # noqa: E402
from model_test import ModelTest


class TestPanguAlpha(ModelTest):
    NATIVE_MODEL_ID = "/monster/data/model/pangu_alpha_2_6B"  # ModelCloud/pangu_alpha_2_6B
    # Native fp16 accuracy measured with the current Evalution harness.
    #
    # The previous 0.1655 / 0.1945 pair was recorded with lm-eval, whose
    # `acc_norm` divides a choice's loglikelihood by its *character* length.
    # Evalution's `accuracy,loglikelihood_norm` divides by the *token* count
    # (verified on all 1172 ARC-Challenge rows), so the two metrics are not
    # comparable. Re-scoring this checkpoint's unchanged native logprobs with
    # character length gives 0.1971; token length gives 0.1809. The
    # normalization change alone accounts for the 0.1945 -> 0.1800 drop;
    # quantization is not involved.
    #
    # Measured on an RTX 4090 (SM 8.9, torch 2.15.0+cu132, transformers
    # 5.23.0, Evalution 0.0.17, eval batch 14) with the unquantized fp16
    # model. The 4-bit fast run scores 0.1672 / 0.1800, one sample below
    # native, so the unchanged 95% floor still gates quantization quality.
    NATIVE_ARC_CHALLENGE_ACC = 0.1672
    NATIVE_ARC_CHALLENGE_ACC_NORM = 0.1809
    NATIVE_ARC_CHALLENGE_ACC_SLOW = NATIVE_ARC_CHALLENGE_ACC
    NATIVE_ARC_CHALLENGE_ACC_NORM_SLOW = NATIVE_ARC_CHALLENGE_ACC_NORM
    NATIVE_ARC_CHALLENGE_ACC_FAST = NATIVE_ARC_CHALLENGE_ACC_SLOW
    NATIVE_ARC_CHALLENGE_ACC_NORM_FAST = NATIVE_ARC_CHALLENGE_ACC_NORM_SLOW
    TORCH_DTYPE = torch.float16
    TRUST_REMOTE_CODE = False
    INPUTS_MAX_LENGTH = 1024
    ASSERT_INFERENCE = True
    # This 2021 Chinese/English checkpoint does not answer the harness's
    # default English "capital city of France" prompt: the *unquantized*
    # fp16 model continues it with off-topic text ("the country of the
    # world"), so the default `paris` keyword can never match. A short
    # Chinese factual prompt is answered correctly by the native model
    # ("法国的首都是" -> "巴黎"), keeping the generation check meaningful.
    INFERENCE_PROMPT = "法国的首都是"
    INFERENCE_RESULT_KEYWORDS = ["巴黎"]

    def test_pangu_alpha(self):
        self.quantize_and_evaluate()
