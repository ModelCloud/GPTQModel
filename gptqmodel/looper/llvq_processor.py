# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..nn_modules.qlinear.llvq_torch import LLVQLinear
from ..quantization.config import FORMAT, METHOD, LLVQConfig
from ..quantization.llvq_codec import LLVQ_SEARCH, llvq_decode_words, llvq_encode_blocks, llvq_tables
from ..quantization.tetra import Tetra
from .tetra_processor import TetraProcessor


class LLVQ(Tetra):
    """Share block Hessian compensation and rotation, with LLVQ shape indices."""

    search_options = LLVQ_SEARCH
    config_cls = LLVQConfig
    codec_tables = staticmethod(llvq_tables)
    encode_blocks = staticmethod(llvq_encode_blocks)
    decode_words = staticmethod(llvq_decode_words)


class LLVQProcessor(TetraProcessor):
    supports_attention_sink_exclusion = True
    task_cls = LLVQ
    linear_cls = LLVQLinear
    method = METHOD.LLVQ
    format = FORMAT.LLVQ
    calibration_dataset_owner = "LLVQProcessor"
