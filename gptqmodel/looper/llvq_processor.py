# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..nn_modules.qlinear.llvq_torch import LLVQLinear
from ..quantization.config import FORMAT, METHOD, LLVQConfig
from ..quantization.llvq_codec import (
    LLVQ_SEARCH,
    llvq_column_scales,
    llvq_decode_words,
    llvq_encode_blocks,
    llvq_tables,
)
from ..quantization.tetra import Tetra
from .tetra_processor import TetraProcessor


class LLVQ(Tetra):
    """Share block Hessian compensation and rotation, with LLVQ shape indices."""

    search_options = LLVQ_SEARCH
    config_cls = LLVQConfig
    codec_tables = staticmethod(llvq_tables)
    encode_blocks = staticmethod(llvq_encode_blocks)
    decode_words = staticmethod(llvq_decode_words)

    def _prepare_rotation(self, weight, *, inplace: bool = False):
        scale = llvq_column_scales(weight)
        # Scaling always produces an owned buffer, so the rotation can update
        # it in place without mutating the caller's weight.
        del inplace
        rotated, rotation = super()._prepare_rotation(weight * scale, inplace=True)
        # Encode W D Q^T; apply Q D^-1 to inputs and to both Hessian axes.
        # The adjoint maps decoded rows back to model coordinates for replay.
        # Folding D^-1 into the signs also persists it for inference.
        rotation.signs.div_(scale)
        return rotated, rotation


class LLVQProcessor(TetraProcessor):
    supports_attention_sink_exclusion = True
    task_cls = LLVQ
    linear_cls = LLVQLinear
    method = METHOD.LLVQ
    format = FORMAT.LLVQ
    calibration_dataset_owner = "LLVQProcessor"
