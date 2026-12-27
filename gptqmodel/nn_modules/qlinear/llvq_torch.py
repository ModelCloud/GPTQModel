# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ...models._const import DEVICE
from ...quantization.config import FORMAT, METHOD
from ...quantization.llvq_codec import MAX_COLUMN_SCALE, _invalid_llvq_word_kind, llvq_decode_words, llvq_tables
from ...utils.backend import BACKEND
from ._compile_support import COMPILE_LEVEL
from .tetra_torch import TetraLinear


class LLVQLinear(TetraLinear):
    """Portable Torch decoder for native shell-indexed LLVQ checkpoints."""

    MIN_ROTATION_MAGNITUDE = 1 / MAX_COLUMN_SCALE
    CODE_BUFFER = "shell_codes"
    CHECKPOINT_REQUIRED_BUFFERS = ("shell_codes", *TetraLinear.CHECKPOINT_REQUIRED_BUFFERS[1:])
    QUANT_TYPE = "llvq"
    SUPPORTS_BACKENDS = [BACKEND.LLVQ_TORCH]
    SUPPORTS_METHODS = [METHOD.LLVQ]
    SUPPORTS_FORMATS = {FORMAT.LLVQ: 100}
    SUPPORTS_ADAPTERS = TetraLinear.SUPPORTS_ADAPTERS
    SUPPORTS_AUTO_PADDING = TetraLinear.SUPPORTS_AUTO_PADDING
    SUPPORTS_BITS = TetraLinear.SUPPORTS_BITS
    SUPPORTS_DTYPES = TetraLinear.SUPPORTS_DTYPES
    SUPPORTS_IN_FEATURES_DIVISIBLE_BY = TetraLinear.SUPPORTS_IN_FEATURES_DIVISIBLE_BY
    SUPPORTS_OUT_FEATURES_DIVISIBLE_BY = TetraLinear.SUPPORTS_OUT_FEATURES_DIVISIBLE_BY
    SUPPORTS_PACK_DTYPES = TetraLinear.SUPPORTS_PACK_DTYPES
    SUPPORTS_PLATFORM = TetraLinear.SUPPORTS_PLATFORM
    SUPPORTS_SHARDS = TetraLinear.SUPPORTS_SHARDS
    SUPPORTS_TRAINING = TetraLinear.SUPPORTS_TRAINING
    SUPPORTS_DEVICES = [DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM]
    # Torch 2.15 traces the CUDA forward. CPU tiling reads the Torch thread count.
    SUPPORTS_COMPILE_LEVEL = COMPILE_LEVEL.DYNAMO
    SUPPORTS_COMPILE_LEVEL_BY_DEVICE = {"cpu": COMPILE_LEVEL.EAGER}
    # The first CUDA forward copies the shell tables from CPU.
    SUPPORTS_GRAPH_CAPTURE = False
    SUPPORTS_COMPILE_EAGER_REASON = "LLVQ uses an eager shell decoder."
    codec_tables = staticmethod(llvq_tables)
    decode_words = staticmethod(llvq_decode_words)

    @property
    def codes(self):
        return self.shell_codes

    @staticmethod
    def decode_weights(words, scales, gains, tables):
        return llvq_decode_words(words, scales, gains, tables)[0]

    def _validate_loaded_state(self):
        super()._validate_loaded_state()
        gain_count = self.gain_centroids.numel()
        for tile in self.codes.split(32):
            invalid = _invalid_llvq_word_kind(self._unpack_words(tile), gain_count)
            if invalid is not None:
                raise ValueError(f"LLVQ checkpoint contains an invalid {invalid} index.")
