# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KERNEL_TRAIT, KernelConstraints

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
    # Torch 2.15 traces the CUDA forward. CPU tiling reads the Torch thread count.
    # The first CUDA forward copies the shell tables from CPU.
    TRAITS = frozenset({KERNEL_TRAIT.WEIGHT_ONLY})
    SUPPORTS = frozenset({
        KERNEL_FEATURE.SHARDS,
        KERNEL_FEATURE.SHARDED_LOAD,
        KERNEL_FEATURE.AUTO_PADDING,
        KERNEL_FEATURE.BACKEND_SELECTION,
        KERNEL_FEATURE.RAW_PACKING,
    })
    CONSTRAINTS = KernelConstraints(
        backends=(BACKEND.LLVQ_TORCH,),
        methods=(METHOD.LLVQ,),
        formats={FORMAT.LLVQ: 100},
        adapters=TetraLinear.CONSTRAINTS.adapters,
        bits=TetraLinear.CONSTRAINTS.bits,
        dtypes=TetraLinear.CONSTRAINTS.dtypes,
        in_features_divisible_by=TetraLinear.CONSTRAINTS.in_features_divisible_by,
        out_features_divisible_by=TetraLinear.CONSTRAINTS.out_features_divisible_by,
        pack_dtypes=TetraLinear.CONSTRAINTS.pack_dtypes,
        platforms=TetraLinear.CONSTRAINTS.platforms,
        devices=(DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM),
        compile_level=COMPILE_LEVEL.DYNAMO,
        compile_level_by_device={"cpu": COMPILE_LEVEL.EAGER},
        compile_eager_reason="LLVQ uses an eager shell decoder.",
    )
    codec_tables = staticmethod(llvq_tables)
    decode_words = staticmethod(llvq_decode_words)

    @property
    def codes(self):
        return self.shell_codes

    @staticmethod
    def decode_weights(words, scales, gains, tables):
        return llvq_decode_words(words, scales, gains, tables)[0]

    def _validate_packed_codes(self, codes, gain_centroids):
        gain_count = gain_centroids.numel()
        for tile in codes.split(32):
            invalid = _invalid_llvq_word_kind(self._unpack_codes(tile), gain_count)
            if invalid is not None:
                raise ValueError(f"LLVQ checkpoint contains an invalid {invalid} index.")
