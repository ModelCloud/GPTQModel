# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Select the serialized tokenizer distributed with released Qwen4 checkpoints."""

from posixpath import join

from transformers.tokenization_utils_tokenizers import TokenizersBackend as _RustTokenizersBackend

from gptqmodel_torch.tokenization.owned_bytelevel import (
    _EXPLICIT_PIPELINE,
    _native_decoder_builder,
)
from gptqmodel_torch.tokenization.qwen_calibration import OwnedQwenTokenizer
from gptqmodel_torch.tokenization.saved_graph_encode import saved_graph_supported

from ..native.auto import get_tokenizer_config


class TokenizersBackend(OwnedQwenTokenizer, _RustTokenizersBackend):
    # Qwen4's larger vocabulary costs more to snapshot and build.
    _calibration_build_after_bytes = 4 * 1024 * 1024


class Qwen4Tokenizer:
    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        config = get_tokenizer_config(model_id_or_path, **kwargs)
        if config.get("tokenizer_class") == "Qwen4Tokenizer":
            # Qwen publishes the serialized equivalent beside the Python tokenizer.
            kwargs["subfolder"] = join(kwargs.get("subfolder") or "", "tokenizer-compat")
            if (
                not _EXPLICIT_PIPELINE.intersection(kwargs)
                and kwargs.get("gguf_file") is None
                and kwargs.get("use_fast") is not False
            ):
                builder = _native_decoder_builder()
                # The saved-graph encoder does not depend on the native decoder,
                # so the owned class still wins on interpreters without one.
                if builder is not None or saved_graph_supported():
                    tokenizer = TokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
                    if builder is not None:
                        tokenizer._enable_owned_decode(builder)
                    return tokenizer
        return _RustTokenizersBackend.from_pretrained(model_id_or_path, **kwargs)
