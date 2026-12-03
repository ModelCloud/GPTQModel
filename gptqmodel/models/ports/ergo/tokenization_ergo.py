# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load Amazon's serialized tokenizer and use its chat and response templates."""
from transformers.tokenization_utils_tokenizers import TokenizersBackend


class ErgoTokenizer(TokenizersBackend):
    """The release ships its full byte-level BPE and special tokens in tokenizer.json."""
