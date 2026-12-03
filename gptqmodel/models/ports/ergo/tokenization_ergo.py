# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load Amazon's serialized tokenizer and use its chat and response templates."""
from transformers.tokenization_utils_tokenizers import TokenizersBackend


class ErgoTokenizer(TokenizersBackend):
    bos_token = "<bos>"
    eos_token = "<ctrl100>"
    pad_token = "<pad>"
    unk_token = "<unk>"
