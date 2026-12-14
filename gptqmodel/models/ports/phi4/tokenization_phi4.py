# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: MIT
"""The released serialized BPE, not TF5's differently constructed GPT2 regex."""

from transformers import TokenizersBackend as Phi4MMTokenizer

from gptqmodel_torch.tokenization.owned_serialized import enable_owned_serialized_decode


__all__ = ["Phi4MMTokenizer"]


def enable_owned_phi4mm_decode(tokenizer, options):
    return enable_owned_serialized_decode(tokenizer, Phi4MMTokenizer, options)


class Phi4MMTokenizerLoader:
    @staticmethod
    def from_pretrained(model_id_or_path, **kwargs):
        tokenizer = Phi4MMTokenizer.from_pretrained(model_id_or_path, **kwargs)
        return enable_owned_phi4mm_decode(tokenizer, kwargs)
