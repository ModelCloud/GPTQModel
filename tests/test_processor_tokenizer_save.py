# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from gptqmodel.models.ports.kosmos2.processing import Kosmos2Processor
from gptqmodel.models.ports.native.clip.image_processing_clip import CLIPImageProcessor
from gptqmodel.models.ports.pp_chart2table.processing import PPChart2TableImageProcessor, PPChart2TableProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend


def _backend():
    backend = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, **{str(i): i for i in range(4, 64)}},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    return backend


def _stock_tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=_backend(), pad_token="[PAD]", eos_token="[EOS]", bos_token="[BOS]", unk_token="[UNK]"
    )


def _owned_tokenizer():
    return TokenizersBackend(
        tokenizer_object=_backend(), pad_token="[PAD]", eos_token="[EOS]", bos_token="[BOS]", unk_token="[UNK]"
    )


@pytest.mark.parametrize(
    "tokenizer_factory", [_stock_tokenizer, _owned_tokenizer], ids=["stock", "owned"]
)
def test_processor_mixin_save_preserves_tokenizer_assets(tmp_path, tokenizer_factory):
    processor = PPChart2TableProcessor(PPChart2TableImageProcessor(), _owned_tokenizer())
    processor.tokenizer = tokenizer_factory()
    processor.save(tmp_path)

    assert (tmp_path / "processor_config.json").is_file()
    assert (tmp_path / "tokenizer_config.json").is_file()
    assert (tmp_path / "tokenizer.json").is_file()
    restored = TokenizersBackend.load(tmp_path)
    assert restored("4 30 unknown", add_special_tokens=False)["input_ids"] == [4, 30, 3]


@pytest.mark.parametrize(
    "tokenizer_factory", [_stock_tokenizer, _owned_tokenizer], ids=["stock", "owned"]
)
def test_processor_save_preserves_tokenizer_assets(tmp_path, tokenizer_factory):
    processor = Kosmos2Processor(CLIPImageProcessor(), _owned_tokenizer())
    processor.tokenizer = tokenizer_factory()
    processor.save(tmp_path)

    assert (tmp_path / "tokenizer_config.json").is_file()
    assert (tmp_path / "tokenizer.json").is_file()
    restored = TokenizersBackend.load(tmp_path)
    assert restored("4 30 unknown", add_special_tokens=False)["input_ids"] == [4, 30, 3]
