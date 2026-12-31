# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel.models.ports.inkling2 import Inkling2TextConfig
from gptqmodel.models.ports.inkling2_loop.configuration import Inkling2LoopTextConfig
from gptqmodel.models.ports.native.inkling.configuration_inkling import InklingTextConfig
from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
from tests.test_standalone_inkling import reference_model, tiny_text


@pytest.mark.parametrize("cls", [InklingTextConfig, Inkling2TextConfig, Inkling2LoopTextConfig])
def test_vocabulary_roundtrip(cls, tmp_path):
    assert cls(vocabulary=cls.VocabularyConfig()).to_dict() == cls().to_dict()
    fields = {"embedding_rows": 64, "visible_tokens": 60, "output_rows": 62}
    config = cls(vocabulary=fields)
    assert config.to_dict() == cls(vocab=64, unpadded_vocab_size=60, lm_head_size=62).to_dict()
    assert {"vocab_size", "vocab", "unpadded_vocab_size", "lm_head_size"}.isdisjoint(vars(config))
    assert config.vocab == config.vocabulary.embedding_rows == 64
    config.vocabulary = {"embedding_rows": 80, "output_rows": 70}
    config.save(tmp_path)
    assert cls.load(tmp_path).vocabulary == config.vocabulary
    with pytest.raises(ValueError, match="Conflicting"):
        cls(vocabulary=fields, vocab=65)


def test_implicit_original_vocabulary_tracks_embedding_rows():
    config = InklingTextConfig(vocab=64)
    config.vocab_size = 96
    assert config.vocabulary.visible_tokens == config.vocabulary.output_rows == config.vocab == 96
    assert config.unpadded_vocab_size is None
    assert "lm_head_size" not in config.to_dict()
    source = {"model_type": "inkling_mm_model", "text_config": {"vocab_size": 64, "unpadded_vocab_size": None}}
    normalized = model_dimensions(source)
    assert normalized["text_config"]["vocabulary"].visible_tokens == 64
    assert checkpoint_dimensions(normalized, source=source) == source


@pytest.mark.parametrize("tied,expected", [(False, 63), (True, 64)])
def test_original_causal_head_rows(tied, expected, tmp_path):
    model = reference_model(dict(tiny_text(), model_type="inkling_text", tie_word_embeddings=tied))
    ids = torch.tensor([[1, 2]])
    assert model.config.vocabulary.output_rows == model.lm_head.weight.shape[0] == expected
    assert model(ids).logits.shape[-1] == expected
    model.save(tmp_path)
    restored = type(model).load(tmp_path, attn_implementation="eager").eval()
    assert restored(ids).logits.shape[-1] == expected


def test_omitted_physical_rows_reload_from_checkpoint(tmp_path):
    config = dict(tiny_text(), model_type="inkling_text", lm_head_size=64)
    model = reference_model(config)
    ids = torch.tensor([[1, 2]])
    with torch.inference_mode():
        expected = model(ids).logits
    assert expected.shape[-1] == 63
    model.save(tmp_path, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    path = tmp_path / "config.json"
    data = json.loads(path.read_text())
    del data["lm_head_size"]
    path.write_text(json.dumps(data))
    reloaded = type(model).load(tmp_path, attn_implementation="eager").eval()
    assert reloaded.config.vocabulary.output_rows == reloaded.lm_head.weight.shape[0] == 64
    assert "lm_head_size" not in reloaded.config.to_dict()
    with torch.inference_mode():
        torch.testing.assert_close(reloaded(ids).logits, expected, atol=0, rtol=0)
