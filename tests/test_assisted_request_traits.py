# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime.cache import Cache, DynamicCompressedLayer, LinearAttnLayer


@pytest.fixture
def model():
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )).eval()


def test_early_exit(model):
    ids = torch.tensor([[1, 5, 8]])
    options = {"max_new_tokens": 5, "do_sample": False, "eos_token_id": None}
    expected = model.generate(ids, **options)
    counts = [0, 0]

    def count(layer, args):
        assert model.config.layers_hidden == 2
        counts[int(layer is model.model.layers[1])] += 1

    for layer in model.model.layers:
        layer.register_forward_pre_hook(count)
    result = model.generate(ids, assistant_early_exit=1, **options)
    assert torch.equal(expected, result)
    assert counts[0] > counts[1] > 0
    with pytest.raises(ValueError, match="assistant_early_exit"):
        model.generate(ids, assistant_early_exit=2, **options)


def test_recording():
    layer = LinearAttnLayer()
    cache = Cache(layers=[layer])
    with cache.assisted_recording(3):
        assert layer.record_past and layer.recurrent_states_to_keep == 3
    assert not layer.record_past
    layer.activate_past_recording(2)
    history = layer.recurrent_states_history
    with pytest.raises(RuntimeError):
        with cache.assisted_recording(5):
            assert layer.recurrent_states_history is not history
            raise RuntimeError
    assert layer.record_past and layer.recurrent_states_to_keep == 2
    assert layer.recurrent_states_history is history


class Tokenizer:
    def __init__(self, mask):
        self.mask = mask
        self.encoded = []

    def get_vocab(self):
        return {str(i): i ^ self.mask for i in range(64 - self.mask)}

    def decode(self, ids, **kwargs):
        return " ".join(str(i ^ self.mask) for i in ids.flatten().tolist())

    def __call__(self, text, **kwargs):
        if text == " ":
            return {"input_ids": []}
        ids = torch.tensor([[int(i) ^ self.mask for i in text.split()]])
        self.encoded.append(ids)
        return {"input_ids": ids}


def test_equal_size_distinct_tokenizers(model):
    ids = torch.tensor([[1, 5, 8]])
    target, draft = Tokenizer(0), Tokenizer(1)
    options = {"max_new_tokens": 5, "do_sample": False, "eos_token_id": None}
    expected = model.generate(ids, **options)
    result = model.generate(ids, assistant_model=model, tokenizer=target, assistant_tokenizer=draft, **options)
    assert torch.equal(draft.encoded[0], ids ^ 1)
    assert torch.equal(expected, result)
    with pytest.raises(ValueError, match="tokenizer"):
        model.generate(ids, assistant_model=model, assistant_tokenizer=draft, **options)


def test_failed_draft_does_not_change_model(model):
    ids = torch.tensor([[1, 4, 3]])
    expected = model.generate(ids, max_new_tokens=4)

    def fail(layer, args):
        raise RuntimeError("draft failure")

    handle = model.model.layers[0].register_forward_pre_hook(fail)
    with pytest.raises(RuntimeError, match="draft failure"):
        model.generate(ids, assistant_early_exit=1, max_new_tokens=4)
    handle.remove()
    assert model.config.layers_hidden == 2
    assert torch.equal(model.generate(ids, max_new_tokens=4), expected)


def test_compressed_history_survives_verification():
    layer = DynamicCompressedLayer()
    layer.activate_past_recording()
    layer.compression_history["prior"].append(1)
    cache = Cache(layers=[layer])
    with cache.assisted_recording(2):
        assert not layer.compression_history
        layer.compression_history["draft"].append(2)
    assert layer.record_past
    assert layer.compression_history == {"prior": [1]}


def test_sampled_translation_preserves_assistant_and_masks_unmapped_logits(model):
    from gptqmodel.models.ports.runtime.generation_candidate import AssistantVocabTranslatorCache

    target, draft = Tokenizer(0), Tokenizer(1)
    translator = AssistantVocabTranslatorCache.get_translator(target, draft, 64, model)
    logits = torch.arange(64, dtype=torch.float).reshape(1, 1, -1)
    mapped = translator.get_target_logits(logits)
    assert torch.equal(mapped[0, 0, :63], logits[0, 0, torch.arange(63) ^ 1])
    assert mapped[0, 0, 63].isneginf()
    assert AssistantVocabTranslatorCache.get_translator(target, draft, 66, model).target_vocab_size == 66
    previous = model.get_input_embeddings(), model.get_output_embeddings(), model.generation_config.repetition_penalty
    ids = torch.tensor([[1, 5, 8]])
    generated = model.generate(ids, assistant_model=model, tokenizer=target, assistant_tokenizer=draft,
                               do_sample=True, max_new_tokens=5, eos_token_id=None)
    assert generated.shape == (1, 8)
    assert previous == (model.get_input_embeddings(), model.get_output_embeddings(), model.generation_config.repetition_penalty)
