# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.ports.donut.configuration import DonutConfig
from gptqmodel.models.ports.donut.modeling import DonutForConditionalGeneration
from gptqmodel.models.ports.runtime import BaseModelOutput
from gptqmodel.models.ports.trocr_vision import TrOCRForConditionalGeneration, TrOCRImageTextConfig
from tests.module_tree.test_donut_local_port import _options as donut_options
from tests.module_tree.test_trocr_vision_port import _options as trocr_options


@pytest.fixture(params=["donut", "trocr"])
def model(request):
    if request.param == "donut":
        cls, config, options = DonutForConditionalGeneration, DonutConfig, donut_options()
    else:
        cls, config, options = TrOCRForConditionalGeneration, TrOCRImageTextConfig, trocr_options()
    options.pop("decoder_start_token_id", None)
    options["decoder"].update(cross_attention_hidden_size=None, decoder_vocab_size=64, decoder_start_token_id=5)
    return cls(config.from_dict(options)).eval()


@torch.no_grad()
def test_image_projection_runs_only_for_missing_cross_attention(model):
    ids = torch.tensor([[2, 9, 7, 4, 6]])
    memory = BaseModelOutput(last_hidden_state=torch.randn(1, 19, model.config.encoder.hidden_size))
    expected = model(encoder_outputs=memory, decoder_input_ids=ids, use_cache=False).logits
    calls = []
    hook = model.encoder_projection.register_forward_pre_hook(lambda _, args: calls.append(args[0].size(1)))
    try:
        prefix = model(encoder_outputs=memory, decoder_input_ids=ids[:, :3], use_cache=True, logits_to_keep=1)
        cache = prefix.cache
        step = model(encoder_outputs=memory, decoder_input_ids=ids[:, 3:4], cache=cache)
        assert calls == [19]
        cache.is_updated[1] = False
        cache.cross_attention_cache.layers[1].reset()
        tail = model(encoder_outputs=memory, decoder_input_ids=ids[:, 4:], cache=cache)
        assert calls == [19, 19]
    finally:
        hook.remove()
    torch.testing.assert_close(torch.cat((prefix.logits, step.logits, tail.logits), dim=1), expected[:, 2:])


@torch.no_grad()
def test_decoder_defaults_and_aligned_loss(model):
    labels = torch.tensor([[7, -100, 4, 2]])
    ids = model.prepare_decoder_input_ids_from_labels(labels)
    assert ids.tolist() == [[5, 7, model.config.pad_token_id, 4]]
    memory = BaseModelOutput(last_hidden_state=torch.randn(1, 19, model.config.encoder.hidden_size))
    expected = model(encoder_outputs=memory, decoder_input_ids=ids, use_cache=False)
    actual = model(encoder_outputs=memory, labels=labels, logits_to_keep=1, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, torch.nn.functional.cross_entropy(expected.logits.transpose(1, 2), labels))


@torch.no_grad()
def test_decoder_vocab_survives_padded_resize_and_reload(model, tmp_path):
    model.resize_token_embeddings(69, pad_to_multiple_of=8, mean_resizing=False)
    assert model.config.decoder.decoder_vocab_size == model.decoder.config.vocab == 72
    model.save(tmp_path)
    restored = type(model).load(tmp_path).eval()
    assert restored.get_input_embeddings().num_embeddings == restored.get_output_embeddings().out_features == 72
    memory = BaseModelOutput(last_hidden_state=torch.randn(1, 19, model.config.encoder.hidden_size))
    inputs = {"encoder_outputs": memory, "decoder_input_ids": torch.tensor([[5, 71]])}
    torch.testing.assert_close(restored(**inputs).logits, model(**inputs).logits)


@pytest.mark.parametrize("hidden, attentions", [(False, False), (True, True), (False, True)])
@torch.no_grad()
def test_vision_encoder_tuple_replay(model, hidden, attentions):
    height, width = model.config.encoder.image_size
    encoded = model.encoder(torch.randn(1, 3, height, width), output_hidden_states=hidden, output_attentions=attentions)
    ids = torch.tensor([[0, 6, 9]])
    expected = model(encoder_outputs=encoded, decoder_input_ids=ids)
    actual = model(encoder_outputs=encoded.to_tuple(), decoder_input_ids=ids)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.encoder_hidden_states, expected.encoder_hidden_states)
    torch.testing.assert_close(actual.encoder_attentions, expected.encoder_attentions)
