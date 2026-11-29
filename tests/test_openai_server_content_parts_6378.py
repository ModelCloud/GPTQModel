# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""#6378: the OpenAI server must flatten content-part arrays before templating.

The Chat Completions API accepts ``content`` as a string or as an array of
content parts. The server passed the array straight to ``apply_chat_template``,
so a Qwen2.5 template raised ``can only concatenate str (not "list") to str``
(HTTP 500) and a Llama-3.x template rendered the Python repr of the list into
the prompt (silently inflating it and conditioning the model on text the caller
never sent).
"""

import pytest
import torch


httpx = pytest.importorskip("httpx")
TestClient = pytest.importorskip("fastapi.testclient").TestClient
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from gptqmodel.utils import openai_server


# Resolved lazily so the file still collects on a tree that lacks the helpers,
# and the behavioural cases below fail with the real symptom instead of an
# ImportError.
OpenAiServer = openai_server.OpenAiServer


pytestmark = [pytest.mark.cpu]

_GENERATED_TEXT_IDS = [65, 66, 67, 68, 69, 70, 71]
_GENERATED_EOS_ID = 94


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {chr(32 + offset): offset for offset in range(95)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="~", pad_token=" "
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n"
        "{% endfor %}assistant:"
    )
    return tokenizer


class _StubConfig:
    name_or_path = "stub-model"


class _StubModel:
    """Scripted generation; records the prompt it was asked to continue."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.config = _StubConfig()
        self.device = "cpu"
        self.calls = []
        self.generated_ids = [*_GENERATED_TEXT_IDS, _GENERATED_EOS_ID]

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["input_ids"]
        sequences = kwargs.get("num_return_sequences") or 1
        row = self.generated_ids[: kwargs.get("max_new_tokens", len(self.generated_ids))]
        generated = torch.tensor([row] * sequences, dtype=prompt.dtype)
        return torch.cat([prompt.repeat(sequences, 1), generated], dim=1)


@pytest.fixture(scope="module")
def tokenizer():
    return _tiny_tokenizer()


@pytest.fixture()
def model(tokenizer):
    return _StubModel(tokenizer)


@pytest.fixture()
def client(model):
    server = OpenAiServer(model=model)
    yield TestClient(server.app)
    server.shutdown()


def _chat(client, content, role="user", **payload):
    body = {"model": "stub-model", "messages": [{"role": role, "content": content}]}
    body.update(payload)
    return client.post("/v1/chat/completions", json=body)


def _prompt_ids(model):
    """The exact token ids the server templated for the last call."""

    return model.calls[-1]["input_ids"][0].tolist()


def _reference_ids(tokenizer, content):
    """Token ids the same message produces when ``content`` is a plain string."""

    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        return_tensors="pt",
    )
    ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    return ids[0].tolist()


def test_plain_string_content_still_works(client, model, tokenizer):
    response = _chat(client, "hi")

    assert response.status_code == 200, response.text
    assert _prompt_ids(model) == _reference_ids(tokenizer, "hi")


def test_single_text_part_is_flattened(client, model, tokenizer):
    response = _chat(client, [{"type": "text", "text": "hi"}])

    assert response.status_code == 200, response.text
    # Exactly the string form: no Python repr, no extra tokens.
    assert _prompt_ids(model) == _reference_ids(tokenizer, "hi")
    assert response.json()["usage"]["prompt_tokens"] == len(_reference_ids(tokenizer, "hi"))


def test_multiple_text_parts_are_concatenated_in_order(client, model, tokenizer):
    response = _chat(
        client,
        [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
    )

    assert response.status_code == 200, response.text
    assert _prompt_ids(model) == _reference_ids(tokenizer, "ab")


def test_content_part_array_matches_the_string_form_for_a_system_prompt(
    client, model, tokenizer
):
    """The array form must not change the prompt or the reported usage."""

    string_body = client.post(
        "/v1/chat/completions",
        json={
            "model": "stub-model",
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
        },
    )
    parts_body = client.post(
        "/v1/chat/completions",
        json={
            "model": "stub-model",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "be brief"}]},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            ],
        },
    )

    assert string_body.status_code == 200, string_body.text
    assert parts_body.status_code == 200, parts_body.text
    assert (
        string_body.json()["usage"]["prompt_tokens"]
        == parts_body.json()["usage"]["prompt_tokens"]
    )


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}],
        [{"type": "input_audio", "input_audio": {"data": "AAA", "format": "wav"}}],
        [{"type": "text"}],
        [{"type": "text", "text": 7}],
        [42],
        {"type": "text", "text": "hi"},
        7,
    ],
)
def test_unusable_content_is_rejected_with_400(client, content):
    response = _chat(client, content)

    assert response.status_code == 400, response.text
    assert response.json()["detail"]


def _flatten():
    helper = getattr(openai_server, "_flatten_content_parts", None)
    assert helper is not None, "the server does not flatten content parts"
    return helper


def _normalize():
    helper = getattr(openai_server, "_normalize_chat_messages", None)
    assert helper is not None, "the server does not normalize chat messages"
    return helper


def test_flatten_content_parts_unit_cases():
    flatten = _flatten()

    assert flatten("hi") == "hi"
    assert flatten(None) == ""
    assert flatten([]) == ""
    assert flatten([{"text": "a"}, "b"]) == "ab"


def test_normalize_preserves_the_other_message_fields():
    normalized = _normalize()(
        [{"role": "user", "name": "tester", "content": [{"type": "text", "text_id": 1, "text": "hi"}]}]
    )

    assert normalized == [{"role": "user", "name": "tester", "content": "hi"}]
