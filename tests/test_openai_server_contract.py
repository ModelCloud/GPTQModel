# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU-only contract tests for the OpenAI-compatible server.

These cover the three defects verified against the previous implementation:

1. unsafe defaults (``0.0.0.0:80``) with no authentication,
2. any request carrying ``stop`` returning HTTP 500, and
3. chat completions serialized with the legacy ``text_completion`` schema.
"""

import asyncio
import inspect
import threading
import time
from types import SimpleNamespace

import pytest
import torch


# FastAPI, its Starlette test client and httpx are optional server
# dependencies. Skip the module instead of failing collection when one of
# them is not installed.
httpx = pytest.importorskip("httpx")
TestClient = pytest.importorskip("fastapi.testclient").TestClient
Headers = pytest.importorskip("starlette.datastructures").Headers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from gptqmodel.models.base import BaseQModel
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.generation_result import GenerationResult
from gptqmodel.utils.openai_server import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_CHOICES,
    MAX_COMPLETION_TOKENS,
    MAX_REQUEST_BODY_BYTES,
    AuthenticationMiddleware,
    OpenAiServer,
    _bearer_token_matches,
    _token_digests,
)


pytestmark = [pytest.mark.cpu]


def _tiny_tokenizer() -> TokenizersBackend:
    # Byte-level BPE over printable ASCII so `StopStringCriteria` can build its vocab.
    # IDs must be contiguous for the embedding lookup in the stub Llama model.
    vocab = {chr(32 + offset): offset for offset in range(95)}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = TokenizersBackend(tokenizer_object=backend, eos_token="~", pad_token=" ")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n"
        "{% endfor %}assistant:"
    )
    return tokenizer


class _StubConfig:
    name_or_path = "stub-model"


# Printable ids from `_tiny_tokenizer`; the last one is EOS ("~").
_GENERATED_TEXT_IDS = [65, 66, 67, 68, 69, 70, 71]
_GENERATED_EOS_ID = 94


class _StubModel:
    """Deterministic stand-in for ``GPTQModel``.

    Scripted outputs keep token counts and finish reasons deterministic.
    The stop-string test uses native generation instead.
    """

    def __init__(self, tokenizer, generated_ids=None, ends_with_eos: bool = True):
        self.tokenizer = tokenizer
        self.config = _StubConfig()
        self.device = "cpu"
        self.calls = []
        if generated_ids is None:
            generated_ids = list(_GENERATED_TEXT_IDS)
            if ends_with_eos:
                generated_ids.append(_GENERATED_EOS_ID)
        self.generated_ids = list(generated_ids)

    def scripted_row(self, max_new_tokens: int) -> list:
        # Truncating never re-adds EOS, so a truncated row really was cut short.
        return self.generated_ids[: max(0, max_new_tokens)]

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["input_ids"]
        sequences = kwargs.get("num_return_sequences") or 1
        row = self.scripted_row(kwargs.get("max_new_tokens", len(self.generated_ids)))
        generated = torch.tensor([row] * sequences, dtype=prompt.dtype)
        return torch.cat([prompt.repeat(sequences, 1), generated], dim=1)


class _NativeModel(_StubModel):
    """Exercise stop-string matching with a tiny native Llama model."""

    def __init__(self, tokenizer):
        super().__init__(tokenizer)
        config = LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        self._llama = LlamaForCausalLM(config).eval()

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self._llama.generate(**kwargs)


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


def _chat(client, headers=None, **payload):
    body = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]}
    body.update(payload)
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_defaults_bind_loopback(model):
    # The default listener must not be reachable from the network.
    assert DEFAULT_HOST == "127.0.0.1"
    assert DEFAULT_PORT == 80

    from gptqmodel import ServerConfig

    assert inspect.signature(BaseQModel.serve).parameters["config"].default == ServerConfig()
    defaults = inspect.signature(ServerConfig).parameters
    assert defaults["host"].default == "127.0.0.1"
    assert defaults["port"].default == 80
    # Authentication is opt-in, and the key is part of the public API.
    assert "api_key" in defaults
    # Deployments that need a custom Host allowlist can pass it explicitly.
    assert "allowed_hosts" in defaults

    # A list of keys is accepted so one deployment can rotate keys.
    server = OpenAiServer(model=model, api_key=["k1", "k2"])
    assert server.api_keys == ["k1", "k2"]


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.0.13.153"])
def test_exposed_bind_without_key_is_refused(model, host):
    server = OpenAiServer(model=model)
    with pytest.raises(ValueError, match="without an API key"):
        server._validate_bind(host, server.api_keys)


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_loopback_bind_without_key_is_allowed(model, host):
    server = OpenAiServer(model=model)
    server._validate_bind(host, server.api_keys)


def test_exposed_bind_with_key_is_allowed(model):
    server = OpenAiServer(model=model, api_key="s3cret")
    server._validate_bind("0.0.0.0", server.api_keys)


def test_loopback_host_validation_rejects_dns_rebinding(model):
    server = OpenAiServer(model=model)
    server._install_host_validation("127.0.0.1")

    loopback = TestClient(server.app, base_url="http://127.0.0.1")
    assert loopback.get("/health").status_code == 200

    rebound = TestClient(server.app, base_url="http://evil.example")
    assert rebound.get("/health").status_code == 400


def test_max_tokens_is_capped(client):
    assert _chat(client, max_tokens=MAX_COMPLETION_TOKENS + 1).status_code == 422
    assert _chat(client, max_tokens=0).status_code == 422


def test_choice_count_is_capped(client):
    assert _chat(client, temperature=0.9, n=MAX_CHOICES + 1).status_code == 422


def test_oversized_request_body_is_rejected(client):
    body = {
        "model": "stub-model",
        "messages": [{"role": "user", "content": "x" * (MAX_REQUEST_BODY_BYTES + 1)}],
    }
    assert client.post("/v1/chat/completions", json=body).status_code == 413


def test_chat_completion_uses_chat_schema(client):
    # Budget must exceed the scripted sequence, otherwise it would end on `length`.
    response = _chat(client, max_tokens=len(_GENERATED_TEXT_IDS) + 1)
    assert response.status_code == 200

    body = response.json()
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert "text" not in choice
    assert choice["message"]["role"] == "assistant"
    assert isinstance(choice["message"]["content"], str)
    assert choice["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]


@pytest.mark.parametrize("config", [{}, {"name_or_path": ""}, {"name_or_path": "named-model"}])
def test_response_model_uses_config_name_or_local_checkpoint(tokenizer, tmp_path, config):
    """An unnamed config must not make every response report ``"model": ""``."""

    model = _StubModel(tokenizer)
    model.config = SimpleNamespace(**config)
    model.model_local_path = tmp_path
    server = OpenAiServer(model=model)
    try:
        response = _chat(TestClient(server.app))
    finally:
        server.shutdown()

    assert response.status_code == 200, response.text
    expected = config.get("name_or_path") or str(tmp_path)
    assert server.src == expected
    assert response.json()["model"] == expected


def test_stop_parameter_stops_generation_instead_of_failing(tokenizer):
    # Real native generation: this is the regression for `stop_strings`
    # without a tokenizer, so the stub must not stand in for the backend here.
    model = _NativeModel(tokenizer)
    client = TestClient(OpenAiServer(model=model).app)

    # Any in-vocabulary string exercises the same preprocessing path; deriving it
    # from sampled output would make the test depend on random weights.
    response = _chat(client, temperature=0, max_tokens=8, stop=["abc"])
    assert response.status_code == 200, response.text

    call = model.calls[-1]
    # Pass the tokenizer alongside the stop strings so generation can match them.
    assert call["stop_strings"] == ["abc"]
    assert call["tokenizer"] is model.tokenizer
    assert isinstance(response.json()["choices"][0]["message"]["content"], str)


def test_stop_accepts_a_plain_string(client, model):
    response = _chat(client, temperature=0, stop="abc")
    assert response.status_code == 200, response.text
    assert model.calls[-1]["stop_strings"] == ["abc"]


def test_blank_stop_entries_are_ignored(client, model):
    response = _chat(client, temperature=0, stop=["", None])
    assert response.status_code == 200, response.text
    assert "stop_strings" not in model.calls[-1]


def test_blank_scalar_stop_is_ignored_like_a_blank_list_entry(client, model):
    # `stop=""` used to be forwarded as [""], which either fails stop-string
    # preprocessing (500) or matches at position zero and drops the whole answer.
    response = _chat(client, temperature=0, stop="")
    assert response.status_code == 200, response.text
    assert "stop_strings" not in model.calls[-1]

    content = response.json()["choices"][0]["message"]["content"]
    assert content.strip(), "an empty stop string must not truncate the completion"


def test_blank_scalar_stop_is_ignored_for_runtime_adapters(model):
    # Runtime adapters receive the OpenAI-style `stop` instead of `stop_strings`.
    class _RuntimeStub(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self._runtime_generate = object()

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return "alpha beta"

    runtime_model = _RuntimeStub(model.tokenizer)
    client = TestClient(OpenAiServer(model=runtime_model).app)

    response = _chat(client, temperature=0, stop="")
    assert response.status_code == 200, response.text
    assert "stop" not in runtime_model.calls[-1]
    assert response.json()["choices"][0]["message"]["content"] == "alpha beta"


def test_greedy_decoding_does_not_request_multiple_sequences(client, model):
    # `num_return_sequences` without sampling makes Hugging Face raise, so n=1 must omit it.
    assert _chat(client, temperature=0).status_code == 200
    assert "num_return_sequences" not in model.calls[-1]

    assert _chat(client, temperature=0.7, n=2).status_code == 200
    assert model.calls[-1]["num_return_sequences"] == 2


def test_greedy_with_multiple_sequences_is_rejected_not_a_server_error(client, model):
    # `n > 1` without sampling makes the backend raise; that must be a 400, not a 500.
    response = _chat(client, temperature=0, n=2)
    assert response.status_code == 400, response.text
    assert "temperature" in response.json()["detail"]
    assert model.calls == [] or "num_return_sequences" not in model.calls[-1]


def test_finish_reason_is_length_when_the_token_budget_runs_out(client):
    # One token is well under the stub's stop condition, so generation is truncated.
    body = _chat(client, temperature=0, max_tokens=1).json()
    assert body["choices"][0]["finish_reason"] == "length"


def test_finish_reason_is_stop_when_a_stop_string_truncates(client):
    # The script emits seven characters, so a five character stop string leaves a
    # prefix: the completion is cut, and the reason is promoted from `length`.
    stop = "bcdef"
    body = _chat(client, temperature=0, max_tokens=len(_GENERATED_TEXT_IDS) + 1, stop=[stop]).json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["choices"][0]["message"]["content"] == "a"


def test_usage_sums_tokens_across_returned_sequences(client, model):
    # 3 sequences of 6 tokens each; the script is fixed so the sum is exact.
    response = _chat(client, temperature=0.9, n=3, max_tokens=6)
    assert response.status_code == 200, response.text

    body = response.json()
    assert len(body["choices"]) == 3
    # Usage covers every returned sequence, so it cannot equal a single sequence's length.
    assert [choice["finish_reason"] for choice in body["choices"]] == ["length"] * 3
    assert body["usage"]["completion_tokens"] == 3 * 6
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + 18


def test_finish_reason_and_usage_when_pad_and_eos_share_an_id(tokenizer):
    # Qwen and Mistral reuse one id for padding and EOS. Masking every pad id
    # also deleted the terminating EOS, which reported a real stop as `length`
    # and under-counted the sequence.
    eos = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token_id == tokenizer.eos_token_id

    first, second = 65, 66

    class _Fixed(_StubModel):
        def generate(self, **kwargs):
            self.calls.append(kwargs)
            prompt = kwargs["input_ids"]
            # Row 0 ends on EOS; row 1 was cut by the budget. Hugging Face pads
            # the finished row with `pad_token_id`, which is the same EOS id here.
            rows = torch.tensor([[first, second, eos, eos], [first, second, 67, 68]])
            return torch.cat([prompt.repeat(len(rows), 1), rows], dim=1)

    client = TestClient(OpenAiServer(model=_Fixed(tokenizer)).app)
    body = _chat(client, temperature=0.7, n=2, max_tokens=4).json()

    assert [choice["finish_reason"] for choice in body["choices"]] == ["stop", "length"]
    assert [choice["message"]["content"] for choice in body["choices"]] == ["ab", "abcd"]
    # 3 tokens for the EOS row (including the EOS) plus 4 for the truncated row.
    assert body["usage"]["completion_tokens"] == 7


def test_runtime_adapter_text_does_not_fabricate_usage_or_finish_reason(model):
    class _TextAdapter(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self._runtime_generate = object()

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return "alpha beta"

    client = TestClient(OpenAiServer(model=_TextAdapter(model.tokenizer)).app)
    body = _chat(client, temperature=0).json()

    assert body["choices"][0]["message"]["content"] == "alpha beta"
    # Reported as unknown rather than as a fabricated zero or a constant "stop".
    assert body["choices"][0]["finish_reason"] is None
    assert body["usage"]["completion_tokens"] is None
    assert body["usage"]["total_tokens"] is None
    assert body["usage"]["prompt_tokens"] > 0


def test_runtime_adapter_can_report_its_own_usage_and_finish_reason(model):
    class _ReportingAdapter(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self._runtime_generate = object()

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return [
                GenerationResult("alpha", completion_tokens=5, finish_reason="stop"),
                GenerationResult("beta", completion_tokens=7, finish_reason="length"),
            ]

    client = TestClient(OpenAiServer(model=_ReportingAdapter(model.tokenizer)).app)
    body = _chat(client, temperature=0.7, n=2).json()

    assert [choice["message"]["content"] for choice in body["choices"]] == ["alpha", "beta"]
    assert [choice["finish_reason"] for choice in body["choices"]] == ["stop", "length"]
    assert body["usage"]["completion_tokens"] == 12
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + 12


def test_runtime_adapter_mappings_are_not_iterated_as_sequences(model):
    class _MappingAdapter(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self._runtime_generate = object()

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return {"text": "alpha", "meta": "ignored"}

    client = TestClient(OpenAiServer(model=_MappingAdapter(model.tokenizer)).app)
    body = _chat(client, temperature=0, max_tokens=4).json()

    # A mapping is one result; iterating it would emit one choice per key.
    assert len(body["choices"]) == 1
    assert body["choices"][0]["message"]["content"] == "alpha"


def test_runtime_adapter_unusable_result_is_an_error_not_silent_text(model):
    class _NoneAdapter(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self._runtime_generate = object()

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return None

    client = TestClient(OpenAiServer(model=_NoneAdapter(model.tokenizer)).app, raise_server_exceptions=False)
    response = _chat(client, temperature=0)

    assert response.status_code == 500
    assert "NoneType" in response.json()["detail"]


def test_generation_does_not_block_the_event_loop(model):
    # A synchronous handler stalls every other task for the whole generation,
    # so a liveness probe times out and a healthy service gets restarted.
    # A ticker measures the largest gap in the loop instead of the latency of a
    # request issued after the block, which cannot distinguish the two cases.
    class _Slow(_StubModel):
        def generate(self, **kwargs):
            time.sleep(0.4)
            return "alpha"

    server = OpenAiServer(model=_Slow(model.tokenizer))
    body = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
    gaps = []

    async def scenario():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            async def ticker():
                last = time.perf_counter()
                while True:
                    await asyncio.sleep(0.01)
                    now = time.perf_counter()
                    gaps.append(now - last)
                    last = now

            tick = asyncio.create_task(ticker())
            response = await client.post("/v1/chat/completions", json=body)
            tick.cancel()
            return response.status_code

    assert asyncio.run(scenario()) == 200
    # A blocking handler keeps the loop from ticking at all, so an empty sample
    # is the worst outcome, not a reason to skip the check.
    assert gaps, "the ticker never ran: the loop was blocked for the whole generation"
    assert max(gaps) < 0.2, f"event loop stalled for {max(gaps):.2f}s during generation"


def test_concurrent_generations_are_serialised(model):
    # The endpoint runs in a threadpool now, so the model itself must stay
    # single-entry: one device cannot serve two generations at once.
    active = []
    overlap = []

    class _Tracking(_StubModel):
        def generate(self, **kwargs):
            active.append(1)
            if len(active) > 1:
                overlap.append(len(active))
            time.sleep(0.2)
            active.pop()
            return "alpha"

    server = OpenAiServer(model=_Tracking(model.tokenizer))
    body = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}

    async def scenario():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            responses = await asyncio.gather(
                *[client.post("/v1/chat/completions", json=body) for _ in range(3)]
            )
            return [response.status_code for response in responses]

    assert asyncio.run(scenario()) == [200, 200, 200]
    assert overlap == [], f"{len(overlap)} concurrent generations reached the model"


def test_rejects_empty_messages(client):
    response = client.post("/v1/chat/completions", json={"model": "stub-model", "messages": []})
    assert response.status_code == 400


def test_no_authentication_required_when_no_key_configured(client):
    assert _chat(client).status_code == 200


def test_token_comparison_compares_every_configured_key(model):
    # Every configured key is compared, so the work does not reveal which one
    # matched, and the digests are fixed length so it cannot reveal key length.
    api_tokens = _token_digests(["k1", "k2"])
    assert len({len(token) for token in api_tokens}) == 1

    assert _bearer_token_matches("Bearer k1", api_tokens) is True
    assert _bearer_token_matches("Bearer k2", api_tokens) is True
    assert _bearer_token_matches("Bearer k", api_tokens) is False
    assert _bearer_token_matches("Bearer ", api_tokens) is False
    assert _bearer_token_matches("", api_tokens) is False
    assert _bearer_token_matches("Bearer anything", []) is False


def test_middleware_verify_token_accepts_any_configured_key(model):
    middleware = AuthenticationMiddleware(app=None, tokens=["k1", "k2"])

    def headers_of(value):
        raw = [(b"authorization", value)] if value else []
        return Headers(scope={"type": "http", "headers": raw})

    assert middleware.verify_token(headers_of(b"Bearer k1")) is True
    assert middleware.verify_token(headers_of(b"Bearer k2")) is True
    assert middleware.verify_token(headers_of(b"Bearer nope")) is False
    assert middleware.verify_token(headers_of(b"k1")) is False
    assert middleware.verify_token(headers_of(None)) is False


def test_configured_api_key_is_enforced(model):
    client = TestClient(OpenAiServer(model=model, api_key="s3cret").app)

    assert _chat(client).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer wrong"}).status_code == 401
    # A non-bearer scheme must not be accepted.
    assert _chat(client, headers={"Authorization": "s3cret"}).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_api_key_can_be_supplied_by_environment(model, monkeypatch):
    monkeypatch.setenv("GPTQMODEL_OPENAI_API_KEY", "from-env")
    client = TestClient(OpenAiServer(model=model).app)

    assert _chat(client).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer from-env"}).status_code == 200


def test_explicit_api_key_argument_beats_environment(model, monkeypatch):
    monkeypatch.setenv("GPTQMODEL_OPENAI_API_KEY", "from-env")
    client = TestClient(OpenAiServer(model=model, api_key="explicit").app)

    # Explicit keys replace the environment fallback instead of being merged into it.
    assert _chat(client, headers={"Authorization": "Bearer from-env"}).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer explicit"}).status_code == 200


@pytest.mark.parametrize("explicit", [[], (), ["", ""], ""])
def test_explicitly_empty_api_key_disables_environment_fallback(model, monkeypatch, explicit):
    # Only `None` may consult the environment; any explicit value is authoritative,
    # otherwise `api_key=[]` would silently re-enable an inherited key.
    monkeypatch.setenv("GPTQMODEL_OPENAI_API_KEY", "from-env")
    client = TestClient(OpenAiServer(model=model, api_key=explicit).app)

    assert _chat(client).status_code == 200
    assert _chat(client, headers={"Authorization": "Bearer from-env"}).status_code == 200


def test_multiple_api_keys_are_all_accepted(model):
    client = TestClient(OpenAiServer(model=model, api_key=["k1", "k2"]).app)

    assert _chat(client).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer k1"}).status_code == 200
    assert _chat(client, headers={"Authorization": "Bearer k2"}).status_code == 200
    assert _chat(client, headers={"Authorization": "Bearer k3"}).status_code == 401


def test_blank_env_key_counts_as_no_key(model, monkeypatch):
    # A blank key is filtered out, so it means "no key configured".
    monkeypatch.setenv("GPTQMODEL_OPENAI_API_KEY", "")
    assert _chat(TestClient(OpenAiServer(model=model).app)).status_code == 200


def test_blank_entries_do_not_weaken_a_configured_key(model):
    client = TestClient(OpenAiServer(model=model, api_key=["", "k1"]).app)

    assert _chat(client).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer "}).status_code == 401
    assert _chat(client, headers={"Authorization": "Bearer k1"}).status_code == 200


def test_health_endpoint_is_not_guarded(model):
    client = TestClient(OpenAiServer(model=model, api_key="s3cret").app)

    assert client.get("/v1/models").status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200


def test_options_preflight_bypasses_authentication(model):
    client = TestClient(OpenAiServer(model=model, api_key="s3cret").app)

    response = client.options("/v1/chat/completions")
    assert response.status_code != 401


def test_shutdown_allowed_from_loopback(model):
    server = OpenAiServer(model=model)
    called = []
    server.shutdown = lambda: called.append(True)
    client = TestClient(server.app, client=("127.0.0.1", 50000))

    assert client.get("/shutdown").status_code == 200
    assert called == [True]


def test_shutdown_requires_the_key_from_loopback_when_one_is_configured(model):
    # A page on the server host can issue this cross-site GET, so loopback must
    # not substitute for the configured key.
    server = OpenAiServer(model=model, api_key="s3cret")
    called = []
    server.shutdown = lambda: called.append(True)
    client = TestClient(server.app, client=("127.0.0.1", 50000))

    assert client.get("/shutdown").status_code == 403
    assert called == []

    assert client.get("/shutdown", headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert called == []

    assert client.get("/shutdown", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert called == [True]


def test_shutdown_rejected_from_remote_caller_without_key(model):
    server = OpenAiServer(model=model)
    called = []
    server.shutdown = lambda: called.append(True)
    client = TestClient(server.app, client=("203.0.113.9", 50000))

    assert client.get("/shutdown").status_code == 403
    assert called == []


def test_shutdown_allowed_from_remote_caller_with_key(model):
    server = OpenAiServer(model=model, api_key="s3cret")
    called = []
    server.shutdown = lambda: called.append(True)
    client = TestClient(server.app, client=("203.0.113.9", 50000))

    assert client.get("/shutdown", headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert called == []

    assert client.get("/shutdown", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert called == [True]


def test_shutdown_is_not_reachable_without_valid_token_when_client_host_is_unparseable(model):
    # TestClient's default peer ("testclient") is not an IP, so it must not count as loopback.
    server = OpenAiServer(model=model)
    called = []
    server.shutdown = lambda: called.append(True)

    assert TestClient(server.app).get("/shutdown").status_code == 403
    assert called == []


def test_stream_parameter_rejected_with_400(client):
    response = _chat(client, stream=True)
    assert response.status_code == 400
    assert "Streaming is not currently supported" in response.json()["detail"]


def test_max_completion_tokens_aliases_max_tokens(client, model):
    response = _chat(client, max_completion_tokens=5)
    assert response.status_code == 200
    assert model.calls[-1]["max_new_tokens"] == 5

    assert _chat(client, max_completion_tokens=0).status_code == 422
    assert _chat(client, max_completion_tokens=MAX_COMPLETION_TOKENS + 1).status_code == 422


def test_negative_temperature_rejected(client):
    assert _chat(client, temperature=-0.5).status_code == 422


def test_unknown_request_fields_rejected_extra_forbid(client):
    assert _chat(client, unrecognized_field="bad").status_code == 422


def test_seed_honored(client, model):
    response = _chat(client, seed=1234)
    assert response.status_code == 200


def test_seed_is_applied_to_native_generation(model):
    class _RecordingSeed(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self.seen_seeds = []

        def generate(self, **kwargs):
            # Read the live seed the way a sampling kernel would.
            self.seen_seeds.append(torch.initial_seed())
            return super().generate(**kwargs)

    stub = _RecordingSeed(model.tokenizer)
    client = TestClient(OpenAiServer(model=stub).app)

    assert _chat(client, temperature=0.7, seed=4321).status_code == 200
    assert stub.seen_seeds == [4321]


def test_seed_does_not_leak_into_the_global_rng(model):
    # `generate` has no seed argument, so the server seeds the process RNG.
    # Leaving that seed applied would move every later unseeded caller onto
    # this request's random stream.
    client = TestClient(OpenAiServer(model=model).app)
    before = torch.get_rng_state().clone()

    assert _chat(client, temperature=0.7, seed=1234).status_code == 200

    assert torch.equal(torch.get_rng_state(), before)


def test_concurrent_seeded_requests_each_keep_their_own_seed(model):
    # Seeding outside `_generation_lock` lets the second request reseed the
    # process while the first is already inside `generate`.
    class _SlowSeed(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self.seen_seeds = []
            self._guard = threading.Lock()

        def generate(self, **kwargs):
            time.sleep(0.3)
            with self._guard:
                self.seen_seeds.append(torch.initial_seed())
            return "alpha"

    stub = _SlowSeed(model.tokenizer)
    server = OpenAiServer(model=stub)

    def payload(seed):
        return {
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "seed": seed,
        }

    async def scenario():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            return await asyncio.gather(
                client.post("/v1/chat/completions", json=payload(11)),
                client.post("/v1/chat/completions", json=payload(22)),
            )

    responses = asyncio.run(scenario())

    assert [response.status_code for response in responses] == [200, 200]
    assert sorted(stub.seen_seeds) == [11, 22]


def test_rng_restore_stays_inside_the_generation_lock(model, monkeypatch):
    """A delayed restore must not overwrite the next request's seed.

    The restore used to run in a ``finally`` after ``with _generation_lock``
    exited. A second request could then seed and start generating before the
    first request restored the global RNG state, so its draw came from the
    previous request's stream. The 0.1 s delay stands in for preemption.
    """

    import gptqmodel.utils.openai_server as server_module

    real_restore = server_module._restore_rng_state

    def delayed_restore(state):
        time.sleep(0.1)
        real_restore(state)

    monkeypatch.setattr(server_module, "_restore_rng_state", delayed_restore)

    class _DrawingSeed(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self.draws = []
            self._guard = threading.Lock()

        def generate(self, **kwargs):
            # Stay inside the generation lock long enough for the previous
            # request's (buggy, lock-free) restore to land mid-generation.
            time.sleep(0.3)
            seed = torch.initial_seed()
            draw = torch.rand(1).item()
            with self._guard:
                self.draws.append((seed, draw))
            return "alpha"

    stub = _DrawingSeed(model.tokenizer)
    server = OpenAiServer(model=stub)

    def payload(seed):
        return {
            "model": "stub-model",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
            "seed": seed,
        }

    async def scenario():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            return await asyncio.gather(
                client.post("/v1/chat/completions", json=payload(11)),
                client.post("/v1/chat/completions", json=payload(22)),
            )

    responses = asyncio.run(scenario())

    assert [response.status_code for response in responses] == [200, 200]
    assert len(stub.draws) == 2
    # A restore outside the lock overwrites the next request's seed, so this
    # set becomes something like {11, 787} instead of the requested seeds.
    assert sorted(seed for seed, _ in stub.draws) == [11, 22], stub.draws
    expected = {}
    for seed in (11, 22):
        torch.manual_seed(seed)
        expected[seed] = torch.rand(1).item()
    for seed, draw in stub.draws:
        assert draw == pytest.approx(expected[seed], rel=0, abs=0), (seed, draw)


def test_multi_eos_token_ids_from_generation_config(tokenizer):
    gen_eos_list = [128001, 128008]

    class _GenConfig:
        eos_token_id = gen_eos_list

    class _MultiEOSModel(_StubModel):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self.generation_config = _GenConfig()

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            prompt = kwargs["input_ids"]
            # Row ends on <|eom_id|> (128008) followed by pad 0
            row = torch.tensor([[65, 66, 128008, 0, 0]])
            return torch.cat([prompt, row], dim=1)

    model = _MultiEOSModel(tokenizer)
    client = TestClient(OpenAiServer(model=model).app)
    response = _chat(client, max_tokens=10)
    assert response.status_code == 200

    call = model.calls[-1]
    assert 128008 in call["eos_token_id"]
    assert 128001 in call["eos_token_id"]

    body = response.json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] == 3


def test_ipv6_bracketed_host_allowed(model):
    server = OpenAiServer(model=model)
    server._install_host_validation("::1")

    # Starlette compares the bracketed Host header "[::1]" when connecting over IPv6
    client = TestClient(server.app, base_url="http://[::1]")
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("encoder_decoder", [False, True])
def test_continuous_chat_routes_and_releases_worker(model, encoder_decoder):
    from concurrent.futures import Future
    from unittest.mock import Mock

    worker = Mock()
    worker.dispatcher.requires_source = encoder_decoder
    model.model = Mock()
    model.model.generation_config.decoder_start_token_id = 7
    result = Future()
    result.set_result([65, _GENERATED_EOS_ID])
    worker.submit.return_value = result
    from gptqmodel import BatchConfig, KVCacheConfig

    model.continuous_batcher = Mock(return_value=worker)
    batching = BatchConfig(batch=3)
    kv = KVCacheConfig(backend="paged")
    server = OpenAiServer(model, batch=3, kv=kv)
    model.continuous_batcher.assert_called_once_with(batching=batching, kv=kv)
    request = {"model": "stub-model", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4}
    try:
        client = TestClient(server.app)
        response = client.post("/v1/chat/completions", json=request)
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["finish_reason"] == "stop"
        kwargs = dict(worker.submit.call_args.kwargs)
        if encoder_decoder:
            assert worker.submit.call_args.args == ([7],)
            source = kwargs.pop("processor_inputs")
            assert source["input_ids"].size(1) > 1
        assert kwargs == {"max_new_tokens": 4, "eos_token_ids": [_GENERATED_EOS_ID]}
        assert client.post("/v1/chat/completions", json={**request, "temperature": 0.5}).status_code == 400
        assert not model.calls
    finally:
        server.shutdown()
    worker.close.assert_called_once()


@pytest.mark.parametrize("field,value", [
    ("queue", -1), ("queue", True), ("queue", 1.5),
    ("batch", 0), ("batch", False), ("batch", 1.5),
])
def test_serve_admission_limits_are_integers(field, value):
    from gptqmodel import ServerConfig

    with pytest.raises((TypeError, ValueError), match=field):
        ServerConfig(**{field: value})


def test_tiny_llama_cb_backpressure(monkeypatch):
    """Hold real decode at capacity and observe overflow, FIFO refill and recovery."""
    from concurrent.futures import ThreadPoolExecutor

    from gptqmodel import ServerConfig

    tokenizer = _tiny_tokenizer()
    # Make completion order depend on the requested budgets, never a random EOS.
    tokenizer.eos_token = None
    native = _NativeModel(tokenizer)
    native.model = native._llama
    native.forward = native.model
    native.continuous_batcher = BaseQModel.continuous_batcher.__get__(native)
    native.continuous_dispatch = BaseQModel.continuous_dispatch.__get__(native)
    monkeypatch.setattr(OpenAiServer, "start", lambda self, **kw: None)
    BaseQModel.serve(native, ServerConfig(queue=2))
    server = native.server
    state = server._endpoint_state
    dispatcher = state.batcher.dispatcher
    assert dispatcher.batch == 2
    entered = threading.Event()
    resume = threading.Event()
    sizes = []
    rows = []
    submitted = []
    submit = state.batcher.submit

    def record(tokens, **kwargs):
        future = submit(tokens, **kwargs)
        submitted.append(tuple(tokens))
        return future

    def hold(module, args, kwargs):
        sizes.append(len(dispatcher._active))
        rows.append(kwargs["input_ids"].shape[0])
        entered.set()
        assert resume.wait(timeout=15)

    def wait_for(predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    def payload(text, budget):
        return {"model": "stub-model", "messages": [{"role": "user", "content": text}], "max_tokens": budget}

    def prompt(text):
        encoded = tokenizer.apply_chat_template(payload(text, 1)["messages"], add_generation_prompt=True, return_tensors="pt")
        return tuple(encoded["input_ids"][0].tolist())

    expected = [prompt(text) for text in ("one", "two", "three", "four")]
    monkeypatch.setattr(state.batcher, "submit", record)
    hook = native.model.register_forward_pre_hook(hold, with_kwargs=True)
    path = "/v1/chat/completions"
    try:
        with TestClient(server.app) as client, ThreadPoolExecutor(max_workers=5) as pool:
            try:
                jobs = [pool.submit(client.post, path, json=payload("one", 4))]
                assert entered.wait(10)
                jobs.append(pool.submit(client.post, path, json=payload("two", 6)))
                wait_for(lambda: len(submitted) == 2)
                for n, text in enumerate(("three", "four"), 1):
                    jobs.append(pool.submit(client.post, path, json=payload(text, 3)))
                    wait_for(lambda: state.admission.waiting == n)
                assert submitted == expected[:2]
                assert client.get("/health").status_code == 200
                overflow = client.post(path, json=payload("five", 2))
                assert overflow.status_code == 429
                assert overflow.headers["retry-after"] == "1"
            finally:
                resume.set()
            for job in jobs:
                response = job.result(timeout=15)
                assert response.status_code == 200, response.text
                assert response.json()["usage"]["completion_tokens"] > 0
            assert submitted == expected
            assert max(sizes) == max(rows) == 2
            assert state.admission.waiting == 0
            assert client.post(path, json=payload("five", 2)).status_code == 200
    finally:
        hook.remove()
        server.shutdown()


def test_admission_limit_defaults_to_dispatch_size(model):
    from unittest.mock import Mock

    from fastapi import HTTPException

    from gptqmodel import BatchConfig, ServerConfig

    limits = BatchConfig(batch=2)
    assert ServerConfig().batch == BatchConfig().batch == 2
    assert ServerConfig().queue == 4
    for obsolete in ({"concurrency": 3}, {"batching": limits}, {"queue_size": 4}):
        with pytest.raises(TypeError):
            ServerConfig(**obsolete)
    model.continuous_batcher = Mock()
    server = OpenAiServer(model, batch=limits.batch, queue=0)
    admission = server._endpoint_state.admission

    async def scenario():
        async with admission.slot(None), admission.slot(None):
            with pytest.raises(HTTPException) as exc:
                async with admission.slot(None):
                    pytest.fail("queue=0 admitted a third request")
            assert exc.value.status_code == 429
        async with admission.slot(None):
            assert admission.waiting == 0

    try:
        asyncio.run(scenario())
    finally:
        server.shutdown()


def test_backlog_cancellation_disconnect_and_shutdown():
    from unittest.mock import AsyncMock

    from fastapi import HTTPException

    from gptqmodel.utils.openai_server import _Admission

    async def scenario():
        gate = _Admission(1, 1)
        connection = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))

        async def queued():
            async with gate.slot(connection):
                pytest.fail("queued request unexpectedly started")

        async with gate.slot(connection):
            cancelled = asyncio.create_task(queued())
            await asyncio.sleep(0)
            assert gate.waiting == 1
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            assert gate.waiting == 0

            connection.is_disconnected.return_value = True
            with pytest.raises(HTTPException) as gone:
                await asyncio.wait_for(queued(), timeout=3)
            assert gone.value.status_code == 499
            assert gate.waiting == 0

            connection.is_disconnected.return_value = False
            waiting = asyncio.create_task(queued())
            await asyncio.sleep(0)
            assert gate.waiting == 1
            gate.close()
            with pytest.raises(HTTPException) as stopped:
                await asyncio.wait_for(waiting, timeout=3)
            assert stopped.value.status_code == 503
        with pytest.raises(HTTPException) as closed:
            await queued()
        assert closed.value.status_code == 503

    asyncio.run(scenario())


def test_active_http_cancellation_keeps_capacity_until_worker_finishes(model):
    entered = threading.Event()
    finish = threading.Event()
    generate = model.generate

    def held_generation(**kwargs):
        entered.set()
        assert finish.wait(10)
        return generate(**kwargs)

    model.generate = held_generation
    server = OpenAiServer(model, batch=1, queue=0)
    payload = {"model": "stub-model", "messages": [{"role": "user", "content": "hi"}]}
    path = "/v1/chat/completions"

    async def scenario():
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            task = asyncio.create_task(client.post(path, json=payload))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                await asyncio.sleep(0)
                response = await asyncio.wait_for(client.post(path, json=payload), timeout=3)
                assert response.status_code == 429
            finally:
                finish.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert (await client.post(path, json=payload)).status_code == 200

    try:
        asyncio.run(scenario())
    finally:
        server.shutdown()


def test_await_ready_accepts_first_batched_chat_request(tokenizer):
    from gptqmodel import ServerConfig

    native = _NativeModel(tokenizer)
    native.model = native.forward = native._llama
    native.continuous_batcher = BaseQModel.continuous_batcher.__get__(native)
    native.continuous_dispatch = BaseQModel.continuous_dispatch.__get__(native)
    native.serve_shutdown = BaseQModel.serve_shutdown.__get__(native)

    async def scenario():
        ready = BaseQModel.serve(native, ServerConfig(port=0, queue=2))
        try:
            assert await asyncio.wait_for(ready, timeout=15) is True
            port = native.server.uvicorn_server.servers[0].sockets[0].getsockname()[1]
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=15) as client:
                response = await client.post("/v1/chat/completions", json={
                    "model": "stub-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2,
                })
            assert response.status_code == 200, response.text
            assert response.json()["usage"]["completion_tokens"] > 0
        finally:
            native.serve_shutdown()

    asyncio.run(scenario())
