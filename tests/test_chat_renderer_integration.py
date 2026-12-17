# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from tokenicer.chat_template import Template
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.calibration import _message_template, _render_chat_row
from gptqmodel_torch.tokenization import Tokenicer, render_chat


_SOURCE = "{% for m in messages %}{{ m.role }}: {{ m.content }} {% endfor %}"
_MESSAGES = [{"role": "user", "content": "ask"}, {"role": "assistant", "content": "answer"}]


def _tokenizer(source):
    words = {"[UNK]": 0, "user": 1, "assistant": 2, ":": 3, "ask": 4, "answer": 5}
    backend = Tokenizer(WordLevel(words, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return TokenizersBackend(tokenizer_object=backend, unk_token="[UNK]", chat_template=source)


def test_calibration_renderer_preserves_prompt_and_ids(monkeypatch):
    tokenizer = _tokenizer(_SOURCE)
    wrapped = Tokenicer()
    wrapped.tokenizer = tokenizer
    calls = []

    class RecordingTemplate(Template):
        def render(self, **data):
            calls.append(data["messages"])
            return super().render(**data)

    monkeypatch.setattr("gptqmodel.utils.calibration.Template", RecordingTemplate)
    rendered, error, _ = _render_chat_row(*_message_template(wrapped), _MESSAGES)
    assert calls == [_MESSAGES]
    assert error is None
    assert rendered == tokenizer.apply_chat_template(_MESSAGES, tokenize=False) == "user: ask assistant: answer "
    ids = tokenizer(rendered, add_special_tokens=False).input_ids
    assert ids == tokenizer.apply_chat_template(_MESSAGES, return_dict=False) == [1, 3, 4, 2, 3, 5]


def test_compatibility_renderer_preserves_generation_masks():
    source = "{% for m in messages %}{{ m.role }}: {% generation %}{{ m.content }}{% endgeneration %} {% endfor %}"
    tokenizer = _tokenizer(source)
    result = render_chat(tokenizer, _MESSAGES, compile_template=Template, return_assistant_tokens_mask=True)
    expected = tokenizer.apply_chat_template(_MESSAGES, return_assistant_tokens_mask=True)
    assert dict(result) == dict(expected)
    assert result["assistant_masks"] == [0, 0, 1, 0, 0, 1]
