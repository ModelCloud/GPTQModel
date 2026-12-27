# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned generation streamers match the framework implementations."""

import ast
import asyncio
from pathlib import Path
from queue import Empty

import pytest
import torch
import transformers.generation.streamers as framework_streamers

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import (
    AsyncTextIteratorStreamer,
    BaseStreamer,
    TextDiffusionStreamer,
    TextIteratorStreamer,
    TextStreamer,
    generation,
    generation_primitives,
    generation_streamers,
)


class FakeTokenizer:
    """Minimal tokenizer mapping token ids to text for streamer tests."""

    def __init__(self, vocab, special_ids=()):
        self.vocab = dict(vocab)
        self.special_ids = set(special_ids)

    def decode(self, token_ids, **kwargs):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        elif hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
            if isinstance(token_ids, int):
                token_ids = [token_ids]
        skip_special = kwargs.get("skip_special_tokens", False)
        return "".join(
            self.vocab.get(int(token_id), "")
            for token_id in token_ids
            if not (skip_special and int(token_id) in self.special_ids)
        )


VOCAB = {
    0: "Hello",
    1: " world",
    2: "\n",
    3: "next",
    4: "中",
    5: "!",
    6: "<eos>",
    7: "a",
    8: " ",
}
SPECIAL_IDS = (6,)


def _tokenizer():
    return FakeTokenizer(VOCAB, SPECIAL_IDS)


def _transformers_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            found.append(node.module)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if alias.name.startswith("transformers"))
    return found


def test_generation_streamers_does_not_import_transformers():
    assert _transformers_imports(Path(generation_streamers.__file__)) == []


def test_streamers_are_package_owned_and_reexported():
    names = (
        "BaseStreamer",
        "TextStreamer",
        "TextIteratorStreamer",
        "AsyncTextIteratorStreamer",
        "TextDiffusionStreamer",
    )
    for name in names:
        package_cls = getattr(generation_streamers, name)
        assert getattr(generation_primitives, name) is package_cls
        assert getattr(generation, name) is package_cls
        assert getattr(runtime, name) is package_cls
        framework_cls = getattr(framework_streamers, name)
        assert package_cls is not framework_cls
    assert not issubclass(TextStreamer, framework_streamers.TextStreamer)
    assert not issubclass(framework_streamers.TextStreamer, TextStreamer)
    assert BaseStreamer is generation_primitives.BaseStreamer


def _record_events(streamer_cls, tokens, skip_prompt=False, decode_kwargs=None, prompt_token=0):
    events = []

    class RecordingStreamer(streamer_cls):
        def on_finalized_text(self, text, stream_end=False):
            events.append((text, stream_end))

    streamer = RecordingStreamer(_tokenizer(), skip_prompt=skip_prompt, **(decode_kwargs or {}))
    if skip_prompt:
        streamer.put(torch.tensor([prompt_token]))
    for token in tokens:
        streamer.put(torch.tensor([token]))
    streamer.end()
    return events


@pytest.mark.parametrize("skip_prompt", [False, True])
def test_text_streamer_events_match_framework(skip_prompt):
    tokens = [0, 1, 4, 5, 2, 3, 6]
    ours = _record_events(TextStreamer, tokens, skip_prompt=skip_prompt)
    theirs = _record_events(framework_streamers.TextStreamer, tokens, skip_prompt=skip_prompt)
    assert ours == theirs
    assert "".join(text for text, _ in ours) == "Hello world中!\nnext<eos>"


@pytest.mark.parametrize("skip_prompt", [False, True])
def test_text_streamer_skip_special_tokens_matches_framework(skip_prompt):
    tokens = [0, 1, 6, 7, 8, 3]
    decode_kwargs = {"skip_special_tokens": True}
    ours = _record_events(TextStreamer, tokens, skip_prompt=skip_prompt, decode_kwargs=decode_kwargs)
    theirs = _record_events(
        framework_streamers.TextStreamer,
        tokens,
        skip_prompt=skip_prompt,
        decode_kwargs=decode_kwargs,
    )
    assert ours == theirs
    assert "<eos>" not in "".join(text for text, _ in ours)


def test_text_streamer_prints_to_stdout_like_framework(capsys):
    tokens = [0, 1, 2, 3]
    outputs = []
    for cls in (TextStreamer, framework_streamers.TextStreamer):
        streamer = cls(_tokenizer())
        for token in tokens:
            streamer.put(torch.tensor([token]))
        streamer.end()
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1] == "Hello world\nnext\n"


def test_text_streamer_rejects_batch_like_framework():
    for cls in (TextStreamer, framework_streamers.TextStreamer):
        streamer = cls(_tokenizer())
        with pytest.raises(ValueError, match="batch size 1"):
            streamer.put(torch.tensor([[0], [1]]))


def test_chinese_char_detection_matches_framework():
    ours = TextStreamer(_tokenizer())
    theirs = framework_streamers.TextStreamer(_tokenizer())
    for cp in (0x4E00, 0x4DBF, 0x3400, 0x9FFF, 0xA000, 0x20000, 0x2A6DF, 0x2FA1F, 0x2FA20, ord("a")):
        assert ours._is_chinese_char(cp) == theirs._is_chinese_char(cp)


def _iterator_output(streamer_cls, tokens, skip_prompt=False, decode_kwargs=None):
    streamer = streamer_cls(_tokenizer(), skip_prompt=skip_prompt, **(decode_kwargs or {}))
    if skip_prompt:
        streamer.put(torch.tensor([0]))
    for token in tokens:
        streamer.put(torch.tensor([token]))
    streamer.end()
    return list(streamer)


@pytest.mark.parametrize("skip_prompt", [False, True])
def test_text_iterator_streamer_matches_framework(skip_prompt):
    tokens = [1, 4, 5, 2, 3, 6]
    ours = _iterator_output(TextIteratorStreamer, tokens, skip_prompt=skip_prompt)
    theirs = _iterator_output(framework_streamers.TextIteratorStreamer, tokens, skip_prompt=skip_prompt)
    assert ours == theirs
    assert "".join(ours) == " world中!\nnext<eos>"


def test_text_iterator_streamer_skip_special_tokens_matches_framework():
    tokens = [0, 6, 1, 6]
    ours = _iterator_output(TextIteratorStreamer, tokens, decode_kwargs={"skip_special_tokens": True})
    theirs = _iterator_output(
        framework_streamers.TextIteratorStreamer,
        tokens,
        decode_kwargs={"skip_special_tokens": True},
    )
    assert ours == theirs
    assert "<eos>" not in "".join(ours)


def test_text_iterator_streamer_timeout_matches_framework():
    for cls in (TextIteratorStreamer, framework_streamers.TextIteratorStreamer):
        streamer = cls(_tokenizer(), timeout=0.01)
        with pytest.raises(Empty):
            next(streamer)
        streamer.put(torch.tensor([[0, 1]]))
        streamer.end()
        assert "".join(streamer) == "Hello world"


async def _collect_async(streamer_cls, tokens, skip_prompt=False, timeout=1.0):
    streamer = streamer_cls(_tokenizer(), skip_prompt=skip_prompt, timeout=timeout)
    if skip_prompt:
        streamer.put(torch.tensor([0]))
    for token in tokens:
        streamer.put(torch.tensor([token]))
    streamer.end()
    return [chunk async for chunk in streamer]


def test_async_text_iterator_streamer_matches_framework():
    tokens = [1, 4, 5, 2, 3, 6]
    ours = asyncio.run(_collect_async(AsyncTextIteratorStreamer, tokens, skip_prompt=True))
    theirs = asyncio.run(
        _collect_async(framework_streamers.AsyncTextIteratorStreamer, tokens, skip_prompt=True)
    )
    assert ours == theirs
    assert "".join(ours) == " world中!\nnext<eos>"


async def _async_timeout(streamer_cls):
    streamer = streamer_cls(_tokenizer(), timeout=0.01)
    with pytest.raises(TimeoutError):
        await anext(streamer)


def test_async_text_iterator_streamer_timeout_matches_framework():
    asyncio.run(_async_timeout(AsyncTextIteratorStreamer))
    asyncio.run(_async_timeout(framework_streamers.AsyncTextIteratorStreamer))


def test_text_diffusion_streamer_output_matches_framework(capsys):
    outputs = []
    for cls in (TextDiffusionStreamer, framework_streamers.TextDiffusionStreamer):
        streamer = cls(_tokenizer())
        streamer.put_draft(torch.tensor([0, 1]))
        streamer.put_draft(torch.tensor([0, 4]))
        streamer.put(torch.tensor([0]))
        streamer.put(torch.tensor([[1]]))
        streamer.end()
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]
    output = outputs[0]
    assert "\033[33mHello world\033[0m" in output
    assert "\033[33mHello中\033[0m" in output
    assert output.count("\0338\033[J") == 2


def test_text_diffusion_streamer_rejects_batch_like_framework():
    for cls in (TextDiffusionStreamer, framework_streamers.TextDiffusionStreamer):
        streamer = cls(_tokenizer())
        with pytest.raises(ValueError, match="batch size 1"):
            streamer.put_draft(torch.tensor([[0], [1]]))
