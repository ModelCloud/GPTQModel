# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned decision surface matches the framework behaviour."""

import ast
from pathlib import Path

import pytest
import torch
from transformers import decision as framework
from transformers.decision import template_utils as framework_templates

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import decision as ours


def test_decision_surface_is_package_owned():
    for name in (
        "DECISION_PROMPT",
        "DecisionConfig",
        "DecisionMixin",
        "Question",
        "label_token_ids",
        "parse_questions",
        "prepare_inputs",
        "read_marks",
    ):
        assert getattr(runtime, name) is getattr(ours, name)
        assert getattr(runtime, name) is not getattr(framework, name)
    assert ours.DECISION_PROMPT == framework.DECISION_PROMPT


def test_modeling_code_does_not_import_transformers_decision():
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers.decision"):
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


@pytest.mark.parametrize(
    "question_request",
    [
        {"type": "noul", "instructions": "Is this spam?", "criteria": {"true": "ads", "false": None}},
        {"type": "choice", "instructions": "Tone?", "criteria": {"calm": "quiet", "loud": None}},
        {"type": "score", "instructions": "Urgency?", "criteria": ["low", "medium", {"high": 1}]},
    ],
)
def test_question_parsing_and_answers_match_the_framework(question_request):
    config = framework.DecisionConfig(labels={"score": ["S0", "S1", "S2"]})
    our_config = ours.DecisionConfig(labels={"score": ["S0", "S1", "S2"]})

    expected = framework.Question.from_request("q", question_request, config)
    actual = ours.Question.from_request("q", question_request, our_config)
    assert vars(actual) == vars(expected)

    for probabilities in ([0.2, 0.8], [0.5, 0.3, 0.2]):
        count = len(actual.options)
        assert actual.answer(probabilities[:count]) == expected.answer(probabilities[:count])


def test_parse_questions_reports_the_same_errors():
    config = ours.DecisionConfig()
    framework_config = framework.DecisionConfig()
    bad = {"q": {"type": "missing"}, "r": {"type": "choice", "criteria": {}}}
    with pytest.raises(ValueError) as ours_error:
        ours.parse_questions(bad, config)
    with pytest.raises(ValueError) as framework_error:
        framework.parse_questions(bad, framework_config)
    assert str(ours_error.value) == str(framework_error.value)


def test_decision_config_round_trip_matches_the_framework(tmp_path):
    config = ours.DecisionConfig(
        labels={"choice": ["A", "B"]},
        temperature={"choice": 0.5},
        chat_template="Q: {{ question.name }}",
        noul_options=["false", "true"],
        sanitize_control_tokens=False,
        adapter="adapter",
    )
    framework_config = framework.DecisionConfig(**config.__dict__)
    our_dir, their_dir = tmp_path / "ours", tmp_path / "theirs"
    config.save_pretrained(our_dir)
    framework_config.save_pretrained(their_dir)
    assert (our_dir / "decision.json").read_text() == (their_dir / "decision.json").read_text()
    assert (our_dir / "decision_template.jinja").read_text() == (their_dir / "decision_template.jinja").read_text()

    loaded = ours.DecisionConfig.from_pretrained(our_dir)
    expected = framework.DecisionConfig.from_pretrained(their_dir)
    assert vars(loaded) == vars(expected)
    with pytest.raises(Exception, match="noul_options"):
        ours.DecisionConfig(noul_options=["true", "true"])


def test_read_marks_matches_the_framework():
    inputs = {
        "input_ids": torch.tensor([[5, 1, 6, 7, 2, 8, 1, 9]]),
        "attention_mask": torch.ones(1, 8, dtype=torch.long),
        "position_ids": torch.arange(8).unsqueeze(0),
        "labels": torch.tensor([[5, 1, 6, 7, 2, 8, 1, 9]]),
    }
    expected_inputs, expected_marks = framework.read_marks(dict(inputs), [1, 2])
    actual_inputs, actual_marks = ours.read_marks(dict(inputs), [1, 2])
    assert list(actual_inputs) == list(expected_inputs)
    for key in expected_inputs:
        assert torch.equal(actual_inputs[key], expected_inputs[key])
    assert torch.equal(actual_marks, expected_marks)


def test_label_token_ids_matches_the_framework():
    class Tokenizer:
        unk_token_id = 0

        def __call__(self, labels, add_special_tokens=False):
            return {"input_ids": [[1], [2]] if list(labels) == ["A", "B"] else [[0], [1]]}

    assert ours.label_token_ids(Tokenizer(), ("A", "B")) == framework.label_token_ids(Tokenizer(), ("A", "B")) == [1, 2]
    with pytest.raises(ValueError, match="not distinct single tokens"):
        ours.label_token_ids(Tokenizer(), ("A", "C"))


class _FakeTokenizer:
    def __init__(self):
        self.vocab = {}

    def get_vocab(self):
        return dict(self.vocab)

    def add_tokens(self, tokens):
        for token in tokens:
            self.vocab.setdefault(str(token), len(self.vocab) + 1)

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[token] for token in tokens]


class _FakeProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append((conversation, kwargs))
        content = conversation[0]["content"]
        ids = []
        index = 0
        while index < len(content):
            if content.startswith("<|mark|>", index):
                ids.append(1)
                index += len("<|mark|>")
            elif content.startswith("<|split|>", index):
                ids.append(2)
                index += len("<|split|>")
            else:
                ids.append(3 + ord(content[index]))
                index += 1
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
        }


@pytest.mark.parametrize("template", [None, "State {{ state }} / {{ question.name }}"])
def test_prepare_inputs_matches_the_framework(template):
    request = {
        "state": {"text": "hello"},
        "questions": {"q": {"type": "noul", "instructions": "Is it?", "criteria": {"true": "yes", "false": "no"}}},
    }
    our_processor, their_processor = _FakeProcessor(), _FakeProcessor()
    our_config = ours.DecisionConfig(chat_template=template)
    their_config = framework.DecisionConfig(chat_template=template)

    our_result = ours.prepare_inputs(our_config, request, our_processor)
    their_result = framework.prepare_inputs(their_config, request, their_processor)
    assert len(our_result) == len(their_result) == 1
    for (our_batch, our_group), (their_batch, their_group) in zip(our_result, their_result, strict=True):
        assert [vars(question) for question in our_group] == [vars(question) for question in their_group]
        assert list(our_batch) == list(their_batch)
        for key in our_batch:
            assert torch.equal(our_batch[key], their_batch[key])
    assert our_processor.calls == their_processor.calls
    assert our_processor.tokenizer.vocab == their_processor.tokenizer.vocab


def test_split_at_placeholders_matches_the_framework():
    assets = {"img-1": "first", "img-long": "second"}
    load = assets.__getitem__
    text = "a img-1 b img-long c"
    assert ours._split_at_placeholders(text, assets, load) == framework_templates._split_at_placeholders(
        text, assets, load
    )
