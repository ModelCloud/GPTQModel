# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned logits processors and stopping criteria match the framework."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers.generation.logits_process as framework_logits
import transformers.generation.stopping_criteria as framework_stopping
import transformers.generation.streamers as framework_streamers

from gptqmodel.models.ports.runtime import generation, generation_primitives


def _transformers_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("transformers"):
            found.append(node.module)
        elif isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names if alias.name.startswith("transformers"))
    return found


def test_generation_primitives_does_not_import_transformers():
    assert _transformers_imports(Path(generation_primitives.__file__)) == []


def test_runtime_generation_exports_package_primitives():
    for name in generation_primitives.__all__:
        assert getattr(generation, name) is getattr(generation_primitives, name), name
    assert generation.LogitsProcessor is not framework_logits.LogitsProcessor
    assert generation.StoppingCriteria is not framework_stopping.StoppingCriteria


def test_logits_processor_list_forwards_keyword_arguments():
    class AddsOffset:
        def __call__(self, input_ids, scores, offset):
            return scores + offset

    processors = generation.LogitsProcessorList([AddsOffset()])
    scores = torch.zeros(1, 4)
    assert torch.equal(processors(torch.zeros(1, 2, dtype=torch.long), scores, offset=2.0), scores + 2.0)
    with pytest.raises(ValueError, match="offset"):
        processors(torch.zeros(1, 2, dtype=torch.long), scores)


@pytest.mark.parametrize(
    "ours, theirs",
    [
        (generation.TemperatureLogitsWarper(0.7), framework_logits.TemperatureLogitsWarper(0.7)),
        (generation.TopPLogitsWarper(0.9), framework_logits.TopPLogitsWarper(0.9)),
        (generation.TopKLogitsWarper(5), framework_logits.TopKLogitsWarper(5)),
        (generation.MinPLogitsWarper(0.1), framework_logits.MinPLogitsWarper(0.1)),
        (
            generation.RepetitionPenaltyLogitsProcessor(1.2),
            framework_logits.RepetitionPenaltyLogitsProcessor(1.2),
        ),
        (generation.NoRepeatNGramLogitsProcessor(2), framework_logits.NoRepeatNGramLogitsProcessor(2)),
        (
            generation.SuppressTokensLogitsProcessor([1, 2]),
            framework_logits.SuppressTokensLogitsProcessor([1, 2]),
        ),
        (
            generation.SuppressTokensAtBeginLogitsProcessor([1, 2], 3),
            framework_logits.SuppressTokensAtBeginLogitsProcessor([1, 2], 3),
        ),
    ],
)
def test_logits_processors_match_framework(ours, theirs):
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(0, 20, (2, 6), generator=generator)
    scores = torch.randn(2, 30, generator=generator)
    assert torch.equal(ours(input_ids, scores), theirs(input_ids, scores))


def test_whisper_timestamp_processor_matches_framework():
    config = SimpleNamespace(
        no_timestamps_token_id=10,
        eos_token_id=2,
        bos_token_id=1,
        max_initial_timestamp_index=3,
        _detect_timestamp_from_logprob=True,
    )
    input_ids = torch.tensor([[1, 10, 12, 13, 3, 2], [1, 10, 12, 12, 4, 2]])
    scores = torch.randn(2, 20)
    ours = generation.WhisperTimeStampLogitsProcessor(config, begin_index=2)
    theirs = framework_logits.WhisperTimeStampLogitsProcessor(config, begin_index=2)
    assert torch.equal(ours(input_ids, scores), theirs(input_ids, scores))


def test_whisper_no_speech_detection_matches_framework():
    scores = torch.tensor([[0.2, 0.3, 0.5, -1.0, 0.0], [0.1, 0.2, 0.3, 0.4, 0.0]])
    input_ids = torch.tensor([[1], [1]])
    ours = generation.WhisperNoSpeechDetection(no_speech_token=3, begin_index=1)
    theirs = framework_logits.WhisperNoSpeechDetection(no_speech_token=3, begin_index=1)
    assert torch.equal(ours(input_ids, scores), theirs(input_ids, scores))
    assert torch.equal(ours.no_speech_prob, theirs.no_speech_prob)


def test_classifier_free_guidance_matches_framework():
    input_ids = torch.zeros(2, 3, dtype=torch.long)
    scores = torch.randn(4, 8)
    ours = generation.ClassifierFreeGuidanceLogitsProcessor(1.5)
    theirs = framework_logits.ClassifierFreeGuidanceLogitsProcessor(1.5)
    assert torch.equal(ours(input_ids, scores), theirs(input_ids, scores))


def test_stopping_criteria_match_framework():
    input_ids = torch.tensor([[1, 2, 3], [1, 2, 4]])
    for max_length in (2, 3, 4):
        ours = generation.MaxLengthCriteria(max_length)
        theirs = framework_stopping.MaxLengthCriteria(max_length)
        assert torch.equal(ours(input_ids, None), theirs(input_ids, None))

    ours = generation.EosTokenCriteria([4, 5])
    theirs = framework_stopping.EosTokenCriteria([4, 5])
    assert torch.equal(ours(input_ids, None), theirs(input_ids, None))

    our_list = generation.StoppingCriteriaList([generation.MaxLengthCriteria(3), generation.EosTokenCriteria(4)])
    their_list = framework_stopping.StoppingCriteriaList(
        [framework_stopping.MaxLengthCriteria(3), framework_stopping.EosTokenCriteria(4)]
    )
    assert torch.equal(our_list(input_ids, None), their_list(input_ids, None))
    assert our_list.max_length == their_list.max_length == 3


def test_base_streamer_is_abstract_like_framework():
    for cls in (generation.BaseStreamer, framework_streamers.BaseStreamer):
        streamer = cls()
        with pytest.raises(NotImplementedError):
            streamer.put(None)
        with pytest.raises(NotImplementedError):
            streamer.end()
