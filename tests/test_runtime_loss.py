# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned task losses match the framework implementations."""

import pytest
import torch
from transformers.loss import loss_ctc, loss_jev, loss_rnnt, loss_tdt, loss_utils

from gptqmodel.models.ports.runtime import LOSS_MAPPING
from gptqmodel.models.ports.runtime import loss as ours


def _assert_close(left, right):
    assert torch.allclose(left, right, atol=1e-6, rtol=1e-5), (left, right)


def test_fixed_cross_entropy_matches_framework():
    torch.manual_seed(0)
    source = torch.randn(8, 5)
    target = torch.randint(0, 5, (8,))
    _assert_close(ours.fixed_cross_entropy(source, target), loss_utils.fixed_cross_entropy(source, target))
    _assert_close(
        ours.fixed_cross_entropy(source, target, num_items_in_batch=torch.tensor(3)),
        loss_utils.fixed_cross_entropy(source, target, num_items_in_batch=torch.tensor(3)),
    )


def test_causal_lm_loss_matches_framework():
    torch.manual_seed(1)
    logits = torch.randn(2, 6, 11)
    labels = torch.randint(0, 11, (2, 6))
    labels[0, 2] = -100
    _assert_close(
        ours.ForCausalLMLoss(logits, labels, 11),
        loss_utils.ForCausalLMLoss(logits, labels, 11),
    )
    shift_labels = labels.clone()
    _assert_close(
        ours.ForCausalLMLoss(logits, labels, 11, shift_labels=shift_labels),
        loss_utils.ForCausalLMLoss(logits, labels, 11, shift_labels=shift_labels),
    )


def test_masked_lm_and_token_classification_match_framework():
    torch.manual_seed(2)
    logits = torch.randn(4, 7)
    labels = torch.randint(0, 7, (4,))
    _assert_close(
        ours.ForMaskedLMLoss(logits, labels, 7),
        loss_utils.ForMaskedLMLoss(logits, labels, 7),
    )

    token_logits = torch.randn(2, 5, 4)
    token_labels = torch.randint(0, 4, (2, 5))
    config = type("Config", (), {"num_labels": 4})()
    _assert_close(
        ours.ForTokenClassification(token_logits, token_labels, config),
        loss_utils.ForTokenClassification(token_logits, token_labels, config),
    )


@pytest.mark.parametrize("problem_type", ["regression", "single_label_classification", "multi_label_classification"])
def test_sequence_classification_loss_matches_framework(problem_type):
    torch.manual_seed(3)
    if problem_type == "regression":
        logits, labels, num_labels = torch.randn(3, 1), torch.randn(3), 1
    elif problem_type == "single_label_classification":
        logits, labels, num_labels = torch.randn(3, 4), torch.randint(0, 4, (3,)), 4
    else:
        logits, labels, num_labels = torch.randn(3, 4), torch.randint(0, 2, (3, 4)).float(), 4

    ours_config = type("Config", (), {"num_labels": num_labels, "problem_type": problem_type})()
    framework_config = type("Config", (), {"num_labels": num_labels, "problem_type": problem_type})()
    _assert_close(
        ours.ForSequenceClassificationLoss(labels, logits, ours_config),
        loss_utils.ForSequenceClassificationLoss(labels, logits, framework_config),
    )


def test_question_answering_loss_matches_framework():
    torch.manual_seed(4)
    start_logits, end_logits = torch.randn(2, 6), torch.randn(2, 6)
    start_positions, end_positions = torch.tensor([1, 2]), torch.tensor([3, 4])
    _assert_close(
        ours.ForQuestionAnsweringLoss(start_logits, end_logits, start_positions, end_positions),
        loss_utils.ForQuestionAnsweringLoss(start_logits, end_logits, start_positions, end_positions),
    )


def test_semantic_segmentation_loss_matches_framework():
    torch.manual_seed(5)
    logits = torch.randn(2, 3, 8, 8)
    labels = torch.randint(0, 3, (2, 8, 8))
    auxiliary = torch.randn(2, 3, 8, 8)
    _assert_close(
        ours.ForSemanticSegmentationLoss(logits, labels, auxiliary_logits=auxiliary),
        loss_utils.ForSemanticSegmentationLoss(logits, labels, auxiliary_logits=auxiliary),
    )


def test_jev_decision_loss_matches_framework():
    torch.manual_seed(6)
    logits = torch.randn(7)
    num_options = torch.tensor([3, 4])
    is_score = torch.tensor([True, False])
    integer_labels = torch.tensor([1, 2])
    _assert_close(
        ours.JevForDecisionLoss(logits, integer_labels, num_options, is_score),
        loss_jev.JevForDecisionLoss(logits, integer_labels, num_options, is_score),
    )
    soft_labels = torch.rand(7)
    weights = torch.tensor([0.5, 1.5])
    _assert_close(
        ours.JevForDecisionLoss(logits, soft_labels, num_options, is_score, loss_weights=weights),
        loss_jev.JevForDecisionLoss(logits, soft_labels, num_options, is_score, loss_weights=weights),
    )


def test_ctc_loss_matches_framework():
    torch.manual_seed(7)
    logits = torch.randn(2, 5, 6)
    labels = torch.tensor([[1, 2, 3], [2, 3, -100]])
    logit_lengths = torch.tensor([5, 4])
    for reduction in ("mean", "sum", "none"):
        _assert_close(
            ours.ForCTCLoss(logits, labels, logit_lengths, blank_token_id=0, reduction=reduction),
            loss_ctc.ForCTCLoss(logits, labels, logit_lengths, blank_token_id=0, reduction=reduction),
        )


def test_tdt_loss_matches_framework():
    generator = torch.Generator().manual_seed(8)
    batch, max_t, max_u, vocab, durations_count = 2, 4, 3, 6, 4
    token_logits = torch.randn(batch, max_t, max_u, vocab, generator=generator)
    duration_logits = torch.randn(batch, max_t, max_u, durations_count, generator=generator)
    targets = torch.randint(0, vocab, (batch, max_u - 1), generator=generator)
    logit_lengths = torch.tensor([4, 3])
    target_lengths = torch.tensor([2, 1])
    for reduction in ("mean", "sum", "none"):
        _assert_close(
            ours.tdt_loss(
                token_logits,
                duration_logits,
                targets,
                logit_lengths,
                target_lengths,
                blank_token_id=0,
                durations=[0, 1, 2, 3],
                reduction=reduction,
            ),
            loss_tdt.tdt_loss(
                token_logits,
                duration_logits,
                targets,
                logit_lengths,
                target_lengths,
                blank_token_id=0,
                durations=[0, 1, 2, 3],
                reduction=reduction,
            ),
        )


def test_rnnt_loss_reports_missing_torchaudio_like_the_framework():
    logits = torch.randn(2, 3, 4, 5)
    targets = torch.tensor([[1, 2], [3, 0]])
    logit_lengths = torch.tensor([3, 2])
    target_lengths = torch.tensor([2, 1])
    for implementation in (ours.rnnt_loss, loss_rnnt.rnnt_loss):
        with pytest.raises(ImportError, match="torchaudio"):
            implementation(logits, targets, logit_lengths, target_lengths, blank_token_id=0)


def test_loss_mapping_covers_the_ported_task_heads():
    for key in (
        "JevForDecision",
        "ForSemanticSegmentation",
        "ForCausalLM",
        "ForMaskedLM",
        "ForQuestionAnswering",
        "ForSequenceClassification",
        "ForImageClassification",
        "ForVideoClassification",
        "ForAudioClassification",
        "ForTokenClassification",
        "ForCTC",
        "ForConditionalGeneration",
        "CsmForConditionalGeneration",
        "ParakeetForRNNT",
        "ParakeetForTDT",
    ):
        assert callable(LOSS_MAPPING[key])
