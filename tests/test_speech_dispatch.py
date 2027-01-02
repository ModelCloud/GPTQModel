# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch import BatchConfig
from gptqmodel_torch.speech_dispatch import SpeechBatcher, SpeechDispatch


def _transducer(kind, blank):
    from gptqmodel.models.ports.native.parakeet import configuration_parakeet, modeling_parakeet

    config = getattr(configuration_parakeet, f"Parakeet{kind}Config")(
        vocab_size=7,
        blank_token_id=6,
        pad_token_id=0,
        decoder_start_token_id=6,
        num_decoder_layers=1,
        decoder_hidden_size=8,
        max_symbols_per_step=2,
        encoder_config={
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "subsampling_conv_channels": 4,
            "subsampling_factor": 2,
            "num_mel_bins": 4,
            "conv_kernel_size": 3,
        },
    )
    model = getattr(modeling_parakeet, f"ParakeetFor{kind}")(config).eval()
    with torch.no_grad():
        # Leave the acoustic and recurrent contributions to every logit intact.
        # Make the predicted symbol exercise the requested frame-transition rule.
        model.joint.head.bias.fill_(-5)
        model.joint.head.bias[config.blank_token_id if blank else 2] = 4
        if kind == "TDT":
            model.joint.head.bias[config.vocab_size + (0 if blank else 2)] = 2
    return model


@pytest.mark.parametrize("kind", ["RNNT", "TDT"])
@pytest.mark.parametrize("blank", [False, True])
@torch.no_grad()
def test_transcription_matches_native_with_different_utterance_lengths(kind, blank):
    torch.manual_seed(24)
    model = _transducer(kind, blank)
    sources = [
        {"input_features": torch.randn(1, 8, 4), "attention_mask": torch.arange(8)[None] < frames}
        for frames in (8, 5)
    ]
    reference_logits = []
    hook = model.joint.register_forward_hook(lambda _, args, out: reference_logits.append(out.detach().clone()))
    expected = []
    expected_logits = []
    for source in sources:
        reference_logits.clear()
        expected.append(model.generate(**source, max_new_tokens=11))
        expected_logits.append(list(reference_logits))
    hook.remove()

    batches = []
    enc_hook = model.encoder.register_forward_hook(lambda _, args, out: batches.append(out.last_hidden_state.size(0)))
    observed = []
    joint_hook = model.joint.register_forward_hook(lambda _, args, out: observed.append(out.detach().clone()))
    from gptqmodel.models.base import BaseQModel

    dispatch = BaseQModel.continuous_dispatch(SimpleNamespace(model=model), batching=BatchConfig(batch=2))
    futures = [dispatch.submit(i, source, max_new_tokens=11) for i, source in enumerate(sources)]
    for _ in range(12):
        dispatch.step()
        if all(f.done() for f in futures):
            break
    assert batches == [2]
    assert observed[0].size(0) == 2
    for idx, future in enumerate(futures):
        actual = future.result(timeout=1)
        assert type(actual) is type(expected[idx])
        assert actual[0] is actual["sequences"] is actual.sequences
        assert actual[1] is actual["durations"] is actual.durations
        assert torch.equal(actual.sequences, expected[idx].sequences)
        assert torch.equal(actual.durations, expected[idx].durations)
        for i, logits in enumerate(expected_logits[idx]):
            batch_row = idx if observed[i].size(0) == 2 else 0
            torch.testing.assert_close(observed[i][batch_row:batch_row+1], logits, atol=1e-6, rtol=1e-5)
    enc_hook.remove()
    joint_hook.remove()


def test_cancel_after_encoding_and_worker_recovers():
    model = _transducer("RNNT", False)
    dispatch = SpeechDispatch(model)
    features = torch.randn(1, 8, 4)
    cancelled = dispatch.submit("a", input_features=features)
    assert dispatch.step() == []
    assert dispatch.cancel("a")
    assert cancelled.cancelled()
    with SpeechBatcher(dispatch) as worker:
        failed = worker.submit(input_features=torch.randn(1, 8, 1))
        with pytest.raises((ValueError, RuntimeError)):
            failed.result(timeout=5)
        actual = worker.submit(input_features=features, max_new_tokens=2).result(timeout=5)
        assert actual.sequences.tolist() == [[6, 2, 2]]
    with pytest.raises(RuntimeError, match="closed"):
        dispatch.submit("a", input_features=features)


@pytest.mark.parametrize("kind", ["RNNT", "TDT"])
def test_frame_transition_selected_by_head(kind):
    from gptqmodel_torch.audio_traits import AudioGeneration

    model = _transducer(kind, False)
    model.config.model_type = "unrelated"
    expected = AudioGeneration.TRANSDUCER if kind == "RNNT" else AudioGeneration.DURATION_TRANSDUCER
    assert SpeechDispatch(model).kind is expected


def test_transducer_name_does_not_qualify_encoder():
    encoder = _transducer("RNNT", False).encoder
    encoder.config.model_type = "parakeet_rnnt"
    with pytest.raises(ValueError, match="SpeechDispatch"):
        SpeechDispatch(encoder)
