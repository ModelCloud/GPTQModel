# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded calibration scratch for MoEQuant EBSS and AGQ capture.

The AGQ routing-order validation used to materialize a full routed activation
copy (twice on token-major dispatch), and the all-kept calibration hook copied
every routed expert activation before handing it to GPTQ.  EBSS recomputed
log-softmax for every candidate at each beam step and retained both the old
logits and several full-vocabulary score temporaries.  These tests pin the
bounded scratch peaks and the bitwise score parity while the existing
``test_moequant_agq.py`` / ``test_moequant_ebss.py`` cases pin routing and
beam-selection behavior.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import gptqmodel.utils.ebss as ebss_module
from gptqmodel.looper.gptq_processor import GPTQProcessor
from gptqmodel.quantization.config import EBSSConfig
from gptqmodel.utils.ebss import (
    _Candidate,
    _expert_balance,
    generate_ebss_calibration,
)
from gptqmodel.utils.looper_helpers import bind_processor_masks
from gptqmodel.utils.moe_affinity import MoEAffinityCapture
from tests.test_torch_helpers_scratch_memory import _measure_peak_mib


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    actual_bytes = actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    expected_bytes = expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(actual_bytes, expected_bytes)


def _routing_inputs(device: torch.device):
    torch.manual_seed(11)
    tokens, hidden, experts, top_k = 2048, 2048, 16, 8
    hidden_states = torch.randn(tokens, hidden, device=device)
    indices = torch.randint(0, experts, (tokens, top_k), device=device)
    weights = torch.rand(tokens, top_k, device=device)
    return hidden_states, indices, weights


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dispatch", ["slot-major", "token-major"])
def test_agq_order_validation_scratch_is_bounded(device, dispatch):
    target = torch.device(device)
    hidden_states, indices, weights = _routing_inputs(target)
    capture = MoEAffinityCapture()
    capture.register_expert("blk.3.gate", "blk", 3)

    if dispatch == "slot-major":
        slots, tokens = torch.where((indices == 3).T)
    else:
        tokens, slots = torch.where(indices == 3)
    inp = hidden_states[tokens]
    expected_weights = weights[tokens, slots]

    def run():
        capture.record("blk", None, (hidden_states, indices, weights), {})
        capture.observe_expert_input("blk", 3, inp)
        capture.clear("blk")

    peak = _measure_peak_mib(
        target,
        run,
        ignore=(hidden_states, indices, weights, inp),
    )
    # The old validation held one full routed copy (slot-major) or two
    # (token-major) beside the bool equality plane.  The chunked path stays
    # under one full routed copy plus one bounded equality chunk.
    assert peak < 7.0, f"{dispatch} routing validation peak {peak:.2f} MiB exceeded 7 MiB"

    # Functional control: the validated rows still select the same affinities.
    capture.record("blk", None, (hidden_states, indices, weights), {})
    capture.observe_expert_input("blk", 3, inp)
    rows, row_weights = capture.calibration_rows("blk.3.gate", inp)
    assert rows is inp
    assert torch.equal(row_weights, expected_weights.to(dtype=torch.float32))
    capture.clear("blk")


@pytest.mark.parametrize("device", DEVICES)
def test_agq_order_validation_rejects_corruption_in_a_later_chunk(device):
    target = torch.device(device)
    hidden_states, indices, weights = _routing_inputs(target)
    tokens, slots = torch.where(indices == 3)
    inp = hidden_states[tokens]
    # The 2048-column FP32 chunk holds 512 rows; the selected expert receives
    # about 1,024 rows, so the corrupted row lands in a later validation chunk.
    assert tokens.numel() > 512
    corrupted = inp.clone()
    corrupted[-1, 0] += 1.0

    capture = MoEAffinityCapture()
    capture.register_expert("blk.3.gate", "blk", 3)
    capture.record("blk", None, (hidden_states, indices, weights), {})
    with pytest.raises(RuntimeError, match="routing order"):
        capture.observe_expert_input("blk", 3, corrupted)
    capture.clear("blk")

    # Valid-order control still accepts the uncorrupted rows.
    capture.record("blk", None, (hidden_states, indices, weights), {})
    capture.observe_expert_input("blk", 3, inp)
    rows, row_weights = capture.calibration_rows("blk.3.gate", inp)
    assert rows is inp
    assert torch.equal(row_weights, weights[tokens, slots].to(dtype=torch.float32))
    capture.clear("blk")


@pytest.mark.parametrize("device", DEVICES)
def test_agq_all_kept_capture_skips_routed_row_copy(device):
    target = torch.device(device)
    hidden_states, indices, weights = _routing_inputs(target)
    tokens, slots = torch.where(indices == 3)
    inp = hidden_states[tokens]
    capture = MoEAffinityCapture()
    capture.register_expert("linear", "blk", 3)
    capture.record("blk", None, (hidden_states, indices, weights), {})
    capture.observe_expert_input("blk", 3, inp)

    layer = nn.Linear(inp.shape[1], 2, bias=False, device=target)
    processor = GPTQProcessor.__new__(GPTQProcessor)
    processor.tasks = {
        "linear": SimpleNamespace(
            module=layer,
            needs_module_output=False,
            add_batch=lambda *args, **kwargs: None,
        )
    }
    processor._batch_tls = SimpleNamespace(index=0)
    processor._mask_tls = threading.local()
    processor.qcfg = None
    processor._activation_headroom_probe = False
    processor._moe_affinity = capture
    processor.preserve_batch_keep_mask = True
    keep = torch.ones(1, hidden_states.shape[0], dtype=torch.bool, device=target)
    # A distinct padding tensor exercises the all-kept branch, not only the
    # identity shortcut where calibration and padding are the same object.
    bind_processor_masks(processor, keep, padding_mask=keep.clone())
    hook = processor.pre_process_fwd_hook("linear")

    peak = _measure_peak_mib(
        target,
        lambda: hook(layer, (inp,), None),
        ignore=(hidden_states, indices, weights, inp),
    )
    assert peak < 4.0, f"all-kept AGQ capture copied {peak:.2f} MiB of routed rows"

    seen = []
    original = processor.tasks["linear"].add_batch
    processor.tasks["linear"].add_batch = lambda rows, out, **kwargs: seen.append(
        (rows, kwargs)
    )
    hook(layer, (inp,), None)
    processor.tasks["linear"].add_batch = original
    assert len(seen) == 1
    rows, kwargs = seen[0]
    assert rows.untyped_storage().data_ptr() == inp.untyped_storage().data_ptr()
    assert torch.equal(kwargs["row_weights"], weights[tokens, slots].to(dtype=torch.float32))

    # The all-kept shortcut still validates the mask against the container rows.
    bad_mask = torch.ones(
        1, hidden_states.shape[0] + 1, dtype=torch.bool, device=target
    )
    with pytest.raises(RuntimeError, match="does not match"):
        capture.calibration_rows(
            "linear", inp, bad_mask, all_kept=True
        )
    capture.clear("blk")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", ["random", "tie", "extreme"])
def test_ebss_candidate_scores_match_reference_bitwise(device, variant):
    target = torch.device(device)
    if variant == "random":
        log_probs = torch.log_softmax(torch.randn(128, device=target), dim=-1)
    elif variant == "tie":
        log_probs = torch.log_softmax(torch.zeros(128, device=target), dim=-1)
    else:
        log_probs = torch.tensor(
            [
                float("-inf"),
                float("inf"),
                float("nan"),
                0.0,
                -0.0,
                1.0,
                -1.0,
            ],
            device=target,
        )

    usage = {
        "layer.0": torch.tensor([4, 2, 0, 1], dtype=torch.int64, device=target),
        "layer.1": torch.tensor([1, 1, 1, 1], dtype=torch.int64, device=target),
    }
    num_experts = {"layer.0": 4, "layer.1": 4}
    candidates = [
        _Candidate(
            tokens=[1],
            log_prob_sum=-0.25,
            usage=usage,
            cache=None,
            log_probs=log_probs,
        ),
        _Candidate(
            tokens=[1, 2],
            log_prob_sum=-1.75,
            usage=usage,
            cache=None,
            log_probs=log_probs,
        ),
    ]
    before = log_probs.clone()
    temperature = 1.2

    score_fn = getattr(ebss_module, "_candidate_scores", None)
    assert score_fn is not None
    actual = score_fn(candidates, log_probs.numel(), num_experts, temperature)
    expected = torch.cat(
        [
            -(candidate.log_prob_sum + candidate.log_probs)
            / float(len(candidate.tokens) + 1)
            + _expert_balance(candidate.usage, num_experts) / float(temperature)
            for candidate in candidates
        ]
    )

    assert _bitwise_equal(actual, expected), f"{variant} score bits differ from reference"
    assert _bitwise_equal(log_probs, before)


class _TinyRouter(nn.Module):
    top_k = 1
    num_experts = 4

    def forward(self, input_ids):
        return torch.zeros(
            (input_ids.shape[0], 1), dtype=torch.long, device=input_ids.device
        )


class _TinyCache:
    def __init__(self):
        self.layers = []

    def batch_select_indices(self, indices):
        return None


class _FixedLogitModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, max_position_embeddings=64)
        self.embedding = nn.Embedding(vocab_size, 4)
        self.router = _TinyRouter()
        torch.manual_seed(0)
        self.logits_buf = torch.randn(8, 1, vocab_size)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache=True, cache=None):
        self.router(input_ids)
        width = input_ids.shape[0]
        return SimpleNamespace(
            logits=self.logits_buf[:width].clone(),
            cache=cache if cache is not None else _TinyCache(),
        )


@pytest.mark.parametrize("device", DEVICES)
def test_ebss_search_scratch_is_bounded(device):
    target = torch.device(device)
    model = _FixedLogitModel(8192).to(target)
    config = EBSSConfig(num_sentences=1, seq_len=5, width=4, seed=1)

    def run():
        return generate_ebss_calibration(model, config)

    peak = _measure_peak_mib(
        target,
        run,
        ignore=(model.logits_buf, model.embedding.weight),
    )
    # The old beam step kept the previous candidate logits, the old score
    # list, the concatenated score buffer, the model logits and each new
    # candidate's logits alive together.  The current path keeps at most the
    # candidate log-probabilities, the score buffer and the model logits.
    assert peak < 0.5, f"EBSS beam step peak {peak:.2f} MiB exceeded 0.5 MiB"

    first = run()
    second = run()
    assert first == second == [[5157, 393, 393, 393, 393]]
