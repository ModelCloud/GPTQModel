# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch.dispatch import ContinuousBatcher, ContinuousDispatch


class RecordingDecoder:
    def __init__(self):
        self.positions = []

    def __call__(self, input_ids, position_ids, attention_mask, cache, **kwargs):
        self.positions.append(position_ids.flatten().tolist())
        if (input_ids < 0).any():
            raise ValueError("negative ID")
        values = input_ids[:, None, :, None].float()
        _, history = cache.update(values, values, 0)
        scores = history.masked_fill(attention_mask.transpose(-1, -2) < 0, 0).sum((1, 2, 3))
        token = scores.long().remainder(10)
        return SimpleNamespace(logits=torch.nn.functional.one_hot(token, 10)[:, None])


def engine(model, capacity=4):
    return ContinuousDispatch(model, device="cpu", dtype=torch.float32,
                              max_batch_size=2, page_size=2, max_prefix_pages=capacity)


def test_prefix_reuse_and_mixed_length_admission():
    model = RecordingDecoder()
    dispatch = engine(model)
    dispatch.submit("a", [1, 2, 3, 4, 5], max_new_tokens=2)
    for _ in range(4):
        assert dispatch.step() == []
    dispatch.submit("b", [1, 2, 7], max_new_tokens=1)
    assert dispatch.step() == [("a", 5, False), ("b", 0, True)]
    assert model.positions[-1] == [4, 2]
    assert dispatch.cancel("a")
    dispatch.submit("a", [1, 2, 3, 4, 9], max_new_tokens=1)
    assert dispatch.step() == [("a", 9, True)]
    assert model.positions[-1] == [4]


@pytest.mark.parametrize("capacity", [0, 1])
def test_prefix_eviction_preserves_live_pages(capacity):
    dispatch = engine(RecordingDecoder(), capacity)
    dispatch.submit(1, [1, 2, 3, 4, 5], max_new_tokens=1)
    dispatch.submit(2, [9, 8, 7, 6, 5], max_new_tokens=1)
    for _ in range(4):
        assert dispatch.step() == []
    assert dispatch.step() == [(1, 5, True), (2, 5, True)]


def test_worker_recovers_from_failed_forward_and_closes():
    with ContinuousBatcher(engine(RecordingDecoder())) as batcher:
        with pytest.raises(ValueError, match="negative"):
            batcher.submit([-1], max_new_tokens=1).result(timeout=5)
        assert batcher.submit([1, 2], max_new_tokens=2).result(timeout=5) == [3, 6]
    with pytest.raises(RuntimeError, match="closed"):
        batcher.submit([1], max_new_tokens=1)


def test_failed_cohort_does_not_cancel_other_requests():
    model = RecordingDecoder()
    def forward(*, input_ids, attention_mask, cache, **kwargs):
        pos = torch.full((input_ids.size(0), 1), cache.get_seq_length())
        return model(input_ids, pos, torch.zeros_like(attention_mask)[:, None, None, :], cache)

    dispatch = ContinuousDispatch(forward, device="cpu", dtype=torch.float32, model_masks=True)
    dispatch.submit("healthy", [2, 3], max_new_tokens=2)
    assert dispatch.step() == []
    dispatch.submit("invalid", [-1], max_new_tokens=1)
    with pytest.raises(ValueError, match="negative ID"):
        dispatch.step()
    assert dispatch.step() == [("healthy", 5, False)]
    assert dispatch.step() == [("healthy", 0, True)]


def test_torch_dispatch_runs_with_transformers_imports_blocked():
    import subprocess
    import sys
    from pathlib import Path
    from textwrap import dedent

    program = dedent("""
        import sys

        class BlockTransformers:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'gptqmodel', 'transformers'}:
                    raise AssertionError(fullname)
                return None

        sys.meta_path.insert(0, BlockTransformers())
        from gptqmodel_torch import conditional_dispatch, diffusion_dispatch, musicgen_dispatch, speech_dispatch
        from tests.test_continuous_dispatch import test_prefix_reuse_and_mixed_length_admission
        test_prefix_reuse_and_mixed_length_admission()
    """)
    subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).resolve().parents[1], check=True)


def test_full_prompt_late_join_with_equal_prompt_lengths():
    positions = []

    def forward(input_ids, position_ids, attention_mask, cache, **kwargs):
        assert position_ids.shape == input_ids.shape
        positions.append(position_ids.tolist())
        values = input_ids[:, None, :, None].float()
        _, history = cache.update(values, values, 0)
        scores = torch.matmul((attention_mask == 0).float(), history).flatten(1)
        assert scores.shape == input_ids.shape
        return SimpleNamespace(logits=torch.nn.functional.one_hot(scores.long().remainder(10), 10))

    dispatch = ContinuousDispatch(forward, device="cpu", dtype=torch.float32, full_prefill=True)
    dispatch.submit("first", [1, 2, 3], max_new_tokens=2)
    assert dispatch.step() == [("first", 6, False)]
    dispatch.submit("late", [4, 5, 6], max_new_tokens=2)
    assert dispatch.step() == [("first", 2, True), ("late", 5, False)]
    assert dispatch.step() == [("late", 0, True)]
    assert positions == [[[0, 1, 2]], [[3]], [[0, 1, 2]], [[3]]]
