# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import weakref
from types import SimpleNamespace

import pytest
import torch

from gptqmodel_torch import BatchConfig, KVCacheConfig, RadixConfig
from gptqmodel_torch.dispatch import ContinuousBatcher, ContinuousDispatch, _Page, _PrefixPageIndex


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
                              batching=BatchConfig(batch=2), kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=capacity)))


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


def test_radix_limits_preserve_an_unextendable_prefix_and_evict_unrelated_leaves():
    prefix = _PrefixPageIndex(limit=3, state_limit=24)
    root, child, sibling = _Page(), _Page(), _Page()
    assert prefix.publish(None, (1,), root, sequence_state={"state": torch.ones(2)})
    assert prefix.publish(root, (2,), child, sequence_state={"state": torch.ones(2)})
    assert prefix.publish(None, (3,), sibling, sequence_state={"state": torch.ones(2)})
    assert prefix.state_bytes == 24
    assert not prefix.publish(child, (4,), _Page(), sequence_state={"state": torch.ones(3)})
    assert prefix.lookup(None, (3,)) is sibling
    assert not prefix.publish(None, (4,), _Page(), sequence_state={"state": torch.ones(7)[:1]})
    assert len(prefix) == 3 and prefix.state_bytes == 24
    assert prefix.lookup(None, (1,)) is root
    assert prefix.publish(None, (5,), _Page(), sequence_state={"state": torch.ones(4)})
    assert len(prefix) == 2 and prefix.state_bytes == 24
    assert not child.indexed and not sibling.indexed and root.indexed


@pytest.mark.parametrize("device", ("cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
)))
def test_radix_admission_owns_an_evicted_recurrent_snapshot(device):
    from gptqmodel_torch.recurrent import RecurrentDecoder

    class AddingDecoder(RecurrentDecoder):
        states_per_layer = 1

        def __init__(self, config):
            super().__init__()
            values = torch.arange(config["vocab"], dtype=torch.float32)[:, None]
            self.embedding = torch.nn.Embedding.from_pretrained(values)

        def get_input_embeddings(self):
            return self.embedding

        def get_blocks(self):
            return (self.sum_tokens,)

        @staticmethod
        def sum_tokens(hidden, state=None):
            totals = hidden.cumsum(dim=1)
            if state is not None:
                totals = totals + state[0][:, None]
            return totals, (totals[:, -1],)

        @staticmethod
        def project_logits(hidden):
            return torch.nn.functional.one_hot(hidden.squeeze(-1).long().remainder(10), 10)

    model = AddingDecoder({"vocab_size": 10}).to(device).eval()
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=4, max_state_bytes=4)))
    dispatch.submit("first", [1, 2, 3], max_new_tokens=1)
    assert dispatch.step() == dispatch.step() == []
    assert dispatch.step() == [("first", 6, True)]
    page = dispatch._prefix.lookup(None, (1, 2))
    stored = weakref.ref(page.sequence_state["recurrent", 0, 0])
    dispatch.submit("borrowed", [1, 2, 7], max_new_tokens=1)
    dispatch._admit()
    assert dispatch._active["borrowed"].position == 2
    assert dispatch._prefix.publish(None, (4, 5), _Page(), sequence_state={"state": torch.ones(1, device=device)})
    assert not page.sequence_state and stored() is not None
    assert dispatch.step() == [("borrowed", 0, True)]
    assert stored() is None


def test_zero_recurrent_budget_keeps_dense_pages_under_page_limit():
    prefix = _PrefixPageIndex(limit=1, state_limit=0)
    page = _Page()
    assert prefix.publish(None, (1,), page)
    assert not prefix.publish(None, (2,), _Page(), sequence_state={"state": torch.ones(1)})
    assert prefix.lookup(None, (1,)) is page
    assert not prefix.publish(page, (3,), _Page())
    assert prefix.publish(None, (4,), _Page())
    assert not page.indexed and len(prefix) == 1 and prefix.state_bytes == 0


def test_exact_text_prefill_reuses_logits_and_recurrent_state_with_an_independent_tail():
    calls = []

    def forward(*, input_ids, attention_mask, cache, use_cache):
        assert input_ids.size(0) == 1
        calls.append(input_ids[0].tolist())
        state = cache.get_recurrent_state(0)
        scores = input_ids.float().cumsum(-1)
        if state is not None:
            scores = scores + state
        cache.update_recurrent_state(scores[:, -1:], 0)
        values = input_ids[:, None, :, None].float()
        _, history = cache.update(values, values, 0)
        torch.testing.assert_close(history.sum((1, 2, 3)), scores[:, -1])
        return SimpleNamespace(logits=torch.nn.functional.one_hot(scores.long().remainder(10), 10).float())

    dispatch = ContinuousDispatch(
        forward, device="cpu", dtype=torch.float32, layer_count=1, model_masks=True,
        exact_text_prefill=True, kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=4, max_state_bytes=52)), batching=BatchConfig(batch=3),
    )
    for label, prompt in (("first", [1, 2, 3]), ("same", [1, 2, 3]), ("different", [4, 5, 6])):
        dispatch.submit(label, prompt, max_new_tokens=2)
    assert dispatch.step() == [("first", 6, False), ("same", 6, False), ("different", 5, False)]
    assert calls == [[1, 2, 3], [4, 5, 6]]
    assert dispatch.cache_stats().text_forwards == len(calls) == 2
    assert dispatch.cache_stats().mixed_adapter_forwards == 0
    assert list(dispatch._exact_prefix.entries) == [(4, 5, 6)]
    assert dispatch.step() == [("first", 2, True), ("same", 2, True), ("different", 0, True)]

    dispatch.submit("warm", [4, 5, 6], max_new_tokens=3)
    assert dispatch.step() == [("warm", 5, False)]
    assert calls == [[1, 2, 3], [4, 5, 6], [6], [6], [5]]
    assert dispatch.step() == [("warm", 0, False)]
    assert dispatch.step() == [("warm", 0, True)]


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


def test_partial_prefix_replays_only_divergent_tail():
    model = RecordingDecoder()
    dispatch = ContinuousDispatch(model, device="cpu", dtype=torch.float32, kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()))
    dispatch.submit("first", [1, 2, 3, 4, 5], max_new_tokens=1)
    for _ in range(5):
        dispatch.step()
    dispatch.submit("branch", [1, 2, 8], max_new_tokens=1)
    assert dispatch.step() == [("branch", 1, True)]
    assert model.positions[-1] == [2]


@pytest.mark.parametrize("bad_limit", [True, 1.5])
def test_direct_dispatch_rejects_raw_invalid_limit(bad_limit):
    with pytest.raises(TypeError, match="batch"):
        ContinuousDispatch(None, device="cpu", dtype=torch.float32, **{"batch": bad_limit})


@pytest.mark.parametrize("bad_limit", [True, 1.5, 0, -1])
def test_batch_policy_validates_both_limits(bad_limit):
    for key in ("batch", "max_batch_tokens"):
        with pytest.raises(ValueError, match=key):
            BatchConfig(**{key: bad_limit})


def test_dispatch_rejects_unsupported_token_budget():
    with pytest.raises(ValueError, match="max_batch_tokens"):
        ContinuousDispatch(None, device="cpu", dtype=torch.float32, batching=BatchConfig(max_batch_tokens=8))


def test_batch_limit_controls_admission():
    dispatch = ContinuousDispatch(
        RecordingDecoder(), device="cpu", dtype=torch.float32, batching=BatchConfig(batch=1),
    )
    dispatch.submit("first", [1], max_new_tokens=1)
    dispatch.submit("next", [2], max_new_tokens=1)
    assert [row[0] for row in dispatch.step()] == ["first"]
    assert [row[0] for row in dispatch.step()] == ["next"]


def test_projection_phase_uses_capacity_for_mixed_and_shrinking_batches():
    from contextlib import nullcontext

    phases = []

    def projections(prefill, max_rows):
        phases.append((prefill, max_rows))
        return nullcontext()

    dispatch = ContinuousDispatch(RecordingDecoder(), device="cpu", dtype=torch.float32,
                                  batching=BatchConfig(batch=5), projection_context=projections)
    dispatch.submit("a", [1], max_new_tokens=4)
    dispatch.submit("b", [2, 3], max_new_tokens=2)
    for _ in range(4):
        dispatch.step()
    assert phases == [(True, 5), (True, 5), (False, 5), (False, 5)]
