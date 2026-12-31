# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QESC processor replay/alignment tests without Transformers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.looper.qesc_processor import QESCProcessor
from gptqmodel.quantization import qesc
from gptqmodel.quantization.config import CalibrationConfig, QescConfig
from gptqmodel.utils.looper_helpers import bind_processor_masks


class _ToyRouter(nn.Module):
    def __init__(self, hidden: int, experts: int, top_k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(experts, hidden))
        self.top_k = top_k

    def forward(self, x):
        logits = torch.nn.functional.linear(x, self.weight)
        vals, idx = torch.topk(logits, self.top_k, dim=-1)
        return logits, vals, idx


class _ToyMoe(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = _ToyRouter(4, 3, 2)
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        logits, vals, idx = self.router(x.reshape(-1, 4))
        return logits, vals, idx, self.proj(x)


class _ToyDualMoe(nn.Module):
    def __init__(self):
        super().__init__()
        self.router_a = _ToyRouter(4, 3, 2)
        self.router_b = _ToyRouter(4, 3, 2)

    def forward(self, x):
        flat = x.reshape(-1, 4)
        return self.router_a(flat), self.router_b(flat)


def _qesc_qcfg(top_k, steps, variant="frozen_teacher"):
    cfg = QescConfig(qesc_top_k=top_k, qesc_steps=steps)
    cfg.qesc_variant = variant
    return cfg


def _fake_forward_batches(processor, model, hidden_batches, masks):
    def run_forward_batches(**_kwargs):
        assert processor._qesc_capture_suppressed is True
        for batch_index, (hidden, mask) in enumerate(zip(hidden_batches, masks)):
            processor._set_current_batch_index(batch_index)
            bind_processor_masks(processor, mask, padding_mask=mask)
            try:
                model(hidden)
            finally:
                bind_processor_masks(processor, None, padding_mask=None)
                processor._set_current_batch_index(None)
        return []

    return run_forward_batches


def test_qesc_teacher_capture_excludes_padding_and_aligns_batches():
    torch.manual_seed(0)
    model = _ToyMoe()
    batches = [
        {
            "input_ids": torch.tensor([[1, 2, 0], [3, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
            "hidden": torch.randn(2, 3, 4),
        }
    ]
    cache = qesc.collect_qesc_teacher_cache(model, batches, top_k=1, device=torch.device("cpu"))
    router = model.router
    entry = cache[id(router)][0]
    assert entry["top_values"].shape == (3, 1)
    assert entry["top_indices"].shape == (3, 1)
    assert "inputs" not in entry and "logits" not in entry
    assert entry["top_indices"].min() >= 0 and entry["top_indices"].max() < 3


def test_qesc_fp64_teacher_cache_stores_only_selected_values():
    router = _ToyRouter(hidden=4, experts=32, top_k=2).double()
    inputs = torch.ones(1, 4, dtype=torch.float64)
    with torch.no_grad():
        router.weight.fill_(1)
    cache = qesc.collect_qesc_teacher_cache(router, [{"hidden": inputs}], top_k=2)
    entry = cache[id(router)][0]
    assert entry["top_indices"].tolist() == [[0, 1]]
    values = entry["top_values"]
    assert values.tolist() == [[4.0, 4.0]]
    assert values.untyped_storage().nbytes() == values.numel() * values.element_size()


def test_qesc_teacher_capture_shared_w_keeps_logits_and_inputs():
    torch.manual_seed(0)
    model = _ToyMoe()
    hidden = torch.randn(1, 2, 4)
    batches = [
        {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "hidden": hidden,
        }
    ]
    cache = qesc.collect_qesc_teacher_cache(
        model, batches, top_k=1, device=torch.device("cpu"), variant="shared_w"
    )
    entry = cache[id(model.router)][0]
    assert entry["logits"].shape == (2, 3)
    assert entry["inputs"].shape == (2, 4)


def test_qesc_teacher_capture_rejects_router_without_logits():
    class _BadRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(2, 4))
            self.top_k = 1

        def forward(self, x):
            # Indices first: no floating logits tensor is exposed.
            return torch.zeros(x.shape[0], 1, dtype=torch.long), torch.ones(x.shape[0], 1)

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = _BadRouter()

        def forward(self, x):
            return self.router(x)

    model = _Model()
    batch = [{"hidden": torch.randn(1, 2, 4)}]
    try:
        qesc.collect_qesc_teacher_cache(model, batch, top_k=1, device=torch.device("cpu"))
    except TypeError as exc:
        assert "router logits" in str(exc)
    else:  # pragma: no cover - fail-closed guard
        raise AssertionError("unsupported router signature must fail closed")


def test_qesc_teacher_capture_rejects_probabilities_in_place_of_logits():
    class _ProbabilityRouter(_ToyRouter):
        def forward(self, x):
            logits, _, indices = super().forward(x)
            probabilities = logits.softmax(-1)
            return probabilities, probabilities.gather(-1, indices), indices

    router = _ProbabilityRouter(hidden=4, experts=3, top_k=2)
    inputs = torch.ones(2, 4)
    with torch.no_grad():
        router.weight.copy_(torch.arange(12).reshape(3, 4))
    with pytest.raises(TypeError, match="router logits"):
        qesc.collect_qesc_teacher_cache(router, [{"hidden": inputs}], top_k=1)
    assert router.training
    assert not router._forward_hooks


def test_qesc_teacher_capture_rejects_biased_or_grouped_router_semantics():
    class _BiasedLinearRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(2, 4))
            self.bias = nn.Parameter(torch.randn(2))
            self.top_k = 1

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight, self.bias)

    class _GroupedRouter(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(4, 4))
            self.top_k = 1
            self.num_group = 2
            self.topk_group = 1

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight)

    class _Model(nn.Module):
        def __init__(self, router):
            super().__init__()
            self.router = router

        def forward(self, x):
            return self.router(x)

    for router in (_BiasedLinearRouter(), _GroupedRouter()):
        model = _Model(router)
        batch = [{"hidden": torch.randn(1, 2, 4)}]
        try:
            qesc.collect_qesc_teacher_cache(
                model, batch, top_k=1, device=torch.device("cpu")
            )
        except NotImplementedError as exc:
            assert "QESC router calibration" in str(exc)
        else:  # pragma: no cover - fail-closed guard
            raise AssertionError("unsupported router semantics must fail closed")


def test_qesc_calibration_updates_router_and_recomputes_output():
    torch.manual_seed(0)
    model = _ToyMoe()
    x = torch.randn(2, 4)
    batches = [{"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2, dtype=torch.long), "hidden": x.unsqueeze(0)}]
    cache = qesc.collect_qesc_teacher_cache(model, batches, top_k=1, device=torch.device("cpu"))
    before = model.router.weight.detach().clone()
    student = x + 0.5
    qesc.apply_router_calibration(model.router, cache[id(model.router)][0], student, top_k=1, steps=2)
    assert not torch.equal(model.router.weight, before)
    assert model.router.weight.dtype == before.dtype


def test_qesc_processor_calibrates_once_and_removes_hook():
    torch.manual_seed(0)
    model = _ToyMoe()
    teacher_x = torch.randn(1, 2, 4)
    student_x = torch.randn(1, 2, 4)
    teacher_batches = [
        {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "hidden": teacher_x,
        }
    ]
    cache = qesc.collect_qesc_teacher_cache(
        model, teacher_batches, top_k=1, device=torch.device("cpu")
    )
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=QescConfig(qesc_top_k=1, qesc_steps=2),
        calibration=CalibrationConfig(),
        teacher_cache=cache,
    )
    subset = {
        "experts": SimpleNamespace(
            state={"is_routed_expert": True},
            full_name="model.layers.0.mlp.experts.0",
        )
    }
    before = model.router.weight.detach().clone()
    masks = [torch.ones(1, 2, dtype=torch.long)]
    processor.prepare_subset_forward_capture(
        layer_module=model,
        subset=subset,
        run_forward_batches=_fake_forward_batches(
            processor, model, [student_x], masks
        ),
        shared_kv_cache_dict={},
        reuse_kv=False,
    )
    after = model.router.weight.detach().clone()
    assert not torch.equal(before, after)
    assert after.dtype == before.dtype
    assert len(processor._qesc_calibrated_routers) == 1
    assert not processor._qesc_capture_suppressed
    assert len(model.router._forward_pre_hooks) == 0

    # Once calibrated, the router is not calibrated again on a later subset.
    def must_not_run(**_kwargs):
        raise AssertionError("already-calibrated router must not replay")

    processor.prepare_subset_forward_capture(
        layer_module=model,
        subset=subset,
        run_forward_batches=must_not_run,
        shared_kv_cache_dict={},
        reuse_kv=False,
    )
    with processor.subset_forward_capture_context(layer_module=model, subset=subset):
        model(student_x)
    assert torch.equal(model.router.weight, after)


def test_qesc_processor_ignores_non_expert_subset():
    model = _ToyMoe()
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=QescConfig(qesc_top_k=1, qesc_steps=2),
        calibration=CalibrationConfig(),
        teacher_cache={},
    )
    before = model.router.weight.detach().clone()
    subset = {"proj": SimpleNamespace(state={}, full_name="model.layers.0.mlp.proj")}
    processor.prepare_subset_forward_capture(
        layer_module=model,
        subset=subset,
        run_forward_batches=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-expert subset must not replay")
        ),
        shared_kv_cache_dict={},
        reuse_kv=False,
    )
    with processor.subset_forward_capture_context(layer_module=model, subset=subset):
        model(torch.randn(1, 2, 4))
    assert torch.equal(model.router.weight, before)


def test_qesc_processor_fails_when_capture_is_missing():
    model = _ToyMoe()
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=QescConfig(qesc_top_k=1, qesc_steps=2),
        calibration=CalibrationConfig(),
        teacher_cache={},
    )
    subset = {"experts": SimpleNamespace(state={"is_routed_expert": True})}
    try:
        processor.prepare_subset_forward_capture(
            layer_module=model,
            subset=subset,
            run_forward_batches=lambda **_kwargs: [],
            shared_kv_cache_dict={},
            reuse_kv=False,
        )
    except RuntimeError as exc:
        assert "missing its teacher capture" in str(exc)
    else:  # pragma: no cover - fail-closed guard
        raise AssertionError("missing teacher capture must fail closed")


def test_qesc_prepass_calibrates_on_all_batches_and_excludes_padding():
    torch.manual_seed(7)
    model = _ToyMoe()
    teacher_masks = [
        torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long),
        torch.tensor([[1, 1, 0]], dtype=torch.long),
    ]
    teacher_batches = [
        {
            "input_ids": torch.ones(2, 3, dtype=torch.long),
            "attention_mask": teacher_masks[0],
            "hidden": torch.randn(2, 3, 4),
        },
        {
            "input_ids": torch.ones(1, 3, dtype=torch.long),
            "attention_mask": teacher_masks[1],
            "hidden": torch.randn(1, 3, 4),
        },
    ]
    cache = qesc.collect_qesc_teacher_cache(
        model, teacher_batches, top_k=1, device=torch.device("cpu")
    )
    student_hidden = [torch.randn(2, 3, 4), torch.randn(1, 3, 4)]
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=QescConfig(qesc_top_k=1, qesc_steps=1),
        calibration=CalibrationConfig(),
        teacher_cache=cache,
    )
    subset = {"experts": SimpleNamespace(state={"is_routed_expert": True})}
    initial_weight = model.router.weight.detach().clone()
    teacher_payload = cache[id(model.router)]
    processor.prepare_subset_forward_capture(
        layer_module=model,
        subset=subset,
        run_forward_batches=_fake_forward_batches(
            processor, model, student_hidden, teacher_masks
        ),
        shared_kv_cache_dict={},
        reuse_kv=False,
    )

    expected_student = torch.cat(
        [
            student_hidden[index].reshape(-1, 4)[mask.reshape(-1).bool()]
            for index, mask in enumerate(teacher_masks)
        ],
        dim=0,
    )
    expected_top_values = torch.cat(
        [teacher_payload[index]["top_values"] for index in range(2)], dim=0
    )
    expected_top_indices = torch.cat(
        [teacher_payload[index]["top_indices"] for index in range(2)], dim=0
    )
    expected, _ = qesc.qesc_calibrate_router(
        None,
        expected_student,
        initial_weight,
        top_k=1,
        steps=1,
        teacher_top_values=expected_top_values,
        teacher_top_indices=expected_top_indices,
    )
    torch.testing.assert_close(model.router.weight.detach(), expected, atol=0, rtol=0)

    first_only, _ = qesc.qesc_calibrate_router(
        None,
        expected_student[:5],
        initial_weight,
        top_k=1,
        steps=1,
        teacher_top_values=expected_top_values[:5],
        teacher_top_indices=expected_top_indices[:5],
    )
    assert not torch.allclose(expected, first_only)


@pytest.mark.parametrize("variant", ["frozen_teacher", "shared_w"])
def test_qesc_prepass_batch_slices_match_concatenated_solver(variant, monkeypatch):
    # Small chunks make global chunks cross batch boundaries, so the batch
    # path must stage rows in order rather than restarting chunks per batch.
    monkeypatch.setattr(qesc, "_QESC_INPUT_CHUNK_ELEMENTS", 8, raising=False)
    torch.manual_seed(11)
    model = _ToyMoe()
    masks = [
        torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long),
        torch.tensor([[1, 1, 0]], dtype=torch.long),
        torch.tensor([[1, 1, 1]], dtype=torch.long),
    ]
    hidden_shapes = [(2, 3, 4), (1, 3, 4), (1, 3, 4)]
    teacher_batches = [
        {
            "input_ids": torch.ones(mask.shape, dtype=torch.long),
            "attention_mask": mask,
            "hidden": torch.randn(shape),
        }
        for mask, shape in zip(masks, hidden_shapes)
    ]
    cache = qesc.collect_qesc_teacher_cache(
        model, teacher_batches, top_k=1, device=torch.device("cpu"), variant=variant
    )
    student_hidden = [torch.randn(shape) for shape in hidden_shapes]
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=_qesc_qcfg(1, 2, variant),
        calibration=CalibrationConfig(),
        teacher_cache=cache,
    )
    subset = {"experts": SimpleNamespace(state={"is_routed_expert": True})}
    initial_weight = model.router.weight.detach().clone()
    teacher_payload = cache[id(model.router)]
    processor.prepare_subset_forward_capture(
        layer_module=model,
        subset=subset,
        run_forward_batches=_fake_forward_batches(
            processor, model, student_hidden, masks
        ),
        shared_kv_cache_dict={},
        reuse_kv=False,
    )

    expected_student = torch.cat(
        [
            student_hidden[index].reshape(-1, 4)[mask.reshape(-1).bool()]
            for index, mask in enumerate(masks)
        ],
        dim=0,
    )
    if variant == "frozen_teacher":
        expected_top_values = torch.cat(
            [teacher_payload[index]["top_values"] for index in range(len(masks))],
            dim=0,
        )
        expected_top_indices = torch.cat(
            [teacher_payload[index]["top_indices"] for index in range(len(masks))],
            dim=0,
        )
        expected, _ = qesc.qesc_calibrate_router(
            None,
            expected_student,
            initial_weight,
            top_k=1,
            steps=2,
            variant=variant,
            teacher_top_values=expected_top_values,
            teacher_top_indices=expected_top_indices,
        )
    else:
        expected_logits = torch.cat(
            [teacher_payload[index]["logits"] for index in range(len(masks))],
            dim=0,
        )
        expected_inputs = torch.cat(
            [teacher_payload[index]["inputs"] for index in range(len(masks))],
            dim=0,
        )
        expected, _ = qesc.qesc_calibrate_router(
            expected_logits,
            expected_student,
            initial_weight,
            top_k=1,
            steps=2,
            variant=variant,
            teacher_inputs=expected_inputs,
        )
    torch.testing.assert_close(model.router.weight.detach(), expected, atol=0, rtol=0)


def test_qesc_prepass_calibrates_multiple_routers_from_batch_slices(monkeypatch):
    monkeypatch.setattr(qesc, "_QESC_INPUT_CHUNK_ELEMENTS", 8, raising=False)
    torch.manual_seed(13)
    model = _ToyDualMoe()
    masks = [
        torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long),
        torch.tensor([[1, 1, 0]], dtype=torch.long),
    ]
    hidden_shapes = [(2, 3, 4), (1, 3, 4)]
    teacher_batches = [
        {
            "input_ids": torch.ones(mask.shape, dtype=torch.long),
            "attention_mask": mask,
            "hidden": torch.randn(shape),
        }
        for mask, shape in zip(masks, hidden_shapes)
    ]
    cache = qesc.collect_qesc_teacher_cache(
        model, teacher_batches, top_k=2, device=torch.device("cpu")
    )
    student_hidden = [torch.randn(shape) for shape in hidden_shapes]
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=QescConfig(qesc_top_k=2, qesc_steps=2),
        calibration=CalibrationConfig(),
        teacher_cache=cache,
    )
    subset = {"experts": SimpleNamespace(state={"is_routed_expert": True})}
    initial_weights = {
        id(router): router.weight.detach().clone()
        for router in (model.router_a, model.router_b)
    }
    payloads = {router_id: cache[router_id] for router_id in initial_weights}
    processor.prepare_subset_forward_capture(
        layer_module=model,
        subset=subset,
        run_forward_batches=_fake_forward_batches(
            processor, model, student_hidden, masks
        ),
        shared_kv_cache_dict={},
        reuse_kv=False,
    )
    expected_student = torch.cat(
        [
            student_hidden[index].reshape(-1, 4)[mask.reshape(-1).bool()]
            for index, mask in enumerate(masks)
        ],
        dim=0,
    )
    for router in (model.router_a, model.router_b):
        payload = payloads[id(router)]
        expected_top_values = torch.cat(
            [payload[index]["top_values"] for index in range(len(masks))], dim=0
        )
        expected_top_indices = torch.cat(
            [payload[index]["top_indices"] for index in range(len(masks))], dim=0
        )
        expected, _ = qesc.qesc_calibrate_router(
            None,
            expected_student,
            initial_weights[id(router)],
            top_k=2,
            steps=2,
            teacher_top_values=expected_top_values,
            teacher_top_indices=expected_top_indices,
        )
        torch.testing.assert_close(router.weight.detach(), expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "field,invalid,match",
    [
        ("top_indices", [[0, 0], [0, 0]], "indices"),
        ("top_values", [[1.0, 0.0], [1e40, 0.0]], "non-finite"),
    ],
)
def test_qesc_prepass_invalid_later_batch_leaves_all_routers_unchanged(field, invalid, match):
    torch.manual_seed(17)
    model = _ToyDualMoe()
    masks = [
        torch.tensor([[1, 1], [1, 1]], dtype=torch.long),
        torch.tensor([[1, 0], [1, 0]], dtype=torch.long),
    ]
    hidden_shapes = [(2, 2, 4), (2, 2, 4)]
    teacher_batches = [
        {
            "input_ids": torch.ones(mask.shape, dtype=torch.long),
            "attention_mask": mask,
            "hidden": torch.randn(shape),
        }
        for mask, shape in zip(masks, hidden_shapes)
    ]
    cache = qesc.collect_qesc_teacher_cache(
        model, teacher_batches, top_k=2, device=torch.device("cpu")
    )
    # The failure comes after the first router's solve. The FP64 case
    # overflows only when narrowed to the solver's FP32 compute dtype.
    dtype = torch.int64 if field == "top_indices" else torch.float64
    cache[id(model.router_b)][1][field] = torch.tensor(invalid, dtype=dtype)
    student_hidden = [torch.randn(shape) for shape in hidden_shapes]
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=QescConfig(qesc_top_k=2, qesc_steps=2),
        calibration=CalibrationConfig(),
        teacher_cache=cache,
    )
    subset = {"experts": SimpleNamespace(state={"is_routed_expert": True})}
    before = {
        id(router): router.weight.detach().clone()
        for router in (model.router_a, model.router_b)
    }
    with pytest.raises(ValueError, match=match):
        processor.prepare_subset_forward_capture(
            layer_module=model,
            subset=subset,
            run_forward_batches=_fake_forward_batches(
                processor, model, student_hidden, masks
            ),
            shared_kv_cache_dict={},
            reuse_kv=False,
        )
    for router in (model.router_a, model.router_b):
        assert torch.equal(router.weight, before[id(router)])
    assert not processor._qesc_calibrated_routers


def test_qesc_shared_teacher_snapshots_reused_batch_storage():
    model = _ToyMoe()
    hidden = torch.ones(1, 4)

    def batches():
        yield {"hidden": hidden}
        hidden.zero_()
        yield {"hidden": hidden}

    cache = qesc.collect_qesc_teacher_cache(model, batches(), top_k=1, variant="shared_w")
    entries = cache[id(model.router)]
    assert torch.equal(entries[0]["inputs"], torch.ones_like(hidden))
    assert torch.equal(entries[1]["inputs"], torch.zeros_like(hidden))


@pytest.mark.parametrize("indices", [[[0, 0]], [[0.5, 1.0]]])
def test_qesc_invalid_cached_indices_leave_router_unchanged(indices):
    router = _ToyRouter(4, 3, 2)
    original = router.weight.detach().clone()
    batch = {"top_values": torch.tensor([[1.0, 2.0]]), "top_indices": torch.tensor(indices)}
    with pytest.raises(ValueError, match="indices"):
        qesc.apply_router_calibration(router, batch, torch.ones(1, 4), top_k=2)
    assert torch.equal(router.weight, original)
