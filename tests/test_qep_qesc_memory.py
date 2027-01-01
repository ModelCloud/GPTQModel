# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient scratch and numerical parity for QEP/LPCD and QESC."""

from __future__ import annotations

import types
import weakref

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.lpcd_pairs import AttnRows, ScopeRows, _attn_losses, _attn_mask, _mlp_losses
from gptqmodel.looper.qesc_processor import QESCProcessor
from gptqmodel.quantization import lpcd, qesc
from gptqmodel.quantization.config import CalibrationConfig, QescConfig
from gptqmodel.quantization.qep import QEP, corrected_weight
from gptqmodel.utils.looper_helpers import bind_processor_masks
from tests.memory_measurement import measure_peak_memory


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors created during the probed call."""

    def __init__(self, ignore=(), *, device=None):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._device = device
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0 or (
                self._device is not None and tensor.device != self._device
            ):
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _symmetric_tridiagonal(size: int, device=None) -> torch.Tensor:
    matrix = torch.eye(size, dtype=torch.float32, device=device)
    if size > 1:
        off = torch.arange(size - 1, device=device)
        matrix[off, off + 1] = 0.25
        matrix[off + 1, off] = 0.25
    return matrix


def _damped_solve_reference(weight, gram, input_delta, residual_delta, *, alpha, beta, damp):
    """Independent FP64 dense solve of (H + λI) ΔWᵀ = α Cᵀ Wᵀ + β Γ."""
    w = weight.double()
    h = gram.double()
    c = input_delta.double()
    damped = h.clone()
    damped.diagonal().add_(h.diagonal().mean() * damp)
    rhs = alpha * (c.T @ w.T)
    if residual_delta is not None:
        rhs = rhs + beta * residual_delta.double()
    correction = torch.linalg.solve(damped, rhs).T
    return w + correction


def _fake_qep_target(in_features, out_features, *, dtype=torch.float32, device="cpu", seed=0):
    generator = torch.Generator().manual_seed(seed)
    h = _symmetric_tridiagonal(in_features, device=device)
    if device != "cpu":
        h = h.to(device)
    dxxT = torch.randn(in_features, in_features, generator=generator, dtype=dtype).to(device) * 0.01
    weight = torch.randn(out_features, in_features, generator=generator, dtype=dtype).to(device)
    product = torch.randn(in_features, out_features, generator=generator, dtype=dtype).to(device) * 0.01
    obj = types.SimpleNamespace(
        H=h,
        dXXT=dxxT,
        qep=None,
        lpcd=types.SimpleNamespace(perccorr=0.7, percdamp=0.03),
        _gptaq_batch_request_count=4,
        nsamples=4,
        _residual_products={torch.device(device): product},
        module_copy=None,
    )
    obj._align_gptaq_hessian_device = lambda: None
    obj.clone_module = lambda device=None: weight.clone()
    return obj, (weight, h, dxxT, product)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_residual", [True, False])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qep_corrected_weight_chunked_matches_fp64_oracle(dtype, with_residual, device):
    generator = torch.Generator().manual_seed(11)
    in_features, out_features = 128, 16384
    weight = torch.randn(out_features, in_features, generator=generator, dtype=dtype).to(device)
    replay = torch.randn(96, in_features, generator=generator, dtype=dtype).to(device)
    gram = replay.T @ replay
    input_delta = (
        torch.randn(in_features, in_features, generator=generator, dtype=dtype) * 0.01
    ).to(device)
    residual = (
        (torch.randn(in_features, out_features, generator=generator, dtype=dtype) * 0.01).to(
            device
        )
        if with_residual
        else None
    )
    weight_before = weight.clone()
    gram_before = gram.clone()
    delta_before = input_delta.clone()
    residual_before = residual.clone() if residual is not None else None

    actual = corrected_weight(
        weight, gram, input_delta, residual, alpha=0.5, beta=0.7, damp=0.03
    )
    expected = _damped_solve_reference(
        weight, gram, input_delta, residual, alpha=0.5, beta=0.7, damp=0.03
    )
    error = (actual.double() - expected).abs()
    if dtype is torch.float32:
        assert error.max().item() < 1e-4
        assert (error.norm() / expected.norm()).item() < 1e-5
    else:
        assert error.max().item() < 1e-11
    assert torch.equal(weight, weight_before)
    assert torch.equal(gram, gram_before)
    assert torch.equal(input_delta, delta_before)
    if residual is not None:
        assert torch.equal(residual, residual_before)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qep_prepare_target_reuses_residual_and_matches_oracle(device):
    in_features, out_features = 128, 16384
    obj, (weight, gram, dxxT, product) = _fake_qep_target(
        in_features, out_features, dtype=torch.float32, device=device, seed=17
    )
    original_product = product.clone()
    original_gram = gram.clone()
    QEP._prepare_target(obj)
    actual = obj.module_copy
    scale = 2.0 / obj._gptaq_batch_request_count
    expected = _damped_solve_reference(
        weight,
        gram,
        dxxT,
        original_product * scale,
        alpha=0.7,
        beta=0.7,
        damp=0.03,
    )
    assert torch.equal(product, original_product * scale)
    assert torch.equal(gram, original_gram)
    assert not obj._residual_products
    assert obj.dXXT is None
    error = (actual.double() - expected).abs()
    assert error.max().item() < 1e-4
    assert (error.norm() / expected.norm()).item() < 1e-5


def test_qep_prepare_target_peak_bounded_cpu():
    in_features, out_features = 1024, 2048
    obj, inputs = _fake_qep_target(
        in_features, out_features, dtype=torch.float32, seed=3
    )
    with _LiveBytesProbe(ignore=inputs) as probe:
        QEP._prepare_target(obj)
    assert probe.peak < 30 * MIB
    assert torch.isfinite(obj.module_copy).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_qep_prepare_target_peak_bounded_cuda():
    in_features, out_features = 2048, 4096

    def setup_target():
        obj, _ = _fake_qep_target(
            in_features, out_features, dtype=torch.float32, device="cuda", seed=5
        )

        def run():
            QEP._prepare_target(obj)
            return obj.module_copy

        return run

    def validate(corrected):
        assert torch.isfinite(corrected).all()

    def baseline_setup():
        gram = _symmetric_tridiagonal(in_features, device="cuda")
        factor = torch.linalg.cholesky(gram)
        rhs = torch.zeros((in_features, out_features // 2), dtype=torch.float32, device="cuda")
        return lambda: torch.cholesky_solve(rhs, factor)

    report = measure_peak_memory(
        setup=setup_target,
        validate=validate,
        baseline_setup=baseline_setup,
        baseline_matmul_shapes=[
            ((in_features, in_features), (in_features, out_features // 2), torch.float32),
        ],
        device="cuda",
    )
    report.assert_within(56 * MIB, label="QEP prepare_target")


def _qesc_autograd_oracle(
    teacher_logits,
    student_inputs,
    initial_weight,
    *,
    top_k,
    steps,
    variant,
    teacher_inputs=None,
    teacher_top_values=None,
    teacher_top_indices=None,
):
    """Independent optimizer oracle using autograd for each gradient step."""
    original_dtype = initial_weight.dtype
    compute_dtype = torch.float64 if original_dtype == torch.float64 else torch.float32
    device = initial_weight.device
    weight = initial_weight.to(device=device, dtype=compute_dtype).clone()
    student = student_inputs.to(device=device, dtype=compute_dtype)
    if teacher_top_indices is None:
        ranking_dtype = torch.float64 if teacher_logits.dtype == torch.float64 else torch.float32
        logits = teacher_logits.to(dtype=ranking_dtype)
        sorted_values, sorted_indices = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        top_values = sorted_values[..., :top_k].to(dtype=compute_dtype).to(device)
        top_indices = sorted_indices[..., :top_k].to(device)
    else:
        top_values = teacher_top_values.to(device=device, dtype=compute_dtype)
        top_indices = teacher_top_indices.to(device=device, dtype=torch.int64)
    if variant == "shared_w":
        design = student - teacher_inputs.to(device=device, dtype=compute_dtype)
        target = 0.0
    else:
        design = student
        target = top_values
    student_logits = design @ weight.T
    diff = student_logits.gather(-1, top_indices) - target
    initial_loss = diff.square().sum() / diff.numel()
    norm_sq = design.square().sum()
    if norm_sq.item() and steps:
        alpha = diff.numel() / (2.0 * norm_sq)
        for _ in range(steps):
            variable = weight.detach().requires_grad_(True)
            logits = design @ variable.T
            delta = logits.gather(-1, top_indices) - target
            loss = delta.square().sum() / delta.numel()
            grad = torch.autograd.grad(loss, variable)[0]
            with torch.no_grad():
                weight = variable.detach() - alpha * grad
    return weight.to(dtype=original_dtype), initial_loss.detach()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("variant", ["frozen_teacher", "shared_w"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qesc_calibrate_router_chunked_matches_autograd_oracle(
    dtype, variant, device, monkeypatch
):
    # Force multiple row chunks on a small fixture.
    monkeypatch.setattr(qesc, "_QESC_INPUT_CHUNK_ELEMENTS", 1024, raising=False)
    monkeypatch.setattr(qesc, "_QESC_MASK_CHUNK_ELEMENTS", 128, raising=False)
    rows, hidden, experts, top_k, steps = 64, 32, 12, 4, 3
    generator = torch.Generator().manual_seed(31)
    weight0 = (
        torch.randn(experts, hidden, generator=generator, dtype=torch.float64)
        .to(dtype)
        .to(device)
    )
    student = (
        torch.randn(rows, hidden, generator=generator, dtype=torch.float64)
        .to(dtype)
        .to(device)
    )
    teacher = (
        torch.randn(rows, hidden, generator=generator, dtype=torch.float64)
        .to(dtype)
        .to(device)
    )
    logits = (
        torch.randn(rows, experts, generator=generator, dtype=torch.float64)
        .to(dtype)
        .to(device)
    )
    if variant == "shared_w":
        actual_w, actual_loss = qesc.qesc_calibrate_router(
            logits,
            student,
            weight0,
            top_k=top_k,
            steps=steps,
            variant=variant,
            teacher_inputs=teacher,
        )
        expected_w, expected_loss = _qesc_autograd_oracle(
            logits, student, weight0, top_k=top_k, steps=steps, variant=variant, teacher_inputs=teacher
        )
    else:
        sorted_values, sorted_indices = torch.sort(
            logits, dim=-1, descending=True, stable=True
        )
        top_values = sorted_values[:, :top_k]
        top_indices = sorted_indices[:, :top_k]
        actual_w, actual_loss = qesc.qesc_calibrate_router(
            None,
            student,
            weight0,
            top_k=top_k,
            steps=steps,
            teacher_top_values=top_values,
            teacher_top_indices=top_indices,
        )
        expected_w, expected_loss = _qesc_autograd_oracle(
            None,
            student,
            weight0,
            top_k=top_k,
            steps=steps,
            variant=variant,
            teacher_top_values=top_values,
            teacher_top_indices=top_indices,
        )
    if dtype is torch.float32:
        torch.testing.assert_close(actual_w, expected_w, atol=1e-4, rtol=1e-4)
        assert abs(actual_loss.item() - expected_loss.item()) < 1e-4
    else:
        torch.testing.assert_close(actual_w, expected_w, atol=1e-10, rtol=1e-10)
        assert abs(actual_loss.item() - expected_loss.item()) < 1e-10


def test_qesc_calibrate_router_default_chunk_oracle_parity():
    rows, hidden, experts, top_k, steps = 2050, 4096, 8, 2, 1
    generator = torch.Generator().manual_seed(47)
    weight0 = torch.randn(experts, hidden, generator=generator)
    student = torch.randn(rows, hidden, generator=generator)
    logits = torch.randn(rows, experts, generator=generator)
    actual_w, actual_loss = qesc.qesc_calibrate_router(
        logits, student, weight0, top_k=top_k, steps=steps
    )
    # Dense full-plane reference in the same FP32 compute dtype.
    sorted_values, sorted_indices = torch.sort(
        logits, dim=-1, descending=True, stable=True
    )
    top_values = sorted_values[:, :top_k]
    top_indices = sorted_indices[:, :top_k]
    weight = weight0.clone()
    student_logits = student @ weight.T
    diff = student_logits.gather(-1, top_indices) - top_values
    expected_loss = diff.square().sum() / diff.numel()
    norm_sq = student.square().sum()
    alpha = diff.numel() / (2.0 * norm_sq)
    delta = torch.zeros_like(student_logits)
    delta.scatter_(-1, top_indices, diff)
    grad = (delta.T @ student) * (2.0 / diff.numel())
    expected_w = weight - alpha * grad
    torch.testing.assert_close(actual_w, expected_w, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(actual_loss, expected_loss, atol=2e-5, rtol=2e-5)


def test_qesc_chunked_finiteness_rejects_late_nonfinite(monkeypatch):
    monkeypatch.setattr(qesc, "_QESC_MASK_CHUNK_ELEMENTS", 1024, raising=False)
    weight = torch.randn(8, 64)
    logits = torch.randn(64, 8)
    student = torch.randn(64, 64)
    student[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        qesc.qesc_calibrate_router(logits, student, weight, top_k=2, steps=1)
    student = torch.randn(64, 64)
    logits[-1, -1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        qesc.qesc_calibrate_router(logits, student, weight, top_k=2, steps=1)


@pytest.mark.parametrize("variant,limit_mib", [("frozen_teacher", 60), ("shared_w", 95)])
def test_qesc_calibrate_router_peak_bounded_cpu(variant, limit_mib):
    rows, hidden, experts, top_k, steps = 4096, 4096, 64, 8, 1
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(experts, hidden, generator=generator)
    student = torch.randn(rows, hidden, generator=generator)
    logits = torch.randn(rows, experts, generator=generator)
    teacher_inputs = (
        torch.randn(rows, hidden, generator=generator) if variant == "shared_w" else None
    )
    ignored = (weight, student, logits) + ((teacher_inputs,) if teacher_inputs is not None else ())
    with _LiveBytesProbe(ignore=ignored) as probe:
        qesc.qesc_calibrate_router(
            logits,
            student,
            weight,
            top_k=top_k,
            steps=steps,
            variant=variant,
            teacher_inputs=teacher_inputs,
        )
    assert probe.peak < limit_mib * MIB


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
@pytest.mark.parametrize("variant", ["frozen_teacher", "shared_w"])
def test_qesc_calibrate_router_peak_bounded_cuda(variant):
    rows, hidden, experts, top_k, steps = 4096, 4096, 64, 8, 1
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(experts, hidden, generator=generator).cuda()
    student = torch.randn(rows, hidden, generator=generator).cuda()
    logits = torch.randn(rows, experts, generator=generator).cuda()
    teacher_inputs = (
        torch.randn(rows, hidden, generator=generator).cuda() if variant == "shared_w" else None
    )

    def run():
        return qesc.qesc_calibrate_router(
            logits,
            student,
            weight,
            top_k=top_k,
            steps=steps,
            variant=variant,
            teacher_inputs=teacher_inputs,
        )

    report = measure_peak_memory(
        run,
        baseline_matmul_shapes=[((2048, 4096), (4096, 64), torch.float32)],
        device="cuda",
    )
    allowance = 32 * MIB if variant == "frozen_teacher" else 64 * MIB
    report.assert_within(allowance, label=f"QESC calibrate {variant}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qesc_teacher_mask_chunked_matches_stable_sort(dtype, device):
    rows, experts, top_k = 8192, 256, 20
    generator = torch.Generator().manual_seed(73)
    values = (
        torch.randint(-2, 3, (rows, experts), generator=generator).to(dtype).to(device)
    )
    values[0, :8] = 0.0
    values[0, 8:16] = -0.0
    sorted_values, sorted_indices = torch.sort(
        values, dim=-1, descending=True, stable=True
    )
    expected_values = sorted_values[..., :top_k]
    expected_indices = sorted_indices[..., :top_k]
    actual_values, actual_indices = qesc.qesc_teacher_mask(values, top_k)
    assert torch.equal(actual_values, expected_values)
    assert torch.equal(actual_indices, expected_indices)


def test_qesc_teacher_mask_noncontiguous_and_chunked():
    rows, experts, top_k = 4096, 128, 16
    generator = torch.Generator().manual_seed(91)
    base = torch.randint(-3, 4, (experts, rows), generator=generator).to(torch.float32)
    values = base.T
    assert not values.is_contiguous()
    sorted_values, sorted_indices = torch.sort(
        values, dim=-1, descending=True, stable=True
    )
    actual_values, actual_indices = qesc.qesc_teacher_mask(values, top_k)
    assert torch.equal(actual_values, sorted_values[..., :top_k])
    assert torch.equal(actual_indices, sorted_indices[..., :top_k])


def test_qesc_teacher_mask_peak_bounded_cpu():
    rows, experts, top_k = 8192, 256, 20
    logits = torch.randn(rows, experts, dtype=torch.float64)
    with _LiveBytesProbe(ignore=(logits,)) as probe:
        qesc.qesc_teacher_mask(logits, top_k)
    assert probe.peak < 24 * MIB


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_qesc_teacher_mask_peak_bounded_cuda():
    rows, experts, top_k = 8192, 256, 20
    logits = torch.randn(rows, experts, dtype=torch.float64, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    qesc.qesc_teacher_mask(logits, top_k)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - baseline < 24 * MIB


def test_qesc_teacher_capture_chunked_verification_and_padding(monkeypatch):
    monkeypatch.setattr(qesc, "_QESC_INPUT_CHUNK_ELEMENTS", 128, raising=False)

    class _Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 32))
            self.top_k = 2

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = _Router()

        def forward(self, x):
            return self.router(x.reshape(-1, 32))

    torch.manual_seed(19)
    model = _Model()
    hidden = torch.randn(2, 3, 32)
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long)
    cache = qesc.collect_qesc_teacher_cache(
        model, [{"hidden": hidden, "attention_mask": mask}], top_k=2, device=torch.device("cpu")
    )
    entry = cache[id(model.router)][0]
    valid = mask.reshape(-1).bool()
    selected = hidden.reshape(-1, 32)[valid]
    logits = selected @ model.router.weight.detach().T
    sorted_values, sorted_indices = torch.sort(
        logits, dim=-1, descending=True, stable=True
    )
    assert torch.equal(entry["top_values"], sorted_values[:, :2])
    assert torch.equal(entry["top_indices"].to(torch.int64), sorted_indices[:, :2])
    assert "logits" not in entry and "inputs" not in entry


def test_qesc_teacher_capture_peak_bounded_cpu():
    class _Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(64, 2048))
            self.top_k = 4

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.router = _Router()

        def forward(self, x):
            return self.router(x.reshape(-1, 2048))

    torch.manual_seed(23)
    model = _Model()
    hidden = torch.randn(2, 1024, 2048)
    mask = torch.ones(2, 1024, dtype=torch.long)
    mask[:, 512:] = 0
    with _LiveBytesProbe(ignore=(hidden,)) as probe:
        qesc.collect_qesc_teacher_cache(
            model,
            [{"hidden": hidden, "attention_mask": mask}],
            top_k=4,
            device=torch.device("cpu"),
        )
    assert probe.peak < 5 * MIB


@pytest.mark.parametrize(
    "variant,limit_mib", [("frozen_teacher", 150), ("shared_w", 200)]
)
def test_qesc_processor_prepass_peak_bounded_cpu(variant, limit_mib):
    class _Router(torch.nn.Module):
        def __init__(self, hidden, experts, top_k):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(experts, hidden))
            self.top_k = top_k

        def forward(self, x):
            return torch.nn.functional.linear(x.reshape(-1, x.shape[-1]), self.weight)

    class _Model(torch.nn.Module):
        def __init__(self, hidden, experts, top_k):
            super().__init__()
            self.router = _Router(hidden, experts, top_k)

        def forward(self, x):
            return self.router(x)

    rows = [1000, 1500, 1596]
    hidden, experts, top_k = 4096, 8, 2
    torch.manual_seed(29)
    model = _Model(hidden, experts, top_k)
    teacher_hidden = [torch.randn(row_count, hidden) for row_count in rows]
    cache = qesc.collect_qesc_teacher_cache(
        model,
        [{"hidden": batch} for batch in teacher_hidden],
        top_k=top_k,
        device=torch.device("cpu"),
        variant=variant,
    )
    del teacher_hidden
    student_hidden = [torch.randn(row_count, hidden) for row_count in rows]
    qcfg = QescConfig(qesc_top_k=top_k, qesc_steps=1)
    qcfg.qesc_variant = variant
    processor = QESCProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        teacher_cache=cache,
    )
    subset = {
        "experts": types.SimpleNamespace(state={"is_routed_expert": True})
    }

    def run_forward_batches(**_kwargs):
        for batch_index, batch in enumerate(student_hidden):
            processor._set_current_batch_index(batch_index)
            bind_processor_masks(processor, None, padding_mask=None)
            try:
                model(batch)
            finally:
                processor._set_current_batch_index(None)
        return []

    cache_tensors = tuple(
        tensor
        for per_batch in cache.values()
        for entry in per_batch.values()
        for tensor in entry.values()
        if isinstance(tensor, torch.Tensor)
    )
    with _LiveBytesProbe(ignore=tuple(student_hidden) + cache_tensors) as probe:
        processor.prepare_subset_forward_capture(
            layer_module=model,
            subset=subset,
            run_forward_batches=run_forward_batches,
            shared_kv_cache_dict={},
            reuse_kv=False,
        )
    assert probe.peak < limit_mib * MIB


@pytest.mark.parametrize(
    "variant,device",
    [
        ("frozen_teacher", "cpu"),
        pytest.param(
            "shared_w",
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_qesc_batch_teacher_scratch_bounded(variant, device, monkeypatch):
    hidden, experts = 2, 16
    top_k = 8
    monkeypatch.setattr(qesc, "_QESC_INPUT_CHUNK_ELEMENTS", 256 * experts)
    monkeypatch.setattr(qesc, "_QESC_MASK_CHUNK_ELEMENTS", 256 * experts)
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(experts, hidden, generator=generator).to(device)
    students = [torch.randn(rows, hidden, generator=generator) for rows in (4095, 4098)]
    teachers = [torch.randn(student.shape, generator=generator) for student in students]
    # Ties straddle top_k, while the last expert is one FP64 step above the tie.
    logit_row = torch.ones(experts, dtype=torch.float64)
    logit_row[-1] += torch.finfo(torch.float64).eps
    logits = [logit_row.expand(student.shape[0], -1) for student in students]
    batches = []
    for student, teacher, logit in zip(students, teachers, logits):
        batch = {"student_inputs": student}
        if variant == "frozen_teacher":
            values, indices = torch.sort(logit, dim=-1, descending=True, stable=True)
            batch["teacher_top_values"] = values[:, :top_k].contiguous()
            batch["teacher_top_indices"] = indices[:, :top_k].to(torch.int16).contiguous()
        else:
            batch["teacher_logits"] = logit
            batch["teacher_inputs"] = teacher
        batches.append(batch)

    captured = tuple(tensor for batch in batches for tensor in batch.values())
    with _LiveBytesProbe(ignore=(weight, *captured), device=weight.device) as probe:
        actual = qesc.qesc_calibrate_from_batches(
            batches, weight, top_k=top_k, steps=2, variant=variant
        )
    assert probe.peak < 128 * 1024
    expected = _qesc_autograd_oracle(
        torch.cat(logits),
        torch.cat(students),
        weight.cpu().double(),
        top_k=top_k,
        steps=2,
        variant=variant,
        teacher_inputs=torch.cat(teachers),
    )
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference.to(result.dtype), rtol=1e-6, atol=1e-6)


def _lpcd_grid(weight, generator):
    scales = (torch.rand(weight.shape, generator=generator) * 0.01 + 0.005).to(weight.device)
    zeros = torch.zeros_like(weight, dtype=torch.int64)
    return lpcd.GPTQGrid(scales, zeros, 7)


def _lpcd_copy_grid(grid):
    return lpcd.GPTQGrid(grid.scales.clone(), grid.zeros.clone(), grid.max_code)


def _lpcd_reference_alternating(weights, grids, names, losses, config):
    """Independent pre-change solver used as the parity oracle."""

    def objective():
        return torch.stack([loss(weights) for loss in losses]).mean()

    with torch.no_grad():
        initial = best = float(objective())
    accepted = set()
    for _ in range(config.alt_steps):
        for name in names:
            source, grid = weights[name], grids[name]
            offset = torch.zeros_like(source, requires_grad=True)
            optimizer = torch.optim.Adam([offset], lr=config.gd_base_lr * config.perccorr)
            for _ in range(config.gd_steps):
                optimizer.zero_grad(set_to_none=True)
                for loss in losses:
                    weights[name] = source + offset * grid.scales
                    (loss(weights) / len(losses)).backward()
                optimizer.step()
            with torch.no_grad():
                relaxed = offset * grid.scales
                current = (torch.round(source / grid.scales) + grid.zeros).clamp_(0, grid.max_code)
                for fraction in (1.0, 0.5, 0.25):
                    candidate = (
                        torch.round((source + fraction * relaxed) / grid.scales) + grid.zeros
                    ).clamp_(0, grid.max_code)
                    if torch.equal(candidate, current):
                        continue
                    weights[name] = (candidate - grid.zeros) * grid.scales
                    loss = float(objective())
                    if loss < best:
                        source, best = weights[name], loss
                        accepted.add(name)
                        break
                weights[name] = source
    return accepted, initial, best


def _lpcd_mlp_rows(tokens, hidden, generator, device, *, mask_stride=None):
    inputs = torch.randn(tokens, hidden, generator=generator).to(device)
    keep = torch.ones(tokens, dtype=torch.bool, device=device)
    if mask_stride is not None:
        keep[::mask_stride] = False
    residual = torch.randn(tokens, hidden, generator=generator).to(device)
    target = torch.randn(tokens, hidden, generator=generator).to(device)
    return ScopeRows(inputs, keep, residual, target)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_lpcd_alternating_chunked_matches_reference(device, monkeypatch):
    monkeypatch.setattr(lpcd, "_LPCD_CODE_CHUNK_ELEMENTS", 32)
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(37)
    hidden, intermediate, tokens = 13, 23, 7
    weights = {
        "mlp.up": (torch.randn(intermediate, hidden, generator=generator) * 0.1).to(dev),
        "mlp.down": (torch.randn(hidden, intermediate, generator=generator) * 0.1).to(dev),
        "mlp.gate": (torch.randn(intermediate, hidden, generator=generator) * 0.1).to(dev),
    }
    biases = dict.fromkeys(weights)
    grids = {name: _lpcd_grid(weights[name], generator) for name in ("mlp.up", "mlp.down")}
    layer = types.SimpleNamespace(mlp=types.SimpleNamespace(act_fn=torch.nn.functional.silu))
    pairs = [
        (rows, rows)
        for rows in (
            _lpcd_mlp_rows(tokens, hidden, generator, dev, mask_stride=3),
            _lpcd_mlp_rows(tokens, hidden, generator, dev),
        )
    ]
    losses = _mlp_losses(layer, weights, biases, pairs, nn.Identity())
    config = types.SimpleNamespace(alt_steps=2, gd_steps=4, gd_base_lr=0.5, perccorr=0.5)
    expected_weights = {name: value.clone() for name, value in weights.items()}
    expected_grids = {name: _lpcd_copy_grid(grid) for name, grid in grids.items()}
    actual = lpcd.alternating_projection(
        weights, grids, ("mlp.up", "mlp.down"), losses, config
    )
    expected = _lpcd_reference_alternating(
        expected_weights, expected_grids, ("mlp.up", "mlp.down"), losses, config
    )
    assert actual == expected
    for name in weights:
        assert torch.equal(weights[name], expected_weights[name])


def test_lpcd_alternating_zero_steps_is_control(monkeypatch):
    monkeypatch.setattr(lpcd, "_LPCD_CODE_CHUNK_ELEMENTS", 1)
    generator = torch.Generator().manual_seed(41)
    weights = {
        "mlp.up": torch.randn(7, 5, generator=generator),
        "mlp.down": torch.randn(5, 7, generator=generator),
        "mlp.gate": torch.randn(7, 5, generator=generator),
    }
    biases = dict.fromkeys(weights)
    grids = {name: _lpcd_grid(weights[name], generator) for name in ("mlp.up", "mlp.down")}
    layer = types.SimpleNamespace(mlp=types.SimpleNamespace(act_fn=torch.nn.functional.silu))
    rows = _lpcd_mlp_rows(9, 5, generator, torch.device("cpu"))
    losses = _mlp_losses(layer, weights, biases, [(rows, rows)], nn.Identity())
    before = {name: value.clone() for name, value in weights.items()}
    config = types.SimpleNamespace(alt_steps=2, gd_steps=0, gd_base_lr=0.5, perccorr=0.5)
    accepted, initial, final = lpcd.alternating_projection(
        weights, grids, ("mlp.up", "mlp.down"), losses, config
    )
    assert accepted == set()
    assert initial == final
    for name in weights:
        assert torch.equal(weights[name], before[name])


@pytest.mark.parametrize("zeros_dtype", [torch.int64, torch.float32, torch.float64])
def test_lpcd_grid_codes_preserve_dtype_and_boundaries(zeros_dtype):
    weight = torch.tensor([-0.5, 0.5, 3.5, 4.5, 7.0, 7.5], dtype=torch.float32).reshape(2, 3)
    scales = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32).reshape(2, 3)
    zeros = torch.tensor([0, 0, 0, 7, 7, 7], dtype=zeros_dtype).reshape(2, 3)
    grid = lpcd.GPTQGrid(scales, zeros, 7)
    expected_codes = (torch.round(weight / scales) + zeros).clamp_(0, 7)
    actual_codes = grid.codes(weight)
    assert actual_codes.dtype == expected_codes.dtype
    assert torch.equal(actual_codes, expected_codes)
    expected_weight = (actual_codes - zeros) * scales
    actual_weight = grid.from_codes(actual_codes)
    assert actual_weight.dtype == expected_weight.dtype
    assert torch.equal(actual_weight, expected_weight)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
@pytest.mark.parametrize("tokens", [17, 257])
def test_lpcd_attention_masked_error_matches_dense_oracle(device, tokens):
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(53)
    heads, head_dim = 4, 16
    query = (torch.randn(heads, tokens, head_dim, generator=generator) * 0.2).to(dev)
    key = (torch.randn(heads, tokens, head_dim, generator=generator) * 0.2).to(dev)
    target = (torch.randn(heads, tokens, tokens, generator=generator) * 0.2).to(dev)
    allowed = torch.tril(torch.ones(tokens, tokens, dtype=torch.bool)).to(dev)
    allowed[0, :] = False
    allowed[:, -2:] = False
    selected = allowed.expand(heads, tokens, tokens)
    count = int(selected.sum())
    scaling = 0.37

    actual_query = query.clone().requires_grad_(True)
    actual_key = key.clone().requires_grad_(True)
    actual = lpcd.attn_masked_squared_error(
        actual_query, actual_key, target, selected, scaling, count
    )
    actual.backward()

    expected_query = query.clone().requires_grad_(True)
    expected_key = key.clone().requires_grad_(True)
    scores = expected_query @ expected_key.transpose(-2, -1)
    expected = (
        ((scores * scaling) - target).masked_fill(~selected, 0).square().sum() / count
    )
    expected.backward()

    assert torch.equal(actual, expected)
    assert torch.equal(actual_query.grad, expected_query.grad)
    assert torch.equal(actual_key.grad, expected_key.grad)
    oracle = (
        (query.double() @ key.double().transpose(-2, -1) * scaling - target.double())
        .masked_fill(~selected, 0)
        .square()
        .sum()
        / count
    )
    assert abs(actual.item() - oracle.item()) <= 1e-5 * max(1.0, abs(oracle.item()))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
def test_lpcd_softcap_logits_and_gradients_match_dense(device):
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(61)
    query = (torch.randn(4, 19, 8, generator=generator) * .2).to(dev).requires_grad_(True)
    key = (torch.randn(4, 19, 8, generator=generator) * .2).to(dev).requires_grad_(True)
    scaling, softcap = 0.37, 3.0
    actual = lpcd.attn_logits(query, key, scaling, softcap)
    actual.backward(torch.ones_like(actual))
    expected_query = query.detach().clone().requires_grad_(True)
    expected_key = key.detach().clone().requires_grad_(True)
    expected = (
        (expected_query @ expected_key.transpose(-2, -1) * scaling) / softcap
    ).tanh() * softcap
    expected.backward(torch.ones_like(expected))
    assert torch.equal(actual, expected)
    assert torch.equal(query.grad, expected_query.grad)
    assert torch.equal(key.grad, expected_key.grad)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
@pytest.mark.parametrize("tokens", [17, 257])
def test_lpcd_probabilities_chunked_and_inplace_match_dense(device, tokens, monkeypatch):
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(67)
    heads = 4
    monkeypatch.setattr(lpcd, "_LPCD_ATTN_CHUNK_ELEMENTS", 4 * heads * tokens)
    scores = (torch.randn(heads, tokens, tokens, generator=generator) * 0.2).to(dev)
    allowed = torch.tril(torch.ones(tokens, tokens, dtype=torch.bool)).to(dev)
    allowed[0, :] = False
    allowed[:, -2:] = False
    bias = (torch.randn(tokens, tokens, generator=generator) * 0.01).to(dev)
    logits = (scores + bias).masked_fill(~allowed, -torch.inf)
    expected = (
        torch.where(allowed.any(dim=-1, keepdim=True), logits, 0.0).softmax(-1)
        .masked_fill(~allowed, 0.0)
    )
    original = scores.clone()
    actual = lpcd.attn_probabilities(scores, allowed, bias)
    assert torch.equal(scores, original)
    assert torch.equal(actual, expected)
    inplace = original.clone()
    result = lpcd.attn_probabilities(inplace, allowed, bias, consume=True)
    assert torch.equal(result, expected)
    none_allowed = torch.zeros_like(allowed)
    masked = lpcd.attn_probabilities(scores, none_allowed, bias)
    assert torch.equal(masked, torch.zeros_like(masked))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires an accelerator",
))])
def test_lpcd_chunked_probabilities_broadcast_captured_key_bias(device):
    tokens = 512
    mask = torch.linspace(-1, 1, tokens).view(1, 1, 1, tokens)
    mask[..., 0] = -torch.inf
    allowed, bias = _attn_mask(mask, None, 0, slice(0, tokens), None, True)
    allowed, bias = allowed.to(device), bias.to(device)
    scores = torch.zeros(16, tokens, tokens, device=device)
    expected = (scores + bias).masked_fill(~allowed, -torch.inf).softmax(-1).masked_fill(~allowed, 0.0)
    actual = lpcd.attn_probabilities(scores, allowed, bias, consume=True)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
@pytest.mark.parametrize("interleaved", [False, True])
def test_lpcd_attn_heads_match_manual_gqa_rope(device, interleaved):
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(71)
    tokens, query_heads, key_heads, head_dim, rope = 13, 4, 2, 8, 4
    query = (torch.randn(tokens, query_heads * head_dim, generator=generator) * 0.2).to(dev)
    key = (torch.randn(tokens, key_heads * head_dim, generator=generator) * 0.2).to(dev)
    cosine = torch.randn(tokens, rope, generator=generator).to(dev)
    sine = torch.randn(tokens, rope, generator=generator).to(dev)
    q_norm = nn.LayerNorm(head_dim).to(dev)
    k_norm = nn.LayerNorm(head_dim).to(dev)
    with torch.no_grad():
        for norm in (q_norm, k_norm):
            norm.weight.copy_(torch.randn(head_dim, generator=generator))
            norm.bias.copy_(torch.randn(head_dim, generator=generator))
    actual_query, actual_key = lpcd.attn_heads(
        query, key, cosine, sine, head_dim, q_norm, k_norm,
        norm_layout="tokens_heads", interleaved=interleaved,
    )

    def rotate(value):
        if interleaved:
            return torch.stack((-value[..., 1::2], value[..., ::2]), dim=-1).flatten(-2)
        left, right = value.chunk(2, dim=-1)
        return torch.cat((-right, left), dim=-1)

    def rotate_heads(projected, norm):
        heads = norm(projected.reshape(tokens, -1, head_dim)).transpose(0, 1)
        return torch.cat(
            (heads[..., :rope] * cosine + rotate(heads[..., :rope]) * sine, heads[..., rope:]),
            dim=-1,
        )

    expected_query = rotate_heads(query, q_norm)
    expected_key = rotate_heads(key, k_norm).repeat_interleave(
        query_heads // key_heads, dim=0
    )
    assert torch.equal(actual_query, expected_query)
    assert torch.equal(actual_key, expected_key)


def _lpcd_mlp_peak(device):
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(73)
    hidden, intermediate, tokens = 512, 1024, 64
    weights = {
        "mlp.up": (torch.randn(intermediate, hidden, generator=generator) * 0.1).to(dev),
        "mlp.down": (torch.randn(hidden, intermediate, generator=generator) * 0.1).to(dev),
        "mlp.gate": (torch.randn(intermediate, hidden, generator=generator) * 0.1).to(dev),
    }
    biases = dict.fromkeys(weights)
    grids = {name: _lpcd_grid(weights[name], generator) for name in ("mlp.up", "mlp.down")}
    layer = types.SimpleNamespace(mlp=types.SimpleNamespace(act_fn=torch.nn.functional.silu))
    rows = _lpcd_mlp_rows(tokens, hidden, generator, dev)
    ignore = (
        *weights.values(), rows.inputs, rows.keep, rows.residual, rows.target,
        grids["mlp.up"].scales, grids["mlp.up"].zeros,
        grids["mlp.down"].scales, grids["mlp.down"].zeros,
    )
    config = types.SimpleNamespace(alt_steps=1, gd_steps=2, gd_base_lr=0.1, perccorr=0.5)
    with _LiveBytesProbe(ignore=ignore, device=weights["mlp.up"].device) as probe:
        losses = _mlp_losses(layer, weights, biases, [(rows, rows)], nn.Identity())
        lpcd.alternating_projection(
            weights, grids, ("mlp.up", "mlp.down"), losses, config,
        )
    return probe.peak


def _lpcd_attn_peak(device, mode):
    dev = torch.device(device)
    generator = torch.Generator().manual_seed(79)
    heads, head_dim, tokens = 4, 64, 512
    hidden = heads * head_dim
    weights = {
        name: (torch.randn(hidden, hidden, generator=generator) * .1).to(dev)
        for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out")
    }
    biases = dict.fromkeys(weights)
    grids = {name: _lpcd_grid(weights[name], generator) for name in weights}
    inputs = torch.randn(tokens, hidden, generator=generator).to(dev)
    keep = torch.ones(tokens, dtype=torch.bool, device=dev)
    residual = torch.randn(tokens, hidden, generator=generator).to(dev)
    target = torch.randn(tokens, hidden, generator=generator).to(dev)
    cosine = torch.randn(tokens, head_dim // 2, generator=generator).to(dev)
    sine = torch.randn(tokens, head_dim // 2, generator=generator).to(dev)
    allowed = torch.tril(torch.ones(tokens, tokens, dtype=torch.bool)).to(dev)
    bias = (torch.randn(tokens, tokens, generator=generator) * .01).to(dev)
    positions = torch.arange(tokens, device=dev)
    attn = AttnRows(
        cosine, sine, allowed, bias,
        torch.randn(tokens, hidden, generator=generator).to(dev),
        torch.randn(tokens, hidden, generator=generator).to(dev),
        positions,
    )
    rows = ScopeRows(inputs, keep, residual, target, attn)
    layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(
        q_norm=None, k_norm=None, head_dim=head_dim, scaling=head_dim ** -0.5,
        config=types.SimpleNamespace(clip_qkv=None), attn_logit_softcapping=None,
        scale_queries=None,
    ))
    layout = types.SimpleNamespace(
        norm_layout="tokens_heads", interleaved=False, clip_qkv=False, gated_query=False,
    )
    ignore = (
        *weights.values(), inputs, keep, residual, target, cosine, sine,
        allowed, bias, attn.q, attn.k, positions,
        *(tensor for name in weights for tensor in (grids[name].scales, grids[name].zeros)),
    )
    names = (
        ("self_attn.q", "self_attn.k") if mode == "qk"
        else ("self_attn.v", "self_attn.out")
    )
    config = types.SimpleNamespace(alt_steps=1, gd_steps=2, gd_base_lr=0.1, perccorr=0.5)
    with _LiveBytesProbe(ignore=ignore, device=weights["self_attn.q"].device) as probe:
        losses = _attn_losses(
            mode, layer, weights, biases, [(rows, rows)], dev, layout, nn.Identity()
        )
        lpcd.alternating_projection(weights, grids, names, losses, config)
    return probe.peak


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires an accelerator"
            ),
        ),
    ],
)
@pytest.mark.parametrize("mode,limit_mib", [("mlp", 18), ("qk", 18), ("vo", 12)])
def test_lpcd_alternating_peak_bounded(device, mode, limit_mib):
    peak = _lpcd_mlp_peak(device) if mode == "mlp" else _lpcd_attn_peak(device, mode)
    assert peak < limit_mib * MIB
