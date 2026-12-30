# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient scratch for EoRA generation and LoRA runtime application."""

from __future__ import annotations

import threading
import types
import weakref
from functools import partial

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.adapter.adapter import Lora
from gptqmodel.eora.eora import eora_compute_lora
from gptqmodel.looper.eora_processor import EoraProcessor


MIB = 1 << 20


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live storage bytes created inside one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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
            if tensor.numel() == 0:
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


def _cpu_peak(run, ignore=()):
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak


def _reference_eora_compute_lora(w_wq_delta, eigen_scaling_diag_matrix, rank, dtype, device):
    """Independent full-matrix formulation of the EoRA low-rank solve."""

    eigh_device = torch.device("cpu") if device.type == "mps" else device
    raw = eigen_scaling_diag_matrix.to(device=eigh_device, dtype=torch.float64)
    L, Q = torch.linalg.eigh(raw)

    relative_tolerance = min(1.0, max(1, L.numel()) * torch.finfo(torch.float32).eps)
    cutoff = L[-1].clamp_min(0.0) * relative_tolerance
    retained = L > cutoff

    sqrt_eigenvalues = torch.zeros_like(L)
    sqrt_eigenvalues[retained] = torch.sqrt(L[retained])
    inv_sqrt_eigenvalues = torch.zeros_like(L)
    inv_sqrt_eigenvalues[retained] = torch.rsqrt(L[retained])

    scaling_diag = (Q * sqrt_eigenvalues.unsqueeze(0)).to(device=device, dtype=torch.float32)
    scaling_inv = (inv_sqrt_eigenvalues.unsqueeze(1) * Q.T).to(device=device, dtype=torch.float32)

    retained_idx = torch.nonzero(retained, as_tuple=False).flatten()
    discarded_idx = torch.nonzero(~retained, as_tuple=False).flatten()
    column_order = torch.cat((retained_idx, discarded_idx)).to(device=device)

    delta_scale = torch.matmul(w_wq_delta, scaling_diag[:, column_order])
    U, S, V = torch.linalg.svd(delta_scale, full_matrices=False)
    truc_s = S[:rank]
    truc_u = U[:, :rank]
    truc_v = torch.matmul(V[:rank, :], scaling_inv[column_order, :])
    sqrt_s = torch.sqrt(torch.diag(truc_s))
    B = torch.matmul(truc_u, sqrt_s).to(dtype=dtype)
    A = torch.matmul(sqrt_s, truc_v).to(dtype=dtype)
    return A, B


@pytest.mark.parametrize(
    "spectrum",
    [
        "full",
        "rank_deficient",
        "all_negative",
    ],
)
def test_eora_compute_lora_matches_reference_bitwise(spectrum):
    torch.manual_seed(0)
    height = 24
    out_features = 12
    rank = 4
    device = torch.device("cpu")

    if spectrum == "full":
        covariance = torch.randn(height, height, dtype=torch.float32)
        covariance = covariance @ covariance.T + 0.5 * torch.eye(height)
    elif spectrum == "rank_deficient":
        eigenvalues = torch.zeros(height, dtype=torch.float64)
        eigenvalues[-8:] = torch.linspace(0.1, 1.0, 8)
        basis, _ = torch.linalg.qr(torch.randn(height, height, dtype=torch.float64))
        covariance = (basis @ torch.diag(eigenvalues) @ basis.T).to(torch.float32)
    else:
        eigenvalues = -torch.logspace(-8, -2, height, dtype=torch.float64)
        basis, _ = torch.linalg.qr(torch.randn(height, height, dtype=torch.float64))
        covariance = (basis @ torch.diag(eigenvalues) @ basis.T).to(torch.float32)

    w_wq_delta = torch.randn(out_features, height, dtype=torch.float32)

    actual_A, actual_B = eora_compute_lora(
        w_wq_delta=w_wq_delta.clone(),
        name=f"eora-{spectrum}",
        eigen_scaling_diag_matrix=covariance.clone(),
        rank=rank,
        dtype=torch.float16,
        device=device,
    )
    expected_A, expected_B = _reference_eora_compute_lora(
        w_wq_delta.clone(), covariance.clone(), rank, torch.float16, device
    )

    assert torch.equal(actual_A, expected_A)
    assert torch.equal(actual_B, expected_B)


def test_eora_compute_lora_scratch_peak_is_bounded():
    torch.manual_seed(0)
    height = 64
    w_wq_delta = torch.randn(height, height, dtype=torch.float32)
    covariance = torch.randn(height, height, dtype=torch.float32)
    covariance = covariance @ covariance.T

    peak = _cpu_peak(
        lambda: eora_compute_lora(
            w_wq_delta=w_wq_delta,
            name="bounded",
            eigen_scaling_diag_matrix=covariance,
            rank=4,
            dtype=torch.float16,
            device=torch.device("cpu"),
        ),
        ignore=(w_wq_delta, covariance),
    )

    # The full-matrix formulation peaks at ~12x one FP32 H x H plane; the
    # chunked scaling build and released eigensolve input stay below 8x.
    assert peak <= 8 * height * height * 4


def test_eora_finalize_reuses_consumed_segment_storage():
    payload = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    segments = {torch.device("cuda:0"): {"total": payload, "token_count": 2}}
    processor = object.__new__(EoraProcessor)
    processor.lock = threading.Lock()
    processor._segment_accumulators = {"layer.proj": segments}
    processor._module_target_devices = {"layer.proj": torch.device("cpu")}

    result = processor._finalize_eigen_scaling_matrix("layer.proj")

    assert result.data_ptr() == payload.data_ptr()
    assert torch.equal(result, payload)
    assert torch.equal(result, torch.arange(16, dtype=torch.float32).reshape(4, 4) / 2)
    assert "layer.proj" not in processor._segment_accumulators
    assert "layer.proj" not in processor._module_target_devices


def test_lora_apply_scratch_peak_and_bitwise_reference():
    torch.manual_seed(0)
    rows, in_features, out_features, rank = 32, 8, 64, 4
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    out = torch.randn(rows, out_features, dtype=torch.bfloat16)
    lora_a = torch.randn(in_features, rank, dtype=torch.bfloat16)
    lora_b = torch.randn(rank, out_features, dtype=torch.bfloat16)

    adapter = Lora(rank=rank, lora_A=lora_a.clone(), lora_B=lora_b.clone())
    adapter._forward_dtype = torch.bfloat16
    adapter._lora_a_dtype = torch.bfloat16
    adapter._lora_b_dtype = torch.bfloat16

    probe = _LiveBytesProbe(ignore=(x, out, lora_a, lora_b))
    with probe:
        actual = adapter.apply(x, out)

    expected = (out.float() + (x.float() @ lora_a.float()) @ lora_b.float()).to(torch.bfloat16)
    assert torch.equal(actual, expected)
    # The old out + update path held both a full FP32 sum and the result;
    # the in-place accumulation keeps one full FP32 plane.
    assert probe.peak <= 2.1 * rows * out_features * 4


def test_lora_apply_unfolded_scale_matches_reference_and_gradients():
    torch.manual_seed(0)
    rows, in_features, out_features, rank = 4, 8, 12, 2
    scale = 2.5
    x = torch.randn(rows, in_features, dtype=torch.float32, requires_grad=True)
    out = torch.randn(rows, out_features, dtype=torch.float32, requires_grad=True)
    lora_a = torch.randn(in_features, rank, dtype=torch.float32, requires_grad=True)
    lora_b = torch.randn(rank, out_features, dtype=torch.float32, requires_grad=True)

    adapter = Lora(rank=rank, lora_A=lora_a, lora_B=lora_b)
    adapter.lora_scale = scale
    adapter._lora_scale_folded = False
    adapter._forward_dtype = torch.float32
    adapter._lora_a_dtype = torch.float32
    adapter._lora_b_dtype = torch.float32

    actual = adapter.apply(x, out)
    reference = out + ((x @ lora_a) @ lora_b) * scale
    assert torch.equal(actual, reference)

    inputs = (x, out, lora_a, lora_b)
    actual_grads = torch.autograd.grad(actual.sum(), inputs, retain_graph=True)
    reference_grads = torch.autograd.grad(reference.sum(), inputs)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        assert torch.equal(actual_grad, reference_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_eora_processor_process_peak_does_not_stack_on_the_eigensolve():
    torch.manual_seed(0)
    device = torch.device("cuda", 0)
    height = 1024
    rank = 8

    def peak_of(run):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del result
        torch.cuda.empty_cache()
        return peak

    standalone_w = torch.randn(height, height, dtype=torch.float32, device=device)
    standalone_covariance = torch.randn(height, height, dtype=torch.float32, device=device)
    standalone_covariance = standalone_covariance @ standalone_covariance.T

    standalone = peak_of(
        partial(
            eora_compute_lora,
            w_wq_delta=standalone_w,
            name="standalone",
            eigen_scaling_diag_matrix=standalone_covariance,
            rank=rank,
            dtype=torch.bfloat16,
            device=device,
        )
    )
    del standalone_w, standalone_covariance

    class FakeModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(height, height, dtype=torch.bfloat16, device=device))

    module = FakeModule()
    w_wq_diff = torch.randn(height, height, dtype=torch.float32, device=device)
    covariance = torch.randn(height, height, dtype=torch.float32, device=device)
    covariance = covariance @ covariance.T
    wq = torch.randn(height, height)
    wq = wq.to(dtype=torch.bfloat16)

    processor = object.__new__(EoraProcessor)
    processor.lock = threading.Lock()
    processor._segment_accumulators = {"layer.proj": {device: {"total": covariance, "token_count": 1}}}
    processor._module_target_devices = {"layer.proj": device}
    processor.eora_compute_lora = eora_compute_lora
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.results = {}

    named_module = types.SimpleNamespace(
        name="layer.proj",
        full_name="layer.proj",
        module_dtype=torch.bfloat16,
        weight=module.weight,
        state={"w_wq_diff": w_wq_diff, "wq": wq},
        adapter_cfg=Lora(rank=rank),
    )

    process_peak = peak_of(partial(processor.process, named_module, device=device))
    # The old ordering cloned the covariance and staged `wq` on the device
    # before the eigensolve, stacking an extra FP32 H x H plane plus a BF16
    # weight copy on the eigensolve workspace.
    assert process_peak <= standalone + 4 * MIB
