# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded KronQ quantization and gradient-calibration scratch.

The solver used to keep several full-size FP32 planes alive at once for
grid fitting, BiIP normalization, block feedback and effective-weight
verification, and the gradient hook materialized three FP32 copies of each
projection gradient.  These tests pin the bounded row/column chunk paths,
compare the chunked results bit-for-bit with a single-chunk reference, and
keep an independent small-shape parity control.
"""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.quantization.kronq as kronq_module
from gptqmodel.quantization.kronq import (
    biip_preprocess,
    fit_kronq_grid,
    kronq_signs,
    solve_kronq_weight,
)
from gptqmodel.quantization.kronq_grad import collect_kronq_gradients


MIB = 1024 * 1024


class _LiveBytes(TorchDispatchMode):
    """Peak bytes of fresh tensor storages allocated inside the block."""

    def __init__(self):
        super().__init__()
        self._refs = {}
        self.peak = 0

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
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
            if ptr not in self._refs:
                self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self._live())
        return result


def _fixture(rows, cols, seed=7, device="cpu"):
    torch.manual_seed(seed)
    weight = (torch.randn(rows, cols, device=device) * 0.4).to(torch.bfloat16)
    samples = torch.randn(cols, 32, device=device)
    hessian = samples @ samples.T + 0.2 * torch.eye(cols, device=device)
    drift = torch.randn(cols, cols, device=device) * 0.03
    gradient = torch.rand(rows, device=device) + 0.1
    return weight, hessian, drift, gradient


def test_fit_kronq_grid_chunks_scratch_and_matches_single_chunk(monkeypatch):
    rows = cols = 2048
    monkeypatch.setattr(kronq_module, "_GRID_STEPS", 2)
    torch.manual_seed(1)
    values = torch.randn(rows, cols)
    values[0] = 0
    values[-1] = torch.linspace(-1, 1, cols)

    probe = _LiveBytes()
    with probe:
        chunked_scale, chunked_zero = fit_kronq_grid(values, 4)

    plane = values.numel() * values.element_size()
    # Two bounded chunk planes instead of the full-size codes/decoded/residual
    # planes.  The base implementation allocates five full-size planes here.
    assert probe.peak <= 2 * plane + 2 * MIB, (
        f"grid fit held {probe.peak / MIB:.1f} MiB; expected bounded chunks"
    )

    monkeypatch.setattr(
        kronq_module, "_GRID_CHUNK_BYTES", 1 << 40, raising=False
    )
    full_scale, full_zero = fit_kronq_grid(values, 4)
    assert torch.equal(chunked_scale, full_scale)
    assert torch.equal(chunked_zero, full_zero)


def test_biip_preprocess_bounds_norm_scratch_and_matches_tight_chunks(
    monkeypatch,
):
    rows = cols = 512
    weight, hessian, drift, gradient = _fixture(rows, cols, seed=11)
    gradient_cov = gradient[:, None] * gradient[None, :]
    sign_in, sign_out = kronq_signs(
        3, "m", cols, rows, dtype=torch.float32, device="cpu"
    )

    probe = _LiveBytes()
    with probe:
        reference = biip_preprocess(
            weight,
            hessian,
            drift,
            gradient_cov,
            rotation="hadamard",
            sign_in=sign_in,
            sign_out=sign_out,
            return_gradient_cov=True,
        )
    plane = rows * cols * 4
    assert probe.peak <= 10 * plane + MIB, (
        f"BiIP held {probe.peak / MIB:.1f} MiB; expected in-place normalization"
    )

    # Force much smaller column/row chunks and verify every field stays
    # bit-identical to the default-budget result.
    monkeypatch.setattr(
        kronq_module, "_CHECK_CHUNK_BYTES", 256 * 1024, raising=False
    )
    chunked = biip_preprocess(
        weight,
        hessian,
        drift,
        gradient_cov,
        rotation="hadamard",
        sign_in=sign_in,
        sign_out=sign_out,
        return_gradient_cov=True,
    )
    for field in (
        "weight",
        "hessian",
        "drift",
        "gradient_cov",
        "scale_in",
        "scale_out",
        "sign_in",
        "sign_out",
        "input_mul",
        "output_mul",
    ):
        expected = getattr(reference, field)
        actual = getattr(chunked, field)
        assert expected is not None
        assert torch.equal(actual, expected), field


def test_solve_kronq_weight_bounds_scratch(monkeypatch):
    rows, cols = 128, 64
    monkeypatch.setattr(kronq_module, "_GRID_STEPS", 1, raising=False)
    budget = 8 * 1024
    for name in (
        "_GRID_CHUNK_BYTES",
        "_VERIFY_CHUNK_BYTES",
        "_SOLVE_CHUNK_BYTES",
        "_CHECK_CHUNK_BYTES",
    ):
        monkeypatch.setattr(kronq_module, name, budget, raising=False)
    weight, hessian, drift, gradient = _fixture(rows, cols, seed=5)

    probe = _LiveBytes()
    with probe:
        result = solve_kronq_weight(
            weight,
            hessian,
            drift,
            gradient,
            bits=4,
            group_size=-1,
            damp_percent=0.01,
            damp_auto_increment=0.0,
            alpha=0.25,
            block_size=8,
            desc_act=False,
            rotation="hadamard",
            seed=0,
            module_name="m",
            replay_dtype=torch.bfloat16,
        )
    plane = rows * cols * 4
    assert probe.peak <= 9 * plane, (
        f"solver held {probe.peak / MIB:.1f} MiB; expected bounded scratch"
    )
    assert result.codes.shape == (rows, cols // 2)
    assert result.quantized_weight.shape == (rows, cols)


@pytest.mark.parametrize(
    "bits,group,desc,rotation",
    [
        (4, 16, False, "hadamard"),
        (4, 16, True, "hadamard"),
        (2, -1, False, "hadamard"),
        (4, 16, False, "none"),
    ],
)
def test_solve_kronq_weight_chunked_matches_unbounded(
    monkeypatch, bits, group, desc, rotation
):
    rows, cols = 96, 64
    monkeypatch.setattr(kronq_module, "_GRID_STEPS", 4, raising=False)
    weight, hessian, drift, gradient = _fixture(rows, cols, seed=9)
    kwargs = {
        "bits": bits,
        "group_size": group,
        "damp_percent": 0.01,
        "damp_auto_increment": 0.0,
        "alpha": 0.25,
        "block_size": 8,
        "desc_act": desc,
        "rotation": rotation,
        "seed": 2,
        "module_name": "m",
        "replay_dtype": torch.bfloat16,
    }
    budget = 8 * 1024
    for name in (
        "_GRID_CHUNK_BYTES",
        "_VERIFY_CHUNK_BYTES",
        "_SOLVE_CHUNK_BYTES",
        "_CHECK_CHUNK_BYTES",
    ):
        monkeypatch.setattr(kronq_module, name, budget, raising=False)
    tight = solve_kronq_weight(
        weight, hessian, drift, gradient if rotation == "hadamard" else None, **kwargs
    )
    for name in (
        "_GRID_CHUNK_BYTES",
        "_VERIFY_CHUNK_BYTES",
        "_SOLVE_CHUNK_BYTES",
        "_CHECK_CHUNK_BYTES",
    ):
        monkeypatch.setattr(kronq_module, name, 1 << 40, raising=False)
    full = solve_kronq_weight(
        weight, hessian, drift, gradient if rotation == "hadamard" else None, **kwargs
    )
    for field in (
        "codes",
        "scale",
        "zero",
        "gid",
        "input_mul",
        "output_mul",
        "quantized_weight",
    ):
        expected = getattr(full, field)
        actual = getattr(tight, field)
        if expected is None:
            assert actual is None
        else:
            assert torch.equal(actual, expected), field


class _ToyLM(nn.Module):
    def __init__(self, hidden=8, out=2048, vocab=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        self.proj = nn.Linear(hidden, out, bias=False, dtype=torch.bfloat16)
        self.head = nn.Linear(out, vocab, bias=False, dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        return SimpleNamespace(logits=self.head(self.proj(self.emb(input_ids))))


def test_kronq_gradient_hook_bounds_scratch():
    torch.manual_seed(1)
    model = _ToyLM()
    tokens = torch.randint(0, 8, (1, 1024))
    batch = {
        "input_ids": tokens,
        "attention_mask": torch.ones_like(tokens),
    }
    probe = _LiveBytes()
    with probe:
        diagonals = collect_kronq_gradients(
            model,
            {"proj": model.proj},
            [batch],
            device="cpu",
            seed=1,
            fisher_samples=1,
        )
    assert probe.peak <= 16 * MIB, (
        f"gradient hook held {probe.peak / MIB:.1f} MiB; expected one FP32 copy"
    )
    diagonal = diagonals["proj"]
    assert diagonal.shape == (2048,)
    assert torch.isfinite(diagonal).all()
    assert (diagonal > 0).any()
