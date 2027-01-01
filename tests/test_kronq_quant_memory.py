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

import threading
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.quantization.kronq as kronq_module
from gptqmodel.looper.kronq_processor import KronQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.kronq import KronQLinear
from gptqmodel.quantization.config import FORMAT, KronQConfig
from gptqmodel.quantization.kronq import (
    KronQ,
    biip_preprocess,
    fit_kronq_grid,
    kronq_signs,
    solve_kronq_weight,
)
from gptqmodel.quantization.kronq_grad import collect_kronq_gradients
from gptqmodel.utils.backend import BACKEND


MIB = 1024 * 1024


class _LiveBytes(TorchDispatchMode):
    """Peak bytes of fresh tensor storages allocated inside the block."""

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
            if ptr not in self._refs and ptr not in self._ignore:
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


def _processor_process_fixture(device, dtype, rows=2048, cols=2048):
    torch.manual_seed(17)
    linear = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    weight = torch.randn(rows, cols, dtype=dtype, device=device)
    linear.weight.data.copy_(weight)
    replay = torch.randn(rows, cols, dtype=dtype, device=device)
    named = NamedModule(
        linear, "proj", "model.layers.0.self_attn.q_proj", layer_index=0
    )
    result = SimpleNamespace(
        codes=torch.zeros(
            (rows, cols // 2), dtype=torch.uint8, device=device
        ),
        scale=torch.ones((rows, 1), dtype=torch.float16, device=device),
        zero=torch.zeros((rows, 1), dtype=torch.float16, device=device),
        gid=None,
        input_mul=torch.ones((cols,), dtype=torch.float16, device=device),
        output_mul=torch.ones((rows,), dtype=torch.float16, device=device),
        quantized_weight=replay,
        stats={},
    )

    class _Task:
        nsamples = 1

        def quantize(self):
            return result, 0.0, 0.0

        def free(self):
            pass

    processor = object.__new__(KronQProcessor)
    processor.calculate_w_wq_diff = True
    processor.tasks = {"proj": _Task()}
    processor.lock = threading.RLock()
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor, named, weight, replay


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_kronq_processor_diff_matches_fp32_reference(device, dtype):
    processor, named, weight, replay = _processor_process_fixture(
        device, dtype, rows=37, cols=29
    )
    KronQProcessor.process(processor, named)
    expected = weight.to(dtype=torch.float32) - replay.to(dtype=torch.float32)
    assert torch.equal(named.state["w_wq_diff"], expected)
    assert torch.equal(named.weight.data, replay)
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == replay.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_kronq_processor_diff_and_replay_stay_bounded(device):
    processor, named, _, replay = _processor_process_fixture(
        device, torch.float16
    )
    probe = _LiveBytes([named.weight.data, replay])
    with probe:
        KronQProcessor.process(processor, named)
    # The previous expression held two full FP32 casts beside the result and
    # a second full CPU copy of the replay weight (48 MiB at this shape).
    assert probe.peak <= 24 * MIB, (
        f"KronQ processor held {probe.peak / MIB:.1f} MiB; expected bounded diff"
    )
    assert (
        named.state["wq"].untyped_storage().data_ptr()
        == replay.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_kronq_task_quantize_does_not_clone_working_weight(device):
    rows, cols = 256, 256
    torch.manual_seed(19)
    layer = nn.Linear(cols, rows, bias=False, dtype=torch.float32, device=device)
    named = NamedModule(layer, "proj", "model.layers.0.proj", layer_index=0)
    task = KronQ(
        named,
        KronQConfig(
            bits=4,
            group_size=-1,
            rotation="none",
            alpha=0.0,
            block_size=256,
            desc_act=False,
        ),
    )
    try:
        task.add_batch(
            torch.eye(cols, dtype=torch.float32, device=device),
            None,
            batch_index=0,
        )
        probe = _LiveBytes()
        with probe:
            result, _, _ = task.quantize()
    finally:
        task.free()
    assert result.codes.shape == (rows, cols // 2)
    # A clone_module call adds one full FP32 working plane (0.25 MiB here)
    # beside the BiIP working copy; 1.85 MiB bounds the clone-free path.
    assert probe.peak <= int(1.85 * MIB), (
        f"KronQ task held {probe.peak / MIB:.3f} MiB; expected no weight clone"
    )


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_kronq_pack_copies_payload_without_target_staging(device):
    rows, cols, bits = 1024, 1024, 4
    module = KronQLinear(
        bits=bits,
        in_features=cols,
        out_features=rows,
        group_size=-1,
        desc_act=False,
        bias=False,
        rotation="hadamard",
        backend=BACKEND.KRONQ_TORCH,
        format=FORMAT.KRONQ,
        dtype=torch.float16,
    ).to(device)
    result = SimpleNamespace(
        bits=bits,
        in_features=cols,
        out_features=rows,
        group_size=-1,
        rotation="hadamard",
        codes=torch.randint(
            0, 256, (rows, cols // 2), dtype=torch.uint8
        ),
        scale=torch.ones((rows, 1), dtype=torch.float16),
        zero=torch.zeros((rows, 1), dtype=torch.float16),
        input_mul=torch.ones((cols,), dtype=torch.float16),
        output_mul=torch.ones((rows,), dtype=torch.float16),
        gid=None,
    )
    probe = _LiveBytes(
        [
            result.codes,
            result.scale,
            result.zero,
            result.input_mul,
            result.output_mul,
            *module.buffers(),
        ]
    )
    with probe:
        module.pack(kronq_result=result)
    assert torch.equal(module.kronq_codes.cpu(), result.codes)
    assert torch.equal(module.kronq_scale.cpu(), result.scale)
    assert torch.equal(module.kronq_zero.cpu(), result.zero)
    # The previous ``.to(device)`` staged a second 0.5 MiB code payload on
    # CUDA before copying it into the destination buffer.
    assert probe.peak <= 0.25 * MIB, (
        f"KronQ pack staged {probe.peak / MIB:.2f} MiB on the target device"
    )
