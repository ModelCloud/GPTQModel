# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GSQ transient memory lifecycle regressions.

The fused scalar relaxation computes its group-scale reduction without a
full ``[rows, columns]`` ``scale_terms`` plane, and lazy staged batching
materializes one microbatch at a time instead of holding every microbatch of
an optimizer batch on the device at once.
"""

import gc
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import gsq_paro as gsq_paro_module
from gptqmodel.quantization import gsq_training_affine as gsq_affine_module
from gptqmodel.quantization.config import GSQConfig
from gptqmodel.quantization.gsq_batching import (
    LazyLlamaStageBatches,
    llama_stage_batches,
)
from gptqmodel.quantization.gsq_cuda_relaxation import cuda_relaxed_scalar_weights
from gptqmodel.quantization.gsq_scalar import affine_codes, refine_affine_scalar
from gptqmodel.quantization.gsq_training import GSQScalarTrainingModule
from gptqmodel.quantization.paro.optimization import ParoOptimizationResult


def _cuda_relaxation_available():
    logits = torch.zeros((5, 1, 1), device="cuda", dtype=torch.bfloat16)
    scales = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    initial = torch.zeros((1, 1), device="cuda", dtype=torch.float32)
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.full_like(logits, 0.5)
    return cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, 1, 1.0, 1.0,
    ) is not None


def _oracle(logits, scales, initial, valid, uniform, group_size, temperature, multiplier):
    """Independent FP64 Torch oracle for the fused scalar relaxation."""
    rows, columns = initial.shape
    groups = torch.arange(columns, device=initial.device) // group_size
    # Run the Gumbel chain in the uniform tensor's dtype (BF16 for BF16 logits,
    # FP32 for FP32 logits), matching the precision contract, then widen.
    noise = (-torch.log(-torch.log(uniform + 1e-8) + 1e-8)).double()
    logits_oracle = logits.detach().double().requires_grad_()
    scales_oracle = scales.detach().double().requires_grad_()
    score = (logits_oracle * multiplier + noise) / temperature
    score = score.masked_fill(~valid, float("-inf"))
    probability = score.softmax(0)
    levels = torch.arange(-2, 3, device=initial.device, dtype=torch.float64)[:, None, None]
    expected = initial.double() + (probability * levels).sum(0)
    output = expected * scales_oracle[:, groups]
    return output, logits_oracle, scales_oracle


@pytest.mark.parametrize("logits_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,columns,group_size", [
    (1, 1, 1),
    (2, 5, 3),
    (3, 7, 4),
    (8, 256, 32),
])
def test_cuda_gsq_relaxation_matches_fp64_oracle_without_scale_terms_plane(
    logits_dtype, rows, columns, group_size,
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not _cuda_relaxation_available():
        pytest.skip("CUDA NVRTC relaxation unavailable")
    torch.manual_seed(131 + rows + columns)
    logits = (torch.randn(5, rows, columns, device="cuda", dtype=logits_dtype) * 0.2).requires_grad_()
    scales = (torch.rand(rows, (columns + group_size - 1) // group_size,
                         device="cuda", dtype=torch.float32) + 0.5).requires_grad_()
    initial = torch.randn(rows, columns, device="cuda", dtype=torch.float32) * 0.1
    valid = torch.rand_like(logits, dtype=torch.float32) > 0.2
    valid[0] = True  # every column keeps at least one legal choice
    uniform = torch.rand_like(logits)
    upstream = torch.randn(rows, columns, device="cuda", dtype=torch.float32)

    fused = cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 0.7, 125.0,
    )
    assert fused is not None
    (fused * upstream).sum().backward()

    expected, logits_oracle, scales_oracle = _oracle(
        logits.detach(), scales.detach(), initial, valid, uniform,
        group_size, 0.7, 125.0,
    )
    (expected * upstream.double()).sum().backward()

    # The scale gradient now comes from the fused reduction reading grad_output
    # and expected directly; compare it with an independent FP64 reduction.
    assert fused.shape == expected.shape
    torch.testing.assert_close(fused.double(), expected, rtol=1e-5, atol=1e-5)
    logits_tol = 2e-2 if logits_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(logits.grad.double(), logits_oracle.grad, rtol=logits_tol, atol=logits_tol)
    torch.testing.assert_close(scales.grad.double(), scales_oracle.grad, rtol=1e-4, atol=1e-5)


def test_cuda_gsq_relaxation_accepts_noncontiguous_grad_output():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not _cuda_relaxation_available():
        pytest.skip("CUDA NVRTC relaxation unavailable")
    torch.manual_seed(77)
    rows, columns, group_size = 4, 32, 16
    logits = (torch.randn(5, rows, columns, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
    scales = (torch.rand(rows, columns // group_size, device="cuda", dtype=torch.float32) + 0.5).requires_grad_()
    initial = torch.randn(rows, columns, device="cuda", dtype=torch.float32) * 0.1
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.rand_like(logits)
    upstream = torch.randn(columns, rows, device="cuda", dtype=torch.float32).t()
    assert not upstream.is_contiguous()

    fused = cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 0.7, 125.0,
    )
    assert fused is not None
    (fused * upstream).sum().backward()

    expected, logits_oracle, scales_oracle = _oracle(
        logits.detach(), scales.detach(), initial, valid, uniform,
        group_size, 0.7, 125.0,
    )
    (expected * upstream.double()).sum().backward()
    torch.testing.assert_close(fused.double(), expected, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(scales.grad.double(), scales_oracle.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(logits.grad.double(), logits_oracle.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("rows,columns", [(0, 32), (4, 0), (0, 0)])
def test_cuda_gsq_relaxation_empty_geometry_keeps_eager_contract(rows, columns):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    group_size = 8
    logits = torch.empty((5, rows, columns), device="cuda", dtype=torch.bfloat16)
    scales = torch.ones((rows, (columns + group_size - 1) // group_size), device="cuda", dtype=torch.float32)
    initial = torch.empty((rows, columns), device="cuda", dtype=torch.float32)
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.full_like(logits, 0.5)
    assert cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 1.0, 1.0,
    ) is None


def test_cuda_gsq_relaxation_has_no_full_scale_terms_plane():
    """The backward must not allocate a full [rows, columns] FP32 terms plane."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not _cuda_relaxation_available():
        pytest.skip("CUDA NVRTC relaxation unavailable")
    rows, columns, group_size = 4096, 4096, 64
    logits = (torch.randn(5, rows, columns, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    scales = torch.rand(rows, columns // group_size, device="cuda", dtype=torch.float32) + 1.0
    initial = torch.randn(rows, columns, device="cuda", dtype=torch.float32)
    valid = torch.ones_like(logits, dtype=torch.bool)
    uniform = torch.rand_like(logits)
    upstream = torch.randn(rows, columns, device="cuda")  # FP32

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fused = cuda_relaxed_scalar_weights(
        logits, scales, initial, valid, uniform, group_size, 0.7, 125.0,
    )
    assert fused is not None
    (fused * upstream).sum().backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    # Base allocated 737 MiB here; without the 64 MiB terms plane it peaks near
    # 673 MiB. The limit is below the old allocation and above the new one.
    assert peak <= 700 * 1024**2, f"peak {peak / 1024**2:.1f} MiB exceeds 700 MiB"


def _documents(count, tokens, width, *, dtype=torch.bfloat16, rotary_width=16):
    generator = torch.Generator().manual_seed(0)
    captured = []
    for _ in range(count):
        hidden = torch.randn(1, tokens, width, generator=generator).to(dtype)
        captured.append((hidden, {
            "position_ids": torch.arange(tokens).unsqueeze(0),
            "attention_mask": None,
            "position_embeddings": (
                torch.randn(1, tokens, rotary_width, generator=generator),
                torch.randn(1, tokens, rotary_width, generator=generator),
            ),
        }))
    return captured


def test_lazy_stage_batches_release_materialized_microbatch():
    """A consumed microbatch is not retained by the lazy batch sequence."""
    captured = _documents(6, 8, 4, dtype=torch.float32)
    lazy = llama_stage_batches(
        captured, batch_size=4, microbatch_size=2, device="cpu",
        implicit_causal=True, lazy=True,
    )
    assert isinstance(lazy, LazyLlamaStageBatches)
    microbatches = lazy[0]
    proxy, count = microbatches[0]
    hidden, kwargs, mask = proxy
    assert count == hidden.numel()
    assert mask is None
    reference = weakref.ref(hidden)
    del hidden, kwargs, mask, proxy
    gc.collect()
    assert reference() is None, "lazy staging retained a consumed microbatch"
    del microbatches


def test_lazy_stage_batches_edge_geometry():
    assert llama_stage_batches(
        [], batch_size=4, microbatch_size=2, device="cpu", lazy=True,
    ).__len__() == 0

    captured = _documents(5, 8, 4, dtype=torch.float32)
    lazy = llama_stage_batches(
        captured, batch_size=4, microbatch_size=2, device="cpu",
        implicit_causal=True, lazy=True,
    )
    assert len(lazy) == 2
    # The trailing optimizer batch has one document, hence one microbatch.
    trailing = lazy[1]
    assert len(trailing) == 1
    proxy, count = trailing[0]
    hidden, kwargs, mask = proxy
    assert hidden.shape == (1, 8, 4)
    assert count == hidden.numel()
    assert mask is None
    assert kwargs["position_ids"].shape == (1, 8)

    with pytest.raises(ValueError, match="microbatch size exceeds"):
        llama_stage_batches(captured, batch_size=4, microbatch_size=8, device="cpu", lazy=True)


def test_lazy_stage_batches_materialize_one_microbatch_on_device():
    """The device peak must be one microbatch, not the whole optimizer batch."""
    if not torch.cuda.is_available():
        pytest.skip("GPU device required")
    captured = _documents(8, 2048, 2048, dtype=torch.bfloat16)
    lazy = llama_stage_batches(
        captured, batch_size=8, microbatch_size=2, device="cuda",
        implicit_causal=True, lazy=True,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    microbatches = lazy[0]
    # Building the microbatches list must not materialize their tensors.
    assert torch.cuda.memory_allocated() == baseline
    for proxy, count in microbatches:
        hidden, kwargs, mask = proxy
        assert count == hidden.numel()
        assert mask is None
        # Touch a value to make sure the allocation is real, then release it.
        hidden[0, 0, 0].item()
        del hidden, kwargs, mask, proxy
    del microbatches
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    # One microbatch is ~16.6 MiB; the old eager-per-batch path peaked at ~66 MiB.
    assert peak <= 32 * 1024**2, f"peak {peak / 1024**2:.1f} MiB exceeds 32 MiB"



# ---------------------------------------------------------------------------
# GSQ Paro basis and affine-export scratch
# ---------------------------------------------------------------------------


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live bytes of fresh tensors, ignoring caller-owned inputs."""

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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _live_peak_mib(fn, inputs=()):
    probe = _LiveBytesProbe(inputs)
    with probe:
        fn()
    return probe.peak / 1024**2


def _bit_equal(actual, expected):
    if actual is None or expected is None:
        return actual is None and expected is None
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return False
    if actual.numel() == 0:
        return True
    if actual.is_floating_point():
        int_dtype = torch.int16 if actual.element_size() == 2 else (
            torch.int32 if actual.element_size() == 4 else torch.int64
        )
        return torch.equal(actual.contiguous().view(int_dtype), expected.contiguous().view(int_dtype))
    return torch.equal(actual, expected)


def _reference_paro_rotation(x, pairs, theta, group_size):
    """Out-of-place reference matching ``_apply_rotation(fused_rotation=False)``."""
    rows, width = x.shape
    num_groups = width // group_size
    half = group_size // 2
    offsets = torch.arange(num_groups, device=pairs.device, dtype=torch.long).unsqueeze(1) * group_size
    pair_view = pairs.to(dtype=torch.long).view(pairs.shape[0], num_groups, half, 2)
    theta_view = theta.view(theta.shape[0], num_groups, half)
    out = x
    for rot_idx in range(pair_view.shape[0]):
        idx_i = (pair_view[rot_idx, :, :, 0] + offsets).reshape(-1)
        idx_j = (pair_view[rot_idx, :, :, 1] + offsets).reshape(-1)
        xi = out[:, idx_i].view(rows, num_groups, half)
        xj = out[:, idx_j].view(rows, num_groups, half)
        cos_t = torch.cos(theta_view[rot_idx]).unsqueeze(0)
        sin_t = torch.sin(theta_view[rot_idx]).unsqueeze(0)
        next_out = out.clone()
        next_out[:, idx_i] = (xi * cos_t + xj * sin_t).reshape(rows, -1)
        next_out[:, idx_j] = (-xi * sin_t + xj * cos_t).reshape(rows, -1)
        out = next_out
    return out


def _reference_paro_basis(weight, inputs, pairs, theta, channel_scales, *, group_size, storage_dtype):
    width = weight.shape[1]
    group = width if group_size == -1 else group_size
    dtype = torch.float64 if torch.float64 in (weight.dtype, inputs.dtype) else torch.float32
    angles = theta.to(storage_dtype).to(dtype)
    scales = channel_scales.reshape(-1).to(storage_dtype).to(dtype)
    teacher = _reference_paro_rotation(weight.to(dtype) / scales, pairs, angles, group)
    features = _reference_paro_rotation(inputs.to(dtype) * scales.view(1, -1), pairs, angles, group)
    return teacher, features


def _reference_refine_paro_export(result, *, teacher, inputs, group_size, config, storage_dtype,
                                  teacher_inputs):
    target, features = _reference_paro_basis(
        teacher, inputs, result.pairs, result.theta, result.channel_scales,
        group_size=group_size, storage_dtype=storage_dtype,
    )
    cross = None
    if teacher_inputs is not None:
        _, clean = _reference_paro_basis(
            teacher, teacher_inputs, result.pairs, result.theta, result.channel_scales,
            group_size=group_size, storage_dtype=storage_dtype,
        )
        cross = (clean.float() - features.float()).T @ features.float()
    width = teacher.shape[1]
    group = width if group_size == -1 else group_size
    groups = torch.arange(width, device=teacher.device) // group
    fitted = refine_affine_scalar(
        result.pack_weight.to(storage_dtype), result.q_scales.to(storage_dtype), result.q_zeros,
        groups, target=target, bits=4, config=config, inputs=features, cross_moment=cross,
        packing="awq_gemm", scale_dtype=storage_dtype,
    )
    if fitted.after >= fitted.before:
        return {
            "pack_weight": result.pack_weight.clone(), "pseudo_weight": result.pseudo_weight.clone(),
            "q_scales": result.q_scales.clone(), "q_zeros": result.q_zeros.clone(),
            "before": fitted.before, "after": fitted.after, "history": fitted.history,
        }
    codes = affine_codes(fitted.weight, fitted.scales, fitted.zeros, groups, 4,
                         packing="awq_gemm", scale_dtype=storage_dtype)
    packed_grid = fitted.scales.to(storage_dtype).float()[:, groups] * (
        codes.float() - fitted.zeros[:, groups].float()
    )
    angles = result.theta.to(storage_dtype).float()
    channel = result.channel_scales.to(storage_dtype).float().reshape(-1)
    if result.pairs.shape[0]:
        rotated = _reference_paro_rotation(
            packed_grid, result.pairs.flip(0), -angles.flip(0).contiguous(), group,
        )
    else:
        rotated = packed_grid
    pseudo = rotated * channel
    return {
        "pack_weight": fitted.weight, "pseudo_weight": pseudo, "q_scales": fitted.scales,
        "q_zeros": fitted.zeros, "before": fitted.before, "after": fitted.after,
        "history": fitted.history,
    }


def _paro_gsq_fixture(out_features, in_features, tokens, *, group=64, krot=4, seed=0,
                      dtype=torch.float32, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=dtype,
    )
    inputs = torch.randn(tokens, in_features, generator=generator).to(device=device, dtype=dtype)
    teacher_inputs = torch.randn(tokens, in_features, generator=generator).to(device=device, dtype=dtype)
    num_groups = in_features // group
    pairs = torch.argsort(
        torch.rand(krot, num_groups, group, generator=generator), dim=-1,
    ).reshape(krot, in_features).to(device=device, dtype=torch.int64)
    theta = (torch.rand(krot, in_features // 2, generator=generator) * 0.2 - 0.1).to(
        device=device, dtype=dtype,
    )
    channel_scales = (torch.rand(in_features, generator=generator) * 0.5 + 0.75).to(
        device=device, dtype=dtype,
    )
    groups = (in_features + group - 1) // group
    pack_weight = (torch.randn(out_features, in_features, generator=generator) * 0.02).to(
        device=device, dtype=torch.float16,
    )
    pseudo_weight = torch.randn(out_features, in_features, generator=generator).to(
        device=device, dtype=torch.float32,
    )
    q_scales = (torch.rand(out_features, groups, generator=generator) * 0.02 + 0.01).to(
        device=device, dtype=torch.float32,
    )
    q_zeros = torch.randint(0, 16, (out_features, groups), generator=generator).float().to(device)
    result = ParoOptimizationResult(
        pseudo_weight, pack_weight, q_scales, q_zeros, pairs, theta, channel_scales,
        0.0, 0.0, False,
    )
    return weight, inputs, teacher_inputs, result


def _device_peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.synchronize()
    return peak / 1024**2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("storage_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("group_size", [32, 64, 128, -1])
@pytest.mark.parametrize("krot", [0, 4, 8])
@pytest.mark.parametrize("rows,tokens", [(1, 1), (16, 17), (33, 65)])
def test_gsq_paro_basis_matches_reference_across_chunk_boundaries(
    dtype, storage_dtype, group_size, krot, rows, tokens, monkeypatch,
):
    monkeypatch.setattr(gsq_paro_module, "_PARO_GSQ_CHUNK_ELEMENTS", 4096, raising=False)
    width = 256
    group = width if group_size == -1 else group_size
    weight, inputs, _, result = _paro_gsq_fixture(
        rows, width, tokens, group=group, krot=krot, dtype=dtype,
    )
    expected_teacher, expected_inputs = _reference_paro_basis(
        weight, inputs, result.pairs, result.theta, result.channel_scales,
        group_size=group_size, storage_dtype=storage_dtype,
    )
    actual_teacher, actual_inputs = gsq_paro_module.paro_gsq_basis(
        weight, inputs, result.pairs, result.theta, result.channel_scales,
        group_size=group_size, storage_dtype=storage_dtype,
    )
    assert _bit_equal(actual_teacher, expected_teacher)
    assert _bit_equal(actual_inputs, expected_inputs)


def test_gsq_paro_basis_identity_control_and_validation():
    width, rows, tokens, group = 256, 13, 11, 64
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(rows, width, generator=generator) * 0.02
    inputs = torch.randn(tokens, width, generator=generator)
    scales = torch.rand(width, generator=generator) * 0.5 + 0.75
    pairs = torch.arange(group).repeat(width // group).unsqueeze(0).repeat(4, 1).long()
    theta = torch.zeros((4, width // 2))
    teacher, features = gsq_paro_module.paro_gsq_basis(
        weight, inputs, pairs, theta, scales, group_size=group, storage_dtype=torch.float32,
    )
    assert _bit_equal(teacher, weight / scales)
    assert _bit_equal(features, inputs * scales)

    bad_pairs = pairs.clone()
    bad_pairs[0, 0] = 1
    with pytest.raises(ValueError, match="disjoint permutations"):
        gsq_paro_module.paro_gsq_basis(
            weight, inputs, bad_pairs, theta, scales, group_size=group,
            storage_dtype=torch.float32,
        )
    nonfinite = inputs.clone()
    nonfinite[0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite floating"):
        gsq_paro_module.paro_gsq_basis(
            weight, nonfinite, pairs, theta, scales, group_size=group,
            storage_dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="positive channel scales"):
        gsq_paro_module.paro_gsq_basis(
            weight, inputs, pairs, theta, scales * 0.0, group_size=group,
            storage_dtype=torch.float32,
        )


@pytest.mark.parametrize("storage_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "teacher_inputs",
    [None, "same"],
    ids=["teacher-inputs-none", "teacher-inputs-present"],
)
@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_refine_paro_export_matches_frozen_reference(
    storage_dtype, dtype, teacher_inputs, device, monkeypatch,
):
    monkeypatch.setattr(gsq_paro_module, "_PARO_GSQ_CHUNK_ELEMENTS", 4096, raising=False)
    weight, inputs, clean_inputs, result = _paro_gsq_fixture(
        13, 256, 17, group=64, krot=4, dtype=dtype, device=device,
    )
    config = GSQConfig(enabled=True, steps=2, candidates=4, learning_rate=0.1, seed=3)
    clean = clean_inputs if teacher_inputs is not None else None
    expected = _reference_refine_paro_export(
        result, teacher=weight, inputs=inputs, group_size=64, config=config,
        storage_dtype=storage_dtype, teacher_inputs=clean,
    )
    actual = gsq_paro_module.refine_paro_export(
        result, teacher=weight, inputs=inputs, group_size=64, config=config,
        storage_dtype=storage_dtype, teacher_inputs=clean,
    )
    for key in ("pack_weight", "pseudo_weight", "q_scales", "q_zeros"):
        assert _bit_equal(actual[key], expected[key]), key
    assert actual["before"] == expected["before"]
    assert actual["after"] == expected["after"]
    assert actual["history"] == expected["history"]


def test_refine_paro_export_control_paths():
    weight, inputs, _, result = _paro_gsq_fixture(9, 128, 8, group=64, krot=2)
    disabled = gsq_paro_module.refine_paro_export(
        result, teacher=weight, inputs=inputs, group_size=64, config=GSQConfig(enabled=False),
        storage_dtype=torch.float16,
    )
    for key, source in (
        ("pack_weight", result.pack_weight), ("pseudo_weight", result.pseudo_weight),
        ("q_scales", result.q_scales), ("q_zeros", result.q_zeros),
    ):
        assert _bit_equal(disabled[key], source)
        assert disabled[key] is not source
    assert disabled["before"] is None and disabled["after"] is None and disabled["history"] == []
    with pytest.raises(ValueError, match="identical row-aligned shapes"):
        gsq_paro_module.refine_paro_export(
            result, teacher=weight, inputs=inputs, group_size=64,
            config=GSQConfig(enabled=True, steps=1, candidates=2),
            storage_dtype=torch.float16, teacher_inputs=inputs[:-1],
        )


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_refine_paro_export_replays_improved_grid_against_reference(device):
    torch.manual_seed(3)
    rows, width, tokens, group, krot = 16, 64, 8, 16, 4
    weight = torch.randn(rows, width, device=device) * 0.02
    inputs = torch.randn(tokens, width, device=device)
    pairs = torch.argsort(
        torch.rand(krot, width // group, group, device=device), dim=-1,
    ).reshape(krot, width).to(dtype=torch.int64)
    theta = (torch.rand(krot, width // 2, device=device) * 0.2 - 0.1)
    channel = (torch.rand(width, device=device) * 0.5 + 0.75)
    groups = width // group
    q_scales = torch.full((rows, groups), 0.02, device=device, dtype=torch.float16)
    q_zeros = torch.full((rows, groups), 8.0, device=device)
    pack_weight = torch.zeros((rows, width), device=device, dtype=torch.float16)
    pseudo_weight = torch.zeros((rows, width), device=device)
    result = ParoOptimizationResult(
        pseudo_weight, pack_weight, q_scales, q_zeros, pairs, theta, channel,
        0.0, 0.0, False,
    )
    config = GSQConfig(
        enabled=True, steps=5, candidates=4, learning_rate=0.1, seed=3,
        max_candidate_bytes=8 * 1024 ** 2,
    )
    expected = _reference_refine_paro_export(
        result, teacher=weight, inputs=inputs, group_size=group, config=config,
        storage_dtype=torch.float16, teacher_inputs=None,
    )
    actual = gsq_paro_module.refine_paro_export(
        result, teacher=weight, inputs=inputs, group_size=group, config=config,
        storage_dtype=torch.float16, teacher_inputs=None,
    )
    assert actual["after"] < actual["before"]
    assert not torch.equal(actual["pseudo_weight"], result.pseudo_weight)
    for key in ("pack_weight", "pseudo_weight", "q_scales", "q_zeros"):
        assert _bit_equal(actual[key], expected[key]), key
    assert actual["before"] == expected["before"]
    assert actual["after"] == expected["after"]
    assert actual["history"] == expected["history"]


def test_gsq_paro_basis_scratch_is_bounded_on_cpu(monkeypatch):
    monkeypatch.setattr(gsq_paro_module, "_PARO_GSQ_CHUNK_ELEMENTS", 4096, raising=False)
    weight, inputs, _, result = _paro_gsq_fixture(128, 256, 64, group=64, krot=4)
    peak = _live_peak_mib(
        lambda: gsq_paro_module.paro_gsq_basis(
            weight, inputs, result.pairs, result.theta, result.channel_scales,
            group_size=64, storage_dtype=torch.float16,
        ),
        (weight, inputs, result.pairs, result.theta, result.channel_scales),
    )
    assert peak <= 0.5, f"Paro GSQ basis live scratch {peak:.3f} MiB exceeds 0.5 MiB"


def test_prepare_affine_export_scratch_is_bounded_on_cpu(monkeypatch):
    monkeypatch.setattr(gsq_affine_module, "_EXPORT_CHUNK_ELEMENTS", 32768, raising=False)
    rows, columns, group = 64, 1024, 128
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (rows, columns), generator=generator)
    scales = (torch.rand(rows, columns // group, generator=generator) * .05 + .01).to(torch.float16)
    zeros = torch.randint(0, 16, (rows, columns // group), generator=generator).float()
    groups = (torch.arange(columns) // group).to(torch.int32)
    peak = _live_peak_mib(
        lambda: gsq_affine_module.prepare_affine_export(
            codes, scales, zeros, groups, bits=4, packing="awq_gemm",
            scale_dtype=torch.float16,
        ),
        (codes, scales, zeros, groups),
    )
    assert peak <= 1.25, f"affine export live scratch {peak:.3f} MiB exceeds 1.25 MiB"


@pytest.mark.parametrize(
    "bits,packing",
    [(2, "gptq"), (3, "gptq"), (4, "gptq"), (4, "awq_gemm")],
)
@pytest.mark.parametrize(
    "scale_dtype", [torch.float16, torch.bfloat16],
)
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize("group_map", ["regular", "rolled"])
def test_prepare_affine_export_matches_reference_across_chunk_boundaries(
    bits, packing, scale_dtype, device, group_map, monkeypatch,
):
    monkeypatch.setattr(gsq_affine_module, "_EXPORT_CHUNK_ELEMENTS", 32768, raising=False)
    rows, columns, group = 37, 1024, 128
    generator = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 2**bits, (rows, columns), generator=generator).to(device)
    codes[0, :group] = 0
    codes[-1, :group] = 2**bits - 1
    scales = (torch.rand(rows, columns // group, generator=generator) * .05 + .01).to(
        device=device, dtype=scale_dtype,
    )
    zeros = torch.randint(0, 2**bits, (rows, columns // group), generator=generator).float().to(device)
    zeros[:, 0] = 0
    zeros[:, -1] = 2**bits - 1
    groups = (torch.arange(columns, device=device) // group).to(torch.int32)
    if group_map == "rolled":
        groups = torch.roll(groups, shifts=3)
    expected_scales = scales.detach().to(scale_dtype).clone()
    expected_codes = codes.float()
    expected_zeros = zeros.detach().float().clone()
    expected_weight = (expected_codes - expected_zeros[:, groups]) * expected_scales[:, groups].float()
    expected_recovered = affine_codes(
        expected_weight, expected_scales, expected_zeros, groups, bits,
        packing=packing, scale_dtype=scale_dtype,
    )
    assert torch.equal(expected_recovered, expected_codes)
    actual = gsq_affine_module.prepare_affine_export(
        codes, scales, zeros, groups, bits=bits, packing=packing, scale_dtype=scale_dtype,
    )
    for key, expected in (
        ("weight", expected_weight), ("scales", expected_scales),
        ("zeros", expected_zeros), ("g_idx", groups), ("codes", expected_codes),
    ):
        assert _bit_equal(actual[key], expected), key


def test_prepare_affine_export_rejects_invalid_codes():
    rows, columns, group = 4, 64, 16
    codes = torch.zeros(rows, columns, dtype=torch.float32)
    codes[0, 0] = 16
    scales = torch.ones(rows, columns // group, dtype=torch.float16)
    zeros = torch.zeros(rows, columns // group, dtype=torch.float32)
    groups = (torch.arange(columns) // group).to(torch.int32)
    with pytest.raises(ValueError, match="Invalid affine export codes"):
        gsq_affine_module.prepare_affine_export(
            codes, scales, zeros, groups, bits=4, packing="awq_gemm",
            scale_dtype=torch.float16,
        )


class _ReferenceAffineModule(GSQScalarTrainingModule):
    """Frozen pre-change constructor for the affine training adapter."""

    def __init__(self, codes, scales, zeros, group_size, *, bits, noise, **kwargs):
        centered = codes.to(scales.dtype) - 2 ** (bits - 1)
        super().__init__(centered, torch.ones_like(scales), group_size, bits=bits, noise=noise, **kwargs)
        self.scales = torch.nn.Parameter(scales.detach().float().clone())
        self.bits = bits
        self.register_buffer("zeros", zeros.detach().clone())
        offset = zeros[:, self.group_index].to(centered.dtype) - 2 ** (bits - 1)
        self.candidates = self.candidates - offset.unsqueeze(0)
        if self.initial is not None:
            self.initial.sub_(offset)

    @torch.no_grad()
    def hard_codes(self):
        selected = self.logits.masked_fill(~self.valid, -torch.inf).argmax(0, keepdim=True)
        return self.candidates.gather(0, selected).squeeze(0) + self.zeros[:, self.group_index]


@pytest.mark.parametrize(
    "bits", [2, 3, 4],
)
@pytest.mark.parametrize(
    "scale_dtype", [torch.float16, torch.float32],
)
@pytest.mark.parametrize(("rows", "columns"), [(37, 1024), (64, 1024)])
def test_gsq_affine_training_module_matches_reference_across_chunks(
    bits, scale_dtype, rows, columns, monkeypatch,
):
    monkeypatch.setattr(gsq_affine_module, "_CANDIDATE_CHUNK_ELEMENTS", 4096, raising=False)
    group = 128
    generator = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 2**bits, (rows, columns), generator=generator)
    scales = (torch.rand(rows, columns // group, generator=generator) * .5 + .5).to(scale_dtype)
    zeros = torch.randint(0, 2**bits, (rows, columns // group), generator=generator).float()
    choices = 4 if bits == 2 else 5
    noise = torch.randn(choices, rows, columns, generator=generator).to(scale_dtype)
    expected = _ReferenceAffineModule(codes, scales, zeros, group, bits=bits, noise=noise)
    actual = gsq_affine_module.GSQAffineTrainingModule(
        codes, scales, zeros, group, bits=bits, noise=noise,
    )
    for name in ("candidates", "valid", "initial", "logits", "scales", "zeros"):
        assert _bit_equal(getattr(actual, name), getattr(expected, name)), name
    assert _bit_equal(actual.hard_codes(), expected.hard_codes())


@pytest.mark.parametrize(("tokens", "limit_mib"), [(16, 128.0), (2048, 150.0)])
def test_gsq_paro_basis_peak_scratch_is_bounded(tokens, limit_mib):
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    weight, inputs, _, result = _paro_gsq_fixture(
        2048, 4096, tokens, group=128, krot=8, device="cuda",
    )
    peak = _device_peak_mib(
        lambda: gsq_paro_module.paro_gsq_basis(
            weight, inputs, result.pairs, result.theta, result.channel_scales,
            group_size=128, storage_dtype=torch.float16,
        ),
    )
    assert peak <= limit_mib, f"basis peak {peak:.1f} MiB exceeds {limit_mib:.1f} MiB"


def test_gsq_paro_refine_export_peak_scratch_is_bounded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    weight, inputs, _, result = _paro_gsq_fixture(
        14336, 4096, 512, group=128, krot=8, device="cuda",
    )
    config = GSQConfig(enabled=True, steps=1, candidates=4, learning_rate=0.1, seed=3)
    peak = _device_peak_mib(
        lambda: gsq_paro_module.refine_paro_export(
            result, teacher=weight, inputs=inputs, group_size=128, config=config,
            storage_dtype=torch.float16,
        ),
    )
    # The bounded affine chunks, released relaxation planes and per-chunk
    # Paro replay grid keep the full path below 860 MiB (base peaked at ~961).
    assert peak <= 860.0, f"refine export peak {peak:.1f} MiB exceeds 860 MiB"


def test_gsq_paro_replay_export_peak_scratch_is_bounded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    rows, width, tokens, group, krot = 4096, 4096, 512, 128, 8
    generator = torch.Generator().manual_seed(0)
    weight = (torch.randn(rows, width, generator=generator) * 0.02).to("cuda")
    inputs = torch.randn(tokens, width, generator=generator).to("cuda")
    pairs = torch.argsort(
        torch.rand(krot, width // group, group, generator=generator), dim=-1,
    ).reshape(krot, width).to(device="cuda", dtype=torch.int64)
    theta = (torch.rand(krot, width // 2, generator=generator) * 0.2 - 0.1).to("cuda")
    channel = (torch.rand(width, generator=generator) * 0.5 + 0.75).to("cuda")
    q_scales = torch.full(
        (rows, width // group), 0.02, device="cuda", dtype=torch.float16,
    )
    q_zeros = torch.full((rows, width // group), 8.0, device="cuda")
    pack = torch.zeros((rows, width), device="cuda", dtype=torch.float16)
    pseudo = torch.zeros((rows, width), device="cuda")
    result = ParoOptimizationResult(
        pseudo, pack, q_scales, q_zeros, pairs, theta, channel, 0.0, 0.0, False,
    )
    config = GSQConfig(
        enabled=True, steps=5, candidates=4, learning_rate=0.1, seed=3,
        max_candidate_bytes=8 * 1024 ** 2,
    )
    peak = _device_peak_mib(
        lambda: gsq_paro_module.refine_paro_export(
            result, teacher=weight, inputs=inputs, group_size=group, config=config,
            storage_dtype=torch.float16,
        ),
    )
    # Replay computes packed-grid rows chunk-wise instead of materializing a
    # full FP32 codes plane before the inverse rotation (~338 -> ~290 MiB).
    assert peak <= 320.0, f"replay export peak {peak:.1f} MiB exceeds 320 MiB"


def test_prepare_affine_export_peak_scratch_is_bounded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    rows, columns, group = 2048, 4096, 128
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (rows, columns), generator=generator).to("cuda")
    scales = (torch.rand(rows, columns // group, generator=generator) * .05 + .01).to(
        device="cuda", dtype=torch.float16,
    )
    zeros = torch.randint(0, 16, (rows, columns // group), generator=generator).float().to("cuda")
    groups = (torch.arange(columns, device="cuda") // group).to(torch.int32)
    peak = _device_peak_mib(
        lambda: gsq_affine_module.prepare_affine_export(
            codes, scales, zeros, groups, bits=4, packing="awq_gemm",
            scale_dtype=torch.float16,
        ),
    )
    assert peak <= 116.0, f"affine export peak {peak:.1f} MiB exceeds 116 MiB"


def test_gsq_affine_training_module_peak_scratch_is_bounded():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    rows, columns, group = 2048, 4096, 128
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 16, (rows, columns), generator=generator).to("cuda")
    scales = (torch.rand(rows, columns // group, generator=generator) * .5 + .5).to(
        device="cuda", dtype=torch.float16,
    )
    zeros = torch.randint(0, 16, (rows, columns // group), generator=generator).float().to("cuda")
    noise = torch.randn(5, rows, columns, generator=generator).to(device="cuda", dtype=torch.float16)
    peak = _device_peak_mib(
        lambda: gsq_affine_module.GSQAffineTrainingModule(
            codes, scales, zeros, group, bits=4, noise=noise,
        ),
    )
    assert peak <= 300.0, f"affine training module peak {peak:.1f} MiB exceeds 300 MiB"
