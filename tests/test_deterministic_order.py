# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Orderings that decide checkpoint contents must agree on CPU and CUDA.

``deterministic_topk`` must return exactly the first ``k`` entries of a stable
sort, whatever the backend does with ties. The reference here is
``torch.sort(stable=True)`` on CPU, which defines ties by position.
"""

import pytest
import torch

from gptqmodel.utils.deterministic_order import deterministic_topk, ordered_float_key


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
ORDERING_PATHS = [(device, False) for device in DEVICES] + ([("cuda", True)] if "cuda" in DEVICES else [])


def _stable_reference(values, k, dim, largest):
    sorted_values, indices = torch.sort(values.cpu(), dim=dim, descending=largest, stable=True)
    return sorted_values.narrow(dim, 0, k), indices.narrow(dim, 0, k)


def _inputs(kind, shape, generator):
    if kind == "random":
        return torch.rand(shape, generator=generator)
    if kind == "few_levels":
        # Many exact ties everywhere, including across the k-th position.
        return torch.randint(0, 3, shape, generator=generator).float()
    if kind == "signed_zeros":
        values = torch.randint(-2, 3, shape, generator=generator).float()
        values[values == 0] = torch.where(
            torch.rand(int((values == 0).sum()), generator=generator) < 0.5, 0.0, -0.0
        )
        return values
    if kind == "inf_mask":
        values = torch.rand(shape, generator=generator) * 10
        values[torch.rand(shape, generator=generator) < 0.7] = float("inf")
        return values
    if kind == "nan":
        values = torch.randint(0, 3, shape, generator=generator).float()
        values[torch.rand(shape, generator=generator) < 0.2] = float("nan")
        return values
    raise ValueError(kind)


@pytest.mark.parametrize("device,prefer_direct", ORDERING_PATHS)
@pytest.mark.parametrize("kind", ["random", "few_levels", "signed_zeros", "inf_mask", "nan"])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("shape,dim,k", [((7, 256), -1, 37), ((256,), 0, 256), ((5, 64, 3), 1, 16)])
def test_topk_matches_a_stable_sort(device, prefer_direct, kind, largest, shape, dim, k):
    generator = torch.Generator().manual_seed(6817 + len(shape) * 31 + k)
    values = _inputs(kind, shape, generator)

    picked, indices = deterministic_topk(values.to(device), k, dim=dim, largest=largest, prefer_direct=prefer_direct)
    ref_values, ref_indices = _stable_reference(values, k, dim, largest)

    assert torch.equal(indices.cpu(), ref_indices)
    torch.testing.assert_close(picked.cpu(), ref_values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
def test_topk_above_direct_limit_matches_a_stable_sort(device):
    values = torch.zeros(2, 300_000, dtype=torch.float32, device=device)
    values[:, ::7] = 1.0
    values[:, ::11] = 2.0

    picked, indices = deterministic_topk(values, 16, largest=False)
    ref_values, ref_indices = _stable_reference(values, 16, -1, False)

    assert torch.equal(indices.cpu(), ref_indices)
    torch.testing.assert_close(picked.cpu(), ref_values, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for the top-k dispatch check")
@pytest.mark.parametrize("shape,k", [((1024, 256), 16), ((2, 131_072), 1000)])
def test_default_gpu_topk_keeps_the_float_probe(shape, k):
    values = torch.randint(0, 4, shape, device="cuda").float()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        picked, indices = deterministic_topk(values, k, largest=False)

    assert "aten::nonzero" in {event.key for event in profile.key_averages()}
    ref_values, ref_indices = _stable_reference(values, k, -1, False)
    assert torch.equal(indices.cpu(), ref_indices)
    assert torch.equal(picked.cpu(), ref_values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required for the top-k dispatch check")
@pytest.mark.parametrize(
    "shape,uses_probe",
    [((1024, 256), False), ((1025, 256), True), ((512, 512), True)],
)
def test_preferred_direct_gpu_topk_stays_within_bounds(shape, uses_probe):
    values = torch.randint(0, 4, shape, device="cuda").float()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        picked, indices = deterministic_topk(values, 16, largest=False, prefer_direct=True)

    dispatched = {event.key for event in profile.key_averages()}
    assert ("aten::nonzero" in dispatched) == uses_probe
    ref_values, ref_indices = _stable_reference(values, 16, -1, False)
    assert torch.equal(indices.cpu(), ref_indices)
    assert torch.equal(picked.cpu(), ref_values)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device,prefer_direct", ORDERING_PATHS)
def test_lower_precision_inputs_keep_their_order(dtype, device, prefer_direct):
    values = torch.tensor([0.5, -0.0, 0.0, 0.5, -1.0, float("inf"), 0.5], dtype=dtype, device=device)

    _, indices = deterministic_topk(values, 5, largest=True, prefer_direct=prefer_direct)

    assert indices.tolist() == [5, 0, 3, 6, 1]


@pytest.mark.parametrize("device,prefer_direct", ORDERING_PATHS)
@pytest.mark.parametrize("kind", ["few_levels", "signed_zeros", "inf_mask", "nan"])
@pytest.mark.parametrize("largest", [True, False])
def test_float64_topk_matches_a_stable_sort(device, prefer_direct, kind, largest):
    generator = torch.Generator().manual_seed(11692)
    values = _inputs(kind, (7, 64), generator).double()

    picked, indices = deterministic_topk(values.to(device), 5, dim=-1, largest=largest, prefer_direct=prefer_direct)
    ref_values, ref_indices = _stable_reference(values, 5, -1, largest)

    assert torch.equal(indices.cpu(), ref_indices)
    torch.testing.assert_close(picked.cpu(), ref_values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
def test_float64_topk_on_lazy_negative_view(device):
    values = torch.tensor([2j, -1j, -1j, -1j], dtype=torch.complex128, device=device).conj().imag
    assert values.is_neg()

    picked, indices = deterministic_topk(values, 2)

    assert indices.tolist() == [1, 2]
    assert picked.tolist() == [1.0, 1.0]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("largest", [True, False])
def test_float64_wide_topk_preserves_payloads_and_returns_compact_results(device, largest):
    levels = torch.tensor(
        [float("-inf"), -1, -0.0, 0.0, 1, 1 + 2**-52, float("inf")], dtype=torch.float64
    )
    nan_bits = torch.tensor([0x7FF8000000000001, -0x0007FFFFFFFFFFFE], dtype=torch.int64)
    levels = torch.cat((levels, nan_bits.view(torch.float64)))
    values = levels.repeat(3, 59).to(device).T
    k = 200

    picked, indices = deterministic_topk(values, k, dim=0, largest=largest)
    ref_values, ref_indices = _stable_reference(values, k, 0, largest)

    assert torch.equal(indices.cpu(), ref_indices)
    assert torch.equal(picked.cpu().view(torch.int64), ref_values.view(torch.int64))
    for result in (picked, indices):
        storage_bytes = result.untyped_storage().nbytes()
        assert storage_bytes == result.numel() * result.element_size()


def test_float_keys_follow_float_order_and_merge_signed_zeros():
    values = torch.tensor([float("-inf"), -2.0, -1e-30, -0.0, 0.0, 1e-30, 3.0, float("inf"), float("nan")])

    keys = ordered_float_key(values)

    assert keys[3] == keys[4]
    assert torch.all(keys[1:3] > keys[:2])
    assert torch.all(keys[5:] > keys[4:-1])


def test_float_keys_reject_wide_inputs():
    with pytest.raises(TypeError):
        ordered_float_key(torch.zeros(2, dtype=torch.float64))


def test_fitq_rings_with_dead_weights_encode_the_same_on_cpu_and_cuda():
    # Zero weights make many beam paths cost exactly the same. Native topk kept
    # a device-specific subset of those paths, so CPU and CUDA wrote different
    # t4 rings for the same targets.
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the cross-device check")
    from gptqmodel.quantization import fitq_codec

    code = fitq_codec.get_code("t4")
    generator = torch.Generator().manual_seed(0)
    weights = torch.randn(8, fitq_codec.TILE_VALUES, generator=generator) * 0.8
    weights[:, ::2] = 0.0
    targets = fitq_codec.q_targets(weights, code, code.default_unit)

    cpu_words, cpu_q = fitq_codec.encode_rings_reference(targets, code, keep=128)
    cuda_words, cuda_q = fitq_codec.encode_rings_reference(targets.cuda(), code, keep=128)

    assert torch.equal(cpu_words, cuda_words.cpu())
    assert torch.equal(cpu_q, cuda_q.cpu())
