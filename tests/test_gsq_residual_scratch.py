# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch regressions for the residual GSQ quantization paths."""

import gc

import pytest
import torch

from gptqmodel.quantization import GSQConfig
from gptqmodel.quantization.gsq_batching import collate_llama_documents
from gptqmodel.quantization.gsq_qqq import qqq_candidate_values, qqq_codes_to_packer_weight
from gptqmodel.quantization.gsq_scalar import refine_affine_scalar
from gptqmodel.quantization.gsq_training_affine import GSQAffineTrainingModule


def _peak_delta(function):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = function()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20, result


def _reference_packer_weight(codes, scales, *, group_size, dtype):
    """Full-plane pre-change producer reconstruction, independent of the chunk loop."""
    rows, width = codes.shape
    resolved = width if group_size == -1 else group_size
    groups = torch.arange(width, device=codes.device) // resolved
    raw = scales[:, groups]
    if resolved == width:
        logical = torch.where(codes >= 8, codes - 16, codes).float()
    else:
        logical = codes.float() - 8
    weight = (logical * raw).to(dtype)
    rounded = (weight / raw).round()
    recovered = (rounded + 8).clamp(0, 15) if resolved != width else rounded.clamp(-15, 15).remainder(16)
    assert torch.equal(recovered, codes)
    return weight


def _reference_candidate_values(codes, scales, *, group_size, in_features, channel_scales):
    indices = torch.arange(in_features, device=codes.device) // group_size
    channel = channel_scales.reshape(-1, 1).float()
    ratio = (scales / channel).half().float()
    ratio = ratio[:, indices]
    values = codes.float()
    return ((values - 8) * ratio).round().clamp(-128, 127) * channel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
@pytest.mark.parametrize("group_size", [-1, 128])
def test_qqq_packer_weight_scratch_is_bounded(group_size):
    torch.manual_seed(11)
    rows, width = 2048, 4096
    codes = torch.randint(0, 16, (rows, width), device="cuda", dtype=torch.int32)
    scales = (torch.rand(rows, width // 128, device="cuda") * 0.05 + 0.01).to(torch.float16)
    if group_size == -1:
        scales = scales[:, :1]
    expected = _reference_packer_weight(codes, scales, group_size=group_size, dtype=torch.float16)
    peak, actual = _peak_delta(
        lambda: qqq_codes_to_packer_weight(codes, scales, group_size=group_size, dtype=torch.float16)
    )
    # Base materializes the full raw, logical, weight, division and recovery
    # planes beside each other (~120 MiB here); the bounded path keeps the
    # output and one row chunk.
    assert peak <= 96.0, f"producer weight peak {peak:.1f} MiB exceeds 96 MiB"
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_qqq_grouped_candidate_decode_scratch_is_bounded():
    torch.manual_seed(13)
    rows, width = 2048, 4096
    codes = torch.randint(0, 16, (rows, width), device="cuda", dtype=torch.int32)
    scales = (torch.rand(rows, width // 128, device="cuda") * 0.05 + 0.01).to(torch.float16)
    channel = torch.rand(rows, device="cuda", dtype=torch.float32) + 0.5
    expected = _reference_candidate_values(
        codes, scales, group_size=128, in_features=width, channel_scales=channel,
    )
    peak, actual = _peak_delta(
        lambda: qqq_candidate_values(
            codes, scales, group_size=128, in_features=width, channel_scales=channel,
        )
    )
    # Base builds the full [out, in] ratio plane beside the value plane (~96
    # MiB); the group-slice loop keeps only the value plane.
    assert peak <= 64.0, f"grouped decode peak {peak:.1f} MiB exceeds 64 MiB"
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
@pytest.mark.parametrize("rows,limit_mib", [(1, 52.0), (256, 200.0)])
def test_refine_affine_inputs_metric_scratch_is_bounded(rows, limit_mib):
    torch.manual_seed(17)
    width, tokens = 2048 if rows == 1 else 4096, 4096 if rows == 1 else 2048
    group = 64
    weight = (torch.randn(rows, width, device="cuda") * 0.1).to(torch.float16)
    target = (torch.randn(rows, width, device="cuda") * 0.1).to(torch.float16)
    scales = torch.rand(rows, width // group, device="cuda", dtype=torch.float32) + 0.5
    zeros = torch.full_like(scales, 8)
    groups = (torch.arange(width, device="cuda") // group).to(torch.int32)
    inputs = torch.randn(tokens, width, device="cuda", dtype=torch.float32)
    config = GSQConfig(enabled=True, steps=1, candidates=4, max_candidate_bytes=64 * 1024 ** 2,
                       seed=7)
    peak, actual = _peak_delta(lambda: refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=config,
        inputs=inputs, packing="gptq", scale_dtype=torch.float16,
    ))
    assert peak <= limit_mib, f"affine inputs peak {peak:.1f} MiB exceeds {limit_mib:.1f} MiB"
    # Control: supplying the contiguous metric directly gives the same result.
    factor = inputs.T.contiguous()
    expected = refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=config,
        inputs=inputs, packing="gptq", scale_dtype=torch.float16, _metric=(factor, None),
    )
    assert torch.equal(actual.weight, expected.weight)
    assert torch.equal(actual.scales, expected.scales)
    assert actual.before == expected.before and actual.after == expected.after
    assert actual.history == expected.history


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
@pytest.mark.parametrize("rows,width,limit_mib", [(1, 2048, 40.0), (256, 4096, 260.0)])
def test_refine_affine_hessian_scratch_is_bounded(rows, width, limit_mib):
    torch.manual_seed(19)
    group = 64
    weight = (torch.randn(rows, width, device="cuda") * 0.1).to(torch.float16)
    target = (torch.randn(rows, width, device="cuda") * 0.1).to(torch.float16)
    scales = torch.rand(rows, width // group, device="cuda", dtype=torch.float32) + 0.5
    zeros = torch.full_like(scales, 8)
    groups = (torch.arange(width, device="cuda") // group).to(torch.int32)
    hessian = torch.eye(width, device="cuda", dtype=torch.float32)
    config = GSQConfig(enabled=True, steps=1, candidates=4, max_candidate_bytes=64 * 1024 ** 2,
                       seed=7)
    peak, actual = _peak_delta(lambda: refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=config,
        hessian=hessian, packing="gptq", scale_dtype=torch.float16,
    ))
    assert peak <= limit_mib, f"affine Hessian peak {peak:.1f} MiB exceeds {limit_mib:.1f} MiB"
    expected = refine_affine_scalar(
        weight, scales, zeros, groups, target=target, bits=4, config=config,
        hessian=hessian, packing="gptq", scale_dtype=torch.float16,
        _metric=(hessian, None),
    )
    assert torch.equal(actual.weight, expected.weight)
    assert torch.equal(actual.scales, expected.scales)
    assert actual.before == expected.before and actual.after == expected.after
    assert actual.history == expected.history


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_affine_hard_codes_scratch_is_bounded():
    torch.manual_seed(23)
    rows, columns, group, bits = 2048, 4096, 128, 4
    generator = torch.Generator(device="cuda").manual_seed(23)
    codes = torch.randint(0, 2**bits, (rows, columns), generator=generator, device="cuda")
    scales = (torch.rand(rows, columns // group, generator=generator, device="cuda") * 0.5 + 0.5)
    zeros = torch.randint(0, 2**bits, (rows, columns // group), generator=generator,
                         device="cuda").float()
    noise = torch.randn(5, rows, columns, generator=generator, device="cuda", dtype=scales.dtype)
    module = GSQAffineTrainingModule(codes, scales, zeros, group, bits=bits, noise=noise)
    peak, actual = _peak_delta(module.hard_codes)
    # Base materializes the full masked logit bank and int64 argmax beside the
    # required output (~224 MiB); bounded row chunks stay near 112 MiB.
    assert peak <= 160.0, f"hard_codes peak {peak:.1f} MiB exceeds 160 MiB"
    selected = module.logits.masked_fill(~module.valid, -torch.inf).argmax(0, keepdim=True)
    expected = module.candidates.gather(0, selected).squeeze(0) + module.zeros[:, module.group_index]
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA memory probe required")
def test_collate_llama_no_mask_scratch_is_bounded():
    torch.manual_seed(29)
    length, width, heads = 4096, 16, 8
    device = torch.device("cuda")
    hidden = [torch.randn(1, length, width, device=device, dtype=torch.float16) for _ in range(2)]
    cos = torch.randn(1, length, heads, device=device, dtype=torch.float16)
    sin = torch.randn(1, length, heads, device=device, dtype=torch.float16)
    documents = [(hidden[i], {"position_embeddings": (cos, sin)}) for i in range(2)]
    peak, result = _peak_delta(
        lambda: collate_llama_documents(documents, device=device, implicit_causal=False)
    )
    # Base allocates one full [length, length] zero mask per document in
    # addition to the output attention mask (~96.9 MiB); direct zeroing keeps
    # only the returned mask (~64.9 MiB).
    assert peak <= 80.0, f"collate peak {peak:.1f} MiB exceeds 80 MiB"
    hidden_batch, kwargs, output_mask = result
    assert output_mask is None
    assert hidden_batch.shape == (2, length, width)
    assert torch.equal(kwargs["attention_mask"], torch.zeros(2, 1, length, length, device=device,
                                                             dtype=torch.float16))
    # Control: an explicit additive mask still routes through copy_.
    explicit = [(hidden[i], {"attention_mask": torch.zeros(1, 1, length, length, device=device,
                                                           dtype=torch.float16),
                             "position_embeddings": (cos, sin)}) for i in range(2)]
    hidden_b, kwargs_b, _ = collate_llama_documents(explicit, device=device)
    assert torch.equal(hidden_b, hidden_batch)
    assert torch.equal(kwargs_b["attention_mask"], kwargs["attention_mask"])
