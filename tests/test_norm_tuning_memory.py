# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch bounds and bitwise parity for norm-tuning distillation."""

from __future__ import annotations

import copy
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.quantization import norm_tuning
from gptqmodel.quantization.config import NormConfig
from gptqmodel.quantization.norm_tuning import _TokenKLDivergence, tune_norm_params


_MIB = 1 << 20
_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
    ),
]


class _LiveBytesProbe(TorchDispatchMode):
    """Peak additional live storage produced by Torch ops during one call."""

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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _peak(device, fn, ignore=()):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - baseline, result
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = fn()
    return probe.peak, result


def _bits(tensor):
    return tensor.view(torch.int32 if tensor.element_size() == 4 else torch.int16)


def _teacher_log_softmax(logits):
    helper = getattr(norm_tuning, "_log_softmax_fp32", None)
    if helper is not None:
        return helper(logits)
    return F.log_softmax(logits.float(), dim=-1)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
        ),
    ],
)
def test_token_kl_scratch_is_bounded(device):
    tokens, vocab = 256, 65536
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    torch.manual_seed(17)
    student = torch.randn(1, tokens, vocab, dtype=dtype, device=device)
    teacher = torch.randn(1, tokens, vocab, dtype=torch.float32, device=device)
    target = F.log_softmax(teacher, dim=-1)
    valid = torch.rand(1, tokens, device=device) > 0.1
    weights = torch.rand(1, tokens, device=device)

    def run():
        leaf = student.detach().requires_grad_(True)
        divergence = _TokenKLDivergence.apply(leaf, target, valid)
        (divergence * weights).sum().backward()
        return leaf.grad

    peak, _ = _peak(device, run, ignore=(student, teacher, target, valid, weights))
    # The required logit-gradient plane plus at most 32 MiB of bounded scratch.
    required = student.numel() * student.element_size()
    bound = required + 32 * _MIB
    assert peak <= bound, f"KL scratch {peak / _MIB:.1f} MiB exceeded {bound / _MIB:.1f} MiB"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
        ),
    ],
)
def test_teacher_target_log_softmax_scratch_is_bounded(device):
    tokens, vocab = 256, 65536
    torch.manual_seed(23)
    logits = torch.randn(1, tokens, vocab, dtype=torch.bfloat16, device=device)

    peak, result = _peak(device, lambda: _teacher_log_softmax(logits), ignore=(logits,))
    assert result.dtype == torch.float32
    # The required FP32 target plane plus at most 24 MiB of bounded scratch.
    required = logits.numel() * 4
    bound = required + 24 * _MIB
    assert peak <= bound, f"teacher target scratch {peak / _MIB:.1f} MiB exceeded {bound / _MIB:.1f} MiB"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
)
@pytest.mark.parametrize(
    "layout",
    ["contiguous", "strided"],
)
def test_token_kl_matches_full_plane_reference(device, dtype, layout):
    torch.manual_seed(31)
    rows, tokens, vocab = 2, 7, 4096
    if layout == "contiguous":
        student_base = torch.randn(rows, tokens, vocab, dtype=dtype, device=device)
        teacher_logits = torch.randn(rows, tokens, vocab, dtype=dtype, device=device)
        valid = torch.rand(rows, tokens, device=device) > 0.2
        weights = torch.rand(rows, tokens, device=device)
    else:
        student_base = torch.randn(rows, vocab, tokens, dtype=dtype, device=device).transpose(1, 2)
        teacher_logits = torch.randn(rows, vocab, tokens, dtype=dtype, device=device).transpose(1, 2)
        valid = (torch.rand(tokens, rows, device=device) > 0.2).t()
        weights = torch.rand(tokens, rows, device=device).t()
        assert not student_base.is_contiguous()
        assert not valid.is_contiguous()

    target = F.log_softmax(teacher_logits.float(), dim=-1)
    target = target.masked_fill(~valid.unsqueeze(-1), float("nan"))

    leaf = student_base.detach().requires_grad_(True)
    divergence = _TokenKLDivergence.apply(leaf, target, valid)
    (divergence * weights).sum().backward()

    reference_log_probs = F.log_softmax(student_base.float(), dim=-1)
    reference_probs = target.exp()
    reference_divergence = (target - reference_log_probs).mul_(reference_probs).sum(-1)
    reference_divergence.masked_fill_(~valid, 0)
    reference_gradient = reference_log_probs.exp().sub_(reference_probs)
    reference_gradient.mul_(weights.unsqueeze(-1)).masked_fill_(~valid.unsqueeze(-1), 0)
    reference_gradient = reference_gradient.to(dtype)

    assert torch.equal(_bits(divergence), _bits(reference_divergence))
    assert torch.equal(_bits(leaf.grad), _bits(reference_gradient))
    assert torch.count_nonzero(leaf.grad[~valid]) == 0


@pytest.mark.parametrize("device", _DEVICES)
def test_token_kl_broadcasts_teacher_and_mask(device):
    torch.manual_seed(53)
    student_base = torch.randn(2, 7, 4096, device=device)
    teacher_logits = torch.randn(1, 7, 4096, device=device)
    target = F.log_softmax(teacher_logits.float(), dim=-1)
    valid = torch.rand(1, 7, device=device) > 0.2
    weights = torch.rand(2, 7, device=device)

    leaf = student_base.detach().requires_grad_(True)
    divergence = _TokenKLDivergence.apply(leaf, target, valid)
    (divergence * weights).sum().backward()

    reference_log_probs = F.log_softmax(student_base.float(), dim=-1)
    reference_probs = target.exp()
    reference_divergence = (target - reference_log_probs).mul_(reference_probs).sum(-1)
    reference_divergence.masked_fill_(~valid, 0)
    reference_gradient = reference_log_probs.exp().sub_(reference_probs)
    reference_gradient.mul_(weights.unsqueeze(-1)).masked_fill_(~valid.unsqueeze(-1), 0)

    assert torch.equal(_bits(divergence), _bits(reference_divergence))
    assert torch.equal(_bits(leaf.grad), _bits(reference_gradient))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
)
@pytest.mark.parametrize("layout", ["contiguous", "strided"])
def test_teacher_target_log_softmax_matches_full_plane_reference(device, dtype, layout):
    torch.manual_seed(41)
    tokens, vocab = 13, 4096
    if layout == "contiguous":
        logits = torch.randn(2, tokens, vocab, dtype=dtype, device=device)
    else:
        logits = torch.randn(2, vocab, tokens, dtype=dtype, device=device).transpose(1, 2)
        assert not logits.is_contiguous()

    expected = F.log_softmax(logits.float(), dim=-1)
    actual = _teacher_log_softmax(logits)

    assert actual.dtype == torch.float32
    assert torch.equal(_bits(actual), _bits(expected))


@pytest.mark.parametrize("device", _DEVICES)
def test_norm_tuning_peak_is_bounded_and_history_matches_full_plane(device):
    tokens_count, vocab = 256, 65536
    torch.manual_seed(5)
    config = LlamaConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    teacher = LlamaForCausalLM(config).to(device).eval()
    student = copy.deepcopy(teacher).to(device).eval()
    with torch.no_grad():
        student.model.norm.weight[::2].mul_(1.1)
    tokens = (torch.arange(tokens_count).reshape(1, tokens_count) % 1000).to(device)
    batches = [{"input_ids": tokens.cpu()}]
    tuning = NormConfig(teacher=teacher, steps=1, reg=0)

    with torch.no_grad():
        attention_mask = torch.ones_like(tokens)
        teacher_logits = teacher(input_ids=tokens, attention_mask=attention_mask, use_cache=False).logits
        student_logits = student(input_ids=tokens, attention_mask=attention_mask, use_cache=False).logits
        target = F.log_softmax(teacher_logits.float(), dim=-1)
        student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
        reference = ((target - student_log_probs) * target.exp()).sum(-1).sum() / tokens.numel()

    peak, result = _peak(
        device,
        lambda: tune_norm_params(student, teacher, batches, ["model.norm"], tuning),
    )
    bound = (256 if device == "cpu" else 240) * _MIB
    assert peak <= bound, f"norm tuning scratch {peak / _MIB:.1f} MiB exceeded {bound / _MIB:.1f} MiB"

    assert result["skipped_steps"] == 0
    assert result["history"][0]["kl"] == pytest.approx(float(reference), abs=1e-8)
