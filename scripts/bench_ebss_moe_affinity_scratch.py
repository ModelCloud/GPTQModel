#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B peak memory and latency for EBSS / AGQ calibration scratch.

The baseline arm reproduces the pre-fix allocation behavior in-process; the
candidate arm calls the shipped implementations.  Both arms are timed through
``scripts/bench_ab.py`` so the arm order alternates every round and the noise
floor is measured on the same host.

Examples:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_ebss_moe_affinity_scratch.py --device cuda --case all \
        --rounds 8 --iters 20

    PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_ebss_moe_affinity_scratch.py --device cpu --case all \
        --rounds 8 --iters 5
"""

from __future__ import annotations

import argparse
import gc
import statistics
import weakref
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.config import EBSSConfig
from gptqmodel.utils import ebss as ebss_module
from gptqmodel.utils.ebss import generate_ebss_calibration
from gptqmodel.utils.moe_affinity import MoEAffinityCapture
from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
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


def _peak_mib(device, fn, ignore=(), repeats=5):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        fn()
        peaks = []
        for _ in range(repeats):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
            result = fn()
            torch.cuda.synchronize(device)
            peaks.append((torch.cuda.max_memory_allocated(device) - base) / MIB)
            del result
        return statistics.median(peaks)
    gc.collect()
    fn()
    peaks = []
    for _ in range(repeats):
        probe = _LiveBytesProbe(ignore)
        with probe:
            result = fn()
        del result
        gc.collect()
        peaks.append(probe.peak / MIB)
    return statistics.median(peaks)


def _routing_fixture(device):
    torch.manual_seed(11)
    tokens, hidden, experts, top_k = 2048, 2048, 16, 8
    hidden_states = torch.randn(tokens, hidden, device=device)
    indices = torch.randint(0, experts, (tokens, top_k), device=device)
    weights = torch.rand(tokens, top_k, device=device)
    return hidden_states, indices, weights


def _old_observe(capture, container, expert, inp):
    entry = capture._routing_entry(container)
    selected = entry.top_k_index == expert
    slots, tokens = torch.where(selected.T)
    expected = entry.hidden_states[tokens.to(entry.hidden_states.device)].to(
        device=inp.device, dtype=inp.dtype
    )
    if not torch.equal(expected, inp):
        tokens, slots = torch.where(selected)
        expected = entry.hidden_states[tokens.to(entry.hidden_states.device)].to(
            device=inp.device, dtype=inp.dtype
        )
        if not torch.equal(expected, inp):
            raise RuntimeError("routing order mismatch")
    weights = entry.top_k_weights[tokens, slots].to(
        device=inp.device, dtype=torch.float32
    )
    entry.rows_by_expert[expert] = (tokens, weights)


def _agq_cases(device):
    hidden_states, indices, weights = _routing_fixture(device)
    capture = MoEAffinityCapture()
    capture.register_expert("blk.3.gate", "blk", 3)
    cases = {}
    for dispatch in ("slot", "token"):
        if dispatch == "slot":
            slots, tokens = torch.where((indices == 3).T)
        else:
            tokens, slots = torch.where(indices == 3)
        inp = hidden_states[tokens]

        def baseline(capture=capture, inp=inp):
            capture.record("blk", None, (hidden_states, indices, weights), {})
            _old_observe(capture, "blk", 3, inp)
            capture.clear("blk")

        def candidate(capture=capture, inp=inp):
            capture.record("blk", None, (hidden_states, indices, weights), {})
            capture.observe_expert_input("blk", 3, inp)
            capture.clear("blk")

        cases[f"agq_observe_{dispatch}"] = {
            "baseline": baseline,
            "candidate": candidate,
            "ignore": (hidden_states, indices, weights, inp),
        }

    slots, tokens = torch.where((indices == 3).T)
    inp = hidden_states[tokens]
    keep = torch.ones(1, hidden_states.shape[0], dtype=torch.bool, device=device)
    baseline_capture = MoEAffinityCapture()
    baseline_capture.register_expert("blk.3.gate", "blk", 3)
    baseline_capture.record("blk", None, (hidden_states, indices, weights), {})
    baseline_capture.observe_expert_input("blk", 3, inp)
    candidate_capture = MoEAffinityCapture()
    candidate_capture.register_expert("blk.3.gate", "blk", 3)
    candidate_capture.record("blk", None, (hidden_states, indices, weights), {})
    candidate_capture.observe_expert_input("blk", 3, inp)
    cases["agq_all_kept_rows"] = {
        "baseline": lambda: baseline_capture.calibration_rows(
            "blk.3.gate", inp, keep
        ),
        "candidate": lambda: candidate_capture.calibration_rows(
            "blk.3.gate", inp, keep, all_kept=True
        ),
        "ignore": (hidden_states, indices, weights, inp),
    }
    return cases


class _TinyRouter(nn.Module):
    top_k = 1
    num_experts = 4

    def forward(self, input_ids):
        return torch.zeros(
            (input_ids.shape[0], 1), dtype=torch.long, device=input_ids.device
        )


class _TinyCache:
    def __init__(self):
        self.layers = []

    def batch_select_indices(self, indices):
        return None


class _FixedLogitModel(nn.Module):
    def __init__(self, vocab_size: int, device):
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size, max_position_embeddings=64
        )
        self.embedding = nn.Embedding(vocab_size, 4, device=device)
        self.router = _TinyRouter()
        torch.manual_seed(0)
        self.logits_buf = torch.randn((8, 1, vocab_size), device=device)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache=True, cache=None):
        self.router(input_ids)
        return SimpleNamespace(
            logits=self.logits_buf[: input_ids.shape[0]].clone(),
            cache=cache if cache is not None else _TinyCache(),
        )


def _old_ebss_sample(model, config, device):
    """The pre-fix batched EBSS loop for the benchmark model."""

    vocab_size = int(model.config.vocab_size)
    training_modes = [(module, module.training) for module in model.modules()]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(config.seed))
    sentences = []
    observer = ebss_module._RoutingObserver(model)
    try:
        model.eval()
        with observer:
            with torch.inference_mode():
                for _ in range(config.num_sentences):
                    first = int(torch.randint(0, vocab_size, (1,), generator=generator).item())
                    observer.begin_forward()
                    output = model(
                        input_ids=torch.tensor([[first]], dtype=torch.long, device=device),
                        use_cache=True,
                    )
                    cache = output.cache
                    logits = output.logits[0, -1].to(dtype=torch.float32)[:vocab_size]
                    usage = observer.end_forward()
                    candidates = [
                        _OldCandidate(
                            tokens=[first],
                            log_prob_sum=0.0,
                            usage=ebss_module._merge_usage({}, usage, observer.num_experts),
                            cache=cache,
                            logits=logits,
                        )
                    ]
                    batched_cache = cache
                    for _step in range(1, int(config.seq_len)):
                        width = min(int(config.width), len(candidates) * vocab_size)
                        flat_scores = []
                        for candidate in candidates:
                            sigma = ebss_module._expert_balance(
                                candidate.usage, observer.num_experts
                            )
                            log_probs = torch.log_softmax(candidate.logits, dim=-1)
                            length = len(candidate.tokens)
                            flat_scores.append(
                                -(candidate.log_prob_sum + log_probs) / float(length + 1)
                                + sigma / float(config.temperature)
                            )
                        scores = torch.cat(flat_scores)
                        top_indices = ebss_module.deterministic_topk(
                            scores, width, largest=False
                        )[1]
                        flat_indices = top_indices.tolist()
                        parent_indices = [index // vocab_size for index in flat_indices]
                        tokens = [index % vocab_size for index in flat_indices]
                        reorder_indices = torch.tensor(
                            parent_indices, dtype=torch.long, device=device
                        )
                        batched_cache.batch_select_indices(reorder_indices)
                        observer.begin_forward()
                        output = model(
                            input_ids=torch.tensor(
                                tokens, dtype=torch.long, device=device
                            ).unsqueeze(1),
                            use_cache=True,
                            cache=batched_cache,
                        )
                        child_usage = observer.end_forward_split()
                        next_candidates = []
                        for row, flat_index in enumerate(flat_indices):
                            parent_index, token = divmod(flat_index, vocab_size)
                            parent = candidates[parent_index]
                            parent_log_probs = torch.log_softmax(parent.logits, dim=-1)
                            token_log_prob = float(parent_log_probs[token].item())
                            row_usage = {
                                key: counts[row]
                                for key, counts in child_usage.items()
                            }
                            next_candidates.append(
                                _OldCandidate(
                                    tokens=parent.tokens + [token],
                                    log_prob_sum=parent.log_prob_sum + token_log_prob,
                                    usage=ebss_module._merge_usage(
                                        parent.usage, row_usage, observer.num_experts
                                    ),
                                    cache=None,
                                    logits=output.logits[row, -1]
                                    .to(dtype=torch.float32)[:vocab_size],
                                )
                            )
                        candidates = next_candidates
                        batched_cache = output.cache
                    def final_score(candidate):
                        sigma = ebss_module._expert_balance(
                            candidate.usage, observer.num_experts
                        )
                        return (
                            -candidate.log_prob_sum / float(len(candidate.tokens))
                            + sigma / float(config.temperature)
                        )
                    best = min(candidates, key=final_score)
                    sentences.append(list(best.tokens))
    finally:
        for module, was_training in training_modes:
            if module.training != was_training:
                module.train(was_training)
    return sentences


class _OldCandidate:
    def __init__(self, *, tokens, log_prob_sum, usage, cache, logits):
        self.tokens = tokens
        self.log_prob_sum = log_prob_sum
        self.usage = usage
        self.cache = cache
        self.logits = logits


def _ebss_case(device):
    model = _FixedLogitModel(151936, device)
    config = EBSSConfig(num_sentences=1, seq_len=8, width=4, seed=1)
    old = _old_ebss_sample(model, config, device)
    new = generate_ebss_calibration(model, config)
    assert old == new, (old, new)
    return {
        "baseline": lambda: _old_ebss_sample(model, config, device),
        "candidate": lambda: generate_ebss_calibration(model, config),
        "ignore": (model.logits_buf, model.embedding.weight),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--case", default="all")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    cases = _agq_cases(device)
    cases["ebss_beam"] = _ebss_case(device)
    selected = list(cases) if args.case == "all" else args.case.split(",")
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)

    for name in selected:
        case = cases[name]
        baseline_peak = _peak_mib(device, case["baseline"], case["ignore"])
        candidate_peak = _peak_mib(device, case["candidate"], case["ignore"])
        result = ab(
            case["baseline"],
            case["candidate"],
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=1.5 if device.type == "cuda" else 0,
            warm_gpu_device=device if device.type == "cuda" else None,
            sync=sync,
        )
        print(
            f"{name:18s} peak {baseline_peak:8.3f} -> {candidate_peak:8.3f} MiB  "
            + format_result("latency", result),
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
