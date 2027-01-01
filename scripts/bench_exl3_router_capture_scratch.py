#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare EXL3 router candidate and capture frontier scratch before/after.

Both arms run in one process. The baseline modules are loaded from
``--baseline-root`` (a checkout of the base commit) and the candidate modules
from the working tree. Peak GPU memory is ``torch.cuda.max_memory_allocated``
above the resident inputs; CPU peak is live tensor storage from a
``TorchDispatchMode`` probe. Latency uses ``scripts/bench_ab.py``.

Example:
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_exl3_router_capture_scratch.py \\
        --baseline-root /path/to/base --json out.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import tempfile
import weakref
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _load_module(root: str, relative: str, name: str):
    path = Path(root).resolve() / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.utils"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _cuda_peak(fn, device):
    fn()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    fn()
    torch.cuda.synchronize(device)
    return (torch.cuda.max_memory_allocated(device) - baseline) / MIB


def _cpu_peak(fn, ignore):
    probe = _LiveBytesProbe(ignore)
    with probe:
        fn()
    return probe.peak / MIB


class _Router(nn.Module):
    def __init__(self, *, experts, groups, topk_groups, grouped):
        super().__init__()
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(experts)
        )
        self.num_group = groups
        self.topk_group = topk_groups
        self.score_fn = torch.sigmoid if grouped else (
            lambda value: torch.softmax(value, dim=-1)
        )
        self.grouped = grouped


def _router_case(mod, *, rows, experts, grouped, dtype, device):
    router = _Router(
        experts=experts,
        groups=8 if grouped else 1,
        topk_groups=4 if grouped else 1,
        grouped=grouped,
    ).to(device)
    if grouped:
        mod.bind_sigmoid_grouped_router_recovery(router)
    else:
        router.e_score_correction_bias = None
        mod.bind_softmax_router_recovery(router)
    if dtype is torch.bfloat16:
        distinct = torch.arange(
            0x3F00, 0x4000, dtype=torch.int16
        ).view(torch.bfloat16)
        logits = distinct.expand(rows, experts).contiguous().to(device)
    else:
        torch.manual_seed(1901)
        logits = torch.randn((rows, experts), dtype=dtype, device=device)
    scores = (
        torch.sigmoid(logits.float())
        if grouped
        else torch.softmax(logits.float(), dim=-1)
    )
    bias = getattr(router, "e_score_correction_bias", None)
    if bias is not None:
        scores = scores + bias.to(device=device, dtype=torch.float32)
    if grouped:
        policy = getattr(router, "_gptqmodel_recovery_group_policy", None)
        num_groups = policy["num_groups"]
        experts_per_group = scores.shape[-1] // num_groups
        group_scores = (
            scores.view(-1, num_groups, experts_per_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_indices = torch.topk(
            group_scores,
            k=policy["topk_groups"],
            dim=-1,
            sorted=False,
        ).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_indices, True)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, num_groups, experts_per_group)
            .reshape_as(scores)
        )
        scores = scores.masked_fill(~score_mask, float("-inf"))
    selected = torch.topk(scores, 2, dim=-1, sorted=False).indices
    return router, logits, selected


def _router_compare(args, dtype):
    device = torch.device(args.device)
    base = _load_module(
        args.baseline_root,
        "gptqmodel/utils/exl3_router_candidates.py",
        "gptqmodel.utils._r18_router_base",
    )
    cand = _load_module(
        ".",
        "gptqmodel/utils/exl3_router_candidates.py",
        "gptqmodel.utils._r18_router_cand",
    )
    results = []
    for label, rows, experts, grouped, dtype in (
        ("grouped 8192x256 bf16", 8192, 256, True, torch.bfloat16),
        ("grouped 8192x256 fp32", 8192, 256, True, torch.float32),
        ("softmax 8192x256 fp32", 8192, 256, False, torch.float32),
    ):
        base_router, base_logits, base_selected = _router_case(
            base,
            rows=rows,
            experts=experts,
            grouped=grouped,
            dtype=dtype,
            device=device,
        )
        cand_router, cand_logits, cand_selected = _router_case(
            cand,
            rows=rows,
            experts=experts,
            grouped=grouped,
            dtype=dtype,
            device=device,
        )

        def base_fn():
            return base.learned_router_ranked_choices(
                base_router,
                base_logits,
                rank_max=12,
                selected_indices=base_selected,
            )

        def cand_fn():
            return cand.learned_router_ranked_choices(
                cand_router,
                cand_logits,
                rank_max=12,
                selected_indices=cand_selected,
            )

        ignore = (base_logits, cand_logits, base_router.e_score_correction_bias)
        if device.type == "cuda":
            base_peak = _cuda_peak(base_fn, device)
            cand_peak = _cuda_peak(cand_fn, device)
            result = ab(
                base_fn,
                cand_fn,
                rounds=args.rounds,
                iters=args.iters,
                warmup=2,
                warm_gpu_seconds=0.5,
            )
        else:
            base_peak = _cpu_peak(base_fn, ignore)
            cand_peak = _cpu_peak(cand_fn, ignore)
            result = ab(
                base_fn,
                cand_fn,
                rounds=args.rounds,
                iters=args.iters,
                warmup=2,
                warm_gpu_seconds=0,
                sync=lambda: None,
            )
        base_out = base_fn()
        cand_out = cand_fn()
        parity = (
            "bitwise"
            if torch.equal(base_out[0], cand_out[0])
            and torch.equal(base_out[1], cand_out[1])
            else "MISMATCH"
        )
        print(
            f"{label:26} peak {base_peak:7.2f} -> {cand_peak:7.2f} MiB  "
            f"{format_result('', result).strip()}  parity {parity}"
        )
        results.append(
            {
                "case": label,
                "peak_before_mib": round(base_peak, 2),
                "peak_after_mib": round(cand_peak, 2),
                "latency": format_result("", result).strip(),
                "parity": parity,
            }
        )
    return results


class _RecoveryRouter(nn.Module):
    def __init__(self, hidden: int, experts: int = 13) -> None:
        super().__init__()
        self.hidden_dim = hidden
        self.top_k = 6
        self.weight = nn.Parameter(torch.zeros(experts, hidden))
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(experts)
        )
        self.score_fn = torch.sigmoid
        self.next_logits = None

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = self.next_logits.expand(flat.shape[0], -1).to(flat.device)
        scores = self.score_fn(logits)
        indices = torch.topk(
            scores + self.e_score_correction_bias,
            self.top_k,
            dim=-1,
            sorted=False,
        ).indices
        return logits, scores.gather(1, indices), indices


class _Expert(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, 3, bias=False)
        self.up_proj = nn.Linear(hidden, 3, bias=False)
        self.down_proj = nn.Linear(3, hidden, bias=False)


class _MLP(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate = _RecoveryRouter(hidden)
        self.experts = nn.ModuleList([_Expert(hidden) for _ in range(13)])
        self.act_fn = F.silu
        self.limit = 2.5


class _Capture:
    def __init__(self, columns: int, natural: int) -> None:
        self.columns = columns
        self.nsamples = natural
        self.H = None
        device = torch.device("cpu")
        self._device_hessian_partials = {
            device: torch.eye(columns, dtype=torch.float32).mul(natural)
        }
        self._device_sample_counts = {device: natural}
        self._hessian_dirty = True
        self._final_hessian_device_hint = device


def _capture_hook(capture):
    def hook(_module, inputs, _output):
        values = inputs[0].reshape(-1, capture.columns).float()
        device = next(iter(capture._device_hessian_partials))
        capture._device_hessian_partials[device].add_(values.T @ values)
        count = int(values.shape[0])
        capture._device_sample_counts[device] += count
        capture.nsamples += count

    return hook


def _rank_logits(hidden: int, experts: int, expert: int, rank: int):
    order = [index for index in range(experts) if index != expert]
    order.insert(rank - 1, expert)
    values = torch.zeros(experts)
    values[order] = torch.arange(experts, 0, -1, dtype=torch.float32)
    return values


class _RecoveryHarness:
    def __init__(self, hidden: int, batches, *, spool: bool = False):
        self.hidden = hidden
        self.batches = batches
        self.spool = spool
        self.layer = nn.Module()
        self.layer.mlp = _MLP(hidden)
        self.model = SimpleNamespace(
            model=SimpleNamespace(
                model=SimpleNamespace(
                    layers=nn.ModuleList([self.layer])
                )
            )
        )
        self.subset = {
            f"mlp.experts.6.{projection}": SimpleNamespace(
                full_name=f"model.layers.0.mlp.experts.6.{projection}"
            )
            for projection in ("gate_proj", "up_proj")
        }
        self.task_names = tuple(sorted(self.subset))
        self.handles = []
        self.processor = None

    def reset(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        captures = {
            name: _Capture(self.hidden, 0) for name in self.task_names
        }
        self.processor = SimpleNamespace(
            tasks={
                name: {
                    "route_evidence": {"expert_route_count": 0},
                    "capture": captures[name],
                }
                for name in self.task_names
            }
        )
        for name in self.task_names:
            projection = name.rsplit(".", 1)[-1]
            self.handles.append(
                getattr(self.layer.mlp.experts[6], projection)
                .register_forward_hook(_capture_hook(captures[name]))
            )
        return captures

    def run(self, mod):
        captures = self.reset()
        if self.spool:
            batches = self.batches

            class _Spool:
                phase = "gate-up"
                key = {"expected_batches": len(batches)}
                committed_indices = frozenset(range(len(batches)))

                @staticmethod
                def load(batch_index):
                    tensors = batches[batch_index]
                    return {
                        name: tensor.clone()
                        for name, tensor in tensors.items()
                    }, {}

            self.processor._active_capture_batch_spool = _Spool()
        try:
            with mod.zero_route_recovery_context(
                self.model,
                looper=SimpleNamespace(
                    _set_processor_hooks_paused=lambda *_args: None
                ),
                processor=self.processor,
                layer_module=self.layer,
                subset=self.subset,
                task_names=self.task_names,
            ):
                if not self.spool:
                    for rank, inputs in self.batches:
                        self.layer.mlp.gate.next_logits = _rank_logits(
                            self.hidden, 13, 6, rank
                        )
                        self.layer.mlp.gate(inputs)
        finally:
            for handle in self.handles:
                handle.remove()
            self.handles = []
        summary = self.processor.tasks[self.task_names[0]][
            "zero_route_recovery_capture"
        ]
        hessians = {
            name: next(
                iter(capture._device_hessian_partials.values())
            ).clone()
            for name, capture in captures.items()
        }
        return summary, hessians


def _recovery_compare(args):
    base = _load_module(
        args.baseline_root,
        "gptqmodel/utils/exl3_router_candidates.py",
        "gptqmodel.utils._r18_router_base_recovery",
    )
    cand = _load_module(
        ".",
        "gptqmodel/utils/exl3_router_candidates.py",
        "gptqmodel.utils._r18_router_cand_recovery",
    )
    hidden = 1024
    rows = 1024
    torch.manual_seed(1902)
    rank8 = torch.randn((1, rows, hidden))
    rank7 = torch.randn((1, rows, hidden))
    results = []
    cases = (
        ("hook rank8->rank7 1024x1024", False, [(8, rank8), (7, rank7)]),
        ("spool rank8->rank7 1024x1024", True, [(8, rank8), (7, rank7)]),
    )
    for label, spool, batches in cases:
        if spool:
            width = 6
            b1 = {
                "router_input": rank8.reshape(rows, hidden),
                "candidate_indices": torch.full(
                    (rows, width), 9, dtype=torch.int64
                ),
                "candidate_score_gaps": torch.arange(
                    rows * width, dtype=torch.float32
                ).reshape(rows, width),
            }
            b1["candidate_indices"][:, 1] = 6
            b2 = {
                "router_input": rank7.reshape(rows, hidden),
                "candidate_indices": torch.full(
                    (rows, width), 9, dtype=torch.int64
                ),
                "candidate_score_gaps": torch.arange(
                    rows * width, dtype=torch.float32
                ).reshape(rows, width)
                * 0.5,
            }
            b2["candidate_indices"][:, 0] = 6
            batches = [b1, b2]
        base_harness = _RecoveryHarness(hidden, batches, spool=spool)
        cand_harness = _RecoveryHarness(hidden, batches, spool=spool)
        ignore = (rank8, rank7)
        base_peak = _cpu_peak(lambda: base_harness.run(base), ignore)
        cand_peak = _cpu_peak(lambda: cand_harness.run(cand), ignore)
        result = ab(
            lambda: base_harness.run(base),
            lambda: cand_harness.run(cand),
            rounds=args.rounds,
            iters=args.iters,
            warmup=1,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
        base_summary, base_hess = base_harness.run(base)
        cand_summary, cand_hess = cand_harness.run(cand)
        parity = (
            "bitwise"
            if base_summary == cand_summary
            and all(
                torch.equal(base_hess[name], cand_hess[name])
                for name in base_hess
            )
            else "MISMATCH"
        )
        print(
            f"{label:30} peak {base_peak:7.2f} -> {cand_peak:7.2f} MiB  "
            f"{format_result('', result).strip()}  parity {parity}"
        )
        results.append(
            {
                "case": label,
                "peak_before_mib": round(base_peak, 2),
                "peak_after_mib": round(cand_peak, 2),
                "latency": format_result("", result).strip(),
                "parity": parity,
            }
        )
    return results


def _frontier_compare(args):
    base = _load_module(
        args.baseline_root,
        "gptqmodel/utils/exl3_capture_frontier.py",
        "gptqmodel.utils._r18_frontier_base",
    )
    cand = _load_module(
        ".",
        "gptqmodel/utils/exl3_capture_frontier.py",
        "gptqmodel.utils._r18_frontier_cand",
    )
    subset = {
        "g": SimpleNamespace(
            full_name="model.layers.0.mlp.experts.7.gate_proj"
        ),
        "u": SimpleNamespace(
            full_name="model.layers.0.mlp.experts.7.up_proj"
        ),
    }
    family = {"source": {"revision": "bench"}}
    results = []
    for side in (2048, 4096):
        torch.manual_seed(1903)
        source_hessian = torch.randn((side, side))

        def commit(mod, store, source):
            descriptors = [
                mod.EXL3CaptureDescriptor(
                    module=named.full_name,
                    sample_count=32,
                    route_evidence={"schema": "bench", "expert": 7},
                )
                for named in subset.values()
            ]
            return store.commit_streaming(
                layer_index=0,
                subset_index=0,
                subset_total=1,
                subset=subset,
                descriptors=descriptors,
                hessian_loader=lambda _module, _source=source: _source.clone(),
            )

        def make_run(mod, source):
            def run():
                with tempfile.TemporaryDirectory() as root:
                    store = mod.EXL3CaptureFrontierStore(
                        Path(root) / "frontier", family_join=family
                    )
                    manifest = commit(mod, store, source)
                    payloads = sorted(store.root.rglob("*.safetensors"))
                    digest = hashlib.sha256(
                        payloads[0].read_bytes()
                    ).hexdigest()
                    return manifest, digest

            return run

        base_run = make_run(base, source_hessian)
        cand_run = make_run(cand, source_hessian)
        ignore = (source_hessian,)
        base_peak = _cpu_peak(lambda: base_run(), ignore)
        cand_peak = _cpu_peak(lambda: cand_run(), ignore)
        result = ab(
            base_run,
            cand_run,
            rounds=max(4, args.rounds - 2),
            iters=max(1, args.iters - 1),
            warmup=1,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
        base_manifest, base_digest = base_run()
        cand_manifest, cand_digest = cand_run()
        parity = (
            "bitwise"
            if base_manifest == cand_manifest and base_digest == cand_digest
            else "MISMATCH"
        )
        label = f"frontier pair {side}x{side}"
        print(
            f"{label:30} peak {base_peak:7.2f} -> {cand_peak:7.2f} MiB  "
            f"{format_result('', result).strip()}  parity {parity}"
        )
        results.append(
            {
                "case": label,
                "peak_before_mib": round(base_peak, 2),
                "peak_after_mib": round(cand_peak, 2),
                "latency": format_result("", result).strip(),
                "parity": parity,
            }
        )
        del source_hessian
        gc.collect()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--mode", choices=("all", "router", "recovery", "frontier"), default="all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        print(
            f"device={torch.cuda.get_device_name(device)} "
            f"torch={torch.__version__}"
        )
    rows = []
    if args.mode in ("all", "router"):
        rows.extend(_router_compare(args, torch.bfloat16))
    if args.mode in ("all", "recovery"):
        rows.extend(_recovery_compare(args))
    if args.mode in ("all", "frontier"):
        rows.extend(_frontier_compare(args))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
