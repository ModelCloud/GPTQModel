# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Warm BF16 distributed generation benchmark. Launch with torchrun, one process per GPU."""

import argparse
import json
import statistics
import time

import torch
import torch.distributed as dist

from gptqmodel import DistributedConfig, DtypeConfig, GPTQModel
from gptqmodel.models.execution import OptimizationConfig
from gptqmodel_torch.kv_policy import KVCacheConfig, SealKVConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sealkv", action="store_true")
    parser.add_argument("--check-eager", action="store_true", help="Compare against the same ranks and KV policy before fusion")
    defaults = {"dp": 1, "tp": 1, "pp": 1, "batch": 4, "prompt": 32768, "decode": 256, "runs": 3}
    for name, default in defaults.items():
        parser.add_argument(f"--{name}", type=int, default=default)
    args = parser.parse_args()
    if any(getattr(args, name) < 1 for name in defaults):
        parser.error("Sizes, lengths and run count must be positive")
    modes = tuple(DistributedConfig(mode=mode, size=size) for mode, size in (
        ("data", args.dp), ("tensor", args.tp), ("pipeline", args.pp),
    ))
    policy = OptimizationConfig(fusion=True, compile_decode=True, compile_prefill=True, backend="cudagraphs")
    kv = KVCacheConfig(backend="paged", tokens_per_page=4096, quantization=SealKVConfig()) if args.sealkv else None
    setup = time.perf_counter()
    with GPTQModel.load(args.model, distributed=modes, dtypes=DtypeConfig(compute=torch.bfloat16),
                        optimization=None if args.check_eager else policy, kv=kv) as engine:
        device = engine.context.device
        vocab = engine.model.config.get_text_config().vocab_size
        ids = torch.randint(3, min(vocab, 65530), (args.batch, args.prompt),
                            generator=torch.Generator().manual_seed(42)).to(device)
        reference = None
        if args.check_eager:
            from gptqmodel.distributed.optimization import configure_stage

            torch.cuda.synchronize(device)
            check_start = time.perf_counter()
            reference = engine.generate(ids, max_new_tokens=args.decode).cpu()
            setup += time.perf_counter() - check_start
            configure_stage(engine.stage, policy, engine.context)
        engine.generate(ids, max_new_tokens=3)
        engine.generate(ids, max_new_tokens=1)
        torch.cuda.synchronize(device)
        setup = time.perf_counter() - setup
        workspaces = {route.workspace for index in engine.stage.layer_range
                      for route in engine.stage.decoder.layers[index].mlp.forward.routes.values()}
        captures = sum(w.captures for w in workspaces)
        before = sum(w.replays for w in workspaces)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(args.decode + 1)]
        sample = engine.sample

        def timed_sample(*inputs, **kwargs):
            token = sample(*inputs, **kwargs)
            next(marks).record()
            return token

        # Observe the end of each token broadcast without synchronizing the decode loop.
        engine.sample = timed_sample
        times, first, intervals = [], [], []
        peak = reserved = 0
        mismatches = []
        for _ in range(args.runs):
            if dist.is_initialized():
                dist.barrier()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            marks = iter(events)
            start = time.perf_counter()
            next(marks).record()
            result = engine.generate(ids, max_new_tokens=args.decode)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            if engine.context.topology.dp_rank < args.batch:
                steps = [events[0].elapsed_time(event) for event in events[1:]]
            else:
                steps = [0.] * args.decode
            stats = torch.tensor([elapsed, torch.cuda.max_memory_allocated(device),
                                  torch.cuda.max_memory_reserved(device), setup, *steps], dtype=torch.float64, device=device)
            if dist.is_initialized():
                dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            elapsed, allocated, cached, setup, *steps = stats.tolist()
            if reference is not None:
                mismatches.append(int((result.cpu() != reference).sum()))
            del result
            times.append(elapsed)
            first.append(steps[0])
            intervals.extend(b - a for a, b in zip(steps, steps[1:]))
            peak = max(peak, int(allocated))
            reserved = max(reserved, int(cached))
        if engine.context.topology.rank == 0:
            median = statistics.median(times)
            summary = {
                **vars(args),
                "setup_and_warmup_seconds": setup,
                "request_seconds": times,
                "max_rank_allocated_bytes": peak,
                "max_rank_reserved_bytes": reserved,
                "rank0_initial_captures": captures,
                "rank0_recaptures": sum(w.captures for w in workspaces) - captures,
                "rank0_replays": sum(w.replays for w in workspaces) - before,
                "request_output_tokens_s": args.batch * args.decode / median,
                "ttft_ms": statistics.median(first),
                "prefill_tokens_s": 1000 * args.batch * args.prompt / statistics.median(first),
            }
            if reference is not None:
                summary["eager_token_mismatches"] = mismatches
            if intervals:
                summary.update(inter_token_ms_p50=statistics.median(intervals),
                               inter_token_ms_p95=sorted(intervals)[int(0.95 * (len(intervals) - 1))],
                               decode_tokens_s=1000 * args.batch / statistics.mean(intervals))
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
