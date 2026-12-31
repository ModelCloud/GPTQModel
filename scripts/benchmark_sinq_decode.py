#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Compare SINQ and RTN greedy-decode latency on the same model and backend.

Builds one SINQ checkpoint and one asymmetric RTN checkpoint from the same
model, runs the same greedy decode, and reports the median wall time, tokens
per second and the SINQ/RTN ratio. A ratio at or below 1.0 means SINQ decode is
not slower than RTN on that backend.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from gptqmodel import DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.quantization import RTNConfig, SINQConfig
from gptqmodel_torch.tokenization._framework import load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--prompt", default="The capital of France is")
    return parser.parse_args()


def build(model_id: str, config, device: str, dtype: torch.dtype) -> GPTQModel:
    model = GPTQModel.load(
        model_id,
        quantization=config,
        backend="gptq_torch",
        placement=PlacementConfig(device=device),
        dtypes=DtypeConfig.from_compute(dtype),
    )
    model.quantize()
    model.model.to(device)
    model.model.eval()
    return model


def bench(model: GPTQModel, tokenizer, args: argparse.Namespace) -> float:
    inputs = tokenizer(args.prompt, return_tensors="pt").to(args.device)
    pad_token_id = tokenizer.eos_token_id

    def run():
        with torch.inference_mode():
            return model.model.generate(
                **inputs,
                max_new_tokens=args.tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
            )

    with torch.inference_mode():
        for _ in range(args.warmup):
            run()
        torch.cuda.synchronize(args.device)
        times = []
        for _ in range(args.repeats):
            torch.cuda.synchronize(args.device)
            start = time.perf_counter()
            run()
            torch.cuda.synchronize(args.device)
            times.append(time.perf_counter() - start)
    return statistics.median(times)


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    tokenizer = load_tokenizer(args.model)

    sinq = build(
        args.model,
        SINQConfig(bits=args.bits, group_size=args.group_size, offload=OffloadConfig(enabled=False)),
        args.device,
        dtype,
    )
    rtn = build(
        args.model,
        RTNConfig(
            bits=args.bits,
            group_size=args.group_size,
            sym=False,
            desc_act=False,
            offload=OffloadConfig(enabled=False),
        ),
        args.device,
        dtype,
    )

    sinq_s = bench(sinq, tokenizer, args)
    rtn_s = bench(rtn, tokenizer, args)
    print(
        f"model={args.model} bits={args.bits} group_size={args.group_size} "
        f"dtype={args.dtype} tokens={args.tokens} repeats={args.repeats}"
    )
    print(
        f"sinq={sinq_s:.3f}s ({args.tokens / sinq_s:.2f} tok/s) "
        f"rtn={rtn_s:.3f}s ({args.tokens / rtn_s:.2f} tok/s) "
        f"ratio={sinq_s / rtn_s:.3f}"
    )


if __name__ == "__main__":
    main()
