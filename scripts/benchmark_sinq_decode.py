#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure single-token decode and prefill latency for a saved SINQ checkpoint.

Load one GPT-QModel SINQ checkpoint, warm up, and time a one-token decode and
a fixed-length prefill on the same device. Run it on two revisions with the
same checkpoint to compare the same backend.
"""

from __future__ import annotations

import argparse
import json

import torch

from gptqmodel import GPTQModel


def _time_forward(model, input_ids, warmup, iters):
    with torch.inference_mode():
        for _ in range(warmup):
            model(input_ids)
        torch.cuda.synchronize(input_ids.device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            model(input_ids)
        end.record()
        end.synchronize()
    return start.elapsed_time(end) / iters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="Local path or Hub id of a saved SINQ checkpoint",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--decode-iters", type=int, default=50)
    parser.add_argument("--prefill-seqlen", type=int, default=512)
    parser.add_argument("--prefill-iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    torch.cuda.set_device(device)
    dtype = getattr(torch, args.dtype)
    holder = GPTQModel.load(args.model, dtype=dtype, device=device)
    model = holder.model.eval()
    vocab_size = int(getattr(model.config, "vocab_size", 1000))
    limit = min(1000, max(1, vocab_size))
    decode_ids = torch.randint(0, limit, (1, 1), device=device)
    prefill_ids = torch.randint(0, limit, (1, args.prefill_seqlen), device=device)

    decode_ms = _time_forward(model, decode_ids, 5, args.decode_iters)
    prefill_ms = _time_forward(model, prefill_ids, 2, args.prefill_iters)
    print(
        json.dumps(
            {
                "model": args.model,
                "dtype": args.dtype,
                "decode_ms": round(decode_ms, 3),
                "prefill_ms": round(prefill_ms, 3),
                "prefill_seqlen": args.prefill_seqlen,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
