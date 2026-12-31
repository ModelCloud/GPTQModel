# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare the standalone CUDA and persistent SealKV encoders on identical rows."""

import argparse
from statistics import median
from unittest.mock import patch

import torch

from gptqmodel.utils import sealkv_cuda, sealkv_trellis
from gptqmodel_torch.kv_codec import _codec_tables


def compare(rows, bits, book):
    count = len(rows)
    times = {"native": [], "persistent": []}
    reference = None
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for iteration in range(13):
        order = ("native", "persistent")
        for name in (order if iteration % 2 == 0 else reversed(order)):
            bounds = (1, count) if name == "native" else (1, 0)
            with patch.object(sealkv_trellis, "_native_encode_range", lambda *_: bounds):
                start.record()
                for _ in range(4):
                    result = sealkv_trellis.encode(rows, bits, book)
                end.record()
                end.synchronize()
            if iteration == 0:
                if reference is None:
                    reference = result
                elif not torch.equal(reference, result):
                    raise AssertionError(f"Packed bytes differ for {rows.shape} at {bits} bits")
            if iteration >= 4:
                times[name].append(start.elapsed_time(end) * 1000 / 4)
    return median(times["native"]), median(times["persistent"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(8, 16, 32, 64, 128, 256), required=True)
    parser.add_argument("--bits", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if min(args.rows) < 1:
        parser.error("row counts must be positive")
    if not torch.cuda.is_available() or sealkv_trellis.driver is None:
        parser.error("requires NVIDIA CUDA and CUDA bindings")
    book = _codec_tables(args.width, 0, "cptc")[1].cuda()
    if not sealkv_cuda.supported(book.new_empty(args.width)):
        parser.error("requires SM80+ and Triton for the persistent encoder")
    torch.manual_seed(2)
    print("rows native_us persistent_us speedup")
    for count in args.rows:
        rows = torch.randn(count, args.width, device="cuda")
        native, persistent = compare(rows, args.bits, book)
        print(f"{count} {native:.2f} {persistent:.2f} {persistent / native:.3f}x")


if __name__ == "__main__":
    main()
