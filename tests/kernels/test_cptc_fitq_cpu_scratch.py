# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded CPU and Python scratch for CPTC and FITQ encoding/inference."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import weakref
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.quantization.cptc import CPTCSpec, viterbi_encode


MIB = 1024 * 1024
ROOT = Path(__file__).resolve().parents[2]


class _LiveBytesProbe(TorchDispatchMode):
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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _live(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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
        self.peak = max(self.peak, self._live())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="VmHWM sampling requires Linux /proc")
def test_fitq_cpu_encoder_workspace_is_bounded():
    script = textwrap.dedent(
        """
        import torch
        from gptqmodel.quantization import fitq_codec as codec
        from gptqmodel.utils.fitq_cpu import cpu_ops

        def hwm():
            with open("/proc/self/status", encoding="ascii") as status:
                for line in status:
                    if line.startswith("VmHWM:"):
                        return int(line.split()[1]) * 1024
            raise RuntimeError("VmHWM missing")

        ops = cpu_ops()
        if ops is None:
            print("SKIP")
            raise SystemExit(0)
        torch.set_num_threads(64)
        code = codec.get_code("t4")
        targets = torch.randn(128, 256)
        before = hwm()
        ops.encode(
            targets, code.L, code.trellis_kS, 1, code.sc, code.delta, code.f_bits,
            1024, 16, 16, -1,
        )
        print(f"PEAK_MIB={(hwm() - before) / 2**20:.3f}")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    if "SKIP" in completed.stdout:
        pytest.skip("FITQ CPU encoder cannot be built here")
    line = next(line for line in completed.stdout.splitlines() if line.startswith("PEAK_MIB="))
    peak_mib = float(line.split("=", 1)[1])
    # The old per-worker vector held one StepCtx per step: 64 x 1.3 KiB
    # times 64 workers = 5.3 MiB of step tables on top of the beam state.
    assert peak_mib < 25, f"FITQ CPU encoder workspace held {peak_mib:.1f} MiB"


def test_fitq_reference_encoder_bounds_ring_scratch():
    code = codec.get_code("t4")
    generator = torch.Generator().manual_seed(7301)
    targets = torch.randn(16, 256, generator=generator)

    probe = _LiveBytesProbe(ignore=(targets,))
    with probe:
        words, q = codec.encode_rings_reference(targets, code, keep=256, warmup_steps=4)

    # The unchunked encoder evaluates all 16 rings at once (~160 MiB);
    # the 128 MiB budget splits them into two chunks (~100 MiB peak).
    assert probe.peak < 120 * MIB, f"FITQ reference encoder held {probe.peak / MIB:.1f} MiB"
    left = codec.encode_rings_reference(targets[:8], code, keep=256, warmup_steps=4)
    right = codec.encode_rings_reference(targets[8:], code, keep=256, warmup_steps=4)
    assert torch.equal(words, torch.cat((left[0], right[0])))
    assert torch.equal(q, torch.cat((left[1], right[1])))


def test_fitq_rotation_does_not_clone_owned_planes():
    rows = columns = 1024
    weight = torch.randn(rows, columns, generator=torch.Generator().manual_seed(7311))
    sign_in = codec.random_signs(columns, 11)
    sign_out = codec.random_signs(rows, 17)

    forward = _LiveBytesProbe(ignore=(weight, sign_in, sign_out))
    with forward:
        rotated = codec.to_rotated_basis(weight, sign_in, 1024, sign_out, 128)
    # One rotated matrix plus one owned sign/butterfly copy is 8 MiB; the old
    # path held both an input and clone copy for each of the two rotations.
    assert forward.peak < 11 * MIB, f"FITQ forward rotation held {forward.peak / MIB:.1f} MiB"

    inverse = _LiveBytesProbe(ignore=(rotated, sign_in, sign_out))
    with inverse:
        restored = codec.from_rotated_basis(rotated, sign_in, 1024, sign_out, 128)
    assert inverse.peak < 11 * MIB, f"FITQ inverse rotation held {inverse.peak / MIB:.1f} MiB"
    torch.testing.assert_close(restored, weight, rtol=1e-5, atol=1e-5)


def test_cptc_argmin_encoder_batches_against_scratch_budget():
    spec = CPTCSpec(bits=6, trellis_depth=6, table_q=6, block_size=256)
    generator = torch.Generator().manual_seed(7317)
    blocks = torch.randn(4096, 256, generator=generator)
    decoded = torch.randn(64, generator=generator)

    probe = _LiveBytesProbe(ignore=(blocks, decoded))
    with probe:
        path = viterbi_encode(blocks, decoded, spec, native=None)

    # The old depth==bits path ignored the 128 MiB budget and allocated a
    # 4096 x 256 x 64 FP32 error tensor (256 MiB).
    assert probe.peak < 160 * MIB, f"CPTC argmin encoder held {probe.peak / MIB:.1f} MiB"
    expected = torch.cat([(chunk[:, :, None] - decoded).abs().argmin(dim=-1).int() for chunk in blocks.split(512)])
    assert torch.equal(path, expected)
