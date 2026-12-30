# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Grouped EXL3 MoE expert kernels and codebook decode drop-ins.

Oracle: ``reconstruct_exl3_tensors`` dense weights with fp32 matmuls. Gate:
operator rel-L2 <= 2e-3 for the decode (stream-K GEMV) and prefill (grouped
tensor-core GEMM) kernels on every K in {2, 3} x {3inst, mcg, mul1} variant.

Set ``GPTQMODEL_EXL3_MOE_FIXTURES`` to a directory of ``k{K}_{codebook}.safetensors``
files holding real quantized expert projections (keys
``<expert>.{gate,up,down}.{trellis,suh,svh,mcg,mul1}``) to also run the gate on
real weights.
"""

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.exllamav3 import ext
from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3
from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
from tests.test_exllamav3_torch_padding import _oracle_inner


pytestmark = pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 0),
    reason="requires NVIDIA SM80 or newer",
)

VARIANTS = [(k, cb) for k in (2, 3) for cb in ("3inst", "mcg", "mul1")]
GATE = 2e-3
LIMIT = 10.0
BOUND = 150.0


def _device():
    return torch.device("cuda", torch.cuda.current_device())


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _projection(k, n, bits, codebook, gen, device):
    trellis = torch.randint(-32768, 32768, (k // 16, n // 16, 16 * bits), dtype=torch.int16,
                            device=device, generator=gen)

    def sign(m):
        return torch.where(torch.rand(m, device=device, generator=gen) < 0.5, -1.0, 1.0)

    # Real experts carry the global weight scale in suh (|suh| ~ 0.02).
    tensors = {"trellis": trellis, "suh": (sign(k) * 0.02).half(), "svh": (sign(n) * 0.5).half()}
    if codebook != "3inst":
        tensors[codebook] = torch.tensor(1, dtype=torch.int32, device=device)
    return tensors


def _linear(tensors):
    k, n = tensors["suh"].numel(), tensors["svh"].numel()
    return LinearEXL3(None, k, n, suh=tensors["suh"], svh=tensors["svh"], trellis=tensors["trellis"],
                      mcg=tensors.get("mcg"), mul1=tensors.get("mul1"), out_dtype=torch.half)


def _synthetic(bits, codebook, *, experts=8, hidden=512, intermediate=256):
    device = _device()
    gen = torch.Generator(device=device).manual_seed(1000 * bits + len(codebook))
    banks = []
    for _ in range(experts):
        banks.append({p: _projection(k, n, bits, codebook, gen, device)
                      for p, (k, n) in (("gate", (hidden, intermediate)), ("up", (hidden, intermediate)),
                                        ("down", (intermediate, hidden)))})
    return banks


def _real(bits, codebook):
    root = os.environ.get("GPTQMODEL_EXL3_MOE_FIXTURES")
    path = Path(root or "") / f"k{bits}_{codebook}.safetensors"
    if not root or not path.is_file():
        pytest.skip("set GPTQMODEL_EXL3_MOE_FIXTURES to run the real-weight gate")
    from safetensors.torch import load_file

    device = _device()
    flat = load_file(str(path))
    names = sorted({key.rsplit(".", 2)[0] for key in flat if key.endswith(".trellis")})
    leaves = ("trellis", "suh", "svh", "mcg", "mul1")
    return [{p: {leaf: flat[f"{name}.{p}.{leaf}"].to(device) for leaf in leaves if f"{name}.{p}.{leaf}" in flat}
             for p in ("gate", "up", "down")} for name in names]


def _prepare(banks, experts):
    from gptqmodel.exllamav3.moe_grouped import build_grouped_experts

    device = _device()
    # Tile the distinct experts to the requested count; repeated experts share storage.
    mods = [{p: _linear(t) for p, t in bank.items()} for bank in banks]
    dense = [{p: reconstruct_exl3_tensors(t, device=device).float() for p, t in bank.items()} for bank in banks]
    sel = [mods[e % len(mods)] for e in range(experts)]
    table = build_grouped_experts([m["gate"] for m in sel], [m["up"] for m in sel], [m["down"] for m in sel], device)
    assert table is not None
    return table, (lambda e: dense[e % len(dense)]), mods


def _routes(tokens, experts, topk, seed):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.randperm(experts, generator=gen)[:topk] for _ in range(tokens)])
    w = torch.rand(tokens, topk, generator=gen) + 0.1
    w = w / w.sum(1, keepdim=True) * 1.5
    return idx.to(_device()), w.float().to(_device())


def _operator_cases(table, dense_of, experts, hidden):
    from gptqmodel.exllamav3.moe_grouped import grouped_experts_probe

    device = _device()
    topk = 6
    cases = [(1, 1, False), (4, 1, False), (4, 1, True), (10, 1, False), (4, 2, False), (96, 2, False)]
    for tokens, mode, exact in cases:
        torch.manual_seed(tokens)
        x = torch.randn(tokens, hidden, device=device).bfloat16()
        idx, _ = _routes(tokens, experts, topk, tokens)
        h = (torch.randn(tokens * topk, table.intermediate, device=device) * 2).bfloat16()
        gu, y = grouped_experts_probe(table, x, idx, h, activation_bound=BOUND, exact=exact, mode=mode)
        flat = idx.reshape(-1).tolist()
        gu_ref = torch.stack([torch.cat([x[p // topk].float() @ dense_of(e)["gate"],
                                         x[p // topk].float() @ dense_of(e)["up"]]) for p, e in enumerate(flat)])
        y_ref = torch.stack([h[p].float() @ dense_of(e)["down"] for p, e in enumerate(flat)])
        yield (tokens, mode, exact), _rel(gu, gu_ref), _rel(y, y_ref)


@pytest.mark.parametrize("bits,codebook", VARIANTS)
def test_grouped_operator_gate_synthetic(bits, codebook):
    experts = 16
    table, dense_of, _ = _prepare(_synthetic(bits, codebook), experts)
    for case, gate_up, down in _operator_cases(table, dense_of, experts, table.hidden):
        assert gate_up <= GATE and down <= GATE, (case, gate_up, down)


@pytest.mark.parametrize("bits,codebook", VARIANTS)
def test_grouped_operator_gate_real_weights(bits, codebook):
    experts = 64
    table, dense_of, _ = _prepare(_real(bits, codebook), experts)
    for case, gate_up, down in _operator_cases(table, dense_of, experts, table.hidden):
        assert gate_up <= GATE and down <= GATE, (case, gate_up, down)


def _reference_stage(x, idx, w, dense_of):
    """Per-expert loop with BF16 projection outputs, fp32 sum in ascending expert order."""
    xf = x.float()
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in idx.unique(sorted=True).tolist():
        rows, slots = torch.where(idx == e)
        d = dense_of(e)
        g = (xf[rows] @ d["gate"]).bfloat16().float().clamp(max=LIMIT)
        u = (xf[rows] @ d["up"]).bfloat16().float().clamp(-LIMIT, LIMIT)
        h = (F.silu(g) * u * w[rows, slots].unsqueeze(-1)).bfloat16()
        out.index_add_(0, rows, (h.float() @ d["down"]).bfloat16().float())
    return out


@pytest.mark.parametrize("bits,codebook", [(2, "mcg"), (3, "mul1"), (2, "3inst")])
def test_grouped_forward_matches_expert_loop(bits, codebook):
    from gptqmodel.exllamav3.moe_grouped import grouped_experts_forward

    experts = 16
    table, dense_of, _ = _prepare(_synthetic(bits, codebook), experts)
    device = _device()
    for tokens in (1, 3, 4, 40):
        torch.manual_seed(tokens)
        x = torch.randn(tokens, table.hidden, device=device).bfloat16()
        idx, w = _routes(tokens, experts, 6, tokens)
        ref = _reference_stage(x, idx, w, dense_of)
        for exact in (False, True):
            y = grouped_experts_forward(table, x, idx, w, limit=LIMIT, activation_bound=BOUND, exact=exact)
            assert y is not None
            # BF16 rounding of the projection outputs dominates: a 1-ulp flip of a few
            # rounded values moves the stage by ~1e-3.
            assert _rel(y, ref) <= 1e-2, (tokens, exact, _rel(y, ref))
        # Deterministic: stream-K partial sums are reduced in a fixed order.
        again = grouped_experts_forward(table, x, idx, w, limit=LIMIT, activation_bound=BOUND)
        assert torch.equal(again, grouped_experts_forward(table, x, idx, w, limit=LIMIT, activation_bound=BOUND))


def test_grouped_decode_graph_capture():
    from gptqmodel.exllamav3.moe_grouped import grouped_experts_forward

    experts = 16
    table, _, _ = _prepare(_synthetic(2, "mcg"), experts)
    device = _device()
    x = torch.randn(2, table.hidden, device=device).bfloat16()
    idx, w = _routes(2, experts, 6, 7)
    eager = grouped_experts_forward(table, x, idx, w, limit=LIMIT, activation_bound=BOUND)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        grouped_experts_forward(table, x, idx, w, limit=LIMIT, activation_bound=BOUND)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = grouped_experts_forward(table, x, idx, w, limit=LIMIT, activation_bound=BOUND)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


def _peak_mib(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20, out


def test_grouped_prefill_bounds_rotated_scratch():
    """Large prefill chunks the rotated gate/up/down inputs without changing output."""
    from gptqmodel.exllamav3.moe_grouped import build_grouped_experts, grouped_experts_forward

    device = _device()
    hidden, intermediate, experts = 2048, 2048, 8
    generator = torch.Generator(device=device).manual_seed(441)
    gate = _linear(_projection(hidden, intermediate, 2, "mul1", generator, device))
    up = _linear(_projection(hidden, intermediate, 2, "mul1", generator, device))
    down = _linear(_projection(intermediate, hidden, 2, "mul1", generator, device))
    table = build_grouped_experts([gate] * experts, [up] * experts, [down] * experts, device)
    assert table is not None

    tokens, topk = 2048, 8
    torch.manual_seed(442)
    x = (torch.randn(tokens, hidden, device=device) * 0.1).bfloat16()
    idx, w = _routes(tokens, experts, topk, 442)

    def run(xx, ii, ww):
        return grouped_experts_forward(table, xx, ii, ww, limit=LIMIT, activation_bound=BOUND)

    peak_mib, out = _peak_mib(lambda: run(x, idx, w))
    # Untiled rotated inputs hold three full routed-pair planes: 192 MiB at
    # these shapes, plus 64 MiB BF16 down staging and 16 MiB FP32 output.
    # Wave-aligned chunks cap the three rotated planes at ~64 MiB.
    assert peak_mib < 200.0, f"grouped prefill kept full routed scratch: {peak_mib:.1f} MiB"

    # Deterministic and independent of the chunk/group boundary and token batch.
    assert torch.equal(out, run(x, idx, w))
    assert torch.equal(out[:128], run(x[:128], idx[:128], w[:128]))

    # The chunked launch loop stays CUDA Graph capture and replay safe.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            run(x, idx, w)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(x, idx, w)
    changed = (torch.randn(tokens, hidden, device=device) * 0.1).bfloat16()
    x.copy_(changed)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, run(x, idx, w))


def test_build_rejects_mixed_codebooks():
    from gptqmodel.exllamav3.moe_grouped import build_grouped_experts

    device = _device()
    a = _synthetic(2, "mcg", experts=1)[0]
    b = _synthetic(2, "mul1", experts=1)[0]
    mods = [{p: _linear(t) for p, t in bank.items()} for bank in (a, b)]
    assert build_grouped_experts([m["gate"] for m in mods], [m["up"] for m in mods],
                                 [m["down"] for m in mods], device) is None


@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_codebook_decode_bitwise(bits, codebook):
    """The IDP4A / swizzled-HADD2 codebook decoders are bit-identical to the reference decode."""
    device = _device()
    gen = torch.Generator(device=device).manual_seed(bits)
    # 32 x 32 tiles x 256 states cover the 16-bit state space many times over.
    packed = torch.randint(-32768, 32768, (32, 32, 16 * bits), dtype=torch.int16, device=device, generator=gen)
    w = torch.empty((32 * 16, 32 * 16), device=device, dtype=torch.float16)
    ext.exllamav3_ext.reconstruct(w, packed, bits, codebook == "mcg", codebook == "mul1")
    tensors = {"trellis": packed}
    if codebook != "3inst":
        tensors[codebook] = True
    expected = _oracle_inner(tensors).half().to(device)
    assert torch.equal(w.view(torch.int16), expected.view(torch.int16))
