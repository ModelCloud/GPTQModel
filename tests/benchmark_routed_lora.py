# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure routed Klear MLP execution including router, shared expert and output mix."""

import argparse
import json
import statistics
import time

import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, QuantizeConfig
from tests.test_klear_local_port import KlearMoeForCausalLM, KlearQModel, tiny_config


def build(device):
    torch.manual_seed(901)
    model = KlearMoeForCausalLM(tiny_config(
        num_hidden_layers=1, hidden_size=2048, moe_intermediate_size=768, num_experts=8,
        num_experts_per_tok=2, decoder_sparse_step=1, num_attention_heads=16,
    )).eval().to(device=device, dtype=torch.float16)
    mlp = model.model.layers[0].mlp
    for expert in mlp.experts:
        for name in ("gate", "up"):
            module = TorchLinear(
                bits=4, group_size=128, sym=True, desc_act=False, in_features=2048, out_features=768,
                bias=False, dtype=torch.float16, format=FORMAT.GPTQ_V2,
            ).to(device).eval()
            module.qweight.random_(-(2**31), 2**31)
            module.qzeros.fill_(-2004318072)  # 0x88888888
            module.scales.fill_(1 / 512)
            module._init_wf_unsqueeze_buffers()
            module.adapter = Lora(
                rank=16,
                lora_A=torch.randn(2048, 16, dtype=torch.float16, device=device) / 128,
                lora_B=torch.randn(16, 768, dtype=torch.float16, device=device) / 128,
            )
            setattr(expert, name, module)
    wrapper = KlearQModel(model, quantized=True, quantize_config=QuantizeConfig(bits=4, group_size=128, sym=True))
    return wrapper, mlp


def measure(wrapper, mlp, x, iterations):
    samples = {"direct": [], "fused": []}
    peaks = {}
    calls = {}
    errors = []
    reference = mlp(x)[0].float()
    for name in ("direct", "fused", "fused", "direct") * 2:
        plan = wrapper.fuse(name == "fused", overrides={"expert_gate_up": True})
        if plan is not None and len(plan.groups) != len(mlp.experts):
            raise RuntimeError(plan.render())
        output = mlp(x)[0].float()
        torch.testing.assert_close(output, reference, atol=1e-3, rtol=1e-2)
        errors.append((output - reference).abs().max().item())
        del output
        if plan is not None:
            calls = {g.decision.parent: g.calls for g in plan.groups}
            if not any(calls.values()):
                raise RuntimeError("Routed execution fell back")
        for _ in range(5):
            mlp(x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
            torch.cuda.reset_peak_memory_stats(x.device)
            initial = torch.cuda.memory_allocated(x.device)
        start = time.perf_counter()
        for _ in range(iterations):
            mlp(x)
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        samples[name].append((time.perf_counter() - start) * 1e6 / iterations)
        if x.is_cuda:
            peak = torch.cuda.max_memory_allocated(x.device) - initial
            peaks[name] = max(peaks.get(name, 0), peak)
    print(json.dumps({
        "device": str(x.device), "rows": x.shape[0], "active_experts": sum(bool(v) for v in calls.values()),
        "max_abs_error": max(errors), "median_us": {k: statistics.median(v) for k, v in samples.items()},
        "peak_extra_bytes": peaks,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    torch.set_num_threads(1)
    with torch.no_grad():
        wrapper, mlp = build(torch.device(args.device))
        for rows in (1, 512):
            measure(wrapper, mlp, torch.randn(rows, 2048, dtype=torch.float16, device=args.device), args.iterations)
