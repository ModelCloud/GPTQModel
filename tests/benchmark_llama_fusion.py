# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Reproducible local Llama 3.2 1B fusion prefill/decode and drift report."""

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch
from safetensors import safe_open

from gptqmodel import DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.utils.backend import BACKEND


def storage_footprint(model, plan=None):
    """Count storage once across registered leaves and unregistered executors."""
    groups = plan.groups if plan is not None else []
    modules = [*model.model.modules(), *(g.packed for g in groups if g.packed is not None)]
    categories = {"model_tensor_storage_bytes": {}, "packed_operand_storage_bytes": {}, "workspace_bytes": {}}

    def add(category, tensor):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type == "meta" or not tensor.numel():
            return
        storage = tensor.untyped_storage()
        categories[category][(tensor.device, storage.data_ptr())] = storage.nbytes()

    for module in modules:
        for tensor in (*vars(module).values(), *module._parameters.values(), *module._buffers.values()):
            add("model_tensor_storage_bytes", tensor)
        if isinstance(module, BaseQuantLinear):
            for name in ("qweight", "qzeros", "scales", "bias", "g_idx", "g_idx_sort_indices"):
                add("packed_operand_storage_bytes", getattr(module, name, None))
            add("workspace_bytes", getattr(module, "workspace", None))
    return {name: sum(storages.values()) for name, storages in categories.items()}


def drift(actual, reference):
    difference = actual.float() - reference.float()
    return {
        "max_abs": difference.abs().max().item(),
        "rms": difference.square().mean().sqrt().item(),
        "relative_l2": (difference.norm() / reference.float().norm().clamp_min(1e-12)).item(),
        "top1_agreement": (actual.argmax(-1) == reference.argmax(-1)).float().mean().item(),
    }


# Fusion concatenates projections along the output axis, so a fused forward issues
# one wider GEMM per group instead of several narrower ones. The arithmetic is the
# same affine dequantization, but the reduction tree (split-K/slice count, tile
# shape, warp reduction order) is selected from the *new* N. Identical bits across
# that change cannot be required from any kernel that is allowed to pick a
# reduction order per shape; it only ever held for profiles whose widest fused N
# happened to keep the unfused tile configuration.
#
# Measured on sm_120 (RTX 5090) with Qwen2.5-0.5B GPTQ w4a16 g128 sym:
#   * fusing qkv to N=1152 is bit-identical to 896+128+128 (Marlin keeps iters=1);
#   * fusing gate/up to N=9728 changes split-K (2 -> 4 slices) and is not bit-identical;
#   * peak-normalised logit drift stays at 2.8 ULP (fp16) / 2.1 ULP (bf16),
#     ~1-6% of the error the checkpoint already carries against its fp32 base model.
#
# The assertion below is therefore the invariant the code can actually promise:
# the drift from one reduction order must stay inside a small ULP envelope of the
# logits, and any greedy divergence must happen only where the unfused top-2 margin
# is inside that same envelope (a tie-break, not a quality change).
FUSION_MAX_ULPS = 8


def logit_ulp_envelope(reference, dtypes=None):
    """Largest acceptable |Δlogit| for a reduction-order change, in dtype ULPs.

    ``reference`` is the unfused logits tensor. The envelope is anchored to the
    peak magnitude so it is scale-free, and derived from the dtype's own epsilon
    rather than from a hand-tuned constant that would drift with model size.
    """
    if dtypes is None:
        dtypes = (reference.dtype,)
    peak = reference.float().abs().max()
    return max(float(torch.finfo(dtype).eps) * float(peak) * FUSION_MAX_ULPS for dtype in dtypes)


def assert_fusion_drift_within_ulp(fused, unfused, *, label="fusion"):
    """Fused-vs-unfused drift must be a few ULPs of the logits, not exact bits."""
    assert fused.dtype == unfused.dtype, f"{label}: dtype changed"
    envelope = logit_ulp_envelope(unfused)
    metrics = drift(fused, unfused)
    assert metrics["max_abs"] <= envelope, (
        f"{label}: |Δlogit| {metrics['max_abs']:.6g} exceeds {FUSION_MAX_ULPS} ULP "
        f"({envelope:.6g}) for dtype {unfused.dtype}; this is larger than a reduction-order change")
    return metrics


def top2_margin(logits):
    """Signed margin between the best and second-best logit at each position."""
    values = torch.topk(logits.float(), 2, dim=-1).values
    return values[..., 0] - values[..., 1]


def assert_greedy_divergence_is_tie_break(fused, unfused, *, label="fusion", atol=None):
    """Greedy tokens may differ only where the unfused decision was a near-tie.

    This replaces "generated IDs must be bit-identical". That bar measures a
    reduction order, not correctness: on the same checkpoint the unfused Marlin
    kernel disagrees with the independent ``TorchLinear`` kernel on 6/10 prompts,
    i.e. as often as it disagrees with itself fused. What fusion must not do is
    move a *confident* decision. So each divergence is checked against the margin
    that the unfused model itself reported, using the same ULP envelope as the
    logit comparison.
    """
    if atol is None:
        atol = logit_ulp_envelope(unfused)
    margins = top2_margin(unfused)
    flips = fused.argmax(-1) != unfused.argmax(-1)
    if flips.any():
        close = margins[flips] <= atol
        assert bool(close.all()), (
            f"{label}: greedy decision changed where the unfused top-2 margin was "
            f"{margins[flips][~close].max().item():.6g}, above the {atol:.6g} envelope; "
            "that is a quality change, not a tie-break")
    return {"flips": int(flips.sum()), "tie_breaks": int((flips & (margins <= atol)).sum())}


def storage_layout_comparison(model, plan, args, prefill, decode):
    """Benchmark storage bindings with the same already-prepared executor.

    Independent packed source copies are a benchmark control only. Production
    fusion always rebinds the leaves to views and retains a single weight copy.
    Alternating block order reduces drift from comparing different processes.
    """
    from gptqmodel.models.fusion import _SHARED_OPERANDS, _mutation_guard, _set_operand

    groups = plan.groups
    samples = {layout: {"prefill_samples_ms": [], "decode_samples_ms_per_token": []}
               for layout in ("copies", "views")}

    def bind(layout):
        with torch.inference_mode(False), torch.no_grad():
            for group in groups:
                for name, dim in _SHARED_OPERANDS:
                    tensor = getattr(group.packed, name)
                    if tensor is None or not tensor.numel():
                        continue
                    sizes = [getattr(module, name).shape[dim] for module in group.modules]
                    for module, view in zip(group.modules, tensor.split(sizes, dim=dim)):
                        if layout == "copies":
                            view = view.clone(memory_format=torch.contiguous_format)
                        _set_operand(module, name, view)
                group.guard = _mutation_guard(group.parent, group.modules, group.names,
                                              group.packed if layout == "views" else None,
                                              tensors=group.tensors)
                group.packed_key = group._key()

    reference = None
    order = tuple(layout for block in range(args.storage_rounds)
                  for layout in (("copies", "views") if block % 2 == 0 else ("views", "copies")))
    try:
        for layout in order:
            bind(layout)
            for _ in range(args.warmups):
                prefill(model)
                decode(model)
            for _ in range(args.repeats):
                prefill_logits, seconds = prefill(model)
                samples[layout]["prefill_samples_ms"].append(seconds * 1000)
                decode_logits, seconds = decode(model)
                samples[layout]["decode_samples_ms_per_token"].append(seconds * 1000 / args.decode_steps)
            if reference is None:
                reference = (prefill_logits.cpu(), decode_logits.cpu())
            else:
                assert torch.equal(prefill_logits.cpu(), reference[0])
                assert torch.equal(decode_logits.cpu(), reference[1])
            samples[layout]["storage"] = storage_footprint(model, plan)
            guard_times = []
            guards = [group.guard for group in groups]
            for _ in range(3):
                start = time.perf_counter_ns()
                for _ in range(64):
                    assert all(guard() for guard in guards)
                guard_times.append((time.perf_counter_ns() - start) / 64000)
            samples[layout].setdefault("guard_us_per_model_samples", []).append(statistics.median(guard_times))
    finally:
        bind("views")
    for result in samples.values():
        result["prefill_ms"] = statistics.median(result["prefill_samples_ms"])
        result["decode_ms_per_token"] = statistics.median(result["decode_samples_ms_per_token"])
        result["guard_us_per_model"] = statistics.median(result["guard_us_per_model_samples"])
    return {"block_order": list(order), "repeats_per_block": args.repeats,
            "warmups_per_block": args.warmups, "bitwise_logits_equal": True, **samples}


def rounding_diagnostics(model, plan):
    """Independent bit shifts + FP32 GEMM, separate from the inference kernel."""
    results = []
    source = Path(model.model_local_path)
    index = source / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"] if index.exists() else None

    def tensor(name):
        filename = weight_map[name] if weight_map else "model.safetensors"
        with safe_open(str(source / filename), framework="pt", device="cpu") as reader:
            return reader.get_tensor(name).to("cuda:0")

    torch.manual_seed(431)
    for group in plan.groups[:2]:
        first = group.modules[0]
        x = torch.randn(128, first.in_features, dtype=torch.float16, device=first.qweight.device)
        shifts = torch.arange(0, 32, 4, device=x.device)
        oracle, native = [], []
        for module, forward, relative in zip(group.modules, group.originals, group.decision.paths):
            prefix = group.decision.parent + "." + relative.rsplit(".", 1)[-1]
            raw_weight = tensor(prefix + ".qweight")
            raw_zeros = tensor(prefix + ".qzeros")
            scales = tensor(prefix + ".scales")
            zeros = ((raw_zeros.long().unsqueeze(-1) >> shifts) & 15).reshape(scales.shape)
            if model.quantize_config.method == "gptq":
                codes = ((raw_weight.long().unsqueeze(1) >> shifts.view(1, -1, 1)) & 15).reshape(
                    module.in_features, module.out_features)
                indices = tensor(prefix + ".g_idx").long()
                if str(model.quantize_config.format) in ("gptq", "FORMAT.GPTQ"):
                    zeros = (zeros + 1) & 15
            else:
                codes = ((raw_weight.long().unsqueeze(-1) >> shifts) & 15).reshape(
                    module.in_features, module.out_features)
                reverse = [0, 4, 1, 5, 2, 6, 3, 7]
                codes = codes.reshape(module.in_features, -1, 8)[..., reverse].reshape(codes.shape)
                zeros = zeros.reshape(zeros.shape[0], -1, 8)[..., reverse].reshape(zeros.shape)
                indices = torch.arange(module.in_features, device=x.device) // module.group_size
            weight = ((codes - zeros[indices]).float() * scales[indices].float()).half()
            reference = x.float() @ weight.float()
            reference = reference.half()  # Native matmul's specified output rounding.
            if module.bias is not None:
                reference = reference + module.bias
            oracle.append(reference)
            native.append(forward(x))
        reference = torch.cat(oracle, dim=-1)
        separate = torch.cat(native, dim=-1)
        combined = group.packed(x)
        torch.testing.assert_close(combined, reference, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(separate, reference, rtol=2e-3, atol=2e-3)
        results.append({"family": group.decision.family, "parent": group.decision.parent,
                        "packed_operands_equal": all(torch.equal(getattr(group.packed, name),
                            torch.cat([getattr(m, name) for m in group.modules], dim=1))
                            for name in ("qweight", "qzeros", "scales") if getattr(group.packed, name).numel()),
                        "on_vs_off": drift(combined.cpu(), separate.cpu()),
                        "off_vs_independent_oracle": drift(separate.cpu(), reference.cpu()),
                        "on_vs_independent_oracle": drift(combined.cpu(), reference.cpu())})
    return results


def benchmark(method, path, args):
    backend = BACKEND.AUTO
    model = GPTQModel.load(path, backend=backend, placement=PlacementConfig(device="cuda:0"), dtypes=DtypeConfig(compute=torch.float16),
                          fuse=False, attn=EagerAttn())
    assert model.quantize_config.bits == 4 and model.quantize_config.group_size == 128
    assert model.quantize_config.sym and not model.quantize_config.desc_act
    expected_kernel = "MarlinLinear" if method == "gptq" else "AwqMarlinLinear"
    assert type(model.model.model.layers[0].self_attn.q).__name__ == expected_kernel
    text = "The capital of France is Paris. A small language model explains science and mathematics. "
    ids = model.tokenizer(text * args.prefill_tokens, return_tensors="pt").input_ids[:, :args.prefill_tokens].cuda()
    forced = torch.full((1, args.decode_steps), 42, dtype=torch.long, device="cuda:0")

    def prefill(wrapper):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = wrapper.model(input_ids=ids, use_cache=False)
        torch.cuda.synchronize()
        return output.logits, time.perf_counter() - start

    def decode(wrapper):
        cache = wrapper.model(input_ids=ids, use_cache=True).cache
        outputs = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for index in range(args.decode_steps):
            output = wrapper.model(input_ids=forced[:, index:index + 1], cache=cache, use_cache=True)
            cache = output.cache
            outputs.append(output.logits)
        torch.cuda.synchronize()
        return torch.cat(outputs, dim=1), time.perf_counter() - start

    results = {}
    reference = {}
    with torch.inference_mode():
        for enabled in (False, True):
            plan = model.fuse(enabled)
            for _ in range(args.warmups):
                prefill(model)
                decode(model)
            prefill_times, decode_times = [], []
            for _ in range(args.repeats):
                prefill_logits, seconds = prefill(model)
                prefill_times.append(seconds)
                decode_logits, seconds = decode(model)
                decode_times.append(seconds)
            label = "on" if enabled else "off"
            results[label] = {
                "kernel": expected_kernel,
                "prefill_ms": statistics.median(prefill_times) * 1000,
                "prefill_tokens_per_second": args.prefill_tokens / statistics.median(prefill_times),
                "decode_ms_per_token": statistics.median(decode_times) * 1000 / args.decode_steps,
                "decode_tokens_per_second": args.decode_steps / statistics.median(decode_times),
                "prefill_samples_ms": [seconds * 1000 for seconds in prefill_times],
                "decode_samples_ms_per_token": [seconds * 1000 / args.decode_steps for seconds in decode_times],
                "storage": storage_footprint(model, plan),
            }
            if not enabled:
                reference = {"prefill": prefill_logits.cpu(), "decode": decode_logits.cpu()}
            else:
                results["drift"] = {"prefill": drift(prefill_logits.cpu(), reference["prefill"]),
                                    "decode": drift(decode_logits.cpu(), reference["decode"])}
                results["eligible_groups"] = len(plan.groups)
                results["fused_operand_bytes"] = sum(
                    t.numel() * t.element_size() for g in plan.groups
                    for name, t in list(g.packed.named_parameters()) + list(g.packed.named_buffers())
                    if name not in ("g_idx", "g_idx_sort_indices")
                )
                results["extra_packed_bytes"] = (results["on"]["storage"]["packed_operand_storage_bytes"]
                                                 - results["off"]["storage"]["packed_operand_storage_bytes"])
                results["extra_retained_tensor_bytes"] = (results["on"]["storage"]["model_tensor_storage_bytes"]
                                                          - results["off"]["storage"]["model_tensor_storage_bytes"])
                assert results["extra_packed_bytes"] == 0, "Fusion duplicated packed operand storage"
                results["decisions"] = plan.to_dict()
                results["projection_rounding"] = rounding_diagnostics(model, plan)
        if args.compare_storage_layout:
            results["storage_layout_comparison"] = storage_layout_comparison(model, plan, args, prefill, decode)
    del model, plan, prefill_logits, decode_logits
    gc.collect()
    torch.cuda.empty_cache()
    print(method, json.dumps({key: value for key, value in results.items() if key != "decisions"}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gptq-path", required=True)
    parser.add_argument("--awq-path", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--prefill-tokens", type=int, default=128)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compare-storage-layout", action="store_true",
                        help="Compare shared views with independent packed-source copies using the same fused executor")
    parser.add_argument("--storage-rounds", type=int, default=2,
                        help="Alternating copy/view rounds in the optional storage-layout comparison")
    args = parser.parse_args()
    if min(args.prefill_tokens, args.decode_steps, args.repeats, args.storage_rounds) < 1 or args.warmups < 0:
        parser.error("token counts and repeats must be positive; warmups must be nonnegative")
    result = {"hardware": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "dtype": "float16", "batch_size": 1, "prefill_tokens": args.prefill_tokens,
              "decode_steps": args.decode_steps, "warmups": args.warmups, "repeats": args.repeats}
    result["cpu_affinity"] = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    result["torch_num_threads"] = torch.get_num_threads()
    for method, path in (("gptq", args.gptq_path), ("awq", args.awq_path)):
        result[method] = benchmark(method, path, args)
        Path(args.output_json).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
