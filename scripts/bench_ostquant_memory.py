#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure OSTQuant scratch memory and latency before/after the bounded change.

The baseline arm loads the pre-change OST modules from a separate checkout of
``origin/main`` (or any older revision) into the same process, so both arms
share the allocator and GPU clock state.  Peak live bytes come from a
``TorchDispatchMode`` storage probe that ignores resident inputs; CUDA peak is
the ``torch.cuda.max_memory_allocated`` delta above resident tensors; latency
uses the alternating A/B protocol in ``scripts/bench_ab.py``.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_ostquant_memory.py \
        --baseline-root /path/to/base-worktree --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import types
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.ost import optim as cand_optim
from gptqmodel.quantization.ost import state as cand_state
from gptqmodel.quantization.ost import train as cand_train
from gptqmodel.quantization.ost.fake_quant import fake_quantize_weight
from scripts.bench_ab import ab, format_result, sample_ms


MIB = 1024 * 1024
OST_PACKAGE = "gptqmodel.quantization.ost"


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by one measured call."""

    def __init__(self, ignore: Iterable[torch.Tensor] = ()) -> None:
        super().__init__()
        self._refs: dict[int, tuple[weakref.ReferenceType, int]] = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self) -> None:
        for pointer in [
            key for key, (ref, _) in self._refs.items() if ref() is None
        ]:
            del self._refs[pointer]

    def _track(self, result) -> None:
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
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _live_peak_mib(fn: Callable[[], object], ignore: Iterable[torch.Tensor]) -> float:
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = fn()
    peak = probe.peak
    del result
    gc.collect()
    return peak / MIB


def _cuda_peak_mib(fn: Callable[[], object], device: torch.device) -> float:
    warm = fn()
    del warm
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    del result
    gc.collect()
    torch.cuda.empty_cache()
    return peak / MIB


def _load_baseline(root: Path) -> SimpleNamespace:
    """Load the pre-change OST modules under private names for in-process A/B."""

    def load(alias: str, relative: str):
        path = root / relative
        module = types.ModuleType(f"{OST_PACKAGE}.{alias}")
        module.__package__ = OST_PACKAGE
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
        return module

    names = ("fake_quant", "optim", "state", "train")
    saved = {name: sys.modules.get(f"{OST_PACKAGE}.{name}") for name in names}
    try:
        base_fake_quant = load(
            "_base_fake_quant", "gptqmodel/quantization/ost/fake_quant.py"
        )
        sys.modules[f"{OST_PACKAGE}.fake_quant"] = base_fake_quant
        base_optim = load("_base_optim", "gptqmodel/quantization/ost/optim.py")
        sys.modules[f"{OST_PACKAGE}.optim"] = base_optim
        base_state = load("_base_state", "gptqmodel/quantization/ost/state.py")
        sys.modules[f"{OST_PACKAGE}.state"] = base_state
        base_train = load("_base_train", "gptqmodel/quantization/ost/train.py")
    finally:
        for name in names:
            original = saved[name]
            key = f"{OST_PACKAGE}.{name}"
            if original is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = original
    return SimpleNamespace(
        fake_quant=base_fake_quant,
        optim=base_optim,
        state=base_state,
        train=base_train,
    )


def _make_layer(
    device: torch.device,
    *,
    hidden: int,
    inter: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> SimpleNamespace:
    torch.manual_seed(0)

    def linear(in_features: int, out_features: int) -> nn.Linear:
        return nn.Linear(in_features, out_features, bias=False).to(
            device=device, dtype=dtype
        )

    kv_width = kv_heads * head_dim
    return SimpleNamespace(
        q_proj=linear(hidden, hidden),
        k_proj=linear(hidden, kv_width),
        v_proj=linear(hidden, kv_width),
        o_proj=linear(hidden, hidden),
        gate_proj=linear(hidden, inter),
        up_proj=linear(hidden, inter),
        down_proj=linear(inter, hidden),
        hidden_size=hidden,
        intermediate_size=inter,
        attn_heads=heads,
        kv_heads=kv_heads,
        kv_groups=heads // kv_heads,
        head_dim=head_dim,
        w_in=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        w_post=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        r_ov=torch.eye(head_dim, device=device, dtype=torch.float32).repeat(
            kv_heads, 1, 1
        ),
        s_norm_qkv=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        s_norm_upgate=torch.rand(hidden, device=device, dtype=torch.float32) + 0.5,
        s_qk=torch.rand(
            kv_heads * (head_dim // 2), device=device, dtype=torch.float32
        )
        + 0.5,
        s_ov=torch.rand(kv_heads * head_dim, device=device, dtype=torch.float32)
        + 0.5,
        s_up_down=torch.rand(inter, device=device, dtype=torch.float32) + 0.5,
    )


def _layer_ignore(layer: SimpleNamespace) -> list[torch.Tensor]:
    return [
        layer.q_proj.weight,
        layer.k_proj.weight,
        layer.v_proj.weight,
        layer.o_proj.weight,
        layer.gate_proj.weight,
        layer.up_proj.weight,
        layer.down_proj.weight,
        layer.w_in,
        layer.w_post,
        layer.r_ov,
        layer.s_norm_qkv,
        layer.s_norm_upgate,
        layer.s_qk,
        layer.s_ov,
        layer.s_up_down,
    ]


def _make_outer_state(
    device: torch.device, *, vocab: int, hidden: int, dtype: torch.dtype
) -> SimpleNamespace:
    torch.manual_seed(0)
    embedding = nn.Embedding(vocab, hidden).to(device=device, dtype=dtype)
    head = nn.Linear(hidden, vocab, bias=False).to(device=device, dtype=dtype)
    model = nn.Module()
    model.embed_tokens = embedding
    model.lm_head = head
    torch.manual_seed(1)
    r_res = torch.randn(hidden, hidden, device=device, dtype=torch.float32) * 0.02
    w_final = torch.rand(hidden, device=device, dtype=torch.float32) + 0.5
    return SimpleNamespace(
        model=model,
        embedding_name="embed_tokens",
        head_name="lm_head",
        embedding_weight_name="embed_tokens.weight",
        head_weight_name="lm_head.weight",
        final_norm_weight_name="norm.weight",
        hidden_size=hidden,
        dtype=dtype,
        device=torch.device(device),
        r_res=r_res,
        w_final=w_final,
        bits=4,
        group_size=-1,
        sym=True,
        mse=0.0,
        grid_budget=None,
    )


class _Owner:
    lm_head = "lm_head"
    pre_lm_head_norm_module = "model.norm"

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self._device = device

    def extract_layers_node(self):
        return ["model.layers"]

    def get_input_embeddings_name(self):
        return "model.embed_tokens"

    def get_output_embeddings_name(self):
        return "lm_head"

    def _pre_quantize_device(self):
        return self._device


def _make_training_fixture(
    device: torch.device,
    *,
    vocab_size: int,
    sequence_length: int,
    hidden: int,
    inter: int,
    heads: int,
    kv_heads: int,
    layers: int,
    dtype: torch.dtype,
):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=hidden,
        intermediate_size=inter,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        num_hidden_layers=layers,
        vocab_size=vocab_size,
        tie_word_embeddings=False,
        attention_bias=True,
        mlp_bias=True,
    )
    model = LlamaForCausalLM(config).to(device=device, dtype=dtype).eval()
    for layer in model.model.layers:
        proxy = nn.Module()
        proxy.weight = layer.post_attention_layernorm.weight
        layer.post_attn_layernorm = proxy
    generator = torch.Generator().manual_seed(3)
    tokens = torch.randint(
        1, vocab_size, (1, sequence_length), generator=generator, dtype=torch.long
    ).to(device)
    batch = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
    return model, _Owner(model, device), batch


def _training_ignore(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    states: Iterable[SimpleNamespace],
) -> list[torch.Tensor]:
    tensors = list(model.parameters()) + list(batch.values())
    for state in states:
        tensors.extend(parameter for _, parameter in state.parameters())
    return tensors


def _shape_profile(device: torch.device) -> dict[str, int]:
    if device.type == "cuda":
        return {
            "fake_rows": 4096,
            "fake_cols": 11008,
            "fake_mse_rows": 2048,
            "fake_mse_cols": 8192,
            "layer_hidden": 4096,
            "layer_inter": 11008,
            "layer_heads": 32,
            "layer_kv_heads": 8,
            "layer_head_dim": 128,
            "outer_vocab": 32768,
            "outer_hidden": 2048,
            "stiefel_size": 2048,
            "womi_width": 4096,
            "womi_rows": 11008,
            "train_vocab": 65536,
            "train_seq": 256,
            "train_hidden": 512,
            "train_inter": 1024,
            "train_heads": 8,
            "train_kv_heads": 4,
            "train_layers": 4,
        }
    return {
        "fake_rows": 4096,
        "fake_cols": 4096,
        "fake_mse_rows": 1024,
        "fake_mse_cols": 2048,
        "layer_hidden": 1024,
        "layer_inter": 4096,
        "layer_heads": 8,
        "layer_kv_heads": 4,
        "layer_head_dim": 128,
        "outer_vocab": 16384,
        "outer_hidden": 512,
        "stiefel_size": 1024,
        "womi_width": 1024,
        "womi_rows": 4096,
        "train_vocab": 8192,
        "train_seq": 128,
        "train_hidden": 256,
        "train_inter": 512,
        "train_heads": 4,
        "train_kv_heads": 2,
        "train_layers": 2,
    }


def _measure_case(
    name: str,
    base_fn: Callable[[], object] | None,
    cand_fn: Callable[[], object],
    ignore: list[torch.Tensor],
    *,
    device: torch.device,
    args,
    iters: int,
    sync: Callable[[], None],
    warm_device: torch.device | None,
) -> None:
    cand_live = _live_peak_mib(cand_fn, ignore)
    base_live = _live_peak_mib(base_fn, ignore) if base_fn is not None else None
    if device.type == "cuda":
        cand_cuda = _cuda_peak_mib(cand_fn, device)
        base_cuda = (
            _cuda_peak_mib(base_fn, device) if base_fn is not None else None
        )
    else:
        cand_cuda = base_cuda = None

    print(f"\n[{name}]")
    if base_live is None:
        print(f"  live peak: {cand_live:.1f} MiB")
    else:
        print(
            f"  live peak: before {base_live:.1f} MiB, "
            f"after {cand_live:.1f} MiB"
        )
    if base_cuda is None and cand_cuda is not None:
        print(f"  CUDA peak: {cand_cuda:.1f} MiB")
    elif cand_cuda is not None:
        print(
            f"  CUDA peak: before {base_cuda:.1f} MiB, "
            f"after {cand_cuda:.1f} MiB"
        )

    if base_fn is not None:
        result = ab(
            base_fn,
            cand_fn,
            rounds=args.rounds,
            iters=iters,
            warmup=1,
            warm_gpu_seconds=args.warm_gpu_seconds,
            warm_gpu_device=warm_device,
            sync=sync,
        )
        print(f"  latency: {format_result(name, result)}")
    else:
        samples = [
            sample_ms(cand_fn, iters=iters, warmup=1, sync=sync)
            for _ in range(args.rounds)
        ]
        print(
            f"  latency: median {statistics.median(samples) * 1000:.1f} us "
            f"over {len(samples)} rounds"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device; defaults to cuda:0 when available, otherwise cpu.",
    )
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.5)
    args = parser.parse_args(argv)
    if args.rounds < 4:
        parser.error("--rounds must be at least 4")
    if args.iters < 1:
        parser.error("--iters must be positive")

    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device or default_device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    sync = (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else (lambda: None)
    )
    warm_device = device if device.type == "cuda" else None
    base = (
        _load_baseline(args.baseline_root)
        if args.baseline_root is not None
        else None
    )
    profile = _shape_profile(device)
    print(
        f"device={device} torch={torch.__version__} "
        f"baseline={'yes' if base is not None else 'no'}"
    )

    # 1. Fake-quantize a full projection, plain grid.
    plain_weight = torch.randn(
        profile["fake_rows"],
        profile["fake_cols"],
        dtype=torch.float16,
        device=device,
    )
    _measure_case(
        f"fake_quant plain {profile['fake_rows']}x{profile['fake_cols']} fp16",
        (lambda: base.fake_quant.fake_quantize_weight(
            plain_weight, bits=4, group_size=-1, sym=True
        ))
        if base is not None
        else None,
        lambda: fake_quantize_weight(
            plain_weight, bits=4, group_size=-1, sym=True
        ),
        [plain_weight],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 2. Fake-quantize with the MSE shrink grid enabled.
    mse_weight = torch.randn(
        profile["fake_mse_rows"],
        profile["fake_mse_cols"],
        dtype=torch.float16,
        device=device,
    )
    mse_weight[:, ::8] *= 6
    _measure_case(
        f"fake_quant MSE {profile['fake_mse_rows']}x{profile['fake_mse_cols']}"
        " group 128 fp16",
        (lambda: base.fake_quant.fake_quantize_weight(
            mse_weight, bits=4, group_size=128, sym=True, mse=2.4
        ))
        if base is not None
        else None,
        lambda: fake_quantize_weight(
            mse_weight, bits=4, group_size=128, sym=True, mse=2.4
        ),
        [mse_weight],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 3. Effective layer projections, plain and fake-quantized.
    layer = _make_layer(
        device,
        hidden=profile["layer_hidden"],
        inter=profile["layer_inter"],
        heads=profile["layer_heads"],
        kv_heads=profile["layer_kv_heads"],
        head_dim=profile["layer_head_dim"],
        dtype=torch.float16,
    )
    r_res = torch.eye(
        profile["layer_hidden"], device=device, dtype=torch.float32
    )
    layer_ignore = _layer_ignore(layer) + [r_res]
    for fake_quant, label in (
        (False, "layer effective weights"),
        (True, "layer fake-quant effective weights"),
    ):
        def call(module, fake_quant=fake_quant):
            return module._layer_weight_tensors(
                layer,
                r_res,
                layer.s_norm_qkv,
                layer.s_norm_upgate,
                layer.s_qk,
                layer.s_ov,
                layer.s_up_down,
                layer.r_ov,
                fake_quant=fake_quant,
                bits=4,
                group_size=128,
                sym=True,
                mse=0.0,
                grid_budget=None,
            )

        _measure_case(
            label,
            (lambda: call(base.state)) if base is not None else None,
            lambda: call(cand_state),
            layer_ignore,
            device=device,
            args=args,
            iters=args.iters,
            sync=sync,
            warm_device=warm_device,
        )

    # 4. Embedding and head outer transforms.
    outer_state = _make_outer_state(
        device,
        vocab=profile["outer_vocab"],
        hidden=profile["outer_hidden"],
        dtype=torch.float16,
    )
    outer_ignore = [
        outer_state.model.embed_tokens.weight,
        outer_state.model.lm_head.weight,
        outer_state.r_res,
        outer_state.w_final,
    ]
    _measure_case(
        "outer embedding + head transform",
        (lambda: base.state.effective_outer_parameters(
            outer_state, fake_quant=False, include_head=False
        ))
        if base is not None
        else None,
        lambda: cand_state.effective_outer_parameters(
            outer_state, fake_quant=False, include_head=False
        ),
        outer_ignore,
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 5. Stiefel tangent projection used by the optimizer.
    size = profile["stiefel_size"]
    param = torch.randn(size, size, device=device)
    gradient = torch.randn(size, size, device=device)
    _measure_case(
        "project_stiefel",
        (lambda: base.optim.project_stiefel(gradient, param))
        if base is not None
        else None,
        lambda: cand_optim.project_stiefel(gradient, param),
        [param, gradient],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 6. WMI covariance and eigensolve scratch.
    womi_width = profile["womi_width"]
    womi_rows = profile["womi_rows"]
    projection = torch.randn(
        womi_rows, womi_width, dtype=torch.float16, device=device
    )
    womi_generator = torch.Generator().manual_seed(1)

    def womi_call(module):
        womi_generator.manual_seed(1)
        return module._womi_matrix(
            [projection],
            width=womi_width,
            generator=womi_generator,
            device=device,
            dtype=torch.float32,
        )

    _measure_case(
        f"WOMI covariance {womi_rows}x{womi_width}",
        (lambda: womi_call(base.state)) if base is not None else None,
        lambda: womi_call(cand_state),
        [projection],
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 7. Fusion of one decoder layer.
    fuse_model, fuse_owner, _ = _make_training_fixture(
        device,
        vocab_size=512,
        sequence_length=8,
        hidden=profile["layer_hidden"],
        inter=profile["layer_inter"],
        heads=profile["layer_heads"],
        kv_heads=profile["layer_kv_heads"],
        layers=1,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    )
    fuse_state_base = (
        base.state.build_ost_state(
            fuse_owner,
            device=device,
            dtype=next(fuse_model.parameters()).dtype,
            seed=1,
            womi=False,
            bits=4,
            group_size=-1,
            sym=True,
            lm_head=False,
        )
        if base is not None
        else None
    )
    fuse_state_cand = cand_state.build_ost_state(
        fuse_owner,
        device=device,
        dtype=next(fuse_model.parameters()).dtype,
        seed=1,
        womi=False,
        bits=4,
        group_size=-1,
        sym=True,
        lm_head=False,
    )

    def fuse_call(module, state):
        rollback = module.fuse_state(state, fuse_model)
        rollback()

    fuse_ignore = _training_ignore(
        fuse_model,
        {},
        [fuse_state_cand] + ([fuse_state_base] if fuse_state_base else []),
    )
    _measure_case(
        "fuse_state one layer",
        (lambda: fuse_call(base.state, fuse_state_base))
        if base is not None
        else None,
        lambda: fuse_call(cand_state, fuse_state_cand),
        fuse_ignore,
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 8. One Stiefel optimizer step, including retraction.
    opt_size = profile["stiefel_size"]
    initial_rotation, _ = torch.linalg.qr(
        torch.randn(opt_size, opt_size, device=device, dtype=torch.float32)
    )
    rotation_gradient = torch.randn(
        opt_size, opt_size, device=device, dtype=torch.float32
    )
    base_rotation = torch.nn.Parameter(initial_rotation.clone())
    cand_rotation = torch.nn.Parameter(initial_rotation.clone())
    base_optimizer = (
        base.optim.OstOptimizer(
            [("rotation", base_rotation)],
            [],
            rotation_learning_rate=0.02,
            scaling_learning_rate=0.0,
        )
        if base is not None
        else None
    )
    cand_optimizer = cand_optim.OstOptimizer(
        [("rotation", cand_rotation)],
        [],
        rotation_learning_rate=0.02,
        scaling_learning_rate=0.0,
    )

    def optimizer_call(rotation, optimizer):
        with torch.no_grad():
            rotation.copy_(initial_rotation)
        optimizer._step = 0
        optimizer._orthogonal_m[0].zero_()
        optimizer._orthogonal_v[0].zero_()
        rotation.grad = rotation_gradient.clone()
        optimizer.step(2)

    optimizer_ignore = [
        initial_rotation,
        rotation_gradient,
        base_rotation,
        cand_rotation,
    ]
    for optimizer in (base_optimizer, cand_optimizer):
        if optimizer is not None:
            optimizer_ignore.extend(optimizer._orthogonal_m)
            optimizer_ignore.extend(optimizer._orthogonal_v)
    _measure_case(
        f"optimizer retraction {opt_size}",
        (lambda: optimizer_call(base_rotation, base_optimizer))
        if base is not None
        else None,
        lambda: optimizer_call(cand_rotation, cand_optimizer),
        optimizer_ignore,
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )

    # 9. One uncached teacher+student training step on a small Llama model.
    train_dtype = torch.float16 if device.type == "cuda" else torch.float32
    model, owner, batch = _make_training_fixture(
        device,
        vocab_size=profile["train_vocab"],
        sequence_length=profile["train_seq"],
        hidden=profile["train_hidden"],
        inter=profile["train_inter"],
        heads=profile["train_heads"],
        kv_heads=profile["train_kv_heads"],
        layers=profile["train_layers"],
        dtype=train_dtype,
    )
    state_base = (
        base.state.build_ost_state(
            owner,
            device=device,
            dtype=train_dtype,
            seed=1,
            womi=True,
            bits=4,
            group_size=-1,
            sym=True,
            lm_head=False,
        )
        if base is not None
        else None
    )
    state_cand = cand_state.build_ost_state(
        owner,
        device=device,
        dtype=train_dtype,
        seed=1,
        womi=True,
        bits=4,
        group_size=-1,
        sym=True,
        lm_head=False,
    )

    def train_call(module, state):
        return module.train_ost_transforms(
            state,
            model,
            [batch],
            steps=1,
            learning_rate=0.01,
            scaling_learning_rate=0.01,
            top_k=1000,
            seed=7,
            device=device,
            batch_size=1,
            micro_batch_size=1,
            padding_side="right",
            pad_token_id=0,
            teacher_cache="none",
            teacher_cache_max_mb=2048,
        )

    train_ignore = _training_ignore(
        model, batch, [state_cand] + ([state_base] if state_base else [])
    )
    _measure_case(
        "training 1 step, uncached teacher",
        (lambda: train_call(base.train, state_base)) if base is not None else None,
        lambda: train_call(cand_train, state_cand),
        train_ignore,
        device=device,
        args=args,
        iters=args.iters,
        sync=sync,
        warm_device=warm_device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
