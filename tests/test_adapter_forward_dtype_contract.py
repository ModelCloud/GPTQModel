# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""LoRA projections follow the forward-dtype contract (K1/K2).

`contracts/kernel/forward-dtype.md` freezes a module's activation dtype at the
first forward and forbids per-call re-casts kept so a later call in another dtype
still works. `Lora.apply()` used to do exactly that: it re-assigned `lora_A` and
`lora_B` inside every forward whose input dtype differed, which also kept
`optimize()` disabled.

The adapter now aligns once - at the bind site when the module dtype is known,
otherwise on the first eager forward - and raises on a later dtype switch.
"""

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.adapter.adapter import AdapterCache, Lora
from gptqmodel.quantization import RTNConfig
from gptqmodel.quantization.config import CalibrationConfig
from tests.tiny_remote_models import build_wordlevel_tokenizer


CPU = torch.device("cpu")
MODULE_KEY = "model.layers.0.self_attn.q_proj"


@pytest.fixture(autouse=True)
def _clear_adapter_cache():
    AdapterCache.reset()
    yield
    AdapterCache.reset()


def _write_adapter(directory, *, rank=1, alpha=4, source_a=1.0, source_b=1.0, store=torch.float32):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_config.json").write_text(
        json.dumps(
            {"r": rank, "lora_alpha": alpha, "use_rslora": False, "target_modules": ["q_proj"]}
        ),
        encoding="utf-8",
    )
    save_file(
        {
            f"base_model.model.{MODULE_KEY}.lora_A.weight": torch.tensor(
                [[source_a]], dtype=store
            ),
            f"base_model.model.{MODULE_KEY}.lora_B.weight": torch.tensor(
                [[source_b]], dtype=store
            ),
        },
        str(directory / "adapter_model.safetensors"),
    )


def test_binding_a_known_dtype_aligns_once_and_locks(tmp_path):
    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))

    adapter.post_init(MODULE_KEY, CPU, dtype=torch.bfloat16)

    assert adapter.lora_A.dtype == torch.bfloat16
    assert adapter.lora_B.dtype == torch.bfloat16
    assert adapter._forward_dtype == torch.bfloat16


def test_a_dtype_switch_after_binding_raises_instead_of_recasting(tmp_path):
    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU, dtype=torch.bfloat16)
    before = (adapter.lora_A, adapter.lora_B)

    with pytest.raises(RuntimeError, match="locked"):
        adapter.apply(
            torch.zeros((1, 1), dtype=torch.float16),
            torch.zeros((1, 1), dtype=torch.float16),
        )

    assert adapter.lora_A is before[0]
    assert adapter.lora_B is before[1]
    assert adapter.lora_A.dtype == torch.bfloat16


def test_same_dtype_forwards_never_touch_the_projections(tmp_path):
    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU, dtype=torch.bfloat16)
    x = torch.full((1, 1), 0.125, dtype=torch.bfloat16)
    base = torch.zeros((1, 1), dtype=torch.bfloat16)
    first = (adapter.lora_A, adapter.lora_B)

    adapter.apply(x, base)
    adapter.apply(x, base)

    assert adapter.lora_A is first[0] and adapter.lora_B is first[1]


def test_without_a_dtype_hint_the_first_forward_aligns_once_then_locks(tmp_path):
    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU)

    assert adapter._forward_dtype is None

    adapter.apply(
        torch.zeros((1, 1), dtype=torch.float16),
        torch.zeros((1, 1), dtype=torch.float16),
    )
    assert adapter.lora_A.dtype == torch.float16
    assert adapter._forward_dtype == torch.float16

    with pytest.raises(RuntimeError, match="locked"):
        adapter.apply(
            torch.zeros((1, 1), dtype=torch.float32),
            torch.zeros((1, 1), dtype=torch.float32),
        )


@pytest.mark.parametrize("bind_dtype", [torch.bfloat16, None])
def test_the_fold_is_judged_in_the_dtype_the_module_runs_in(tmp_path, bind_dtype):
    """``B = 32768`` with ``alpha / rank = 4`` cannot be folded in FP16 but can in BF16.

    Folding it into FP16 storage turns 131072 into ``inf`` (#5426). Judged in
    the module's real dtype the fold is safe, so the multiply disappears from
    the forward.
    """

    _write_adapter(tmp_path, source_b=32768.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU, dtype=bind_dtype)

    x = torch.full((1, 1), 0.125, dtype=torch.bfloat16)
    base = torch.zeros((1, 1), dtype=torch.bfloat16)
    expected = float(x.double() @ torch.ones((1, 1), dtype=torch.float64) @ torch.tensor([[32768.0]], dtype=torch.float64) * 4.0)

    if bind_dtype is torch.bfloat16:
        assert adapter._lora_scale_folded is True
        assert torch.isfinite(adapter.lora_B).all()
    else:
        # No dtype known yet: the conservative FP16 bound keeps the product
        # multiply instead of risking an overflow on a later FP16 activation.
        assert adapter._lora_scale_folded is False

    result = adapter.apply(x, base)
    assert torch.isfinite(result).all()
    assert result.item() == pytest.approx(expected, rel=1e-3)


def test_a_float64_adapter_without_a_hint_does_not_lock_to_float32(tmp_path):
    """Storage narrowing is not the activation dtype (review on #6019).

    A float64 export is stored as float32, but a BF16 model must still be able
    to run the first forward: the lock comes from the hint, not from the
    storage rule.
    """

    _write_adapter(tmp_path, source_b=1.0, store=torch.float64)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU)

    assert adapter._forward_dtype is None
    assert adapter.lora_A.dtype == torch.float32

    adapter.apply(
        torch.zeros((1, 1), dtype=torch.bfloat16),
        torch.zeros((1, 1), dtype=torch.bfloat16),
    )

    assert adapter._forward_dtype == torch.bfloat16
    assert adapter.lora_A.dtype == torch.bfloat16

    with pytest.raises(RuntimeError, match="locked"):
        adapter.apply(
            torch.zeros((1, 1), dtype=torch.float16),
            torch.zeros((1, 1), dtype=torch.float16),
        )


def test_a_manual_recast_of_the_projections_is_caught(tmp_path):
    """The lock compares the projections too, not only the activation."""

    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU, dtype=torch.bfloat16)
    adapter.lora_A = adapter.lora_A.half()
    adapter.lora_B = adapter.lora_B.half()

    for activation in (torch.float16, torch.bfloat16):
        with pytest.raises(RuntimeError, match="locked"):
            adapter.apply(
                torch.zeros((1, 1), dtype=activation),
                torch.zeros((1, 1), dtype=activation),
            )


def test_another_threads_compile_session_does_not_block_the_lock(tmp_path, monkeypatch):
    """`dynamo_is_compiling()` is per-thread; the raw global call leaked (#5427)."""

    from gptqmodel.adapter import adapter as adapter_module

    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU)
    monkeypatch.setattr(adapter_module, "dynamo_is_compiling", lambda: True)

    # Same dtype: the forward runs, but the lock must not be recorded while
    # tracing, exactly like ForwardDtypeLockMixin.
    adapter.apply(
        torch.zeros((1, 1), dtype=torch.float32),
        torch.zeros((1, 1), dtype=torch.float32),
    )
    assert adapter._forward_dtype is None

    # Different dtype while tracing: refuse instead of mutating the projections.
    projected = adapter.lora_A
    with pytest.raises(RuntimeError, match="while tracing"):
        adapter.apply(
            torch.zeros((1, 1), dtype=torch.float16),
            torch.zeros((1, 1), dtype=torch.float16),
        )
    assert adapter.lora_A is projected


def test_align_forward_dtype_locks_the_projections_before_the_first_forward(tmp_path):
    _write_adapter(tmp_path, source_b=1.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU)

    adapter.align_forward_dtype(torch.bfloat16)

    assert adapter.lora_A.dtype == torch.bfloat16
    assert adapter.lora_B.dtype == torch.bfloat16
    assert adapter._forward_dtype == torch.bfloat16
    # Repeating the same dtype is a no-op, but a different dtype is still a
    # post-forward dtype change.
    adapter.align_forward_dtype(torch.bfloat16)
    with pytest.raises(RuntimeError, match="locked"):
        adapter.align_forward_dtype(torch.float16)


_TINY_VOCAB = 256
_TINY_HIDDEN = 64
_TINY_INTERMEDIATE = 128
_TINY_LAYERS = 1
_TINY_ADAPTER_RANK = 8


def _tiny_llama_config() -> LlamaConfig:
    return LlamaConfig(
        vocab_size=_TINY_VOCAB,
        hidden_size=_TINY_HIDDEN,
        intermediate_size=_TINY_INTERMEDIATE,
        num_hidden_layers=_TINY_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )


def _write_fp32_lora(directory, *, layers, hidden, rank):
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(6109)
    weights = {}
    for layer in range(layers):
        key = f"model.layers.{layer}.self_attn.q_proj"
        weights[f"base_model.model.{key}.lora_A.weight"] = (
            torch.randn(rank, hidden, dtype=torch.float32) * 0.01
        )
        weights[f"base_model.model.{key}.lora_B.weight"] = (
            torch.randn(hidden, rank, dtype=torch.float32) * 0.01
        )
    save_file(weights, str(directory / "adapter_model.safetensors"))
    (directory / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": rank,
                "lora_alpha": 16,
                "use_rslora": False,
                "target_modules": ["q_proj"],
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def fp32_adapter_gptq_checkpoint(tmp_path_factory):
    """A tiny BF16 GPTQ checkpoint with an FP32 LoRA adapter beside it."""

    root = tmp_path_factory.mktemp("adapter-6109")
    base = root / "base"
    base.mkdir()
    torch.manual_seed(6109)
    LlamaForCausalLM(_tiny_llama_config()).to(torch.bfloat16).save_pretrained(base)
    tokenizer = build_wordlevel_tokenizer(vocab_size=_TINY_VOCAB)
    tokenizer.save(base)

    texts = [
        "the quick brown fox jumps over the lazy dog and keeps running through the field",
        "a tiny calibration sample with enough tokens to survive length filtering",
        "another synthetic calibration example deliberately verbose for the tokenizer",
        "gravity attracts objects with mass and measurements help test predictions",
    ]
    calibration = [dict(tokenizer(text, return_tensors="pt")) for text in texts]

    model = GPTQModel.load(
        str(base),
        quantization=RTNConfig(
            bits=4, group_size=128, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
        attn=EagerAttn(),
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    checkpoint = root / "rtn-4bit-g128"
    model.save(str(checkpoint))
    del model

    adapter = root / "adapter-fp32"
    _write_fp32_lora(
        adapter,
        layers=_TINY_LAYERS,
        hidden=_TINY_HIDDEN,
        rank=_TINY_ADAPTER_RANK,
    )
    return str(checkpoint), str(adapter)


def _load_fp32_adapter_model(checkpoint, adapter):
    return GPTQModel.load(
        checkpoint,
        adapter=Lora(path=adapter, rank=_TINY_ADAPTER_RANK),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
        attn=EagerAttn(),
    )


def test_optimize_aligns_an_fp32_adapter_before_tracing(fp32_adapter_gptq_checkpoint):
    """``optimize()`` must align the adapter before the traced first forward.

    A quantized linear binds its adapter without a dtype, so the adapter used to
    wait for the first forward to align. ``optimize()`` traces that forward, and
    the alignment raised ``cannot align ... while tracing`` (#6109). The model
    dtype is known before compiling, so ``optimize()`` now aligns every adapter
    first; the traced graph only consumes already-matching projections.
    """

    checkpoint, adapter_path = fp32_adapter_gptq_checkpoint
    model = _load_fp32_adapter_model(checkpoint, adapter_path)
    try:
        # The native decoder registers the canonical slot; the adapter resolves
        # the published ``q_proj`` target onto it (#7845).
        q_proj = model.model.model.layers[0].self_attn.q
        assert q_proj.adapter.lora_A.dtype == torch.float32
        assert q_proj.adapter._forward_dtype is None

        # ``eager`` still traces the first forward through dynamo, which is the
        # path that raised, but skips the slow inductor compile.
        model.optimize(backend="eager")
        if not getattr(model, "compiled", False):
            pytest.skip("torch.compile is unavailable on this build")

        ids = model.tokenizer("the quick brown fox", return_tensors="pt")
        out = model.generate(**ids, max_new_tokens=4, do_sample=False)
        assert out.shape[-1] > ids["input_ids"].shape[-1]

        for module in model.model.modules():
            adapter = getattr(module, "adapter", None)
            if not isinstance(adapter, Lora):
                continue
            assert adapter.lora_A.dtype == torch.bfloat16
            assert adapter.lora_B.dtype == torch.bfloat16
            assert adapter._forward_dtype == torch.bfloat16
    finally:
        del model


def test_eager_generate_still_applies_an_fp32_adapter(fp32_adapter_gptq_checkpoint):
    """Eager control: the same fixture works without ``optimize()``."""

    checkpoint, adapter_path = fp32_adapter_gptq_checkpoint
    model = _load_fp32_adapter_model(checkpoint, adapter_path)
    try:
        ids = model.tokenizer("the quick brown fox", return_tensors="pt")
        out = model.generate(**ids, max_new_tokens=4, do_sample=False)
        assert out.shape[-1] > ids["input_ids"].shape[-1]
    finally:
        del model


@pytest.fixture(params=["cpu", "cuda"])
def range_test_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm is unavailable")
    return torch.device(request.param)


@pytest.mark.parametrize("align_mode", ["first_forward", "bind_dtype", "align_method"])
@pytest.mark.parametrize("store", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("source_b", "x_value", "expected"),
    [
        (131072.0, 0.125, 16384.0),
        (2.0**-26, 4096.0, 6.103515625e-5),
    ],
)
def test_fp16_alignment_preserves_wide_lora_b_when_cast_overflows_or_flushes(
    tmp_path, range_test_device, align_mode, store, source_b, x_value, expected
):
    _write_adapter(tmp_path, rank=1, alpha=1, source_a=1.0, source_b=source_b, store=store)
    adapter = Lora(rank=1, path=str(tmp_path))
    device = range_test_device
    if align_mode == "bind_dtype":
        adapter.post_init(MODULE_KEY, device, dtype=torch.float16)
    else:
        adapter.post_init(MODULE_KEY, device)
        if align_mode == "align_method":
            adapter.align_forward_dtype(torch.float16)

    x = torch.tensor([[x_value]], dtype=torch.float16, device=device)
    base = torch.zeros_like(x)
    result = adapter.apply(x, base)

    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    assert result.item() == pytest.approx(expected, rel=1e-3)
    assert adapter._forward_dtype == torch.float16
    assert adapter.lora_A.dtype == torch.float16
    assert adapter.lora_B.dtype == store

    # Repeated same-dtype forward and align call succeed; dtype changes stay locked.
    repeat = adapter.apply(x, base)
    assert repeat.item() == pytest.approx(expected, rel=1e-3)
    adapter.align_forward_dtype(torch.float16)
    with pytest.raises(RuntimeError, match="locked"):
        adapter.apply(x.bfloat16(), base.bfloat16())
    with pytest.raises(RuntimeError, match="locked"):
        adapter.align_forward_dtype(torch.bfloat16)

    adapter.lora_B = adapter.lora_B.half()
    with pytest.raises(RuntimeError, match="locked"):
        adapter.apply(x, base)


@pytest.mark.parametrize("store", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("source_a", "x_value", "expected"),
    [
        (131072.0, 0.125, 16384.0),
        (2.0**-26, 4096.0, 6.103515625e-5),
    ],
)
def test_fp16_alignment_preserves_wide_lora_a_when_cast_overflows_or_flushes(
    tmp_path, store, source_a, x_value, expected
):
    _write_adapter(tmp_path, rank=1, alpha=1, source_a=source_a, source_b=1.0, store=store)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU)

    x = torch.tensor([[x_value]], dtype=torch.float16)
    result = adapter.apply(x, torch.zeros((1, 1), dtype=torch.float16))

    assert result.dtype == torch.float16
    assert result.item() == pytest.approx(expected, rel=1e-3)
    assert adapter.lora_A.dtype == store
    assert adapter.lora_B.dtype == torch.float16
    assert adapter._forward_dtype == torch.float16


def test_fp16_alignment_keeps_in_range_narrowing_and_preexisting_nonfinite(tmp_path):
    in_range = tmp_path / "in_range"
    _write_adapter(in_range, rank=1, alpha=1, source_a=1.0, source_b=2.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(in_range))
    adapter.post_init(MODULE_KEY, CPU)
    result = adapter.apply(
        torch.tensor([[0.5]], dtype=torch.float16),
        torch.zeros((1, 1), dtype=torch.float16),
    )
    assert result.item() == 1.0
    assert adapter.lora_A.dtype == torch.float16
    assert adapter.lora_B.dtype == torch.float16

    nonfinite = tmp_path / "nonfinite"
    _write_adapter(nonfinite, rank=1, alpha=1, source_a=1.0, source_b=float("inf"), store=torch.float32)
    bad = Lora(rank=1, path=str(nonfinite))
    bad.post_init(MODULE_KEY, CPU)
    bad.apply(
        torch.tensor([[0.5]], dtype=torch.float16),
        torch.zeros((1, 1), dtype=torch.float16),
    )
    assert bad.lora_B.dtype == torch.float16
    assert torch.isinf(bad.lora_B).all()


def test_wide_projection_preserves_unfolded_scale_in_fp32(tmp_path):
    _write_adapter(tmp_path, rank=1, alpha=4, source_a=1.0, source_b=131072.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU, dtype=torch.float16)

    assert adapter._lora_scale_folded is False
    assert adapter.lora_B.dtype == torch.float32

    x = torch.tensor([[0.0625]], dtype=torch.float16)
    result = adapter.apply(x, torch.zeros((1, 1), dtype=torch.float16))
    assert result.dtype == torch.float16
    assert result.item() == 32768.0


def test_fp16_bind_dtype_narrows_float64_to_float32_not_float64(tmp_path):
    _write_adapter(tmp_path, rank=1, alpha=1, source_a=1.0, source_b=131072.0, store=torch.float64)
    adapter = Lora(rank=1, path=str(tmp_path))
    adapter.post_init(MODULE_KEY, CPU, dtype=torch.float16)

    assert adapter.lora_A.dtype == torch.float16
    assert adapter.lora_B.dtype == torch.float32
    assert adapter._forward_dtype == torch.float16

    x = torch.tensor([[0.125]], dtype=torch.float16)
    result = adapter.apply(x, torch.zeros((1, 1), dtype=torch.float16))
    assert result.dtype == torch.float16
    assert result.item() == 16384.0


def test_preloaded_projections_are_bound_without_losing_range(range_test_device):
    device = range_test_device
    a = torch.ones((1, 1), device=device, dtype=torch.float32)
    b = torch.full_like(a, 131072.0)
    adapter = Lora(rank=1)
    adapter.post_init(MODULE_KEY, device, lora_A=a, lora_B=b, dtype=torch.float16)

    x = torch.full((1, 1), 0.125, device=device, dtype=torch.float16)
    base = torch.zeros_like(x)
    assert adapter.apply(x, base).item() == 16384.0
    assert adapter.lora_A.dtype == torch.float16
    assert adapter.lora_B is b
    adapter.align_forward_dtype(torch.float16)
    adapter.lora_B = b.half()
    with pytest.raises(RuntimeError, match="locked"):
        adapter.apply(x, base)


@pytest.mark.parametrize("bind_dtype", [None, torch.float16])
@pytest.mark.parametrize(
    ("source_a", "source_b", "x_value", "expected"),
    [
        (2.0**-125, 2.0**130, 1.0, 32.0),
        (2.0**125, 2.0**-150, 4096.0, 2.0**-13),
    ],
)
def test_float64_storage_narrowing_preserves_range(
    tmp_path, range_test_device, bind_dtype, source_a, source_b, x_value, expected
):
    _write_adapter(tmp_path, alpha=1, source_a=source_a, source_b=source_b, store=torch.float64)
    adapter = Lora(rank=1, path=str(tmp_path))
    device = range_test_device
    adapter.post_init(MODULE_KEY, device, dtype=bind_dtype)

    x = torch.full((1, 1), x_value, device=device, dtype=torch.float16)
    result = adapter.apply(x, torch.zeros_like(x))

    assert result.dtype == x.dtype
    assert result.item() == expected
    assert adapter.lora_B.dtype == torch.float64


@pytest.mark.parametrize("compiled", [False, True])
def test_wide_update_is_added_before_rounding(tmp_path, range_test_device, compiled):
    _write_adapter(tmp_path, alpha=1, source_b=131072.0, store=torch.float32)
    adapter = Lora(rank=1, path=str(tmp_path))
    device = range_test_device
    adapter.post_init(MODULE_KEY, device)
    adapter.align_forward_dtype(torch.float16)

    apply = torch.compile(adapter.apply, backend="eager", fullgraph=True) if compiled else adapter.apply
    x = torch.full((1, 1), 0.5, device=device, dtype=torch.float16)
    base = torch.full_like(x, -32768.0)
    projections = adapter.lora_A, adapter.lora_B

    for _ in range(2):
        result = apply(x, base)
        assert result.dtype == x.dtype
        assert result.item() == 32768.0
        assert adapter.lora_A is projections[0]
        assert adapter.lora_B is projections[1]
