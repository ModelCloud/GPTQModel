# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""End-to-end invariants for the symmetric-``qzeros`` state machine.

Six changes landed in one day (``#6388``, ``#6392``, ``#6391``, ``#6395``,
``#6409`` and the pending ``#6157`` normalization). Each was verified on its
own; these tests pin the *combination*, because the invariants below are what
the individual fixes exist to protect and a later edit can satisfy one while
breaking another.

The state machine has three markers and two encodings:

``_HF_LEGACY_QZEROS``
    the checkpoint came from a pre-#2983 producer whose ``qzeros`` used the
    floor width ``out_features // 32 * bits``.
``_HF_CHECKPOINT_SYM``
    that producer's ``sym`` flag.
``_HF_DEFER_SYM_QZEROS``
    hide the checkpoint tensor from the loader's expected-key set and rebuild
    it in ``hf_gptqmodel_post_init``. Only a real floor-width mismatch needs
    this (``#6409``): deferring a 32-aligned projection leaves the buffer on
    ``meta`` through ``accelerate.dispatch_model`` and raises ``qzeros is on
    the meta device`` (``#6396``).
``qzero_format()`` / ``_load_target_qzeros_format()``
    the v1 (``zero - 1``) and v2 (logical) word encodings. ``_qzeros_format``
    starts as a constructor placeholder, so only the ``_load_target_*``
    variant is safe before a layout is established (``#4377``).
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from gptqmodel.nn_modules.qlinear import (
    GPTQQuantLinear,
    legacy_qzeros_columns,
    qzeros_standard_shape,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.utils.importer import _hf_legacy_qzeros_quant_linear
from gptqmodel.utils.model import _materialize_hf_sym_qzeros


# Kernels that hold checkpoint-layout words in a real ``qzeros`` buffer.
# Marlin is excluded: its symmetric scalar types keep the zero point outside
# the buffer, so it has no words to materialize (covered by the deferral
# tests in ``test_hf_bridge_legacy_qzeros_marlin_6274.py``).
BUFFER_KERNELS = [TorchLinear, TorchAtenLinear, TorchFusedLinear, TorchCpuAvx512Linear]
# Each kernel validates its own bit support; probe the ones that build.
KERNEL_BITS = {TorchLinear: (2, 4, 8), TorchAtenLinear: (4,), TorchFusedLinear: (4,), TorchCpuAvx512Linear: (4,)}

IN_FEATURES = 64
GROUP = 32
# ``out_features % 32 != 0`` so the pre-#2983 floor width really is narrower.
FLOOR_WIDTHS = (80, 100)
# ``out_features % 32 == 0``: legacy and current widths agree.
ALIGNED_WIDTHS = (64, 96)

V1_WORD_4BIT = 0x77777777
V2_WORD_4BIT = 0x88888888


class _Box(torch.nn.Module):
    """Minimal container: ``_materialize_hf_sym_qzeros`` walks ``modules()``."""

    def __init__(self, module):
        super().__init__()
        self.module = module


def _legacy_module(cls, *, bits, sym, out_features, format=None):
    legacy_cls = _hf_legacy_qzeros_quant_linear(cls, sym=sym)
    kwargs = {} if format is None else {"format": format}
    return legacy_cls(
        bits=bits,
        group_size=GROUP,
        desc_act=False,
        sym=sym,
        in_features=IN_FEATURES,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        **kwargs,
    )


def _legacy_module_or_skip(cls, *, bits, sym, out_features):
    """Build a legacy module, or skip when the kernel rejects the geometry.

    Most kernels validate ``out_features % 32 == 0``, so only a kernel that
    accepts a non-aligned width can exercise the floor-width deferral at all.
    The capability matrix is recorded in the audit report; here it is an
    environment gate, not a failure.
    """

    try:
        return _legacy_module(cls, bits=bits, sym=sym, out_features=out_features)
    except NotImplementedError as exc:
        pytest.skip(f"{cls.__name__} does not support out_features={out_features}: {exc}")
    # ``pytest.skip`` raises, so this is unreachable. It is spelled out because
    # a bare call at the end of the function reads as an implicit ``return
    # None`` to static analysis, which then flags the function as mixing
    # explicit and implicit returns.
    return None


def _shrink_to_floor_width(module):
    """Emulate a pre-#2983 checkpoint tensor on a freshly built module."""

    standard = qzeros_standard_shape(
        module.in_features,
        module.out_features,
        module.group_size,
        module.bits,
        module.pack_dtype_bits,
    )
    legacy = legacy_qzeros_columns(module.out_features, module.bits)
    if legacy >= standard[1]:
        return False
    module._buffers.pop("qzeros", None)
    module.qzeros = torch.nn.Parameter(
        torch.zeros(standard[0], legacy, dtype=torch.int32), requires_grad=False
    )
    return True


def _assert_coherent(module, *, label):
    qzeros = getattr(module, "qzeros", None)
    assert isinstance(qzeros, torch.Tensor), f"{label}: no qzeros buffer"
    assert not qzeros.is_meta, f"{label}: qzeros is still on the meta device"
    expected = qzeros_standard_shape(
        module.in_features,
        module.out_features,
        module.group_size,
        module.bits,
        module.pack_dtype_bits,
    )
    assert tuple(qzeros.shape) == expected, f"{label}: {tuple(qzeros.shape)} != {expected}"
    # A materialized buffer means the deferral is over.
    assert not getattr(module, "_HF_DEFER_SYM_QZEROS", False), f"{label}: still deferred"
    # The layout must be resolved, and must agree with what the kernel decodes.
    assert getattr(module, "_qzeros_format_established", False), f"{label}: layout unestablished"
    assert module.qzero_format() == module._load_target_qzeros_format(), f"{label}: layout disagrees"
    # A symmetric zero point is one constant, so every packed word is equal.
    if not qzeros.dtype.is_floating_point and qzeros.numel():
        assert int(torch.unique(qzeros).numel()) == 1, f"{label}: non-constant symmetric qzeros"


@pytest.mark.parametrize("cls", BUFFER_KERNELS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("out_features", ALIGNED_WIDTHS)
def test_an_aligned_legacy_layer_never_defers(cls, out_features):
    """``#6409``: a matching width must keep its checkpoint tensor.

    Deferring it hides ``qzeros`` from the loader, so a mixed device map
    raises ``qzeros is on the meta device`` inside ``dispatch_model`` before
    ``hf_gptqmodel_post_init`` can rebuild it (``#6396``).
    """

    module = _legacy_module(cls, bits=4, sym=True, out_features=out_features)
    assert module._HF_LEGACY_QZEROS is True
    assert module._HF_DEFER_SYM_QZEROS is False
    assert "qzeros" in module._buffers


@pytest.mark.parametrize("cls", BUFFER_KERNELS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("out_features", FLOOR_WIDTHS)
def test_a_floor_width_legacy_layer_defers(cls, out_features):
    """A real floor-width mismatch is the only reason to defer."""

    module = _legacy_module_or_skip(cls, bits=4, sym=True, out_features=out_features)
    assert module._HF_DEFER_SYM_QZEROS is True
    assert legacy_qzeros_columns(out_features, 4) < qzeros_standard_shape(
        IN_FEATURES, out_features, GROUP, 4, module.pack_dtype_bits
    )[1]


@pytest.mark.parametrize("cls", BUFFER_KERNELS, ids=lambda c: c.__name__)
@pytest.mark.parametrize("out_features", FLOOR_WIDTHS)
def test_an_asymmetric_floor_width_layer_refuses_loudly(cls, out_features):
    """The truncated tail never stored asym zero points, so fail closed."""

    try:
        _legacy_module(cls, bits=4, sym=False, out_features=out_features)
    except NotImplementedError as exc:
        pytest.skip(f"{cls.__name__} does not support out_features={out_features}: {exc}")
    except ValueError as exc:
        assert "legacy pre-#2983" in str(exc), exc
    else:
        pytest.fail("an asymmetric floor-width checkpoint was accepted instead of refused")


@pytest.mark.parametrize(
    "cls,bits,out_features",
    [
        (cls, bits, width)
        for cls in BUFFER_KERNELS
        for bits in KERNEL_BITS[cls]
        for width in FLOOR_WIDTHS
    ],
    ids=lambda value: value.__name__ if isinstance(value, type) else str(value),
)
def test_deferred_materialization_produces_the_kernel_layout(cls, bits, out_features):
    module = _legacy_module_or_skip(cls, bits=bits, sym=True, out_features=out_features)
    if not _shrink_to_floor_width(module):
        pytest.skip("this width has no legacy floor mismatch")
    _materialize_hf_sym_qzeros(_Box(module))
    _assert_coherent(module, label=f"{cls.__name__}/{bits}-bit/{out_features}")


@pytest.mark.parametrize(
    "bits,out_features",
    [(bits, width) for bits in (2, 4, 8) for width in FLOOR_WIDTHS],
)
def test_materialization_is_idempotent(bits, out_features):
    """A second post-init must not shift the words again (``#6383``/#``#6419``)."""

    module = _legacy_module(TorchLinear, bits=bits, sym=True, out_features=out_features)
    _shrink_to_floor_width(module)
    _materialize_hf_sym_qzeros(_Box(module))
    first = module.qzeros.clone()
    _materialize_hf_sym_qzeros(_Box(module))
    assert torch.equal(first, module.qzeros), "second materialization changed the words"


@pytest.mark.parametrize(
    "bits,out_features",
    [(bits, width) for bits in (2, 4, 8) for width in FLOOR_WIDTHS + ALIGNED_WIDTHS],
)
def test_deferral_and_a_materialized_buffer_are_mutually_exclusive(bits, out_features):
    """The marker means "the buffer is not the checkpoint tensor"."""

    module = _legacy_module(TorchLinear, bits=bits, sym=True, out_features=out_features)
    _shrink_to_floor_width(module)
    if module._HF_DEFER_SYM_QZEROS:
        _materialize_hf_sym_qzeros(_Box(module))
    qzeros = getattr(module, "qzeros", None)
    owns_buffer = "qzeros" in module._buffers
    assert not (module._HF_DEFER_SYM_QZEROS and owns_buffer and not qzeros.is_meta)


def test_a_float_qzeros_buffer_is_never_filled_with_a_packed_word():
    """``TorchAtenLinear``/``TorchFusedLinear`` rebind ``qzeros`` to affine offsets.

    Those offsets are ``0.0`` for a symmetric checkpoint and live in a float
    dtype. Writing a packed integer word there would store ~2e9 in every
    offset and destroy the layer. Only the pending ``#6157`` midpoint
    normalizer rewrites an already-materialized buffer, so this invariant is
    asserted against it when it exists and skipped otherwise.
    """

    from gptqmodel.utils import model as model_utils

    normalizer = getattr(model_utils, "_normalize_sym_qzeros_to_midpoint", None)
    if normalizer is None:
        pytest.skip("_normalize_sym_qzeros_to_midpoint is not present on this tree")

    module = _legacy_module(TorchAtenLinear, bits=4, sym=True, out_features=80)
    module._buffers.pop("qzeros", None)
    offsets = torch.zeros(4, 10, dtype=torch.float32)
    module.register_buffer("qzeros", offsets)
    module.qzero_format(format=2)
    normalizer(_Box(module))
    assert module.qzeros.dtype == torch.float32
    assert torch.equal(module.qzeros, offsets), "a float qzeros buffer was rewritten"


# ---------------------------------------------------------------------------
# Full-load invariants: the markers only mean something through a real load.
# ---------------------------------------------------------------------------

BITS = 4
HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 32
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _tiny_llama():
    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).half()


def _quantize_config(*, producer, checkpoint_format):
    return {
        "bits": BITS,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": checkpoint_format,
        "backend": "gptq_torch",
        "meta": {
            "quantizer": [f"gptqmodel:{producer}"],
            "uri": "https://github.com/modelcloud/gptqmodel",
            "damp_percent": 0.05,
            "damp_auto_increment": 0.01,
            "static_groups": False,
            "true_sequential": True,
            "mse": 0.0,
            "v2": False,
            "v2_alpha": 0.25,
            "act_group_aware": True,
            "pack_impl": "cpu",
        },
    }


def _write_checkpoint(directory, *, producer, checkpoint_format, word, floor_width):
    """Write a symmetric checkpoint whose ``qzeros`` is one known constant."""

    model = _tiny_llama()
    state = model.state_dict()
    signed = word if word < 2**31 else word - 2**32
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.rsplit(".", 1)[-1] not in PROJECTIONS:
            continue
        layer = TorchLinear(
            bits=BITS,
            group_size=GROUP,
            desc_act=False,
            sym=True,
            in_features=module.in_features,
            out_features=module.out_features,
            bias=False,
            register_buffers=True,
        )
        prefix = name + "."
        columns = layer.qzeros.shape[1]
        if floor_width:
            columns = min(columns, legacy_qzeros_columns(module.out_features, BITS))
        state[prefix + "qweight"] = layer.qweight.clone()
        state[prefix + "scales"] = layer.scales.clone()
        state[prefix + "g_idx"] = layer.g_idx.clone()
        state[prefix + "qzeros"] = torch.full(
            (layer.qzeros.shape[0], columns), signed, dtype=torch.int32
        )
        state.pop(name + ".weight")

    os.makedirs(directory, exist_ok=True)
    save_file(
        state,
        os.path.join(directory, "model.safetensors"),
        metadata={"format": "pt"},
    )
    payload = _quantize_config(producer=producer, checkpoint_format=checkpoint_format)
    config = model.config.to_dict()
    config["quantization_config"] = payload
    for name in ("config.json", "quantize_config.json"):
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            json.dump(config if name == "config.json" else payload, handle, indent=2)
    return directory


def _loaded_words(model):
    words = {}
    for name, module in model.named_modules():
        if not isinstance(module, GPTQQuantLinear):
            continue
        qzeros = getattr(module, "qzeros", None)
        if not isinstance(qzeros, torch.Tensor) or qzeros.is_meta or not qzeros.numel():
            continue
        words[name] = int(qzeros.detach().reshape(-1)[0].item()) & 0xFFFFFFFF
    return words


def _load(directory):
    return AutoModelForCausalLM.from_pretrained(str(directory), device_map="cpu")


def test_a_clean_checkpoint_word_survives_the_load(tmp_path):
    """Invariant: a correct v2 word is never rewritten.

    This is the guard the pending ``#6157`` normalization must respect: it
    repairs a uniform *non-midpoint* word, so it must leave ``0x88888888``
    alone. Reading the placeholder ``_qzeros_format`` instead of
    ``_load_target_qzeros_format`` is what would break this (``#4377``).
    """

    directory = _write_checkpoint(
        tmp_path / "clean",
        producer="7.12.4",
        checkpoint_format="gptq_v2",
        word=V2_WORD_4BIT,
        floor_width=False,
    )
    words = _loaded_words(_load(directory))
    assert words, "no quantized layer loaded"
    assert set(words.values()) == {V2_WORD_4BIT}, sorted(hex(w) for w in set(words.values()))


def test_a_v1_checkpoint_loads_as_the_equivalent_v2_word(tmp_path):
    """The v1 and v2 encodings denote the same zero point, so a load converts."""

    directory = _write_checkpoint(
        tmp_path / "v1",
        producer="7.2.0",
        checkpoint_format="gptq",
        word=V1_WORD_4BIT,
        floor_width=False,
    )
    words = _loaded_words(_load(directory))
    assert set(words.values()) == {V2_WORD_4BIT}, sorted(hex(w) for w in set(words.values()))


@pytest.mark.parametrize(
    "producer,checkpoint_format",
    [
        ("5.1.0-dev", "gptq"),
        ("7.2.0", "gptq"),
        ("7.3.3", "gptq"),
        ("7.3.4", "gptq"),
        ("7.12.4", "gptq_v2"),
    ],
)
def test_every_producer_lands_on_one_constant_layout(tmp_path, producer, checkpoint_format):
    """Pre- and post-#2983 producers converge on the same decoded zero point."""

    word = V2_WORD_4BIT if checkpoint_format == "gptq_v2" else V1_WORD_4BIT
    directory = _write_checkpoint(
        tmp_path / f"p-{producer}",
        producer=producer,
        checkpoint_format=checkpoint_format,
        word=word,
        floor_width=True,
    )
    model = _load(directory)
    words = _loaded_words(model)
    assert set(words.values()) == {V2_WORD_4BIT}, sorted(hex(w) for w in set(words.values()))
    for name, module in model.named_modules():
        if not isinstance(module, GPTQQuantLinear):
            continue
        assert not module._HF_DEFER_SYM_QZEROS, f"{name}: still deferred after load"
        qzeros = getattr(module, "qzeros", None)
        if isinstance(qzeros, torch.Tensor):
            assert not qzeros.is_meta, f"{name}: qzeros left on the meta device"
