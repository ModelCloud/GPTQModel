# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A symmetric checkpoint's zero points must decode the same on every kernel.

``sym=True`` fixes the GPTQ zero point at ``2 ** (bits - 1)`` for every group,
so a symmetric checkpoint's packed ``qzeros`` are redundant. Marlin's symmetric
scalar types ignore them and apply that implicit midpoint; the portable kernels
(``TorchLinear``, the CPU AVX512 kernels, ...) decode them.
When the stored words hold some other constant the two families disagree and
the portable kernels shift every weight by ``(midpoint - stored) * scale`` --
silently, because the word is still a well-formed packed integer (#6157).

The published trigger was a v2->v1 re-serialization that subtracted the 4-bit
``0x11111111`` constant from 8-bit words, turning ``0x80808080`` into
``0x6F6F6F6F``. The affected layers then produced ``"fade fade fade ..."`` on
CPU/TORCH/TRITON while CUDA ``AUTO`` (Marlin) stayed correct.

``gptqmodel_post_init`` now normalizes every ``sym=True`` table back to the
midpoint, so every kernel decodes the same weights. An asymmetric module
(``sym=False``) is left alone because its per-group zero points are real.
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from gptqmodel.nn_modules.qlinear import (
    GPTQQuantLinear,
    qzeros_symmetric_word,
    qzeros_word_for_dtype,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils import model as model_utils
from tests.tiny_tokenizer import write_tiny_tokenizer


GROUP = 32
HIDDEN = 64
INTERMEDIATE = 128
VOCAB = 32
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# The exact #6157 word: the v1 8-bit midpoint ``0x7F7F7F7F`` with the 4-bit
# constant subtracted twice, i.e. what a 1.5.x writer stored for an 8-bit
# ``dynamic`` override. The 4-bit entry is an arbitrary wrong constant.
CORRUPT_WORDS = {4: 0x66666666, 8: 0x6F6F6F6F}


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


def _quantize_config(bits):
    """A ``quantize_config.json`` the bridge accepts, pinned to ``TorchLinear``.

    ``gptq_torch`` keeps the CPU test on a checkpoint-layout ``qzeros`` buffer;
    the AUTO CPU kernel may rebind ``qzeros`` to a private int4pack layout.
    """

    return {
        "bits": bits,
        "group_size": GROUP,
        "desc_act": False,
        "sym": True,
        "quant_method": "gptq",
        "checkpoint_format": "gptq",
        "backend": "gptq_torch",
        "meta": {
            "quantizer": ["gptqmodel:1.5.1-dev"],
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


def _build_checkpoint(directory, *, bits, wrong_word=None):
    """Write a tiny symmetric GPTQ checkpoint, optionally with corrupt words."""

    model = _tiny_llama()
    state = model.state_dict()

    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.rsplit(".", 1)[-1] not in PROJECTIONS:
            continue
        layer = TorchLinear(
            bits=bits,
            group_size=GROUP,
            desc_act=False,
            sym=True,
            in_features=module.in_features,
            out_features=module.out_features,
            bias=False,
            register_buffers=True,
        )
        prefix = name + "."
        state[prefix + "qweight"] = layer.qweight.clone()
        state[prefix + "scales"] = layer.scales.clone()
        state[prefix + "g_idx"] = layer.g_idx.clone()
        qzeros = layer.qzeros.clone()
        # A freshly built kernel holds a placeholder word, not the zero point it
        # would decode. Write the v1 checkpoint convention the config declares
        # (``checkpoint_format: gptq``) so the clean fixture is a *valid*
        # symmetric checkpoint and only the corrupt one differs.
        qzeros.fill_(qzeros_symmetric_word(bits, layer.pack_dtype_bits, stored=True))
        if wrong_word is not None:
            qzeros.fill_(wrong_word)
        state[prefix + "qzeros"] = qzeros
        state.pop(name + ".weight")

    os.makedirs(directory, exist_ok=True)
    save_file(state, os.path.join(directory, "model.safetensors"), metadata={"format": "pt"})
    payload = _quantize_config(bits)
    config = model.config.to_dict()
    config["quantization_config"] = payload
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    with open(os.path.join(directory, "quantize_config.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    # GPTQModel.load reads a tokenizer with the checkpoint.
    write_tiny_tokenizer(directory, vocab_size=VOCAB)
    return directory


def _load(directory):
    return AutoModelForCausalLM.from_pretrained(str(directory))


def _logits(model):
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids).logits
    assert torch.isfinite(out.float()).all()
    return out.float()


def _qzeros_words(model):
    """The raw packed words each loaded module decodes, keyed by module name."""

    return {
        name: module.qzeros.detach().reshape(-1).to(torch.int64).tolist()
        for name, module in model.named_modules()
        if isinstance(module, GPTQQuantLinear)
        and isinstance(getattr(module, "qzeros", None), torch.Tensor)
        and "qzeros" in getattr(module, "_buffers", {})
    }


class _WarnRecorder:
    def __init__(self):
        self.messages = []

    def __call__(self, message, *args, **kwargs):
        self.messages.append(str(message))

    def __getattr__(self, name):
        # ``log.warn.once(...)`` and ``log.warn(...)`` both record.
        return self.__call__


class _Noop:
    def __call__(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return self


class _LogRecorder:
    def __init__(self):
        self.warn = _WarnRecorder()

    def __getattr__(self, name):
        return _Noop()


@pytest.mark.parametrize("bits", [4, 8])
def test_corrupt_sym_checkpoint_loads_like_the_clean_one(tmp_path, bits):
    """#6157: a uniform non-midpoint ``qzeros`` must not change the weights."""

    clean = _load(_build_checkpoint(tmp_path / "clean", bits=bits))
    corrupt = _load(
        _build_checkpoint(tmp_path / "corrupt", bits=bits, wrong_word=CORRUPT_WORDS[bits])
    )

    clean_words = _qzeros_words(clean)
    corrupt_words = _qzeros_words(corrupt)
    assert corrupt_words, "fixture must quantize at least one projection"
    assert corrupt_words == clean_words, (
        "a symmetric checkpoint's corrupt qzeros must be normalized to the same "
        "words a clean checkpoint holds"
    )

    torch.testing.assert_close(_logits(corrupt), _logits(clean), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [4, 8])
def test_corrupt_sym_qzeros_is_reported_once(tmp_path, monkeypatch, bits):
    """The repair must name what it changed instead of silently rewriting."""

    recorder = _LogRecorder()
    monkeypatch.setattr(model_utils, "log", recorder)

    _load(_build_checkpoint(tmp_path / "corrupt", bits=bits, wrong_word=CORRUPT_WORDS[bits]))

    assert recorder.warn.messages, "a normalized symmetric checkpoint must be logged"
    message = recorder.warn.messages[0]
    assert "#6157" in message
    assert f"{bits}-bit" in message
    assert "q_proj" in message


@pytest.mark.parametrize("bits", [4, 8])
def test_clean_sym_checkpoint_is_not_rewritten_or_logged(tmp_path, monkeypatch, bits):
    """A midpoint checkpoint must not even reach the repair branch."""

    recorder = _LogRecorder()
    monkeypatch.setattr(model_utils, "log", recorder)

    _load(_build_checkpoint(tmp_path / "clean", bits=bits))

    assert not [m for m in recorder.warn.messages if "#6157" in m]


def _single_layer(bits, sym):
    layer = TorchLinear(
        bits=bits,
        group_size=GROUP,
        desc_act=False,
        sym=sym,
        in_features=HIDDEN,
        out_features=INTERMEDIATE,
        bias=False,
        register_buffers=True,
    )
    # A freshly built kernel still holds the constructor placeholder (v1) and
    # ``TorchLinear`` decodes v2, so record the layout a real load resolves
    # before the words are compared. Normalizing an unresolved layout would
    # rewrite a correct v2 word to the v1 word.
    layer.qzero_format(format=2)
    return layer


class _Holder(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj = layer


@pytest.mark.parametrize("bits", [4, 8])
def test_data_dependent_sym_qzeros_is_normalized(bits):
    """A per-group table under ``sym=True`` must not decode differently per kernel.

    Marlin's symmetric scalar types ignore ``qzeros`` and apply the midpoint,
    while the portable kernels read the table. Leaving a data-dependent table
    in place therefore makes the same checkpoint produce different weights
    depending on the backend. ``sym=True`` is authoritative, so normalize it.
    """

    layer = _single_layer(bits, sym=True)
    table = torch.arange(
        layer.qzeros.numel(), dtype=layer.qzeros.dtype, device=layer.qzeros.device
    ).reshape(layer.qzeros.shape)
    layer.qzeros.data.copy_(table)

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    expected = qzeros_symmetric_word(bits, layer.pack_dtype_bits, stored=False)
    assert torch.equal(
        layer.qzeros,
        torch.full_like(layer.qzeros, qzeros_word_for_dtype(expected, layer.qzeros.dtype)),
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_asymmetric_qzeros_is_left_alone(bits):
    """``sym=False`` stores a real per-group zero point, so it is never rewritten."""

    layer = _single_layer(bits, sym=False)
    layer.qzeros.data.fill_(CORRUPT_WORDS[bits])
    before = layer.qzeros.clone()

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    assert torch.equal(layer.qzeros, before)


@pytest.mark.parametrize("bits", [4, 8])
def test_uniform_non_midpoint_word_is_normalized_in_place(bits):
    """The unit-level contract the load path relies on."""

    layer = _single_layer(bits, sym=True)
    layer.qzeros.data.fill_(CORRUPT_WORDS[bits])

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    words = set(layer.qzeros.reshape(-1).tolist())
    assert len(words) == 1
    word = words.pop() & 0xFFFFFFFF
    assert word == qzeros_symmetric_word(
        bits, layer.pack_dtype_bits, stored=False
    ), f"expected the v2 midpoint word, got {word:#010x}"


@pytest.mark.parametrize("bits", [4, 8])
def test_a_clean_v2_checkpoint_word_is_not_rewritten(bits):
    """A correct v2 word must survive; only a *wrong* constant is repaired.

    ``_qzeros_format`` starts as the constructor placeholder (v1) and a
    ``REQUIRES_FORMAT_V2`` kernel decodes v2 while that placeholder is still
    set (#4377). Reading the placeholder here turned a correct
    ``0x88888888`` into the v1 ``0x77777777``, which then decoded every weight
    one step off -- the opposite of this repair.
    """

    layer = _single_layer(bits, sym=True)
    # A kernel that has not resolved its layout yet: ``REQUIRES_FORMAT_V2``
    # still decodes v2 while the marker holds the constructor placeholder.
    layer._qzeros_format = 1
    layer._qzeros_format_established = False
    clean = qzeros_symmetric_word(bits, layer.pack_dtype_bits, stored=False)
    layer.qzeros.data.fill_(qzeros_word_for_dtype(clean, layer.qzeros.dtype))
    before = layer.qzeros.clone()

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    assert torch.equal(layer.qzeros, before), (
        f"a clean v2 checkpoint word {clean:#010x} was rewritten to "
        f"{int(layer.qzeros.reshape(-1)[0]) & 0xFFFFFFFF:#010x}"
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_an_unresolved_qzeros_layout_is_not_guessed(bits):
    """A module whose layout is still the constructor placeholder is skipped."""

    layer = _single_layer(bits, sym=True)
    # Rewind to the state a kernel has before packing/loading resolves it.
    layer._qzeros_format = 1
    layer._qzeros_format_established = False
    layer.qzeros.data.fill_(CORRUPT_WORDS[bits])
    before = layer.qzeros.clone()

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    assert torch.equal(layer.qzeros, before)


@pytest.mark.parametrize("bits", [4, 8])
def test_a_float_affine_offset_buffer_is_left_alone(bits):
    """``TorchAtenLinear``/``TorchFusedLinear`` keep int4pack affine offsets.

    For a symmetric checkpoint those offsets are exactly ``0``, so the
    uniform-word test matches. Filling a float buffer with a packed word
    stores ~2e9 in every offset and destroys the layer.
    """

    layer = _single_layer(bits, sym=True)
    layer.qzeros = torch.zeros_like(layer.qzeros, dtype=torch.float32)
    before = layer.qzeros.clone()

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    assert torch.equal(layer.qzeros, before)


@pytest.mark.parametrize("bits", [4, 8])
def test_an_offloaded_symmetric_checkpoint_is_repaired_like_a_resident_one(tmp_path, bits):
    """A disk-offloaded layer must decode the same words as a resident one (#6157).

    The decoder layers are stored in the offload directory (``disk>cpu``) and
    re-read for every forward. Offload must not change the weights: the
    offloaded load must produce exactly the logits of the clean checkpoint, like
    the resident load of the same corrupt checkpoint. (The Transformers
    ``device_map="auto"`` + ``offload_folder`` spelling cannot run in a
    GPT-QModel process, #6471.)
    """

    from gptqmodel import GPTQModel, PlacementConfig
    from gptqmodel.weight_loader import Placement

    clean = GPTQModel.load(str(_build_checkpoint(tmp_path / "clean", bits=bits)), placement=PlacementConfig(device="cpu")).model
    checkpoint = _build_checkpoint(
        tmp_path / "corrupt", bits=bits, wrong_word=CORRUPT_WORDS[bits]
    )
    resident = GPTQModel.load(str(checkpoint), placement=PlacementConfig(device="cpu")).model

    offload_dir = tmp_path / "offload"
    offloaded = GPTQModel.load(
        str(checkpoint),
        placement=PlacementConfig(plan=Placement({"": "cpu", "model.layers": "disk>cpu"}, offload_dir=str(offload_dir))),
    ).model
    assert "disk" in {str(place) for place in offloaded.hf_device_map.values()}, (
        "the fixture must actually be offloaded, or this test proves nothing"
    )

    # Compare against the *clean* checkpoint, not only against the resident
    # load: a build that repairs neither placement would still satisfy
    # ``offloaded == resident`` while decoding both with the wrong zero point.
    assert _qzeros_words(clean), "fixture must quantize at least one projection"
    assert _qzeros_words(resident) == _qzeros_words(clean)
    torch.testing.assert_close(_logits(resident), _logits(clean), rtol=0, atol=0)
    torch.testing.assert_close(_logits(offloaded), _logits(clean), rtol=0, atol=0)


def _kernel_zero_point_table(layer):
    """The state ``TorchCpuAvx512Linear`` holds after its first forward.

    The kernel replaces the packed checkpoint words with a per-field zero-point
    byte table: ``uint8``, one entry per ``(group, output)`` pair, every value
    the symmetric midpoint ``8``. It is correct kernel state, and its values are
    uniform, so a midpoint heuristic that only looks at values mistakes it for a
    corrupt packed word.
    """

    groups = -(-layer.in_features // layer.group_size)
    return torch.full(
        (groups, layer.out_features),
        1 << (layer.bits - 1),
        dtype=torch.uint8,
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_a_kernel_runtime_zero_point_table_is_not_rewritten(bits):
    """A rebound kernel layout must be left alone instead of crashing the fill.

    ``TorchCpuAvx512Linear`` rebinds ``qzeros`` to a ``uint8`` byte table after
    the first forward. The normalizer used to see a uniform integer buffer,
    treat it as a corrupt packed word, and ``fill_`` it with the packed word --
    raising ``value cannot be converted to type uint8_t without overflow`` on a
    second ``gptqmodel_post_init``.
    """

    layer = _single_layer(bits, sym=True)
    table = _kernel_zero_point_table(layer)
    layer.qzeros = table
    before = layer.qzeros.clone()

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    assert torch.equal(layer.qzeros, before), (
        "a kernel-private zero-point table must not be rewritten as a packed word"
    )


@pytest.mark.parametrize("bits", [4, 8])
def test_a_packed_shape_buffer_is_still_repaired(bits):
    """The runtime-layout guard must not disable the #6157 repair itself."""

    layer = _single_layer(bits, sym=True)
    layer.qzeros.data.fill_(CORRUPT_WORDS[bits])

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    expected = qzeros_symmetric_word(bits, 32, stored=False) & 0xFFFFFFFF
    assert int(layer.qzeros.reshape(-1)[0].item()) & 0xFFFFFFFF == expected, (
        "a corrupt packed-shape buffer must still be normalized to the midpoint"
    )


def test_the_kernel_table_shape_is_not_the_packed_shape():
    """The guard's premise: the rebound table cannot be mistaken for packed words."""

    from gptqmodel.nn_modules.qlinear import qzeros_standard_shape

    layer = _single_layer(4, sym=True)
    packed = qzeros_standard_shape(
        layer.in_features, layer.out_features, layer.group_size, layer.bits, layer.pack_dtype_bits
    )
    table = tuple(_kernel_zero_point_table(layer).shape)
    assert table != packed, (
        "the AVX512 zero-point table must be distinguishable from the packed qzeros shape"
    )


def _padded_layer(bits, columns):
    """A symmetric layer whose last qzeros word carries unused padding lanes."""

    lanes = 32 // bits
    layer = TorchLinear(
        bits=bits,
        group_size=GROUP,
        desc_act=False,
        sym=True,
        in_features=HIDDEN,
        out_features=(columns - 1) * lanes + lanes // 2,
        bias=False,
        register_buffers=True,
    )
    layer.qzero_format(format=2)
    return layer


def _fill_with_padding(layer, word, padding_word):
    lanes = layer.pack_dtype_bits // layer.bits
    real = (1 << (layer.bits * (layer.out_features % lanes))) - 1
    words = torch.full(layer.qzeros.shape, word, dtype=torch.int64)
    words[:, -1] = (word & real) | (padding_word & ~real & 0xFFFFFFFF)
    signed = torch.where(words >= 2**31, words - 2**32, words)
    layer.qzeros.data.copy_(signed.to(layer.qzeros.dtype))


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("bits", [4, 8])
def test_padding_lanes_do_not_make_a_clean_word_look_corrupt(bits, columns, monkeypatch):
    """A v1->v2 load leaves the unused lanes of the last word at 0 (``0x00008888``).

    Only the lanes below ``out_features`` decode weights, so a word whose real
    lanes all hold the midpoint is clean and must be neither rewritten nor
    reported.
    """

    layer = _padded_layer(bits, columns)
    clean = qzeros_symmetric_word(bits, layer.pack_dtype_bits, stored=False)
    _fill_with_padding(layer, clean, 0)
    before = layer.qzeros.clone()
    recorder = _LogRecorder()
    monkeypatch.setattr(model_utils, "log", recorder)

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    assert torch.equal(layer.qzeros, before)
    assert not [m for m in recorder.warn.messages if "#6157" in m]


@pytest.mark.parametrize("columns", [1, 2])
@pytest.mark.parametrize("bits", [4, 8])
def test_a_corrupt_word_with_padding_lanes_is_still_repaired(bits, columns):
    layer = _padded_layer(bits, columns)
    _fill_with_padding(layer, CORRUPT_WORDS[bits], 0)

    model_utils._normalize_sym_qzeros_to_midpoint(_Holder(layer))

    words = {int(w) & 0xFFFFFFFF for w in layer.qzeros.reshape(-1).tolist()}
    assert words == {qzeros_symmetric_word(bits, layer.pack_dtype_bits, stored=False)}
