# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Issue #4380: a disk-offloaded GPTQ layer must decode as v2 in-session.

``module.state_dict()`` writes checkpoint-layout (v1) ``qzeros`` plus a
``qzeros_format=1`` marker. The old meta+hook offload stored that layout and
copied it back without ``_load_from_state_dict``, so every zero point decoded
one too low (NLL 14.06 vs 1.65 on the report's model).

The file-backed offload stores the *live* tensors and rebinds the module to
views of them, so the in-session layout never changes, while ``state_dict()``
(what a save or a checkpoint capture reads) still converts to checkpoint layout.
"""

import os

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, HubConfig, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, QuantizeConfig
from gptqmodel.utils.offload import FILE_BACKED_NAME, offload_to_disk, undo_offload_to_disk
from gptqmodel.weight_loader import mapped_bytes
from gptqmodel.weight_loader.filebacked import FILE_BACKED_ATTR


HIDDEN = 32
INTERMEDIATE = 64
VOCAB = 32
GROUP = 32
BITS = 4
# Released checkpoint spelling on the Transformers fixture model.
FIXTURE_QPROJ = "model.layers.0.self_attn.q_proj"
# Canonical runtime spelling on the GPT-QModel Llama port.
QPROJ = "model.layers.0.self_attn.q"


class _Container(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.q_proj = module


def _torchlinear(in_features, out_features, seed, sym=False):
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.1)
    scales = torch.rand(out_features, in_features // GROUP) * 0.05 + 1e-3
    if sym:
        # ``sym=True`` fixes every zero point at the midpoint. A data-dependent
        # table is not a valid symmetric checkpoint; the loader normalizes it.
        zeros = torch.full(
            (out_features, in_features // GROUP), 1 << (BITS - 1), dtype=torch.int32,
        )
    else:
        zeros = torch.randint(
            0, 1 << BITS, (out_features, in_features // GROUP), dtype=torch.int32,
        )
    module = TorchLinear(
        bits=BITS,
        group_size=GROUP,
        sym=sym,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        pack_dtype=torch.int32,
        backend=BACKEND.GPTQ_TORCH,
        bias=False,
        register_buffers=True,
        format=FORMAT.GPTQ,
    )
    module.pack_original(linear, scales, zeros)
    return module


def _offload(module, tmp_path):
    model = _Container(module)
    offload_to_disk(
        module=module,
        model=model,
        disk_path=str(tmp_path),
        force=True,
    )
    return model


def _backing(tmp_path, name="q_proj"):
    return tmp_path / name / FILE_BACKED_NAME


def _assert_file_backed(module, path):
    """The module's tensors are views of ``path`` (no meta, no offload hook)."""

    assert getattr(module, FILE_BACKED_ATTR, None) == str(path)
    assert path.is_file()
    assert not any(t.is_meta for t in list(module.parameters()) + list(module.buffers()))
    assert getattr(module, "_placement_hook", None) is None
    real = os.path.realpath(path)
    ranges = []
    with open("/proc/self/maps") as handle:
        for line in handle:
            parts = line.split(None, 5)
            if len(parts) == 6 and parts[5].strip() == real:
                low, high = (int(v, 16) for v in parts[0].split("-"))
                ranges.append((low, high))
    assert mapped_bytes(str(path)) > 0
    assert any(low <= module.qweight.data_ptr() < high for low, high in ranges), "qweight is not a file view"


def test_disk_offload_forward_matches_pre_offload(tmp_path):
    """The accelerate hook must reload qzeros in the live v2 layout."""

    module = _torchlinear(HIDDEN, HIDDEN, seed=0)
    assert module.qzero_format() == 2
    inputs = torch.randn(3, HIDDEN, dtype=torch.float16)
    reference = module(inputs).clone()
    live_qzeros = module.qzeros.clone()
    checkpoint_qzeros = module.state_dict()["qzeros"].clone()
    assert not torch.equal(live_qzeros, checkpoint_qzeros)

    _offload(module, tmp_path)
    _assert_file_backed(module, _backing(tmp_path))

    # In session the live v2 words are kept; the backing file stores them as-is.
    assert torch.equal(module.qzeros, live_qzeros)
    assert torch.equal(load_file(str(_backing(tmp_path)))["qzeros"], live_qzeros)
    # Next consumer (save / checkpoint capture): state_dict() still converts to
    # the checkpoint layout and marker.
    state = module.state_dict()
    assert torch.equal(state["qzeros"], checkpoint_qzeros)
    assert int(state["qzeros_format"]) == 1

    assert torch.equal(module(inputs), reference), (
        "the file-backed layer decoded the wrong qzeros layout; in-session output drifted"
    )


def test_undo_offload_restores_live_qzeros(tmp_path):
    """``undo_offload_to_disk`` must decode to the pre-offload weights."""

    module = _torchlinear(HIDDEN, HIDDEN, seed=1)
    live_qzeros = module.qzeros.clone()
    reference_weight = module.dequantize_weight().clone()
    inputs = torch.randn(2, HIDDEN, dtype=torch.float16)
    reference = module(inputs).clone()

    _offload(module, tmp_path)
    undo_offload_to_disk(module, device=torch.device("cpu"))

    assert module.qzero_format() == 2
    assert torch.equal(module.qzeros, live_qzeros), (
        "restored qzeros are checkpoint-layout v1 words, not the live v2 words"
    )
    assert int(module._buffers["qzeros_format"].item()) == 2
    assert torch.equal(module.dequantize_weight(), reference_weight)
    assert torch.equal(module(inputs), reference)

    # The restored marker must describe the restored words: a refill built from
    # the live buffers must not convert the v2 words a second time.
    persistent = set(module.state_dict())
    refill = {
        name: value.detach().clone()
        for name, value in module.named_buffers()
        if name in persistent
    }
    module.load_state_dict(refill)
    assert torch.equal(module.qzeros, live_qzeros)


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
    return config, LlamaForCausalLM(config).half()


def _save_tokenizer(directory):
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog", "a tiny llama sample"],
        WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    ).save_pretrained(directory)


def test_offload_bundle_round_trips_through_gptqmodel_load(tmp_path):
    """The bundle stays a valid checkpoint payload for ``GPTQModel.load``."""

    config, model = _tiny_llama()
    live_qzeros = {}
    for index, (name, linear) in enumerate(list(model.named_modules())):
        if not isinstance(linear, nn.Linear) or name == "lm_head":
            continue
        quant = _torchlinear(linear.in_features, linear.out_features, seed=index, sym=True)
        model.set_submodule(name, quant)
        live_qzeros[name] = quant.qzeros.clone()

    module = model.get_submodule(FIXTURE_QPROJ)
    before_offload = {name: value.clone() for name, value in model.state_dict().items()}

    offload_to_disk(
        module=module,
        model=model,
        disk_path=str(tmp_path / "offload"),
        force=True,
    )
    _assert_file_backed(module, tmp_path / "offload" / FIXTURE_QPROJ / FILE_BACKED_NAME)
    # The save path reads state_dict() of the file-backed model: it must be
    # the same checkpoint-layout payload as before the offload.
    after_offload = model.state_dict()
    assert set(after_offload) == set(before_offload)
    for name, value in before_offload.items():
        assert torch.equal(after_offload[name], value), name
    checkpoint_state = {
        name: value.clone()
        for name, value in after_offload.items()
        if not name.endswith(".qzeros_format")
    }

    checkpoint = tmp_path / "checkpoint"
    os.makedirs(checkpoint)
    save_file(checkpoint_state, str(checkpoint / "model.safetensors"), metadata={"format": "pt"})
    config.architectures = ["LlamaForCausalLM"]
    config.save_pretrained(str(checkpoint))
    QuantizeConfig(
        bits=BITS,
        group_size=GROUP,
        desc_act=False,
        sym=True,
        format=FORMAT.GPTQ,
        offload=OffloadConfig(enabled=False),
    ).save(str(checkpoint))
    _save_tokenizer(str(checkpoint))

    reloaded = GPTQModel.load(
        str(checkpoint),
        backend=BACKEND.GPTQ_TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        hub=HubConfig(offline=True),
    )
    reloaded_module = reloaded.model.get_submodule(QPROJ)
    assert reloaded_module.qzero_format() == 2
    assert torch.equal(reloaded_module.qzeros, live_qzeros[FIXTURE_QPROJ]), (
        "the checkpoint saved from the file-backed model did not decode to the live zeros"
    )


def _state_dict_snapshot(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def _assert_state_dict_equal(actual, expected):
    assert set(actual) == set(expected)
    for name, tensor in expected.items():
        assert torch.equal(actual[name], tensor), f"state-dict tensor drifted: {name}"


def test_forced_offload_does_not_convert_qzeros(tmp_path, monkeypatch):
    """A forced offload must not build state dicts it does not need (#5850).

    Each state dict runs the v2 -> v1 qzero conversion. The file-backed offload
    stores the live tensors, so a forced offload needs no conversion at all;
    ``force=True`` also skips the 4 KiB preflight state dict.
    """

    from gptqmodel.utils import model_dequant

    module = _torchlinear(HIDDEN, HIDDEN, seed=0)
    assert module.qzero_format() == 2
    checkpoint_before = _state_dict_snapshot(module)
    inputs = torch.randn(3, HIDDEN, dtype=torch.float16)
    reference = module(inputs).clone()

    calls = []
    original = model_dequant._revert_gptq_v1_qzeros_correction

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model_dequant, "_revert_gptq_v1_qzeros_correction", counting)

    model = _Container(module)
    offload_to_disk(module=module, model=model, disk_path=str(tmp_path), force=True)

    assert len(calls) == 0, (
        f"forced file-backed offload ran {len(calls)} v2 -> v1 conversion(s); it needs none"
    )
    _assert_file_backed(module, _backing(tmp_path))
    assert torch.equal(module(inputs), reference), "file-backed forward drifted"
    # The checkpoint view (one conversion, done by the consumer) is unchanged.
    _assert_state_dict_equal(_state_dict_snapshot(module), checkpoint_before)
    assert len(calls) == 1

    undo_offload_to_disk(module, device=torch.device("cpu"))
    assert module.qzero_format() == 2
    _assert_state_dict_equal(_state_dict_snapshot(module), checkpoint_before)
    assert torch.equal(module(inputs), reference), "restored forward drifted"


def test_non_forced_offload_still_enforces_size_threshold(tmp_path):
    """Without ``force`` the 4 KiB size preflight must still skip small modules."""

    small = _torchlinear(64, 64, seed=1)
    small_inputs = torch.randn(2, 64, dtype=torch.float16)
    small_reference = small(small_inputs).clone()
    small_model = _Container(small)

    offload_to_disk(module=small, model=small_model, disk_path=str(tmp_path / "small"))

    assert not (tmp_path / "small" / "q_proj").exists(), (
        "a below-threshold module was offloaded without force"
    )
    assert not small.qweight.is_meta
    assert torch.equal(small(small_inputs), small_reference)

    large = _torchlinear(256, 256, seed=2)
    checkpoint_before = _state_dict_snapshot(large)
    inputs = torch.randn(2, 256, dtype=torch.float16)
    reference = large(inputs).clone()
    large_model = _Container(large)

    offload_to_disk(module=large, model=large_model, disk_path=str(tmp_path / "large"))

    _assert_file_backed(large, _backing(tmp_path / "large"))
    _assert_state_dict_equal(_state_dict_snapshot(large), checkpoint_before)
    assert torch.equal(large(inputs), reference), "file-backed forward drifted"
