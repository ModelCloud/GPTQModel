# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""LFM2-MoE routed experts use the released ``w1/w3/w2`` checkpoint names.

``LiquidAI/LFM2-8B-A1B`` stores every routed expert as
``...feed_forward.experts.<n>.w1/w3/w2.weight`` and vLLM's
``Lfm2MoeForCausalLM`` reads exactly those names. The defused runtime keeps
the experts as canonical ``gate``/``up``/``down`` linears, so a writer that
publishes the runtime names produces a checkpoint vLLM loads with
uninitialized experts (issue #6283). The loader also rejected checkpoints that
use the released names. Older GPT-QModel releases wrote
``gate_proj``/``up_proj``/``down_proj``; those checkpoints stay loadable.

These tests use a tiny random LFM2-MoE model on CPU: no 8B download and no
vLLM needed. The vLLM-name test is skipped when vLLM is not installed.
"""

from __future__ import annotations

import shutil

import pcre
import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeConfig
from gptqmodel.models.definitions.lfm2_moe import LFM2MoeQModel
from gptqmodel.models.ports.native.lfm2_moe.configuration_lfm2_moe import Lfm2MoeConfig
from gptqmodel.models.ports.native.lfm2_moe.modeling_lfm2_moe import Lfm2MoeForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import FORMAT


_EXPERT_KEY = pcre.compile(
    r"^(?P<prefix>.*\.(?:feed_forward|mlp)\.experts\.(?P<index>\d+)\.)"
    r"(?P<projection>gate_proj|up_proj|down_proj|gate|up|down|w1|w2|w3)"
    r"(?P<suffix>\..*)$"
)

_TO_RELEASED = {
    "gate_proj": "w1", "up_proj": "w3", "down_proj": "w2",
    "gate": "w1", "up": "w3", "down": "w2",
}
_TO_RUNTIME = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
_CANONICAL = ("gate", "up", "down")


def _tiny_config() -> Lfm2MoeConfig:
    return Lfm2MoeConfig(
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=99,
        num_experts=4,
        num_experts_per_tok=2,
        num_dense_layers=1,
        layer_types=["full_attention", "conv"],
        max_position_embeddings=64,
    )


def _rename_expert_projections(tensors, mapping):
    renamed = {}
    for name, tensor in tensors.items():
        match = _EXPERT_KEY.match(name)
        if match is not None:
            name = (
                match.group("prefix")
                + mapping.get(match.group("projection"), match.group("projection"))
                + match.group("suffix")
            )
        renamed[name] = tensor
    return renamed


def _copy_checkpoint_with_expert_names(source, target, mapping):
    shutil.copytree(source, target)
    index = target / "model.safetensors.index.json"
    if index.exists():
        index.unlink()
    tensors = _rename_expert_projections(load_file(str(source / "model.safetensors")), mapping)
    save_file(tensors, str(target / "model.safetensors"), metadata={"format": "pt"})
    return load_file(str(target / "model.safetensors"))


def _expert_projections(tensors):
    return {
        match.group("projection")
        for name in tensors
        if (match := _EXPERT_KEY.match(name)) is not None
    }


def _expert_indices(tensors):
    return {
        int(match.group("index"))
        for name in tensors
        if (match := _EXPERT_KEY.match(name)) is not None
    }


def _forward_logits(model):
    with torch.inference_mode():
        return model.model(
            input_ids=torch.arange(4, 20).unsqueeze(0),
            attention_mask=torch.ones(1, 16, dtype=torch.long),
        ).logits


@pytest.fixture(scope="module")
def quantized_lfm2_moe(tmp_path_factory):
    """Quantize a tiny LFM2-MoE model on CPU and save it with this writer."""

    root = tmp_path_factory.mktemp("lfm2_moe_6283")
    native = root / "native"
    native.mkdir()
    torch.manual_seed(6283)
    Lfm2MoeForCausalLM(_tiny_config()).eval().save(native)
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(
            WordLevel({f"tok{i}": i for i in range(99)}, unk_token="tok3")
        ),
        pad_token="tok0",
        bos_token="tok1",
        eos_token="tok2",
        unk_token="tok3",
    )
    tokenizer.save(native)

    quantize_config = QuantizeConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        lm_head=False,
        placement=PlacementConfig(device="cpu"),
        format=FORMAT.GPTQ,
    )
    model = GPTQModel.load(
        str(native),
        quantization=quantize_config,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    inputs = {
        "input_ids": torch.arange(4, 36).unsqueeze(0),
        "attention_mask": torch.ones(1, 32, dtype=torch.long),
    }
    model.quantize(CalibrationConfig(dataset=[inputs]), backend=BACKEND.TORCH)

    saved = root / "quantized"
    model.save(str(saved))
    return saved


def test_definition_maps_routed_experts_both_ways():
    save = LFM2MoeQModel.checkpoint_key_for_save
    load = LFM2MoeQModel.checkpoint_key_for_load

    prefix = "model.layers.2.feed_forward.experts.0."
    assert save(prefix + "gate_proj.qweight") == prefix + "w1.qweight"
    assert save(prefix + "up_proj.scales") == prefix + "w3.scales"
    assert save(prefix + "down_proj.qzeros") == prefix + "w2.qzeros"
    assert load(prefix + "w1.qweight") == prefix + "gate.qweight"
    assert load(prefix + "w3.scales") == prefix + "up.scales"
    assert load(prefix + "w2.qzeros") == prefix + "down.qzeros"

    # Both directions pass already-converted keys through, so a re-save or a
    # legacy checkpoint is not renamed twice.
    for name in (
        prefix + "w1.qweight",
        prefix + "w2.qweight",
        prefix + "w3.qweight",
        prefix + "gate_proj.qweight",
        prefix + "up_proj.qweight",
        prefix + "down_proj.qweight",
        prefix + "gate.qweight",
        prefix + "up.qweight",
        prefix + "down.qweight",
    ):
        assert save(save(name)) == save(name)
        assert load(load(name)) == load(name)

    # Dense and routed MLPs both publish the released w1/w3/w2 leaves.
    dense = "model.layers.0.mlp."
    assert save(dense + "gate.qweight") == dense + "w1.qweight"
    assert save(dense + "up.scales") == dense + "w3.scales"
    assert save(dense + "down.qzeros") == dense + "w2.qzeros"
    assert load(dense + "w1.qweight") == dense + "gate.qweight"
    assert load(dense + "w3.scales") == dense + "up.scales"
    assert load(dense + "w2.qzeros") == dense + "down.qzeros"

    # Attention, convolution, router and bias tensors must not be touched.
    for name in (
        "model.layers.0.feed_forward.w1.qweight",
        "model.layers.0.feed_forward.w2.qweight",
        "model.layers.0.feed_forward.w3.qweight",
        "model.layers.2.self_attn.q_proj.qweight",
        "model.layers.2.conv.in_proj.qweight",
        "model.layers.2.feed_forward.gate.weight",
        "model.layers.2.feed_forward.expert_bias",
    ):
        assert save(name) == name
        assert load(name) == name


def test_save_writes_released_expert_names(quantized_lfm2_moe):
    saved = load_file(str(quantized_lfm2_moe / "model.safetensors"))

    expert_indices = _expert_indices(saved)
    assert expert_indices, "the saved checkpoint has no routed-expert tensors"
    assert _expert_projections(saved) == {"w1", "w2", "w3"}
    for index in expert_indices:
        prefix = f"model.layers.1.mlp.experts.{index}."
        for projection in ("w1", "w2", "w3"):
            assert prefix + projection + ".qweight" in saved

    # The dense MLP publishes the released leaves; the canonical runtime keeps
    # canonical attention names.
    for name in (
        "model.layers.0.mlp.w1.qweight",
        "model.layers.0.mlp.w2.qweight",
        "model.layers.0.mlp.w3.qweight",
    ):
        assert name in saved
    assert "model.layers.0.self_attn.q.qweight" in saved
    assert "model.layers.1.conv.in_proj.qweight" in saved
    assert "model.layers.1.mlp.router.weight" in saved

    assert not any(
        name.startswith("model.layers.1.mlp.experts.")
        and any(f".{projection}." in name for projection in (*_CANONICAL, *_TO_RUNTIME.values()))
        for name in saved
    )


def test_save_load_round_trip(quantized_lfm2_moe):
    saved = load_file(str(quantized_lfm2_moe / "model.safetensors"))
    assert _expert_projections(saved) == {"w1", "w2", "w3"}

    reloaded = GPTQModel.load(
        str(quantized_lfm2_moe), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )

    for index in _expert_indices(saved):
        for runtime_name in _CANONICAL:
            module = reloaded.model.get_submodule(
                f"model.layers.1.mlp.experts.{index}.{runtime_name}"
            )
            assert torch.isfinite(module.dequantize_weight()).all()

    logits = _forward_logits(reloaded)
    assert logits.shape == (1, 16, 99)
    assert torch.isfinite(logits).all()


def test_load_checkpoint_with_released_expert_names(quantized_lfm2_moe, tmp_path):
    """A checkpoint using the released names (for example from vLLM tooling) loads."""

    released = _copy_checkpoint_with_expert_names(
        quantized_lfm2_moe, tmp_path / "released", _TO_RELEASED
    )
    assert _expert_projections(released) == {"w1", "w2", "w3"}

    # Before the loader mapping this raises "Missing required quantized weights
    # ... experts.<n>.down_proj.qweight".
    reloaded = GPTQModel.load(
        str(tmp_path / "released"), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )
    assert torch.isfinite(_forward_logits(reloaded)).all()


def test_load_legacy_gate_up_down_checkpoint(quantized_lfm2_moe, tmp_path):
    """Checkpoints written by older GPT-QModel releases keep loading."""

    legacy = _copy_checkpoint_with_expert_names(
        quantized_lfm2_moe, tmp_path / "legacy", _TO_RUNTIME
    )
    assert _expert_projections(legacy) == {"gate_proj", "up_proj", "down_proj"}

    reloaded = GPTQModel.load(
        str(tmp_path / "legacy"), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )
    assert torch.isfinite(_forward_logits(reloaded)).all()


def test_resave_legacy_checkpoint_migrates_to_released_names(quantized_lfm2_moe, tmp_path):
    """A quantized reload keeps the released layout when the checkpoint is re-saved."""

    legacy = _copy_checkpoint_with_expert_names(
        quantized_lfm2_moe, tmp_path / "legacy", _TO_RUNTIME
    )
    assert _expert_projections(legacy) == {"gate_proj", "up_proj", "down_proj"}

    model = GPTQModel.load(
        str(tmp_path / "legacy"), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )
    resaved_dir = tmp_path / "resaved"
    model.save(str(resaved_dir))

    resaved = load_file(str(resaved_dir / "model.safetensors"))
    assert _expert_projections(resaved) == {"w1", "w2", "w3"}
    reloaded = GPTQModel.load(
        str(resaved_dir), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16)
    )
    assert torch.isfinite(_forward_logits(reloaded)).all()


def test_saved_expert_names_match_vllm_ckpt_names(quantized_lfm2_moe):
    vllm_modeling = pytest.importorskip(
        "vllm.model_executor.models.lfm2_moe",
        reason=(
            "vLLM is not installed in this CPU-only environment; the released "
            "w1/w3/w2 layout is asserted directly against the saved keys instead"
        ),
    )
    model_class = getattr(vllm_modeling, "Lfm2MoeForCausalLM", None)
    ckpt_names = tuple(getattr(model_class, "ckpt_names", ()) or ())
    if not ckpt_names:
        pytest.skip("this vLLM build does not expose Lfm2MoeForCausalLM.ckpt_names")

    saved = load_file(str(quantized_lfm2_moe / "model.safetensors"))
    assert _expert_projections(saved) == set(ckpt_names)
