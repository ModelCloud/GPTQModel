# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GGUF K-quant rows whose width does not divide the 256-element block.

llama.cpp demotes such a tensor to the block-32 type of the closest quality
(``tensor_type_fallback``) instead of padding the row. ``GGUFConfig`` mirrors
that by default, records the chosen type per module in ``dynamic``, and offers
``shape_fallback=False`` to refuse instead of substituting.
"""

from __future__ import annotations

import json
from pathlib import Path

import pcre
import pytest
import torch

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization import config as config_module
from gptqmodel.quantization.config import (
    GGUFConfig,
    QuantizeConfig,
    clone_weight_only_config_for_module,
)
from gptqmodel.utils.model import create_quant_module
from tests.tiny_tokenizer import write_tiny_tokenizer


NAME = "model.layers.0.self_attn.q_proj"


def _gguf_module(config, *, in_features: int = 896):
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    root.model.layers[0].self_attn = torch.nn.Module()
    root.model.layers[0].self_attn.q_proj = torch.nn.Linear(
        in_features, 256, bias=False
    )

    create_quant_module(
        name=NAME,
        linear_cls=GGUFTorchLinear,
        bits=config.runtime_bits,
        desc_act=False,
        dynamic={},
        group_size=-1,
        module=root,
        submodule=root.get_submodule(NAME),
        sym=True,
        device="cpu",
        lm_head_name="lm_head",
        pack_dtype=torch.int32,
        format=FORMAT.GGUF,
        register_buffers=True,
    )
    return root.get_submodule(NAME)


def test_896_wide_q4_k_row_falls_back_to_q5_0_without_padding():
    """Qwen2.5-0.5B's 896-wide layers pack as Q5_0, not a padded Q4_K row."""

    config = GGUFConfig(bits=4, format="q_k_m")
    clone = clone_weight_only_config_for_module(config, NAME, in_features=896)

    assert clone.runtime_bits.to_string() == "q5_0"
    module = _gguf_module(clone)
    assert module.gguf_tensor_qtype == "Q5_0"
    assert module.padded_in_features == 896


def test_1024_wide_q4_k_row_is_unchanged():
    """A width that divides 256 keeps the requested type and no fallback."""

    config = GGUFConfig(bits=4, format="q_k_m")
    clone = clone_weight_only_config_for_module(config, NAME, in_features=1024)

    assert clone.runtime_bits.to_string() == "q4_k_m"
    module = _gguf_module(clone, in_features=1024)
    assert module.gguf_tensor_qtype == "Q4_K"
    assert module.padded_in_features == 1024


def test_fallback_logs_the_requested_and_used_type(monkeypatch):
    messages = []
    monkeypatch.setattr(
        config_module.log, "warn", lambda message, *args, **kwargs: messages.append(message)
    )

    clone_weight_only_config_for_module(
        GGUFConfig(bits=4, format="q_k_m"), NAME, in_features=896
    )

    assert any(
        "not divisible by 256" in message
        and "Q4_K" in message
        and "Q5_0" in message
        and NAME in message
        for message in messages
    )


@pytest.mark.parametrize(
    ("bits", "fmt", "in_features", "expected"),
    [
        (4, "q_k_m", 896, "q5_0"),
        (5, "q_k_m", 896, "q5_1"),
        (6, "q_k", 896, "q8_0"),
        (2, "q_k", 896, "q4_0"),
        (3, "q_k", 896, "q4_0"),
    ],
)
def test_k_quant_fallback_table_matches_llama_cpp(bits, fmt, in_features, expected):
    clone = clone_weight_only_config_for_module(
        GGUFConfig(bits=bits, format=fmt), NAME, in_features=in_features
    )
    assert clone.runtime_bits.to_string() == expected


def test_shape_fallback_round_trips_through_the_saved_payload():
    for strict in (True, False):
        config = GGUFConfig(bits=4, format="q_k_m", shape_fallback=strict)
        payload = json.loads(json.dumps(config.to_dict()))
        assert payload["shape_fallback"] is strict
        reloaded = QuantizeConfig.from_quant_config(payload)
        assert isinstance(reloaded, GGUFConfig)
        assert reloaded.shape_fallback is strict


def test_shape_fallback_rejects_a_non_bool_value():
    with pytest.raises(TypeError, match="shape_fallback"):
        GGUFConfig(bits=4, format="q_k_m", shape_fallback="false")


def _build_tiny_fixture(model_dir: Path) -> None:
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    write_tiny_tokenizer(model_dir, texts=["tiny gguf calibration sample with enough tokens"])
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir)
    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=896,
        intermediate_size=1792,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config)
    model.save_pretrained(model_dir)


def _tiny_model(tmp_path: Path, config: GGUFConfig) -> GPTQModel:
    model_dir = tmp_path / "native"
    model_dir.mkdir()
    _build_tiny_fixture(model_dir)
    return GPTQModel.load(
        str(model_dir),
        quantization=config,
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
    )


def test_strict_mode_refuses_before_packing_and_lists_every_module(tmp_path: Path):
    model = _tiny_model(
        tmp_path, GGUFConfig(bits=4, format="q_k_m", shape_fallback=False)
    )

    with pytest.raises(ValueError) as excinfo:
        model.quantize(backend=BACKEND.TORCH)

    message = str(excinfo.value)
    assert "shape_fallback=False" in message
    for leaf in (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
    ):
        assert f"model.layers.0.{leaf}" in message
    assert "ncols=896" in message
    # `mlp.down` reads the 1792-wide intermediate size, which divides 256.
    assert "mlp.down" not in message
    assert model.quantized is False


def test_default_save_records_the_fallback_override(tmp_path: Path):
    model = _tiny_model(
        tmp_path, GGUFConfig(bits=4, format="q_k_m", shape_fallback=True)
    )
    model.quantize(backend=BACKEND.TORCH)
    save_dir = tmp_path / "quantized"
    model.save(str(save_dir))

    payload = json.loads((save_dir / "quantize_config.json").read_text())
    dynamic = payload["dynamic"]
    # The serializer stores the width-less public token, so the payload
    # round-trips through `from_quant_config` unchanged.
    assert dynamic[r"^model\.layers\.0\.self_attn\.q$"] == {"bits": 5, "format": "q_0"}
    assert dynamic[r"^model\.layers\.0\.mlp\.gate$"] == {"bits": 5, "format": "q_0"}
    assert r"^model\.layers\.0\.mlp\.down$" not in dynamic
    assert payload["shape_fallback"] is True

    reloaded_config = QuantizeConfig.load(str(save_dir))
    assert reloaded_config.to_dict() == payload

    reloaded = QuantizeConfig.from_quant_config(payload)
    clone = clone_weight_only_config_for_module(
        reloaded, "model.layers.0.self_attn.q"
    )
    assert clone.runtime_bits.to_string() == "q5_0"

    # The saved checkpoint loads through the existing GGUF kernels with the
    # recorded type and no padded row.
    loaded = GPTQModel.load(str(save_dir), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    modules = {
        name: module
        for name, module in loaded.model.named_modules()
        if isinstance(module, GGUFTorchLinear)
    }
    q = modules["model.layers.0.self_attn.q"]
    assert q.gguf_tensor_qtype == "Q5_0"
    assert q.padded_in_features == 896
    down = modules["model.layers.0.mlp.down"]
    assert down.gguf_tensor_qtype == "Q4_K"
    assert down.padded_in_features == 1792


def test_packaged_file_uses_the_fallback_type_per_module(tmp_path: Path):
    gguf = pytest.importorskip("gguf")

    from gptqmodel.packaging import GGUFPackageConfig, package

    model = _tiny_model(
        tmp_path, GGUFConfig(bits=4, format="q_k_m", shape_fallback=True)
    )
    model.quantize(backend=BACKEND.TORCH)
    save_dir = tmp_path / "quantized"
    model.save(str(save_dir))

    out = package(
        GGUFPackageConfig(model_path=str(save_dir), out_path=str(tmp_path / "tiny.gguf"))
    )
    reader = gguf.GGUFReader(str(out))
    qtypes = {tensor.name: tensor.tensor_type for tensor in reader.tensors}

    assert qtypes["blk.0.attn_q.weight"] == gguf.GGMLQuantizationType.Q5_0
    assert qtypes["blk.0.ffn_gate.weight"] == gguf.GGMLQuantizationType.Q5_0
    assert qtypes["blk.0.ffn_down.weight"] == gguf.GGMLQuantizationType.Q4_K


def test_save_fallback_replaces_stale_exact_dynamic_entry():
    from gptqmodel.models.writer import _record_gguf_block_fallbacks

    pattern = f"^{pcre.escape(NAME)}$"
    config = GGUFConfig(
        bits=4,
        format="q_k_m",
        shape_fallback=True,
        dynamic={
            pattern: {"bits": 4, "format": "q_k_m", "mse": 0.0},
            r"+:^model\.layers\.0\.": {"bits": 4, "format": "q_k_m"},
        },
    )
    module = _gguf_module(clone_weight_only_config_for_module(config, NAME, in_features=896))
    owner = torch.nn.Module()
    owner.model = torch.nn.Module()
    owner.model.model = torch.nn.Module()
    owner.model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    owner.model.model.layers[0].self_attn = torch.nn.Module()
    owner.model.model.layers[0].self_attn.q_proj = module

    _record_gguf_block_fallbacks(owner, config)

    assert config.dynamic[pattern] == {"bits": 5, "format": "q_0", "mse": 0.0}
    assert r"+:^model\.layers\.0\." in config.dynamic


def test_saved_fallback_rule_does_not_shadow_prefix_neighbor(tmp_path: Path):
    from gptqmodel.models.writer import _record_gguf_block_fallbacks

    neighbor_name = f"{NAME}_extra"
    config = GGUFConfig(
        bits=4,
        format="q_0",
        dynamic={NAME: {"bits": 4, "format": "q_k_m", "mse": 0.0}},
        offload=OffloadConfig(enabled=False),
    )
    owner = torch.nn.Module()
    owner.model = torch.nn.Module()
    owner.model.model = torch.nn.Module()
    owner.model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    attn = owner.model.model.layers[0].self_attn = torch.nn.Module()
    attn.q_proj = _gguf_module(
        clone_weight_only_config_for_module(config, NAME, in_features=896)
    )
    attn.q_proj_extra = _gguf_module(
        clone_weight_only_config_for_module(config, neighbor_name, in_features=1024),
        in_features=1024,
    )

    _record_gguf_block_fallbacks(owner, config)
    config.save(str(tmp_path))
    reloaded = QuantizeConfig.load(str(tmp_path))

    assert reloaded.dynamic[NAME] == {"bits": 4, "format": "q_k_m", "mse": 0.0}
    assert clone_weight_only_config_for_module(reloaded, neighbor_name).runtime_bits.to_string() == "q4_k_m"
    assert clone_weight_only_config_for_module(reloaded, NAME).runtime_bits.to_string() == "q5_0"
    assert reloaded.dynamic_get(NAME, "mse") == 0.0


def test_explicit_dynamic_rule_keeps_shape_fallback_through_save_and_reload(tmp_path: Path):
    name = "model.layers.0.self_attn.q"
    model = _tiny_model(
        tmp_path,
        GGUFConfig(
            bits=4,
            format="q_k_m",
            shape_fallback=True,
            dynamic={name: {"bits": 4, "format": "q_k_m"}},
        ),
    )
    model.quantize(backend=BACKEND.TORCH)

    q = model.model.get_submodule(name)
    k = model.model.get_submodule(name[:-1] + "k")
    assert q.gguf_tensor_qtype == "Q5_0"
    assert q.padded_in_features == 896
    assert q.qweight.shape == (896, 616)
    assert k.gguf_tensor_qtype == "Q5_0"
    assert k.padded_in_features == 896

    save_dir = tmp_path / "quantized"
    model.save(str(save_dir))
    payload = json.loads((save_dir / "quantize_config.json").read_text())
    assert payload["dynamic"][f"^{pcre.escape(name)}$"] == {"bits": 5, "format": "q_0"}
    assert payload["dynamic"][name] == {"bits": 4, "format": "q_k_m"}

    loaded = GPTQModel.load(str(save_dir), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    loaded_q = loaded.model.get_submodule(name)
    assert loaded_q.gguf_tensor_qtype == "Q5_0"
    assert loaded_q.padded_in_features == 896
    assert torch.equal(loaded_q.qweight, q.qweight)
