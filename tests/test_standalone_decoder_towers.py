# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.text_backbones import (
    CohereCompassTextQModel,
    Dots3NoteTextQModel,
    Inkling2LoopTextQModel,
    Inkling2TextQModel,
    InklingTextQModel,
    MiniMaxM3VLTextQModel,
)
from tests.test_inkling2_local_port import tiny_config
from tests.test_standalone_llama import released_key_map


DEFINITIONS = {
    "cohere_compass": CohereCompassTextQModel,
    "dots3_note": Dots3NoteTextQModel,
    "inkling": InklingTextQModel,
    "inkling2": Inkling2TextQModel,
    "inkling2_loop": Inkling2LoopTextQModel,
    "minimax_m3_vl": MiniMaxM3VLTextQModel,
}


def text_config(family):
    if family in ("inkling2", "inkling2_loop"):
        config = tiny_config()["text_config"]
        if family == "inkling2_loop":
            config.update(
                num_hidden_layers=6, layer_types=["hybrid_sliding", "hybrid"] * 3,
                loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=2,
            )
    else:
        fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / f"{family}.json"
        config = json.loads(fixture.read_text())["config"]["text_config"]
    config.pop("model_type", None)
    return AutoConfig.for_model(family + "_text", **config, attn_implementation="eager")


@pytest.mark.parametrize("family", DEFINITIONS)
def test_standalone_checkpoint_decoder_and_plan(tmp_path, family):
    config = text_config(family)
    definition = DEFINITIONS[family]
    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(53)
        reference = AutoModelForCausalLM.from_config(config).eval()
        reference.save_pretrained(tmp_path, save_original_format=False)
        local, status = definition.loader.load(tmp_path, output_loading_info=True, attn_implementation="eager")
        assert not any(status.values())
        # The standalone runtime uses the canonical vocabulary while the native
        # transformers reference keeps the released projection spellings.
        assert set(released_key_map(reference, local.state_dict()).values()) == set(local.state_dict())
        ids = torch.tensor([[1, 2, 3, 4]])
        expected = reference(ids, use_cache=False).logits
        actual = local.eval()(ids, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
        assert definition.module_tree[:3] == ["model", "layers", "#"]
        for path in (*definition.calibration_device_modules, definition.pre_lm_head_norm_module):
            assert isinstance(local.get_submodule(path), torch.nn.Module)


@pytest.mark.parametrize(("family", "packed_count"), [
    ("cohere_compass", 14), ("dots3_note", 32), ("inkling", 61),
    ("inkling2", 51), ("inkling2_loop", 102), ("minimax_m3_vl", 26),
])
def test_text_decoder_awq_roundtrip(tmp_path, family, packed_count):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization import AWQConfig
    from tests.test_llama_local_port import save_tokenizer

    cfg = text_config(family)
    if family == "dots3_note":
        # GEMM packs eight output columns per word. Include the indexer and
        # the attention output gate in the packed region.
        cfg.num_attention_heads = cfg.num_key_value_heads = cfg.index_n_heads = 8
    for name in ("intermediate_size", "moe_intermediate_size", "kv_lora_rank", "q_lora_rank"):
        width = getattr(cfg, name, None)
        if width and width < 16:
            setattr(cfg, name, 16)
    src, out = tmp_path / "source", tmp_path / "packed"
    reference = AutoModelForCausalLM.from_config(cfg)
    # Each original expert bank must become three separately packed linears per expert.
    expected_experts = {
        f"{name.removesuffix('.down_proj')}.{expert}.{projection}"
        for name, weight in reference.named_parameters() if name.endswith(".experts.down_proj")
        for expert in range(weight.shape[0])
        for projection in ("gate", "up", "down")
    }
    reference.save_pretrained(src, save_original_format=False)
    del reference
    save_tokenizer(src)
    qcfg = AWQConfig(placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')))
    wrapper = GPTQModel.load(str(src), quantization=qcfg, backend=BACKEND.TORCH,
                             dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    assert type(wrapper) is DEFINITIONS[family]
    ids = torch.tensor([[1, 3, 8, 4, 9, 12, 8, 2]])
    batches = [{"input_ids": values} for values in (ids, ids.flip(-1))]
    wrapper.quantize(CalibrationConfig(dataset=batches, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    def packed_names(model):
        return {name for name, layer in model.named_modules() if isinstance(layer, BaseQuantLinear)}

    packed = packed_names(wrapper.model)
    assert {name for name in packed if ".experts." in name} == expected_experts
    if family == "inkling":
        expected_attention = {f"model.layers.{layer}.self_attn.{projection}"
                              for layer in range(2) for projection in ("q", "k", "v", "r_proj", "out")}
        expected_dense = {f"model.layers.0.mlp.{projection}" for projection in ("gate", "up", "down")}
        assert packed == expected_attention | expected_dense | expected_experts
    assert len(packed) == packed_count
    with torch.inference_mode():
        expected = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(expected).all()
    wrapper.save(str(out))
    restored = GPTQModel.load(str(out), placement=PlacementConfig(device="cpu"), backend=BACKEND.AWQ_TORCH,
                              dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    assert packed_names(restored.model) == packed
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(ids, use_cache=False).logits, expected, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["inkling2", "inkling2_loop"])
def test_default_standalone_meta_schema(family, tmp_path):
    cfg = AutoConfig.for_model(family + "_text")
    cfg.save_pretrained(tmp_path)
    loader = DEFINITIONS[family].loader
    with torch.device("meta"):
        reference = AutoModelForCausalLM.from_config(cfg)
        local = loader.build(loader.load_config(tmp_path))
    released = reference.state_dict()
    mapped = released_key_map(reference, local.state_dict())
    assert set(mapped) == set(released)
    assert {mapped[key]: tuple(released[key].shape) for key in mapped} == {
        key: tuple(value.shape) for key, value in local.state_dict().items()
    }


def test_compass_bare_config_builds_released_attention_pattern(tmp_path):
    cfg = AutoConfig.for_model("cohere_compass_text", num_hidden_layers=2,
                               layer_types=["full_attention", "sliding_attention"])
    cfg.save_pretrained(tmp_path)
    loader = CohereCompassTextQModel.loader
    with torch.device("meta"):
        model = loader.build(loader.load_config(tmp_path))
    assert model.config.rope_parameters["full_attention"] is None
    assert model.config.rope_parameters["sliding_attention"]["rope_theta"] == 50000
