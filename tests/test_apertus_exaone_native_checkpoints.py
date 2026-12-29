# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.weight_loader.source import CheckpointSource
from tests.test_apertus_local_port import tiny_config as apertus_config
from tests.test_exaone_local_port import tiny_config as exaone_config


@pytest.mark.parametrize("family", ["exaone", "apertus1p5_text", "apertus1p5"])
@pytest.mark.parametrize("native_format", [False, True])
def test_upstream_safetensors_have_identical_loaded_logits_and_cache(tmp_path, family, native_format):
    local_config = exaone_config() if family == "exaone" else apertus_config(family)
    config_dict = local_config.to_dict()
    config_dict.pop("model_type")
    if family == "exaone":
        config_dict.update(attention_bias=True, mlp_bias=True, head_dim=12)
    config = AutoConfig.for_model(family, **config_dict)
    factory = AutoModelForImageTextToText if family == "apertus1p5" else AutoModelForCausalLM
    torch.manual_seed(317)
    reference = factory.from_config(config, attn_implementation="eager").eval()
    reference.save_pretrained(tmp_path, save_original_format=not native_format)
    definition = MODEL_MAP[family]
    local, report = definition.loader.load(tmp_path, output_loading_info=True, attn_implementation="eager")
    assert not any(report.values()), report
    pixels = torch.randn(1, 3, 8, 8)
    audio = torch.randn(1, 1, 17)
    media = {}
    ids = torch.tensor([[1, 6, 8, 7, 3]])
    if family == "apertus1p5":
        ids = torch.tensor([[1] + [4] * 16 + [5] * 5 + [12]])
        media = {
            "pixel_values": pixels,
            "image_sizes": torch.tensor([[8, 8]]),
            "input_values": audio,
            "padding_mask": torch.ones(1, 17, dtype=torch.long),
        }
    with torch.inference_mode():
        outputs = [model(ids, use_cache=True, **media) for model in (local, reference)]
        torch.testing.assert_close(outputs[0].logits, outputs[1].logits, atol=1e-6, rtol=1e-5)
        steps = [
            model(torch.tensor([[7]]), cache=output.cache).logits for model, output in zip((local, reference), outputs)
        ]
        torch.testing.assert_close(*steps, atol=1e-6, rtol=1e-5)
        assert torch.equal(
            local.generate(ids, **media, max_new_tokens=2, num_beams=2, do_sample=False),
            reference.generate(ids, **media, max_new_tokens=2, num_beams=2, do_sample=False),
        )

    if family == "exaone":
        # The lazy quantization shell must resolve every key just as the eager loader does.
        with torch.device("meta"):
            shell = definition.loader.build(local.config)
        source = CheckpointSource.load(
            src=str(tmp_path),
            config=local.config,
            target_model=shell,
            checkpoint_map=definition.resolve_checkpoint_map(shell),
        )
        for name, module in shell.named_modules():
            if not list(module.parameters(recurse=False)):
                continue
            source.materialize_submodule(
                target_model=shell,
                target_submodule=module,
                module_path=name,
                device=torch.device("cpu"),
                recurse=False,
                show_progress=False,
            )
        for key, value in local.state_dict().items():
            torch.testing.assert_close(shell.state_dict()[key], value, atol=0, rtol=0)
        # Saving preserves the layout the caller supplied.
        local.save(tmp_path / "roundtrip")
        with safe_open(tmp_path / "model.safetensors", framework="pt") as before:
            with safe_open(tmp_path / "roundtrip/model.safetensors", framework="pt") as after:
                assert before.keys() == after.keys()


@pytest.mark.parametrize(
    "family,count,sha",
    [
        ("exaone", 272, "ff5f8ac70963d6a0283a3b143a7c6310a7f1533489b931dfd4ac1f86ce57d661"),
        ("apertus1p5", 764, "c0cedfd0e4f4b4074b6f2610843c87b12bfe8bd2d6a7aca3c882062c4259297d"),
    ],
)
def test_released_safetensors_key_and_shape_inventory(family, count, sha):
    # EXAONE-3.5-2.4B-Instruct@ccce25bd39c141fe053e0bc75818a8f5fe962802.
    # Apertus: artificialy-sa/Apertus-v1.5-8B-FP8-DYNAMIC@8485c340d0df8415fc72bf038d9272e2790fb90a,
    # excluding its quantizer's 192 scales and audio-only synthesis backbone/head (160 tensors).
    # Fixtures preserve the upstream model dimensions and omit external dispatch/quantizer settings.
    import hashlib

    from gptqmodel.weight_loader.translate import CheckpointTranslator

    loader = MODEL_MAP[family].loader
    path = Path(__file__).parent / "fixtures" / "ports" / "apertus_exaone_schema" / f"{family}.json"
    with torch.device("meta"):
        model = loader.build(loader.load_config(path))
    physical = {key: list(tensor.shape) for key, tensor in model.state_dict().items()}
    if family == "exaone":
        assert model.lm_head.weight is model.transformer.token_embedding.weight
        del physical["lm_head.weight"]
    else:
        aliases = MODEL_MAP[family].CHECKPOINT_MAP
        physical = {CheckpointTranslator.convert_checkpoint_key(k, aliases): shape for k, shape in physical.items()}
    # Compare against published tensor names. Vision q/k/v and the "down"
    # stage container must retain their original names.
    if family == "exaone":
        text_names = {
            "token_embedding": "wte", "final_layernorm": "ln_f", "input_layernorm": "ln_1",
            "post_attn_layernorm": "ln_2", "self_attn": "attn", "attn": "attention", "q": "q_proj", "k": "k_proj",
            "v": "v_proj", "out": "out_proj", "gate": "c_fc_0", "up": "c_fc_1", "down": "c_proj",
        }
    else:
        text_names = {
            "token_embedding": "embed_tokens", "q": "q_proj", "k": "k_proj", "v": "v_proj",
            "input_layernorm": "attention_layernorm",
            "out": "o_proj", "up": "up_proj", "down": "down_proj",
        }
    vision_names = {"input_layernorm": "norm1", "post_attn_layernorm": "norm2"}
    released = {}
    for key, shape in physical.items():
        names = vision_names if key.startswith("model.vision_tokenizer.") else text_names
        released[".".join(names.get(part, part) for part in key.split("."))] = shape
    assert len(released) == count
    digest = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(physical) == count
    assert digest == sha


def test_original_apertus_config_honors_explicit_encoder_dimensions():
    payload = apertus_config("apertus1p5").to_dict()
    vision = payload.pop("vision_config")
    audio = payload.pop("audio_config")
    config = type(apertus_config("apertus1p5")).from_dict(
        {
            **payload,
            "vision_tokenizer_config": vision,
            "audio_tokenizer_config": {**audio, "model_type": "wavtokenizer"},
        }
    )
    assert config.vision_config.resolution == 8
    assert config.audio_config.hidden_size == 8
    assert config.audio_config.model_type == "wavtokenizer_encoder"


def test_exaone_native_base_model_safetensors(tmp_path):
    from transformers import AutoModel

    from gptqmodel.models.ports.exaone.modeling_exaone import ExaoneModel

    cfg = exaone_config().to_dict()
    cfg.pop("model_type")
    ref = AutoModel.from_config(AutoConfig.for_model("exaone", **cfg)).eval()
    ref.save_pretrained(tmp_path, save_original_format=False)
    local, report = ExaoneModel.load(tmp_path, output_loading_info=True)
    assert not any(report.values()), report
    ids = torch.tensor([[3, 5, 7]])
    with torch.inference_mode():
        torch.testing.assert_close(local(ids).last_hidden_state, ref(ids).last_hidden_state)
