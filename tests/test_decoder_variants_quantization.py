# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file
from test_decoder_variants_local import CASES
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


@pytest.mark.parametrize(("model_type", "prefix", "specific"), CASES)
@pytest.mark.parametrize("recipe", [AWQConfig, GPTQConfig])
def test_public_quantization_packs_decoder_projections(model_type, prefix, specific, recipe, tmp_path):
    src = tmp_path / "source"
    attrs = {
        "vocab_size": 64,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "attn_implementation": "eager",
    }
    config = AutoConfig.for_model(model_type, **(attrs | specific))
    model = AutoModelForCausalLM.from_config(config).eval()
    model.save_pretrained(src, save_original_format=True)
    if model_type == "axk1":
        # SKT publishes stacked experts, one extra dense-layer norm and no router bias.
        weights = {
            name.replace("mlp.post_mlp_layernorm.", "post_mlp_layernorm."): value.contiguous()
            for name, value in model.state_dict().items()
            if not name.endswith("e_score_correction_bias")
        }
        weights["model.layers.1.post_mlp_layernorm.weight"] = torch.ones(config.hidden_size)
        save_file(weights, src / "model.safetensors")
    if model_type == "ministral":
        # mistralai/Ministral-8B-Instruct-2410 used the legacy Mistral identifier.
        path = src / "config.json"
        release = json.loads(path.read_text())
        release.update(model_type="mistral", architectures=["MistralForCausalLM"])
        path.write_text(json.dumps(release))
    save_tokenizer(src)
    wrapper = GPTQModel.load(
        str(src),
        quantization=recipe(
            placement=PlacementConfig(device="cpu"),
            bits=4,
            group_size=16,
            fallback=None,
            offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
        ),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert type(wrapper) is MODEL_MAP[model_type]
    ids = torch.tensor([[1, 3, 7, 9, 4, 15, 8, 11]])
    rows = [{"input_ids": ids}, {"input_ids": ids.flip(-1)}]
    targets = {
        n for n, m in wrapper.model.named_modules() if n.startswith("model.layers.") and isinstance(m, torch.nn.Linear)
    }
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = {n for n, m in wrapper.model.named_modules() if isinstance(m, BaseQuantLinear)}
    assert packed == targets
    with torch.inference_mode():
        expected = wrapper.model(ids, use_cache=False).logits
    assert expected.isfinite().all()
    wrapper.save(str(tmp_path / "packed"))
    restored = GPTQModel.load(
        str(tmp_path / "packed"),
        backend=BACKEND.AWQ_TORCH if recipe is AWQConfig else BACKEND.TORCH,
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float16),
        attn=EagerAttn(),
    )
    assert {n for n, m in restored.model.named_modules() if isinstance(m, BaseQuantLinear)} == targets
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(ids, use_cache=False).logits, expected, atol=0, rtol=0)
