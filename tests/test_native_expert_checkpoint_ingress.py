# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib
import json
from pathlib import Path

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from safetensors.torch import save_file

from gptqmodel.models.local import local_model_loader


PARITY_FIXTURES = Path(__file__).parent / "fixtures" / "ports" / "native_parity"


@pytest.mark.parametrize(("family", "pairs"), [
    ("cohere2_moe", (
        ("model.layers.1.mlp.experts.down_proj", "model.layers.1.mlp.experts.down"),
    )),
    ("jamba", (
        ("model.layers.1.feed_forward.experts.gate_up_proj", "model.layers.1.mlp.experts.gate_up_proj"),
        ("model.layers.1.feed_forward.experts.down_proj", "model.layers.1.mlp.experts.down"),
    )),
    ("lfm2_moe", (
        ("model.layers.1.feed_forward.experts.gate_up_proj", "model.layers.1.mlp.experts.gate_up_proj"),
        ("model.layers.1.feed_forward.experts.down_proj", "model.layers.1.mlp.experts.down"),
    )),
    ("nemotron_h", (
        ("model.norm_f.weight", "model.final_layernorm.weight"),
        ("model.layers.3.mixer.q_proj.weight", "model.layers.3.mixer.q.weight"),
        ("model.layers.1.mixer.experts.up_proj", "model.layers.1.mixer.experts.up"),
    )),
])
def test_stock_conversion_installs_canonical_weights(family, pairs, tmp_path):
    spec = json.loads((PARITY_FIXTURES / f"{family}.json").read_text())
    config_module = importlib.import_module(f"transformers.models.{family}.{spec['config_module']}")
    modeling_file, model_class = next(pair for pair in spec["model_classes"] if pair[1].endswith("ForCausalLM"))
    model_module = importlib.import_module(f"transformers.models.{family}.{modeling_file}")
    config = getattr(config_module, spec["config_class"]).from_dict(spec["config"])
    torch.manual_seed(80)
    stock = getattr(model_module, model_class)(config).eval()
    with torch.no_grad():
        for stock_key, _ in pairs:
            if stock_key.endswith(".norm_f.weight"):
                stock.get_parameter(stock_key).copy_(torch.linspace(0.8, 1.2, config.hidden_size))
    stock.save_pretrained(tmp_path)
    if family == "nemotron_h":
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        from gptqmodel import GPTQModel

        vocabulary = {str(i): i for i in range(config.vocab_size)}
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="0")),
            unk_token="0",
        )
        loaded = GPTQModel.load(str(tmp_path), tokenizer=tokenizer, device="cpu", dtype=torch.float32).model.eval()
    else:
        loaded = local_model_loader(family).from_pretrained(tmp_path).eval()
    for stock_key, native_key in pairs:
        torch.testing.assert_close(loaded.state_dict()[native_key], stock.state_dict()[stock_key], rtol=0, atol=0)

    tokens = torch.tensor([[2, 6, 10, 13]])
    with eager_torch_ssm_kernels(), torch.inference_mode():
        expected = stock(tokens, use_cache=False).logits
        observed = loaded(tokens, use_cache=False).logits
    torch.testing.assert_close(observed, expected, rtol=2e-6, atol=2e-6)


def test_fused_expert_bank_uses_its_canonical_slot(tmp_path):
    from gptqmodel.models.ports.native.cohere2_moe.modeling_cohere2_moe import (
        Cohere2MoeConfig,
        Cohere2MoeForCausalLM,
    )

    fixture = json.loads((PARITY_FIXTURES / "cohere2_moe.json").read_text())
    config = Cohere2MoeConfig.from_dict(fixture["config"])
    model = Cohere2MoeForCausalLM(config).eval()
    config.save_pretrained(tmp_path)
    weights = model.state_dict()
    canonical = "model.layers.1.mlp.experts.down"
    bank = torch.arange(weights[canonical].numel(), dtype=torch.float32).reshape(weights[canonical].shape) / 128
    weights[canonical] = bank
    save_file(dict(weights), str(tmp_path / "model.safetensors"))

    loader = local_model_loader("cohere2_moe")
    baseline = loader.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(baseline.state_dict()[canonical], bank, rtol=0, atol=0)

    weights[canonical + "_proj"] = weights.pop(canonical)
    save_file(dict(weights), str(tmp_path / "model.safetensors"))
    loaded = loader.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(loaded.state_dict()[canonical], bank, rtol=0, atol=0)
