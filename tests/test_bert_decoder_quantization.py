# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


@pytest.mark.parametrize(
    "family",
    [
        "roc_bert",
        "xmod",
        "megatron-bert",
        "roberta-prelayernorm",
        "xlm-roberta-xl",
        "rembert",
        "xlnet",
        "big_bird",
        "roformer",
        "bert",
        "bert-generation",
        "roberta",
        "camembert",
        "xlm-roberta",
        "electra",
        "ernie",
        "data2vec-text",
    ],
)
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_causal_checkpoint_public_quantize_and_reload(tmp_path, family, recipe):
    src = tmp_path / "src"
    if family == "xlnet":
        config = AutoConfig.for_model(
            family, vocab_size=48, d_model=32, n_layer=2, d_inner=64, n_head=4, attn_type="uni"
        )
    else:
        config = AutoConfig.for_model(
            family,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            vocab_size=48,
            max_position_embeddings=64,
            is_decoder=True,
        )
    if family == "xmod":
        config.default_language = "en_XX"
    if family == "big_bird":
        config.attention_type = "original_full"
    reference = AutoModelForCausalLM.from_config(config).eval()
    reference.save_pretrained(src)
    save_tokenizer(src)
    quant = recipe(placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(
        str(src), quantization=quant, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    ids = torch.tensor([[5, 8, 12, 3, 22, 17, 6, 9]])
    samples = [{"input_ids": v, "attention_mask": torch.ones_like(v)} for v in (ids, ids.flip(-1))]
    wrapper.quantize(CalibrationConfig(dataset=samples, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = {name for name, module in wrapper.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert len(packed) == (4 if family == "xlnet" else 12)
    with torch.inference_mode():
        expected = wrapper.model(ids).logits
    assert torch.isfinite(expected).all()
    target = tmp_path / "packed"
    wrapper.save(str(target))
    restored = GPTQModel.load(
        str(target), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    )
    assert {k for k, m in restored.model.named_modules() if isinstance(m, BaseQuantLinear)} == packed
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(ids).logits, expected, rtol=0, atol=0)
