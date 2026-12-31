# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from tests.test_standalone_bart import check_masked_source_decoding
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["xglm", "biogpt", "xglm_source"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    variant = request.param
    folder = tmp_path_factory.mktemp(variant)
    dense = folder / "dense"
    common = {
        "vocab_size": 96,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": variant == "biogpt",
        "scale_embedding": variant != "xglm_source",
    }
    if variant == "biogpt":
        config = AutoConfig.for_model(
            "biogpt", **common, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128
        )
    else:
        config = AutoConfig.for_model(
            "xglm",
            **common,
            d_model=64,
            num_layers=2,
            attention_heads=4,
            ffn_dim=128,
            add_cross_attention=variant == "xglm_source",
        )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(886)
        model = AutoModelForCausalLM.from_config(config).half().eval()
        for name, value in model.named_parameters():
            if name.endswith(".bias"):
                value.uniform_(-0.03, 0.03)
            elif "layer_norm.weight" in name:
                value.uniform_(0.6, 1.4)
        model.save_pretrained(dense, max_shard_size="40KB")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        bos_token="1",
        eos_token="2",
        pad_token="0",
    ).save_pretrained(dense)
    mode = {"xglm": "convert", "biogpt": "convert_gptq_v2", "xglm_source": "convert_gptq"}[variant]
    return convert_sharded(dense, folder / "packed", mode)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_absolute_decoder_parity(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)
    if json.loads((packed / "config.json").read_text()).get("add_cross_attention"):
        check_masked_source_decoding(packed, device, tmp_path)


@pytest.mark.parametrize("family", ["biogpt", "xglm"])
def test_default_schema(family):
    from transformers import AutoConfig, AutoModelForCausalLM

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
    from gptqmodel_torch.llama import decoder_class

    cfg = {"model_type": family, "quantization_config": {"bits": 4, "group_size": -1, "quant_method": "awq"}}
    with torch.device("meta"):
        model = decoder_class(cfg)(cfg)
        oracle = AutoModelForCausalLM.from_config(AutoConfig.for_model(family))
    expected = {
        canonicalize_checkpoint_key(k): tuple(v.shape) for k, v in oracle.state_dict().items()
    }
    assert _source_shapes(model)[0] == expected


@torch.inference_mode()
def test_absolute_positions_and_inputs_embeds(packed):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device="cpu", dtype=torch.float16)
    reference = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    padding = torch.tensor([[0, 1, 1, 0, 1], [1, 1, 0, 1, 1]])
    ids = torch.tensor([[0, 3, 4, 0, 6], [1, 2, 0, 3, 4]])
    positions = torch.tensor([[-2, 3, 4, -2, 5], [31, 32, -2, 33, 34]])
    hidden = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(15)).half()
    for inputs in ({"input_ids": ids}, {"inputs_embeds": hidden}):
        expected = reference(**inputs, attention_mask=padding, position_ids=positions, use_cache=False).logits
        actual = model(**inputs, attention_mask=padding, position_ids=positions).logits
        visible = padding.bool()
        torch.testing.assert_close(actual[visible], expected[visible], atol=1e-3, rtol=2e-3)
