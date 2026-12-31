# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=[
    ("phi", "convert"), ("phi_gqa", "convert_gptq_v2"), ("gpt_neox_japanese", "convert_gptq"),
    ("japanese_partial", "convert"), ("persimmon", "convert_gptq_v2"),
    ("phi_gqa", "calibrate_gptq_v2"), ("japanese_partial", "calibrate_gptq_v2"),
    ("persimmon", "calibrate_gptq_v2"),
], ids=["phi", "phi-gqa", "japanese", "japanese-partial", "persimmon",
        "phi-gqa-calibrated", "japanese-partial-calibrated", "persimmon-calibrated"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    variant, mode = request.param
    folder = tmp_path_factory.mktemp(variant)
    dense = folder / "dense"
    common = {
        "vocab_size": 96,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": variant != "phi",
    }
    common.update(hidden_size=64, num_hidden_layers=2, num_attention_heads=4)
    if variant == "japanese_partial":
        from gptqmodel.models.ports.gpt_neox_japanese import GPTNeoXJapaneseConfig, GPTNeoXJapaneseForCausalLM

        config = GPTNeoXJapaneseConfig(
            **common,
            intermediate_multiple_size=2,
            attention_bias=True,
            rotary_pct=0.5,
        )
        build = GPTNeoXJapaneseForCausalLM
    elif variant == "phi_gqa":
        from gptqmodel.models.ports.native.phi.configuration_phi import PhiConfig
        from gptqmodel.models.ports.native.phi.modeling_phi import PhiForCausalLM

        config = PhiConfig(**common, intermediate_size=128, qk_layernorm=True, num_key_value_heads=2, head_dim=32)
        build = PhiForCausalLM
    else:
        inner = {"intermediate_multiple_size": 2} if variant == "gpt_neox_japanese" else {"intermediate_size": 128}
        config = AutoConfig.for_model(variant, **common, **inner)
        build = AutoModelForCausalLM.from_config
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(886)
        model = build(config).half().eval()
        for name, value in model.named_parameters():
            if name.endswith("bias"):
                value.uniform_(-0.03, 0.03)
            elif "layernorm.weight" in name:
                value.uniform_(0.6, 1.4)
        if variant in {"japanese_partial", "phi_gqa"}:
            model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")))
        else:
            model.save_pretrained(dense, max_shard_size="40KB")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        bos_token="1",
        eos_token="2",
        pad_token="0",
    ).save_pretrained(dense)
    return convert_sharded(dense, folder / "packed", mode)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_phi_japanese_decoder_parity(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


@pytest.mark.parametrize("family", ["phi", "gpt_neox_japanese", "persimmon"])
def test_default_checkpoint_layout(family):
    from transformers import AutoConfig, AutoModelForCausalLM

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = {"model_type": family, "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": -1}}
    with torch.device("meta"):
        model = decoder_class(config)(config)
        oracle = AutoModelForCausalLM.from_config(AutoConfig.for_model(family))
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    expected = {
        canonicalize_checkpoint_key(k): tuple(v.shape) for k, v in oracle.state_dict().items()
    }
    assert _source_shapes(model)[0] == expected


@pytest.mark.parametrize("family", ["phi", "gpt_neox_japanese", "persimmon"])
def test_reject_unsupported_rope(family):
    from gptqmodel_torch.llama import decoder_class

    config = {"model_type": family, "rope_parameters": {"rope_type": "longrope"}}
    with pytest.raises(ValueError, match="default rotary"):
        decoder_class(config)(config)
