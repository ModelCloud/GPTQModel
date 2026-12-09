# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import Emu3ForCausalLM, Emu3TextConfig, PreTrainedTokenizerFast

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=[("emu3_text_model", "convert"), ("Emu3", "calibrate_gptq_v2")])
def packed(request, tmp_path_factory):
    family, mode = request.param
    root = tmp_path_factory.mktemp(family)
    dense = root / "dense"
    config = Emu3TextConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    torch.manual_seed(917)
    Emu3ForCausalLM(config).half().save_pretrained(dense, max_shard_size="32KB")
    file = dense / "config.json"
    payload = json.loads(file.read_text())
    payload["model_type"] = family
    for key in ("rope_theta", "rope_parameters", "rms_norm_eps"):
        payload.pop(key, None)
    file.write_text(json.dumps(payload))
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
                            unk_token="0", pad_token="0", bos_token="1", eos_token="2").save_pretrained(dense)
    assets = {"emu3.tiktoken": b"YQ== 0\n", "emu3_vision_tokens.txt": b"<|visual token 000000|>\n"}
    for name, content in assets.items():
        (dense / name).write_bytes(content)
    packed = convert_sharded(dense, root / "packed", mode)
    for name, content in assets.items():
        assert (packed / name).read_bytes() == content
    return packed


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_discrete_tokens_decode(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


@pytest.mark.parametrize("overrides", [{"vq_config": {}}, {"text_config": {}},
                                       {"architectures": ["Emu3ForConditionalGeneration"]}])
def test_rejects_conditional_checkpoint(overrides):
    from gptqmodel_torch.llama import decoder_class

    config = {"model_type": "Emu3", **overrides}
    with pytest.raises(ValueError, match="Emu3 requires"):
        decoder_class(config)(config)


def test_lowercase_emu3_is_the_composite_model_type():
    from gptqmodel_torch.checkpoint_inspection import resolve_config

    with pytest.raises(ValueError, match="composite Emu3"):
        resolve_config({"model_type": "emu3", "architectures": ["Emu3ForCausalLM"]})
