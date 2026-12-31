# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker, compare_decoding


def write_tokenizer(source):
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.runtime import TokenizersBackend

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({chr(i + 32): i for i in range(4, 96)})
    TokenizersBackend(
        tokenizer_object=Tokenizer(models.BPE(vocab, [], unk_token="<unk>")),
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save(source)


@pytest.fixture(scope="module")
def rwkv_source(tmp_path_factory):
    from gptqmodel.models.ports.rwkv import RwkvBlock, RwkvConfig, RwkvForCausalLM
    from gptqmodel_torch import rwkv_blocks

    assert RwkvBlock is rwkv_blocks.RwkvBlock
    source = tmp_path_factory.mktemp("rwkv-source")
    config = RwkvConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=3, rescale_every=2)
    torch.manual_seed(5321)
    RwkvForCausalLM(config).half().eval().save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="20KB")))
    write_tokenizer(source)
    return source


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed_rwkv(rwkv_source, request, tmp_path_factory):
    target = tmp_path_factory.mktemp("rwkv-packed") / "checkpoint"
    _worker(request.param, rwkv_source, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_rwkv_checkpoint_and_request_state(packed_rwkv, tmp_path, device):
    compare_decoding(packed_rwkv, tmp_path, device)
