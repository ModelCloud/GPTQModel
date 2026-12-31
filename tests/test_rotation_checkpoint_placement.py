# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import FORMAT
from gptqmodel.utils.backend import BACKEND
from tests.accelerator_gates import requires_nvidia_cuda


@pytest.fixture(scope="module")
def mixed_rotation_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("mixed-rotation-checkpoint")
    source, packed = root / "source", root / "packed"
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=768, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).half().eval().save(source)
    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "hello": 4, "world": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenizer, pad_token="[PAD]", bos_token="[BOS]",
        eos_token="[EOS]", unk_token="[UNK]",
    ).save(source)
    cfg = QuantizeConfig(bits=4, group_size=16, desc_act=False, format=FORMAT.GPTQ_V2,
                         rotation="hadamard", offload=OffloadConfig(enabled=False), pack_impl="original", placement=PlacementConfig(device="cpu"))
    model = GPTQModel.load(str(source), quantization=cfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    model.quantize(CalibrationConfig(dataset=[{"input_ids": [4, 5, 7, 11, 17, 21]}], min_length=1),
                   backend=BACKEND.TORCH)
    model.save(str(packed))
    return packed


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda:0", marks=pytest.mark.skipif(not requires_nvidia_cuda(), reason="requires NVIDIA CUDA")),
    pytest.param("cuda:1", marks=pytest.mark.skipif(
        not requires_nvidia_cuda() or torch.cuda.device_count() < 2, reason="requires two NVIDIA CUDA ordinals",
    )),
])
def test_reloaded_rotation_places_factor_with_packed_projection(mixed_rotation_checkpoint, device):
    model = GPTQModel.load(str(mixed_rotation_checkpoint), backend=BACKEND.TORCH,
                           dtypes=DtypeConfig(compute=torch.float16), placement=PlacementConfig(device=device))
    down = model.model.model.layers[0].mlp.down
    x = torch.randn(2, 768, device=device, dtype=torch.float16)
    expected = down(x)
    assert down.online_full_had and down.K == 12
    assert "had_K" not in down.state_dict()

    if x.is_cuda:
        with torch.cuda.device(x.device):
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=x.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(graph, stream=stream):
                actual = down(x)
            graph.replay()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            previous = actual.clone()
            x.mul_(0.5)
            expected = down(x).clone()
            graph.replay()
            assert not torch.equal(actual, previous)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert down.had_K.device == x.device
    assert down.had_K.dtype == x.dtype
