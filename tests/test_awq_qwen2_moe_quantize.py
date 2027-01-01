# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.ports.native.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
from gptqmodel.models.ports.native.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import AWQConfig


def _tiny_tokenizer() -> TokenizersBackend:
    backend = Tokenizer(
        models.WordLevel(
            vocab={f"tok{i}": i for i in range(1000)},
            unk_token="tok0",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return TokenizersBackend(
        tokenizer_object=backend,
        unk_token="tok0",
        pad_token="tok0",
        bos_token="tok1",
        eos_token="tok2",
    )


@pytest.mark.parametrize("dense_layers", [[], [1], [0, 1]], ids=["sparse", "mixed", "dense"])
def test_awq_qwen2_moe_packs_the_live_decoder_layout(tmp_path, dense_layers):
    torch.manual_seed(991)
    config = Qwen2MoeConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, moe_intermediate_size=16, shared_expert_intermediate_size=16,
        num_experts=2, num_experts_per_tok=2, mlp_only_layers=dense_layers,
    )
    tokenizer = _tiny_tokenizer()
    Qwen2MoeForCausalLM(config).save(tmp_path)
    tokenizer.save(tmp_path)
    assert (tmp_path / "tokenizer.json").is_file()
    assert (tmp_path / "tokenizer_config.json").is_file()
    model = GPTQModel.load(
        str(tmp_path), quantization=AWQConfig(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False)),
        dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.AWQ_TORCH,
    )
    assert tokenizer("tok37 tok4", add_special_tokens=False)["input_ids"] == [37, 4]
    assert model.tokenizer("tok37 tok4", add_special_tokens=False)["input_ids"] == [37, 4]
    ids = torch.randint(3, config.vocab_size, (4, 16))
    with torch.no_grad():
        reference = model.model(input_ids=ids, use_cache=False).logits.float()

    rows = [{"input_ids": row, "attention_mask": [1] * len(row)} for row in ids.tolist()]
    model.quantize(
        CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.AWQ_TORCH,
    )
    for index, layer in enumerate(model.model.model.layers):
        projections = {name for name, member in layer.named_modules() if isinstance(member, AwqTorchLinear)}
        expected = {f"self_attn.{suffix}" for suffix in ("q", "k", "v", "out")}
        mlps = ["mlp"] if index in dense_layers else ["mlp.shared_expert", "mlp.experts.0", "mlp.experts.1"]
        expected.update(f"{mlp}.{suffix}" for mlp in mlps for suffix in ("gate", "up", "down"))
        assert projections == expected

    with torch.no_grad():
        quantized = model.model(input_ids=ids, use_cache=False).logits.float()
    assert torch.isfinite(quantized).all()
    relative_error = (quantized - reference).norm() / reference.norm()
    assert relative_error < 0.3

    destination = tmp_path / "quantized"
    model.save(destination)
    assert (destination / "tokenizer.json").is_file()
    assert (destination / "tokenizer_config.json").is_file()
    reloaded = GPTQModel.load(
        str(destination), dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.AWQ_TORCH,
    )
    assert isinstance(reloaded.tokenizer.tokenizer, TokenizersBackend)
    assert reloaded.tokenizer("tok37 tok4", add_special_tokens=False).input_ids == [37, 4]
