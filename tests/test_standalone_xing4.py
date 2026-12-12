# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check standalone Xing4.0 conversion and multistream replay."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tests.port_assets import read_port_json
from tests.test_standalone_llama import _worker
from tests.test_standalone_mixtral import check_packed_moe
from tests.test_xing4_0_local_port import ASSETS, source_oracle, tiny_model


@pytest.fixture(scope="module")
def xing_source(tmp_path_factory):
    native = tiny_model(
        vocab_size=96, hidden_size=64, intermediate_size=64, moe_intermediate_size=32, q_lora_rank=32, kv_lora_rank=32,
        qk_nope_head_dim=32, qk_rope_head_dim=32, v_head_dim=32,
    )
    folder = tmp_path_factory.mktemp("xing4") / "source"
    folder.mkdir()
    native.config.save_pretrained(folder)
    config = json.loads((folder / "config.json").read_text())
    config.update(
        architectures=["Xing4_0ForCausalLM"],
        auto_map={"AutoModelForCausalLM": "unavailable.UntrustedModel"},
    )
    (folder / "config.json").write_text(json.dumps(config))
    tensors = {name: value.half() for name, value in native.state_dict().items()}
    tensors["model.layers.1.mlp.router.e_score_correction_bias"] = (
        native.model.layers[1].mlp.router.e_score_correction_bias
    )
    tensors["model.layers.2.eh_proj.weight"] = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8)
    save_file(tensors, folder / "model.safetensors")
    vocab = Path(__file__).parent / "fixtures/tokenizer_engines/interns1.model"
    (folder / "tokenizer.model").write_bytes(vocab.read_bytes())
    (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Xing4_0Tokenizer"}))
    return folder


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"],
                ids=["awq", "gptq-v2", "activated-gptq-v2"])
def xing_packed(request, xing_source):
    result = xing_source.parent / request.param
    _worker(request.param, xing_source, "cpu", result)
    return result


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_xing4_packed_multistream_dispatch(xing_packed, tmp_path, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import _checkpoint_index

    check_packed_moe(xing_packed, tmp_path, device, projection_count=28, attention="sdpa")
    model = load_checkpoint(xing_packed, device=device)
    packed = _checkpoint_index(xing_packed)
    draft = "model.layers.2.eh_proj.weight"
    torch.testing.assert_close(packed.refs[draft].load(), torch.arange(16, dtype=torch.bfloat16).reshape(2, 8))
    assert len(model.model.layers) == 2
    correction = model.model.layers[1].mlp.router.e_score_correction_bias
    assert correction.dtype == torch.float32
    torch.testing.assert_close(
        correction.cpu(), packed.refs["model.layers.1.mlp.router.e_score_correction_bias"].load()
    )


@pytest.mark.parametrize("rank,bias,interleave", [(8, False, True), (None, True, False)])
@torch.inference_mode()
def test_xing4_independent_equations_and_latent_cache(rank, bias, interleave):
    from gptqmodel_torch.xing4_0 import StandaloneXing4

    class DenseXing(StandaloneXing4):
        dense_projections = True

    source = tiny_model(q_lora_rank=rank, attention_bias=bias, rope_interleave=interleave)
    model = DenseXing(source.config.to_dict())
    model.load_state_dict(source.state_dict(), strict=True)
    ids = torch.tensor([[4, 7, 5, 11, 9, 6], [8, 10, 14, 5, 7, 12]])
    position = torch.arange(2300, 2300 + ids.size(1)).expand_as(ids)
    expected = source_oracle(source, ids, positions=position)
    prefill = model(ids[:, :3], position_ids=position[:, :3], use_cache=True)
    append = model(ids[:, 3:], position_ids=position[:, 3:], cache=prefill.cache, use_cache=True)
    for layer in range(len(model.model.layers)):
        latent, rotary = append.cache.layers[layer]
        assert latent.shape == (2, 1, 6, 8)
        assert rotary.shape == (2, 1, 6, 4)
    torch.testing.assert_close(prefill.logits.double(), expected[:, :3], atol=3e-7, rtol=2e-5)
    torch.testing.assert_close(append.logits.double(), expected[:, 3:], atol=3e-7, rtol=2e-5)


def test_xing4_release_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.xing4_0 import StandaloneXing4

    config = read_port_json(ASSETS / "config.json")
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128}
    with torch.device("meta"):
        model = StandaloneXing4(config)
        shapes, projections = _source_shapes(model)
    assert (len(shapes), len(projections)) == (8095, 7616)
    assert model.auxiliary_tensor_prefixes == ("model.layers.40.",)

    # Runtime leaves are canonical; the released checkpoint keeps
    # ``embed_tokens``/``*_proj``/``mlp.gate``. Protect the router while the
    # generic FFN rename runs, then restore its released spelling.
    released = {}
    for name, shape in shapes.items():
        key = (
            name.replace(".token_embedding.", ".embed_tokens.")
            .replace(".self_attn.q.", ".self_attn.q_proj.")
            .replace(".self_attn.k.", ".self_attn.k_proj.")
            .replace(".self_attn.v.", ".self_attn.v_proj.")
            .replace(".self_attn.out.", ".self_attn.o_proj.")
            .replace(".mlp.router.", ".mlp.__router__.")
        )
        if ".mlp." in key:
            key = (
                key.replace(".gate.", ".gate_proj.")
                .replace(".up.", ".up_proj.")
                .replace(".down.", ".down_proj.")
            )
        released[key.replace(".mlp.__router__.", ".mlp.gate.")] = shape

    signature = hashlib.sha256(json.dumps(released, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert signature == "452269d727e54fc2a310f435c2ee693c2b4b9280d3eee6ddeb3aa1407f5fd258"
