# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PanGu-α top-query decoding and sequential GPTQ without Transformers."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import SaveConfig, ShardConfig
from tests.piece_model_fixture import write_test_piece_model
from tests.port_assets import PORTS, read_port_json
from tests.test_standalone_llama import _CALIBRATION_IDS, compare_decoding, convert_sharded


_FIXTURE = PORTS / "pangu_alpha/fixtures"


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"])
def packed_pangu(request, tmp_path_factory):
    pytest.importorskip("jieba", reason="The integrated PanGu reference loader requires jieba")

    from gptqmodel.models.ports.pangu_alpha import GPTPanguConfig, GPTPanguForCausalLM
    from gptqmodel.models.ports.pangu_alpha.tokenization_pangu import GPTPanguTokenizer

    root = tmp_path_factory.mktemp("pangu")
    dense = root / "dense"
    torch.manual_seed(4093)
    calibrated = request.param == "calibrate_gptq_v2"
    config = GPTPanguConfig(
        vocab_size=96, hidden_size=64, intermediate_size=96, num_layers=2, num_heads=4,
        max_position_embeddings=128, tie_word_embeddings=not calibrated, scale_attn_weights=not calibrated,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    model = GPTPanguForCausalLM(config).half().eval()
    with torch.no_grad():
        model.transformer.final_layernorm.weight.uniform_(0.45, 1.55)
        model.transformer.final_layernorm.bias.uniform_(-0.08, 0.08)
        model.transformer.wqe.weight.mul_(2.0)
    model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="48KB")))
    vocabulary = write_test_piece_model(dense / "vocab.model")
    GPTPanguTokenizer(vocabulary, eos_token="</s>", pad_token="<unk>").save(dense)
    output = convert_sharded(dense, root / "packed", request.param)
    assert (output / "vocab.model").read_bytes() == (dense / "vocab.model").read_bytes()
    return output


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_pangu_packed_cache_and_generation(packed_pangu, tmp_path, device):
    compare_decoding(packed_pangu, tmp_path, device)


@pytest.mark.parametrize("packed_pangu", ["calibrate_gptq_v2"], indirect=True)
@torch.inference_mode()
def test_calibrated_pangu_uses_independent_query_and_kv_inputs(packed_pangu):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed_pangu, dtype=torch.float16)
    backbone = model.transformer
    last = backbone.h[-1]
    query_input, kv_input = [], []
    for sample in _CALIBRATION_IDS:
        ids = torch.tensor([sample])
        positions = torch.arange(ids.size(1))[None]
        hidden = model.add_position_embeddings(model.embed(ids), positions)
        for block in backbone.h[:-1]:
            hidden = block(hidden, None, None, None)
        query_input.append(backbone.wqe(positions).squeeze(0))
        kv_input.append(last.input_layernorm(backbone.final_layernorm(hidden)).squeeze(0))

    def expected_group_map(features):
        diagonal = torch.cat(features).float().square().sum(dim=0)
        order = diagonal.argsort(descending=True, stable=True)
        group_map = torch.empty(64, dtype=torch.int32)
        group_map[order] = torch.arange(64, dtype=torch.int32) // 32
        return group_map

    query_map = expected_group_map(query_input)
    kv_map = expected_group_map(kv_input)
    assert not torch.equal(query_map, kv_map)
    torch.testing.assert_close(last.self_attn.q.g_idx, query_map)
    torch.testing.assert_close(last.self_attn.k.g_idx, kv_map)
    torch.testing.assert_close(last.self_attn.v.g_idx, kv_map)


def test_pangu_release_schema():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    def runtime_key(name):
        """Map the released ``attn``/``*_proj`` spelling onto the runtime tree."""
        return (
            name.replace(".attn.q_proj.", ".self_attn.q.")
            .replace(".attn.k_proj.", ".self_attn.k.")
            .replace(".attn.v_proj.", ".self_attn.v.")
            .replace(".attn.c_proj.", ".self_attn.out.")
            .replace(".ln_1.", ".input_layernorm.")
            .replace(".ln_2.", ".post_attn_layernorm.")
            .replace(".mlp.c_fc.", ".mlp.up.")
            .replace(".mlp.c_proj.", ".mlp.down.")
            .replace(".wte.", ".token_embedding.")
            .replace(".ln_f.", ".final_layernorm.")
        )

    # ModelCloud/pangu_alpha_2_6B at bb1b22082af1dd84984a4f9bcd2343d946c4bc22.
    config = read_port_json(_FIXTURE / "config.json")
    expected = read_port_json(_FIXTURE / "released_key_shapes.json")
    config["quantization_config"] = {"bits": 4, "group_size": 128, "quant_method": "awq"}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert len(projections) == 32 * 6
    runtime_expected = {runtime_key(name): tuple(shape) for name, shape in expected.items()}
    auxiliary = {runtime_key(name) for name in model.auxiliary_tensor_keys}
    missing = runtime_expected.keys() - shapes.keys()
    assert missing <= auxiliary
    assert shapes == {name: runtime_expected[name] for name in runtime_expected.keys() - missing}


def test_pangu_rejects_pickle_only_release(tmp_path):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    (tmp_path / "config.json").write_text(json.dumps(read_port_json(_FIXTURE / "config.json")))
    (tmp_path / "pytorch_model.bin").write_bytes(b"Legacy container placeholder")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        quantize_checkpoint(tmp_path, tmp_path / "unpublished")
    assert not (tmp_path / "unpublished").exists()


def test_pangu_rejects_noncanonical_checkpoint_mask(tmp_path):
    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.classic_gpt import StandalonePangu

    config = {
        "model_type": "gpt_pangu", "hidden_size": 64, "num_layers": 1, "num_heads": 4, "max_position_embeddings": 8,
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
    }
    with torch.device("meta"):
        model = StandalonePangu(config)
    save_file({"transformer.h.0.attn.bias": torch.ones((1, 1, 8, 8), dtype=torch.uint8)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid historical PanGu mask values"):
        model.normalize_checkpoint_index(_checkpoint_index(tmp_path))
