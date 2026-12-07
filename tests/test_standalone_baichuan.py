# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed compatibility with Baichuan 1/2 7B and 13B layouts."""

import io
import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=[("rope", False), ("rope", True), ("alibi", False), ("alibi", True)])
def packed(request, tmp_path_factory):
    import sentencepiece as spm

    from gptqmodel.models.ports.baichuan.configuration_baichuan import BaichuanConfig
    from gptqmodel.models.ports.baichuan.modeling_baichuan import BaichuanForCausalLM
    from gptqmodel.models.ports.baichuan.tokenization_baichuan import BaichuanTokenizer

    kind, normalize = request.param
    root = tmp_path_factory.mktemp("baichuan")
    dense = root / "dense"
    config = BaichuanConfig(
        vocab_size=96,
        hidden_size=96,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=6,
        max_position_embeddings=6,
        position_embedding_type=kind,
        normalize_lm_head=normalize,
    )
    with torch.random.fork_rng():
        torch.manual_seed(815)
        model = BaichuanForCausalLM(config).half().eval()
        if kind == "rope" and not normalize:
            # The v1 extended-context path consults the persisted frequencies;
            # the initial table is generated independently in float32.
            for layer in model.model.layers:
                layer.self_attn.rotary_emb.inv_freq.mul_(1.25)
        model.save_pretrained(dense, max_shard_size="40KB")
    if kind == "rope" and not normalize:
        config_path = dense / "config.json"
        raw = json.loads(config_path.read_text())
        raw["architectures"] = ["BaiChuanForCausalLM"]
        config_path.write_text(json.dumps(raw))
    # A real offline SentencePiece tokenizer exercises the production model-specific loader.
    content = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["a small local tokenizer for model loading"]),
        model_writer=content,
        vocab_size=40,
        hard_vocab_limit=False,
        minloglevel=2,
    )
    path = dense / "tokenizer.model"
    path.write_bytes(content.getvalue())
    BaichuanTokenizer(str(path)).save_pretrained(dense)
    return convert_sharded(dense, root / "packed", "calibrate_gptq_v2" if normalize else "convert")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_four_packed_layouts(packed, device, tmp_path):
    # The normalized 2.x projection amplifies FP16 matmul rounding on CUDA.
    config = json.loads((packed / "config.json").read_text())
    atol = 2e-3 if device == "cuda" and config["normalize_lm_head"] else 1e-3
    compare_decoding(packed, tmp_path, device, atol=atol)


@torch.inference_mode()
def test_document_ids_and_custom_positions(packed):
    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device="cpu", dtype=torch.float16)
    reference = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16, attn_implementation="eager"
    ).model.eval()
    ids = torch.tensor([[1, 9, 6, 8, 7], [0, 3, 4, 1, 7]])
    docs = torch.tensor([[1, 1, 1, 2, 2], [0, 1, 1, 1, 1]])
    positions = torch.tensor([[4, 5, 6, 10, 11], [0, 0, 1, 2, 3]])
    for mask in (docs, docs[:, None, :].eq(docs[:, :, None])):
        expected = reference(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
        actual = model(input_ids=ids, attention_mask=mask, position_ids=positions).logits
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-3)


@pytest.mark.parametrize("width,heads,layers", [(4096, 32, 32), (5120, 40, 40)])
@pytest.mark.parametrize("vocab", [64000, 125696])
def test_released_config_selects_checkpoint_layout(width, heads, layers, vocab):
    from gptqmodel.models.ports.baichuan.configuration_baichuan import BaichuanConfig
    from gptqmodel.models.ports.baichuan.modeling_baichuan import BaichuanForCausalLM
    from gptqmodel_torch.baichuan import StandaloneBaichuan
    from gptqmodel_torch.checkpoint import _source_shapes

    config = {
        "model_type": "baichuan",
        "vocab_size": vocab,
        "hidden_size": width,
        "num_attention_heads": heads,
        "intermediate_size": 11008 if width == 4096 else 13696,
        "num_hidden_layers": layers,
        "architectures": ["BaiChuanForCausalLM" if width == 4096 and vocab == 64000 else "BaichuanForCausalLM"],
    }
    with torch.device("meta"):
        model = StandaloneBaichuan(
            {**config, "quantization_config": {"bits": 4, "quant_method": "awq", "group_size": 128}}
        )
        oracle = BaichuanForCausalLM(BaichuanConfig(**config))
    assert _source_shapes(model)[0] == {name: tuple(v.shape) for name, v in oracle.state_dict().items()}
    assert model.config["normalize_lm_head"] == (vocab == 125696)
    assert model.config["position_embedding_type"] == ("rope" if width == 4096 else "alibi")
