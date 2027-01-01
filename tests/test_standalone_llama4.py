# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker
from tests.test_standalone_rwkv import compare_decoding, write_tokenizer


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def packed_checkpoint(request, tmp_path_factory):
    from gptqmodel.models.ports.native.llama4.configuration_llama4 import Llama4TextConfig
    from gptqmodel.models.ports.native.llama4.modeling_llama4 import Llama4ForCausalLM

    cfg = Llama4TextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        intermediate_size_mlp=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_local_experts=3,
        num_experts_per_tok=2,
        moe_layers=[1, 2],
        no_rope_layers=[1, 0, 1],
        attention_chunk_size=4,
        floor_scale=3,
        attn_scale=0.4,
        attention_bias=True,
        rope_parameters={
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 16.0,
            "original_max_position_embeddings": 8192,
            "low_freq_factor": 1.0,
            "high_freq_factor": 1.0,
        }
        if request.param == "convert_gptq_v2"
        else None,
    )
    torch.manual_seed(673)
    model = Llama4ForCausalLM(cfg).half().eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith(".bias") or "layernorm" in name:
                value.add_(torch.randn_like(value) * 0.05)
    source = tmp_path_factory.mktemp("llama4text")
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    write_tokenizer(source)
    target = source / "packed"
    _worker(request.param, source, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_llama4_text_checkpoint(packed_checkpoint, device, tmp_path):
    compare_decoding(packed_checkpoint, tmp_path, device)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_llama4_image_checkpoint(tmp_path, device):
    from safetensors.torch import load_file, save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Llama4ImageProcessor, Llama4Processor, PreTrainedTokenizerFast

    from gptqmodel.models.ports.native.llama4.configuration_llama4 import Llama4Config
    from gptqmodel.models.ports.native.llama4.modeling_llama4 import Llama4ForConditionalGeneration
    from tests.test_standalone_llava import _check_in_worker

    torch.manual_seed(1098)
    cfg = Llama4Config(
        text_config={
            "vocab_size": 96,
            "hidden_size": 64,
            "intermediate_size": 96,
            "intermediate_size_mlp": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_local_experts": 3,
            "num_experts_per_tok": 1,
            "interleave_moe_layer_step": 1,
            "no_rope_layers": [1, 0],
            "attention_chunk_size": 4,
        },
        vision_config={
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "image_size": 16,
            "patch_size": 4,
            "vision_output_dim": 32,
            "projector_input_dim": 64,
            "projector_output_dim": 32,
        },
        image_token_index=6,
        boi_token_index=4,
        eoi_token_index=5,
    )
    model = Llama4ForConditionalGeneration(cfg).half().eval()
    with torch.no_grad():
        model.multi_modal_projector.linear_1.weight.normal_(std=0.18)
        for fc in (model.vision_model.vision_adapter.mlp.fc1, model.vision_model.vision_adapter.mlp.fc2):
            fc.weight.normal_(std=0.12)
    source = tmp_path / "source"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    specials = [
        "<pad>",
        "<s>",
        "<unk>",
        "<|image|>",
        "<|image_start|>",
        "<|image_end|>",
        "<|patch|>",
        "<|tile_x_separator|>",
        "<|tile_y_separator|>",
    ]
    vocab = {name: i for i, name in enumerate(specials)}
    vocab["read"] = 9
    vocab.update({str(i): i for i in range(10, 96)})
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token="<pad>",
        bos_token="<s>",
        unk_token="<unk>",
        additional_special_tokens=specials[3:],
    )
    processor = Llama4Processor(
        image_processor=Llama4ImageProcessor(size={"height": 16, "width": 16}), tokenizer=tok, patch_size=4
    )
    processor.save_pretrained(source)
    image = torch.randint(0, 256, (3, 16, 16), dtype=torch.uint8)
    values = processor(text="read <|image|>", images=[image], return_tensors="pt")
    save_file({"input_ids": values.input_ids, "pixel_values": values.pixel_values}, tmp_path / "prompt.safetensors")
    for mode in ("standalone", "reference"):
        _check_in_worker(mode, tmp_path, device)
    got = load_file(tmp_path / "standalone.safetensors")
    expected = load_file(tmp_path / "reference.safetensors")
    for name in got:
        torch.testing.assert_close(
            got[name], expected[name], rtol=0 if name == "greedy" else 0.004, atol=0 if name == "greedy" else 0.0012
        )


def test_scout_release_checkpoint_schema():
    """Compare the complete fp checkpoint namespace using a storage-free Scout model."""
    import hashlib

    import pcre

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama4 import StandaloneLlama4

    config = {
        "model_type": "llama4",
        "quantization_config": {"bits": 4, "group_size": 64, "quant_method": "awq", "zero_point": True},
        "text_config": {"num_hidden_layers": 48, "num_local_experts": 16, "vocab_size": 202048},
        "vision_config": {"hidden_size": 1408, "image_size": 336, "vision_output_dim": 4096},
    }
    with torch.device("meta"):
        model = StandaloneLlama4(config)
    shapes, _ = _source_shapes(model)
    assert shapes["vision_model.patch_embedding.linear.weight"] == (1408, 588)
    assert shapes["multi_modal_projector.linear_1.weight"] == (5120, 4096)

    def release_key(name):
        name = name.replace(
            "language_model.model.token_embedding.weight",
            "language_model.model.embed_tokens.weight",
        )
        name = pcre.sub(
            r"^(language_model\.model\.layers\.\d+)\.mlp\.experts\.\d+\.(gate|up)\.weight$",
            r"\1.feed_forward.experts.gate_up_proj",
            name,
        )
        name = pcre.sub(
            r"^(language_model\.model\.layers\.\d+)\.mlp\.experts\.\d+\.down\.weight$",
            r"\1.feed_forward.experts.down_proj",
            name,
        )
        name = pcre.sub(r"^(language_model\.model\.layers\.\d+)\.mlp\.", r"\1.feed_forward.", name)
        name = pcre.sub(
            r"^(language_model\.model\.layers\.\d+)\.feed_forward\.(gate|up|down)\.weight$",
            lambda m: f"{m[1]}.feed_forward.{m[2]}_proj.weight",
            name,
        )
        name = pcre.sub(
            r"\.shared_expert\.(gate|up|down)\.",
            lambda m: f".shared_expert.{m[1]}_proj.",
            name,
        )
        name = pcre.sub(r"\.self_attn\.(q|k|v)\.", lambda m: f".self_attn.{m[1]}_proj.", name)
        name = name.replace(".self_attn.out.", ".self_attn.o_proj.")
        name = pcre.sub(r"^(vision_model\.model\.layers\.\d+)\.mlp\.up\.", r"\1.mlp.fc1.", name)
        name = pcre.sub(r"^(vision_model\.model\.layers\.\d+)\.mlp\.down\.", r"\1.mlp.fc2.", name)
        return name

    keys = {release_key(key) for key in shapes}
    # unsloth/Llama-4-Scout-17B-16E-Instruct@afd8e498c87bda51c7ea8ec68ea2f7c066e6340b,
    # model.safetensors.index.json, SHA-256 of its sorted, newline-joined weight_map keys.
    assert len(keys) == 1133
    assert hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest() == (
        "470796bafa6d5e8dad699e1257b1423cce20831845f1095a1b783f3e1838a41d"
    )


def test_left_padding_anchors_attention_chunks():
    from gptqmodel_torch.llama import _window_mask

    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]])
    x = torch.zeros(1, 8, 16)
    allowed = _window_mask(mask, None, 0, 8, 4, x, 0, chunked=True)[0, 0]
    assert allowed[5].nonzero().flatten().tolist() == [2, 3, 4, 5]
    assert allowed[6].nonzero().flatten().tolist() == [6]
    assert allowed[7].nonzero().flatten().tolist() == [6, 7]
