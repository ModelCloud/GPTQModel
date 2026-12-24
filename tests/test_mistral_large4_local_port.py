# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import MistralLarge4Config as ReferenceConfig
from transformers import MistralLarge4ForConditionalGeneration as ReferenceModel
from transformers import PixtralImageProcessor as ReferenceImageProcessor
from transformers import PreTrainedTokenizerFast

from gptqmodel.models.definitions.mistral_large4 import MistralLarge4QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4ForConditionalGeneration,
    MistralLarge4ImageProcessor,
    MistralLarge4Processor,
)
from gptqmodel.models.ports.runtime.cache import DummyLayer, DynamicCompressedLayer
from gptqmodel.utils.hf import build_shell_model, load_model_config


def tiny_text_config(**overrides):
    values = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "kv_lora_rank": 8,
        "v_head_dim": 8,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 10,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "no_rope_layers": [1, 0, 0, 0],
        "kv_source_layers": [0, 1, 1, 1],
        "indexer_types": ["full", "shared", "full", "shared"],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "max_position_embeddings": 128,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    values.update(overrides)
    return values


def tiny_values(**overrides):
    values = {
        "model_type": "mistral_large4",
        "text_config": tiny_text_config(),
        "vision_config": {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 4,
            "hidden_act": "silu",
        },
        "image_token_index": 10,
    }
    values.update(overrides)
    return values


def tiny_model(seed=42, **overrides):
    torch.manual_seed(seed)
    return MistralLarge4ForConditionalGeneration(
        MistralLarge4Config(**tiny_values(**overrides))
    ).eval()


def l2_text_config(**overrides):
    values = tiny_text_config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=9,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        kv_lora_rank=32,
        v_head_dim=32,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=3,
        n_routed_experts=8,
        num_experts_per_tok=4,
        n_shared_experts=1,
        first_k_dense_replace=1,
        no_rope_layers=[1, 1, 0, 1, 1, 1, 0, 0, 0],
        kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 6, 6],
        indexer_types=["full", "full", "full", "full", "shared", "shared", "full", "full", "full"],
        mlp_layer_types=["dense"] + ["sparse"] * 8,
        layer_types=["indexed_attention"] * 9,
        max_position_embeddings=1048576,
    )
    values.update(overrides)
    return values


def l2_values(**overrides):
    values = tiny_values(
        text_config=l2_text_config(),
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "patch_size": 14,
            "image_size": 1540,
            "hidden_act": "silu",
        },
        image_token_index=10,
    )
    values.update(overrides)
    return values


def l2_parity_values(**overrides):
    values = l2_values(text_config=l2_text_config(index_topk=9))
    values.update(overrides)
    return values


def tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    vocab = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3}
    for token_id in range(4, 32):
        if token_id not in (10, 12, 13):
            vocab[f"t{token_id}"] = token_id
    vocab.update({"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13})
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        additional_special_tokens=["[IMG]", "[IMG_BREAK]", "[IMG_END]"],
    )


def tiny_processor():
    return MistralLarge4Processor(
        image_processor=MistralLarge4ImageProcessor(),
        tokenizer=tiny_tokenizer(),
    )


def mutate_controls(model):
    with torch.no_grad():
        model.model.language_model.rotary_emb.alpha.normal_(0.0, 0.25)
        for layer in model.model.language_model.layers:
            layer.self_attn.softmax_scaling.scale.normal_(0.0, 0.3)
            layer.self_attn.softmax_scaling.bias.normal_(0.0, 0.3)
            if layer.self_attn.indexer is not None:
                layer.self_attn.indexer.softmax_scaling.scale.normal_(0.0, 0.3)
                layer.self_attn.indexer.softmax_scaling.bias.normal_(0.0, 0.3)


def mutate_l2_controls(model):
    mutate_controls(model)
    generator = torch.Generator().manual_seed(314)
    with torch.no_grad():
        for layer in model.model.language_model.layers:
            if not hasattr(layer.mlp, "experts"):
                continue
            experts = layer.mlp.experts
            experts.gate_up_proj.copy_(
                torch.randn(experts.gate_up_proj.shape, generator=generator) * 0.03
            )
            experts.down_proj.copy_(
                torch.randn(experts.down_proj.shape, generator=generator) * 0.03
            )


def load_reference_pair(root, seed=42, values=None, mutate=mutate_controls):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        reference = ReferenceModel(
            ReferenceConfig(**(tiny_values() if values is None else values))
        ).eval()
        mutate(reference)
        source = root / "source"
        source.mkdir()
        reference.save_pretrained(source, save_original_format=True)
    model, info = MistralLarge4QModel.loader.from_pretrained(
        source,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    reloaded = ReferenceModel.from_pretrained(source, attn_implementation="eager").eval()
    return reloaded, model, source


def test_released_config_normalization_validation_and_round_trip():
    config = MistralLarge4Config.from_pretrained(
        Path(__file__).with_name("fixtures") / "ports/mistral_large4/released_config.json"
    )
    text = config.text_config
    assert config.model_type == "mistral_large4"
    assert text.vocab == 204800
    assert text.layers_hidden == 72
    assert text.qk_head_dim == 128
    assert text.head_dim == 64
    assert text.no_rope_layers.count(1) == 54
    assert text.no_rope_layers.count(0) == 18
    assert text.indexer_types.count("full") == 44
    assert text.indexer_types.count("shared") == 28
    assert text.mlp_layer_types.count("dense") == 1
    assert text.kv_sharing_modes.count(None) == 62
    assert text.kv_sharing_modes.count("store") == 1
    assert text.kv_sharing_modes.count("reuse_but_indexer") == 9
    assert text.kv_sharing_modes[35] == "store"
    assert all(text.kv_sharing_modes[reader] == "reuse_but_indexer" for reader in range(39, 72, 4))
    assert config.vision_config.head_dim == 128
    assert config.vision_config.layers_hidden == 30

    restored = MistralLarge4Config.from_dict(config.to_dict())
    assert restored.text_config.kv_sharing_modes == text.kv_sharing_modes
    assert restored.text_config.indexer_types == text.indexer_types
    assert restored.vision_config.rope_parameters["rope_type"] == "axial"

    with pytest.raises(ValueError, match="earlier layer"):
        MistralLarge4Config(**tiny_values(text_config=tiny_text_config(kv_source_layers=[0, 2, 1, 3])))
    with pytest.raises(ValueError, match="owns its cache"):
        MistralLarge4Config(**tiny_values(text_config=tiny_text_config(kv_source_layers=[0, 0, 1, 3], no_rope_layers=[1, 1, 1, 1])))
    with pytest.raises(ValueError, match="same RoPE mode"):
        MistralLarge4Config(**tiny_values(text_config=tiny_text_config(kv_source_layers=[0, 0, 2, 3])))
    with pytest.raises(ValueError, match="no preceding full indexer"):
        MistralLarge4Config(
            **tiny_values(
                text_config=tiny_text_config(indexer_types=["shared", "shared", "full", "full"])
            )
        )
    with pytest.raises(ValueError, match="no_rope_layers"):
        MistralLarge4Config(**tiny_values(text_config=tiny_text_config(no_rope_layers=[1, 0])))
    with pytest.raises(ValueError, match="mlp_layer_types"):
        MistralLarge4Config(
            **tiny_values(text_config=tiny_text_config(mlp_layer_types=["dense", "sparse"]))
        )
    with pytest.raises(ValueError, match="qk_head_dim"):
        MistralLarge4Config(**tiny_values(text_config=tiny_text_config(qk_head_dim=64)))


@pytest.mark.parametrize("trust,bypass", [(False, None), (True, "1")])
def test_package_selection_ignores_checkpoint_python(tmp_path, monkeypatch, trust, bypass):
    if bypass is None:
        monkeypatch.delenv("GPTQ_BYPASS_SAFETY_CHECKS", raising=False)
    else:
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", bypass)
    values = tiny_values(
        auto_map={
            "AutoConfig": "hostile.EvilConfig",
            "AutoModelForCausalLM": "hostile.EvilModel",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(values))
    (tmp_path / "hostile.py").write_text("raise AssertionError('checkpoint Python executed')\n")
    config = load_model_config(tmp_path, trust_remote_code=trust)
    shell = build_shell_model(
        MistralLarge4QModel.loader,
        config=config,
        trust_remote_code=trust,
        _fast_init=True,
    )
    model = MistralLarge4QModel.loader.from_config(config, trust_remote_code=trust)
    assert type(config).__module__.startswith("gptqmodel.models.ports.mistral_large4.")
    assert type(model).__module__.startswith("gptqmodel.models.ports.mistral_large4.")
    assert type(shell) is type(model)
    assert all(param.is_meta for param in shell.parameters())


def test_tiny_text_parity_cache_and_decode(tmp_path):
    reference, model, _ = load_reference_pair(tmp_path)
    ids = torch.tensor(
        [
            [1, 7, 12, 3, 9, 5],
            [2, 4, 8, 6, 0, 11],
        ]
    )
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    with torch.inference_mode():
        actual = model(
            ids,
            attention_mask=mask,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
        expected = reference(
            ids,
            attention_mask=mask,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
    assert len(actual.hidden_states) == len(expected.hidden_states)
    for left, right in zip(actual.hidden_states, expected.hidden_states):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
    for left, right in zip(actual.router_logits, expected.router_logits):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)

    assert [type(layer) for layer in actual.cache.layers] == [
        DynamicCompressedLayer,
        DynamicCompressedLayer,
        DynamicCompressedLayer,
        DummyLayer,
    ]
    assert [
        layer.get_seq_length() if isinstance(layer, DynamicCompressedLayer) else layer.get_max_length()
        for layer in actual.cache.layers
    ] == [6, 6, 0, -1]
    assert actual.cache.layers[0].compressed_states["indexer"].shape[1] == 6
    assert actual.cache.layers[2].compressed_states["indexer"].shape[1] == 6

    next_ids = torch.tensor([[4], [9]])
    next_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0, 1]])
    with torch.inference_mode():
        actual_next = model(
            next_ids,
            attention_mask=next_mask,
            cache=actual.cache,
            use_cache=True,
        )
        expected_next = reference(
            next_ids,
            attention_mask=next_mask,
            cache=expected.cache,
            use_cache=True,
        )
    torch.testing.assert_close(actual_next.logits, expected_next.logits, atol=1e-5, rtol=1e-5)
    assert actual_next.cache.get_seq_length() == 7


def test_shared_kv_readers_use_configured_producers():
    model = tiny_model(text_config=tiny_text_config(
        no_rope_layers=[1, 1, 1, 1],
        kv_source_layers=[0, 1, 0, 1],
    ))
    layers = model.model.language_model.layers
    produced = {}
    consumed = {}

    def capture_output(layer_idx):
        def capture(_module, _args, output):
            produced[layer_idx] = output
        return capture

    def capture_input(layer_idx):
        def capture(_module, args):
            consumed[layer_idx] = args[0]
        return capture

    for layer_idx in (0, 1):
        layers[layer_idx].self_attn.kv_a_layernorm.register_forward_hook(
            capture_output(layer_idx)
        )
    for layer_idx in (2, 3):
        layers[layer_idx].self_attn.kv_b_proj.register_forward_pre_hook(
            capture_input(layer_idx)
        )

    ids = torch.tensor([[1, 7, 12, 3]])
    with torch.inference_mode():
        baseline = model(ids, use_cache=False)
        assert not torch.equal(produced[0], produced[1])
        torch.testing.assert_close(consumed[2].squeeze(1), produced[0], atol=0, rtol=0)
        torch.testing.assert_close(consumed[3].squeeze(1), produced[1], atol=0, rtol=0)
        prefix = model(ids[:, :-1], use_cache=True)
        decoded = model(ids[:, -1:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(decoded.logits, baseline.logits[:, -1:], atol=1e-5, rtol=1e-5)


def test_l2_nine_layer_schedule_padding_packed_chunked_and_positions(tmp_path):
    reference, model, source = load_reference_pair(
        tmp_path,
        seed=42,
        values=l2_parity_values(),
        mutate=mutate_l2_controls,
    )
    text = model.config.text_config
    assert text.kv_source_layers == [0, 1, 2, 3, 4, 5, 6, 6, 6]
    assert text.kv_sharing_modes == [
        None,
        None,
        None,
        None,
        None,
        None,
        "store",
        "reuse_but_indexer",
        "reuse_but_indexer",
    ]
    assert text.indexer_types[4:6] == ["shared", "shared"]
    assert text.indexer_types[7:] == ["full", "full"]

    ids = torch.tensor(
        [
            [0, 0, 1, 7, 12, 3, 9, 5, 4],
            [2, 4, 8, 6, 11, 3, 5, 7, 9],
        ]
    )
    mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 0, 0],
        ]
    )
    with torch.inference_mode():
        actual = model(
            ids,
            attention_mask=mask,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
        expected = reference(
            ids,
            attention_mask=mask,
            use_cache=True,
            output_hidden_states=True,
            output_router_logits=True,
        )
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
    assert len(actual.hidden_states) == len(expected.hidden_states)
    for left, right in zip(actual.hidden_states, expected.hidden_states):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
    for left, right in zip(actual.router_logits, expected.router_logits):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)

    cache = actual.cache
    assert all(isinstance(layer, DynamicCompressedLayer) for layer in cache.layers)
    assert cache.layers[6].keys.shape[-2] == 9
    assert cache.layers[6].compressed_states["indexer"].shape[1] == 9
    assert "indexer" not in cache.layers[4].compressed_states
    for layer_idx in (7, 8):
        assert cache.layers[layer_idx].keys is None
        assert cache.layers[layer_idx].values is None
        assert cache.layers[layer_idx].compressed_states["indexer"].shape[1] == 9

    packed_ids = torch.tensor([[1, 7, 12, 3, 9, 5, 8, 4, 6]])
    cu_seq_lens_q = torch.tensor([0, 2, 5, 9], dtype=torch.int32)
    with torch.inference_mode():
        actual_packed = model(
            packed_ids,
            cu_seq_lens_q=cu_seq_lens_q,
            use_cache=False,
            output_hidden_states=True,
        )
        expected_packed = reference(
            packed_ids,
            cu_seq_lens_q=cu_seq_lens_q,
            use_cache=False,
            output_hidden_states=True,
        )
    torch.testing.assert_close(
        actual_packed.logits,
        expected_packed.logits,
        atol=1e-5,
        rtol=1e-5,
    )
    for left, right in zip(actual_packed.hidden_states, expected_packed.hidden_states):
        torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)

    chunk_mask = torch.ones_like(packed_ids)
    with torch.inference_mode():
        actual_first = model(
            packed_ids[:, :4],
            attention_mask=chunk_mask[:, :4],
            use_cache=True,
        )
        expected_first = reference(
            packed_ids[:, :4],
            attention_mask=chunk_mask[:, :4],
            use_cache=True,
        )
        actual_second = model(
            packed_ids[:, 4:],
            attention_mask=chunk_mask,
            cache=actual_first.cache,
            use_cache=True,
        )
        expected_second = reference(
            packed_ids[:, 4:],
            attention_mask=chunk_mask,
            cache=expected_first.cache,
            use_cache=True,
        )
    torch.testing.assert_close(
        actual_second.logits,
        expected_second.logits,
        atol=1e-5,
        rtol=1e-5,
    )
    assert actual_second.cache.get_seq_length() == 9

    actual_ids = torch.tensor([[1, 7, 12, 3]])
    expected_ids = actual_ids.clone()
    for _ in range(4):
        with torch.inference_mode():
            actual_logits = model(actual_ids, use_cache=False).logits[:, -1]
            expected_logits = reference(expected_ids, use_cache=False).logits[:, -1]
        torch.testing.assert_close(
            actual_logits,
            expected_logits,
            atol=1e-5,
            rtol=1e-5,
        )
        actual_next = actual_logits.argmax(dim=-1, keepdim=True)
        expected_next = expected_logits.argmax(dim=-1, keepdim=True)
        assert torch.equal(actual_next, expected_next)
        actual_ids = torch.cat((actual_ids, actual_next), dim=1)
        expected_ids = torch.cat((expected_ids, expected_next), dim=1)
    assert torch.equal(actual_ids, expected_ids)

    single = torch.tensor([[7]])
    for position in (511, 512, 1048575):
        position_ids = torch.tensor([[position]])
        with torch.inference_mode():
            actual_position = model(
                single,
                position_ids=position_ids,
                use_cache=False,
            )
            expected_position = reference(
                single,
                position_ids=position_ids,
                use_cache=False,
            )
        torch.testing.assert_close(
            actual_position.logits,
            expected_position.logits,
            atol=1e-5,
            rtol=1e-5,
        )

    bf16_model, info = MistralLarge4QModel.loader.from_pretrained(
        source,
        output_loading_info=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    bf16_reference = ReferenceModel.from_pretrained(
        source,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    with torch.inference_mode():
        bf16_actual = bf16_model(ids, attention_mask=mask, use_cache=False)
        bf16_expected = bf16_reference(ids, attention_mask=mask, use_cache=False)
    torch.testing.assert_close(
        bf16_actual.logits,
        bf16_expected.logits,
        atol=2e-2,
        rtol=2e-2,
    )


def test_tiny_multimodal_parity_placeholder_validation_and_generation(tmp_path):
    reference, model, _ = load_reference_pair(tmp_path, seed=52)
    input_ids = torch.tensor([[1, 10, 13, 10, 10, 13, 7, 9]])
    pixel_values = torch.randn(2, 3, 8, 16, generator=torch.Generator().manual_seed(7))
    image_sizes = torch.tensor([[8, 8], [8, 16]])
    with torch.inference_mode():
        actual = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            use_cache=True,
        )
        expected = reference(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            use_cache=True,
        )
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
    assert actual.image_outputs is not None
    assert len(actual.image_outputs.pooler_output) == 2
    assert [tuple(features.shape) for features in actual.image_outputs.pooler_output] == [(1, 32), (2, 32)]

    with torch.inference_mode():
        decoded = model(torch.tensor([[4]]), cache=actual.cache)
        expected_decoded = reference(torch.tensor([[4]]), cache=expected.cache)
    torch.testing.assert_close(decoded.logits, expected_decoded.logits, atol=1e-5, rtol=1e-5)

    # A single merged patch must retain its token axis when split by image.
    with torch.inference_mode():
        single = model(
            input_ids=input_ids[:, :3],
            pixel_values=pixel_values[:1, :, :, :8],
            use_cache=False,
        )
    torch.testing.assert_close(single.image_outputs.pooler_output[0], actual.image_outputs.pooler_output[0])
    torch.testing.assert_close(single.logits, actual.logits[:, :3], atol=1e-5, rtol=1e-5)

    with torch.inference_mode():
        reused = model(
            inputs_embeds=model.get_input_embeddings()(input_ids),
            mm_encoder_outputs={"image": actual.image_outputs},
            use_cache=False,
        )
    torch.testing.assert_close(reused.logits, actual.logits, atol=1e-5, rtol=1e-5)

    bad_ids = torch.tensor([[1, 10, 13, 7, 9]])
    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        with torch.inference_mode():
            model(
                input_ids=bad_ids,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                use_cache=False,
            )

    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=2,
            do_sample=False,
        )
    assert generated.shape == (1, input_ids.shape[1] + 2)


@torch.inference_mode()
def test_multiple_vision_layers_merge_before_concatenation():
    model = tiny_model(vision_feature_layer=[-2, -1])
    pixels = torch.randn(1, 3, 8, 16)
    sizes = [[8, 16]]
    output = model.get_image_features(pixels, image_sizes=sizes, output_hidden_states=True)
    projector = model.model.multi_modal_projector
    features = [
        projector.patch_merger(projector.norm(layer[0]), sizes)
        for layer in output.hidden_states[-2:]
    ]
    expected = projector.linear_2(projector.act(projector.linear_1(torch.cat(features, dim=-1))))
    torch.testing.assert_close(output.pooler_output[0], expected)


def test_l2_multimodal_28x56_bf16_cross_image_isolation_and_decode(tmp_path):
    reference, model, source = load_reference_pair(
        tmp_path,
        seed=42,
        values=l2_parity_values(),
        mutate=mutate_l2_controls,
    )
    input_ids = torch.tensor([[1, 10, 13, 10, 10, 13, 7]])
    pixel_values = torch.randn(
        2,
        3,
        28,
        56,
        generator=torch.Generator().manual_seed(11),
    )
    image_sizes = torch.tensor([[28, 28], [28, 56]])
    with torch.inference_mode():
        actual = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            use_cache=True,
        )
        expected = reference(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            use_cache=True,
        )
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
    assert actual.image_outputs is not None
    assert [tuple(features.shape) for features in actual.image_outputs.pooler_output] == [
        (1, 128),
        (2, 128),
    ]

    altered_pixels = pixel_values.clone()
    altered_pixels[1].zero_()
    with torch.inference_mode():
        features = model.get_image_features(
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            vision_feature_layer=-1,
            return_dict=True,
        )
        altered_features = model.get_image_features(
            pixel_values=altered_pixels,
            image_sizes=image_sizes,
            vision_feature_layer=-1,
            return_dict=True,
        )
    torch.testing.assert_close(
        features.pooler_output[0],
        altered_features.pooler_output[0],
        atol=0,
        rtol=0,
    )
    assert (features.pooler_output[1] - altered_features.pooler_output[1]).abs().max() > 0

    bad_input_ids = torch.tensor([[1, 10, 13, 7]])
    with pytest.raises(ValueError, match="Image features and image tokens do not match"):
        with torch.inference_mode():
            model(
                input_ids=bad_input_ids,
                pixel_values=pixel_values,
                image_sizes=image_sizes,
                use_cache=False,
            )

    with torch.inference_mode():
        actual_decode = model(torch.tensor([[4]]), cache=actual.cache)
        expected_decode = reference(torch.tensor([[4]]), cache=expected.cache)
    torch.testing.assert_close(
        actual_decode.logits,
        expected_decode.logits,
        atol=1e-5,
        rtol=1e-5,
    )

    bf16_model, info = MistralLarge4QModel.loader.from_pretrained(
        source,
        output_loading_info=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    bf16_reference = ReferenceModel.from_pretrained(
        source,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    with torch.inference_mode():
        bf16_actual = bf16_model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            use_cache=False,
        )
        bf16_expected = bf16_reference(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            use_cache=False,
        )
    torch.testing.assert_close(
        bf16_actual.logits,
        bf16_expected.logits,
        atol=2e-2,
        rtol=2e-2,
    )


def test_l2_indexer_budget_three_tie_oracle():
    from gptqmodel.models.ports.mistral_large4.modeling_mistral_large4 import (
        _select_indexer_tokens,
    )

    attention_mask = torch.arange(10).unsqueeze(0)
    scores = torch.full((1, 9, 9), float("-inf"))
    scores[0, 0, 0] = 1.0
    scores[0, 1, :2] = 5.0
    scores[0, 4, :4] = 3.0
    scores[0, 4, 4] = 2.0
    scores[0, 8, :] = 0.0

    selected = _select_indexer_tokens(scores, attention_mask, 3)
    assert selected[0, 0].tolist() == [0, -1, -1]
    assert selected[0, 1].tolist() == [0, 1, -1]
    assert selected[0, 4].tolist() == [0, 1, 2]
    assert selected[0, 8].tolist() == [0, 1, 2]


def test_router_and_indexer_ties_resolve_by_original_position():
    from gptqmodel.models.ports.mistral_large4.modeling_mistral_large4 import (
        MistralLarge4TextTopkRouter,
        _select_topk_indices,
    )

    config = MistralLarge4Config(**tiny_values()).text_config
    router = MistralLarge4TextTopkRouter(config)
    with torch.no_grad():
        router.weight.zero_()
    logits, weights, indices = router(torch.ones(2, 5, config.hidden_size))
    assert torch.equal(indices, torch.tensor([[0, 1]]).repeat(10, 1))
    assert torch.equal(logits, torch.zeros_like(logits))
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))

    scores = torch.zeros(2, 4, 7)
    indices = _select_topk_indices(scores, 3)
    assert torch.equal(indices, torch.tensor([[0, 1, 2]]).repeat(2, 4, 1))


def test_processor_placeholders_and_reference_image_processor(tmp_path):
    processor = tiny_processor()
    assert processor.patch_size == 14
    assert processor.spatial_merge_size == 2
    assert processor.replace_image_token({"image_sizes": [(28, 28), (28, 56)]}, 0) == (
        "[IMG][IMG_END]"
    )
    assert processor.replace_image_token({"image_sizes": [(28, 28), (28, 56)]}, 1) == (
        "[IMG][IMG][IMG_END]"
    )
    tokens = processor._get_num_multimodal_tokens(image_sizes=[(28, 28), (28, 56)])
    assert tokens.num_image_tokens == [1, 2]

    saved = tmp_path / "processor"
    processor.save_pretrained(saved)
    restored = MistralLarge4Processor.from_pretrained(saved, local_files_only=True)
    assert type(restored) is MistralLarge4Processor
    assert type(restored.image_processor) is MistralLarge4ImageProcessor
    assert restored.image_processor.patch_size == {"height": 14, "width": 14}
    assert restored.image_processor.size == {"longest_edge": 1540}
    assert restored.image_processor.patch_size == processor.image_processor.patch_size

    image = torch.arange(3 * 28 * 56, dtype=torch.uint8).reshape(3, 28, 56)
    actual = MistralLarge4ImageProcessor()(images=[image], return_tensors="pt")
    expected = ReferenceImageProcessor(
        patch_size={"height": 14, "width": 14},
        size={"longest_edge": 1540},
    )(images=[image], return_tensors="pt")
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value, atol=0, rtol=0)


def test_released_checkpoint_round_trip_and_ignored_draft_branch(tmp_path):
    _, model, source = load_reference_pair(tmp_path)
    saved = tmp_path / "saved"
    model.save_pretrained(saved, save_original_format=True)

    source_tensors = load_file(source / "model.safetensors")
    saved_tensors = load_file(saved / "model.safetensors")
    assert set(saved_tensors) == set(source_tensors)
    for key in (
        "tok_embeddings.weight",
        "lerope.alpha",
        "layers.0.attention.wq.weight",
        "layers.0.attention.wkv_a_with_mqa.weight",
        "layers.0.attention.kv_a_norm.weight",
        "layers.0.attention.ssmax_scaling.s",
        "layers.1.experts.0.w1.weight",
        "layers.1.experts.0.w3.weight",
        "layers.1.experts.0.w2.weight",
        "vision_encoder.transformer.layers.0.attention.wq.weight",
        "vision_language_adapter.w_in.weight",
        "output.weight",
    ):
        assert key in saved_tensors, key
    for key, expected in source_tensors.items():
        torch.testing.assert_close(saved_tensors[key], expected, atol=0, rtol=0)

    reloaded, info = MistralLarge4QModel.loader.from_pretrained(
        saved,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    ids = torch.tensor([[1, 7, 12, 3, 9, 5]])
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded(ids, use_cache=False).logits,
            model(ids, use_cache=False).logits,
            atol=1e-5,
            rtol=1e-5,
        )

    canonical = tmp_path / "canonical"
    model.save_pretrained(canonical)
    canonical_tensors = load_file(canonical / "model.safetensors")
    assert set(canonical_tensors) == set(model.state_dict())
    canonical_reload, info = MistralLarge4QModel.loader.from_pretrained(
        canonical, output_loading_info=True, attn_implementation="eager",
    )
    assert not any(info.values()), info
    for name, value in canonical_reload.state_dict().items():
        torch.testing.assert_close(value, canonical_tensors[name], atol=0, rtol=0)

    dirty = dict(source_tensors)
    dirty["mtp_dspark.foo.weight"] = torch.zeros(1, 1)
    save_file(dirty, source / "model.safetensors", metadata={"format": "pt"})
    clean, info = MistralLarge4QModel.loader.from_pretrained(
        source,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    assert "mtp_dspark.foo.weight" not in clean.state_dict()
    with torch.inference_mode():
        torch.testing.assert_close(
            clean(ids, use_cache=False).logits,
            model(ids, use_cache=False).logits,
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires accelerator support",
))])
@torch.inference_mode()
def test_eager_expert_routes_preserve_slots_and_padding(device):
    bank = tiny_model().model.language_model.layers[1].mlp.experts.to(device=device, dtype=torch.bfloat16)
    bank.config._experts_implementation = "eager"
    bank.gate_up_proj.zero_()
    bank.down_proj.zero_()
    for expert in (0, 3):
        bank.gate_up_proj[expert, 0, 0] = 1 + expert
        bank.gate_up_proj[expert, bank.intermediate_dim, 1] = 2
        bank.down_proj[expert, 2, 0] = 1
    tokens = torch.zeros(3, bank.hidden_dim, dtype=torch.bfloat16, device=device)
    tokens[:, 0] = 1
    tokens[:, 1] = torch.tensor([1, 2, 3], device=device)
    routes = torch.tensor([[3, 0], [0, 4], [4, 4]], device=device)
    weights = torch.tensor([[0.37, 0.63], [0.81, 0.19], [0.25, 0.75]], device=device)
    expected = torch.zeros_like(tokens)
    for row, slot, gate in ((0, 1, 1), (0, 0, 4), (1, 0, 1)):
        activated = torch.nn.functional.silu(tokens.new_tensor(gate))
        value = activated * (2 * tokens[row, 1])
        expected[row, 2] += (value * weights[row, slot]).to(tokens.dtype)
    torch.testing.assert_close(bank(tokens, routes, weights), expected, rtol=0, atol=0)
    assert bank(tokens[:0], routes[:0], weights[:0]).shape == (0, bank.hidden_dim)


def test_fused_experts_defuse_without_changing_outputs():
    model = tiny_model()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    ids = torch.tensor([[1, 7, 12, 3, 9, 5]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits

    assert _convert_model_with_defuser(MistralLarge4QModel, model, cleanup_original=True)
    for layer_idx in (1, 2, 3):
        layer = model.model.language_model.layers[layer_idx]
        fused_gate_up = before[f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"]
        fused_down = before[f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"]
        for expert_idx in range(model.config.text_config.n_routed_experts):
            gate, up = fused_gate_up[expert_idx].chunk(2, dim=0)
            expert = layer.mlp.experts[expert_idx]
            torch.testing.assert_close(expert.gate.weight, gate, atol=0, rtol=0)
            torch.testing.assert_close(expert.up.weight, up, atol=0, rtol=0)
            torch.testing.assert_close(
                expert.down.weight, fused_down[expert_idx], atol=0, rtol=0
            )
        assert not hasattr(layer.mlp.experts, "gate_up_proj")
        assert not hasattr(layer.mlp.experts, "down_proj")

    with torch.inference_mode():
        torch.testing.assert_close(
            model(ids, use_cache=False).logits,
            expected,
            atol=1e-5,
            rtol=1e-5,
        )


def test_awq_policy_is_explicitly_rejected(tmp_path):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization import AWQConfig

    model = tiny_model()
    wrapper = object.__new__(MistralLarge4QModel)
    assert MistralLarge4QModel.fusable is None
    assert MistralLarge4QModel.awq_hand_declared_folds is True
    layer = model.model.language_model.layers[1]
    assert MistralLarge4QModel.awq_fold_declarations(wrapper, layer) == ()
    with pytest.raises(NotImplementedError, match="Mistral-Large-4 AWQ"):
        MistralLarge4QModel.awq_get_modules_for_scaling(wrapper, layer, {}, None)

    source = tmp_path / "source"
    model.save_pretrained(source)
    tiny_processor().save_pretrained(source)
    awq = GPTQModel.load(
        str(source),
        quantize_config=AWQConfig(
            bits=4,
            group_size=16,
            device="cpu",
            offload_to_disk=False,
            fallback=None,
        ),
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    with pytest.raises(NotImplementedError, match="Mistral-Large-4 AWQ"):
        awq.quantize(
            CalibrationConfig(
                dataset=[
                    {
                        "input_ids": torch.tensor([[1, 7, 12, 3, 9, 5, 8, 4]]),
                        "attention_mask": torch.ones(1, 8, dtype=torch.long),
                    }
                ],
                batch_size=1,
                min_length=1,
            ),
            backend=BACKEND.TORCH,
        )


def test_gptq_quantization_save_reload_and_exclusions(tmp_path, monkeypatch):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization import QuantizeConfig

    source = tmp_path / "source"
    model = tiny_model(seed=73)
    model.save_pretrained(source)
    tiny_processor().save_pretrained(source)

    qconfig = QuantizeConfig(
        bits=4,
        group_size=16,
        desc_act=False,
        device="cpu",
        offload_to_disk=False,
    )
    wrapper = GPTQModel.load(
        str(source),
        quantize_config=qconfig,
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    ids = torch.tensor([[1, 7, 12, 3, 9, 5, 8, 4]])
    with torch.inference_mode():
        dense_logits = wrapper.model(ids, use_cache=False).logits
        dense_generated = wrapper.model.generate(
            ids,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )
    assert torch.isfinite(dense_logits).all()
    assert dense_generated.shape == (1, ids.shape[1] + 2)

    capture_calls = []
    layer_type_capture_calls = []
    original_capture = wrapper.capture_first_layer_input_kwargs
    original_layer_type_capture = wrapper.capture_layer_type_replay_kwargs

    def spy_capture(*args, **kwargs):
        capture_calls.append(1)
        return original_capture(*args, **kwargs)

    def spy_layer_type_capture(*args, **kwargs):
        layer_type_capture_calls.append(1)
        return original_layer_type_capture(*args, **kwargs)

    monkeypatch.setattr(wrapper, "capture_first_layer_input_kwargs", spy_capture)
    monkeypatch.setattr(
        wrapper,
        "capture_layer_type_replay_kwargs",
        spy_layer_type_capture,
    )

    layers = list(wrapper.model.model.language_model.layers)
    replay_events = []

    def make_layer_hook(layer_index):
        def hook(module, args, kwargs):
            shared = kwargs.get("shared_kv_states")
            previous = kwargs.get("prev_topk_indices")
            replay_events.append(
                {
                    "layer": layer_index,
                    "shared_keys": (
                        tuple(sorted(shared.keys())) if shared is not None else None
                    ),
                    "previous_shape": (
                        tuple(previous.shape) if torch.is_tensor(previous) else None
                    ),
                }
            )

        return hook

    handles = [
        layer.register_forward_pre_hook(
            make_layer_hook(layer_index),
            with_kwargs=True,
        )
        for layer_index, layer in enumerate(layers)
    ]
    rows = [
        {
            "input_ids": torch.tensor([[1, 7, 12, 3, 9, 5, 8, 4]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[2, 4, 8, 6, 0, 11, 1, 3]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        },
    ]
    try:
        wrapper.quantize(
            CalibrationConfig(dataset=rows, batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert len(capture_calls) == 2
    assert len(layer_type_capture_calls) == 2
    assert any(
        event["layer"] == 0 and event["shared_keys"] == ()
        for event in replay_events
    )
    shared_kv_events = [
        event for event in replay_events if event["layer"] in (2, 3)
    ]
    assert shared_kv_events
    assert all("1" in event["shared_keys"] for event in shared_kv_events)
    shared_indexer_events = [
        event for event in replay_events if event["layer"] in (1, 3)
    ]
    assert shared_indexer_events
    assert all(
        event["previous_shape"] == (1, 8, 10)
        for event in shared_indexer_events
    )

    packed_modules = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, TorchLinear)
    }
    packed = set(packed_modules)
    expected = {
        "model.language_model.layers.0.self_attn.q",
        "model.language_model.layers.0.self_attn.out",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.up",
        "model.language_model.layers.0.mlp.down",
    }
    for layer_idx in range(1, 4):
        prefix = f"model.language_model.layers.{layer_idx}"
        expected.update(
            {
                f"{prefix}.self_attn.q",
                f"{prefix}.self_attn.out",
                f"{prefix}.mlp.shared_experts.gate",
                f"{prefix}.mlp.shared_experts.up",
                f"{prefix}.mlp.shared_experts.down",
            }
        )
        for expert_idx in range(4):
            for projection in ("gate", "up", "down"):
                expected.add(
                    f"{prefix}.mlp.experts.{expert_idx}.{projection}"
                )
    assert packed == expected
    assert len(packed_modules) == 56
    assert {type(module).__name__ for module in packed_modules.values()} == {
        "TorchLinear"
    }
    assert all(
        module.qweight.numel() > 0
        and module.qzeros.numel() > 0
        and module.scales.numel() > 0
        for module in packed_modules.values()
    )
    assert not any(
        marker in name
        for name in packed
        for marker in (
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "indexer",
            "mlp.router",
            "vision_tower",
            "multi_modal_projector",
            "lm_head",
        )
    )

    preserved = {
        "model.vision_tower.patch_embedding.weight",
        "model.multi_modal_projector.linear_1.weight",
        "model.language_model.token_embedding.weight",
        "model.language_model.layers.0.self_attn.kv_a_layernorm.weight",
        "model.language_model.layers.0.self_attn.softmax_scaling.scale",
        "model.language_model.layers.0.self_attn.indexer.k.weight",
        "model.language_model.layers.1.self_attn.kv_a_proj_with_mqa.weight",
        "model.language_model.layers.1.self_attn.kv_b_proj.weight",
        "model.language_model.layers.1.mlp.router.weight",
        "model.language_model.rotary_emb.alpha",
        "model.language_model.norm.weight",
        "lm_head.weight",
    }
    quantized_state = {
        name: tensor.clone()
        for name, tensor in wrapper.model.state_dict().items()
        if name in preserved
    }
    with torch.inference_mode():
        reference = wrapper.model(ids, use_cache=False).logits
    assert torch.isfinite(reference).all()
    assert reference.shape == dense_logits.shape
    assert (reference - dense_logits).abs().max().item() > 0.0

    destination = tmp_path / "quantized"
    wrapper.save(str(destination))
    saved_file = destination / "model.safetensors"
    assert saved_file.is_file()
    saved_tensors = load_file(saved_file)
    assert sum(name.endswith(".qweight") for name in saved_tensors) == len(
        packed_modules
    )
    assert any(
        name.endswith("kv_a_proj_with_mqa.weight")
        or name.endswith("wkv_a_with_mqa.weight")
        for name in saved_tensors
    )
    restored = GPTQModel.load(
        str(destination),
        offload_dir=str(tmp_path / "loader-scratch"),
        backend=BACKEND.TORCH,
        device="cpu",
        dtype=torch.float16,
        attn_implementation="eager",
    )
    restored_packed = {
        name
        for name, module in restored.model.named_modules()
        if isinstance(module, TorchLinear)
    }
    assert restored_packed == packed
    with torch.inference_mode():
        generated = wrapper.model.generate(
            ids,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )
        restored_generated = restored.model.generate(
            ids,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )
    assert generated.shape == (1, ids.shape[1] + 2)
    assert torch.equal(restored_generated, generated)
    restored_state = restored.model.state_dict()
    for name, expected_tensor in quantized_state.items():
        torch.testing.assert_close(restored_state[name], expected_tensor, atol=0, rtol=0)
    with torch.inference_mode():
        torch.testing.assert_close(
            restored.model(ids, use_cache=False).logits,
            reference,
            atol=0,
            rtol=0,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_tiny_gptq_cuda_quantization_reload_forward_and_generate(tmp_path):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization import QuantizeConfig

    source = tmp_path / "source"
    model = tiny_model(seed=73)
    model.save_pretrained(source)
    tiny_processor().save_pretrained(source)

    wrapper = GPTQModel.load(
        str(source),
        quantize_config=QuantizeConfig(
            bits=4,
            group_size=16,
            desc_act=False,
            device="cuda:0",
            offload_to_disk=False,
        ),
        backend=BACKEND.TORCH,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    rows = [
        {
            "input_ids": torch.tensor([[1, 7, 12, 3, 9, 5, 8, 4]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([[2, 4, 8, 6, 0, 11, 1, 3]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
        },
    ]
    wrapper.quantize(
        CalibrationConfig(dataset=rows, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    packed = {
        name: module
        for name, module in wrapper.model.named_modules()
        if isinstance(module, TorchLinear)
    }
    assert len(packed) == 56
    assert {type(module).__name__ for module in packed.values()} == {
        "TorchLinear"
    }

    wrapper.model.to("cuda:0")
    assert all(module.qweight.device.type == "cuda" for module in packed.values())
    ids = rows[0]["input_ids"].to("cuda:0")
    with torch.inference_mode():
        logits = wrapper.model(ids, use_cache=False).logits
        generated = wrapper.model.generate(
            ids,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )
    assert logits.device.type == "cuda"
    assert torch.isfinite(logits).all()
    assert generated.shape == (1, ids.shape[1] + 2)

    destination = tmp_path / "quantized"
    wrapper.save(str(destination))
    restored = GPTQModel.load(
        str(destination),
        offload_dir=str(tmp_path / "loader-scratch"),
        backend=BACKEND.TORCH,
        device="cuda:0",
        dtype=torch.float16,
        attn_implementation="eager",
    )
    restored_packed = [
        module
        for module in restored.model.modules()
        if isinstance(module, TorchLinear)
    ]
    assert len(restored_packed) == 56
    assert all(module.qweight.device.type == "cuda" for module in restored_packed)
    with torch.inference_mode():
        restored_generated = restored.model.generate(
            ids,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=0,
        )
    assert torch.equal(restored_generated, generated)


def test_synthetic_256_fp8_qscale_weight_naming_decode_boundaries_and_reload(tmp_path):
    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.models import base as base_module
    from gptqmodel.models.definitions.mistral_large4 import MistralLarge4QModel
    from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization import QuantizeConfig
    from gptqmodel.weight_loader.source import CheckpointSource

    text = tiny_text_config(
        vocab_size=32,
        hidden_size=256,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        kv_lora_rank=16,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=32,
        index_topk=10,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=1,
        first_k_dense_replace=1,
        no_rope_layers=[1, 0],
        kv_source_layers=[0, 1],
        indexer_types=["full", "shared"],
        mlp_layer_types=["dense", "sparse"],
        max_position_embeddings=128,
    )
    config_values = tiny_values(
        text_config=text,
        quantization_config={
            "activation_scheme": "dynamic",
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
        },
    )
    config = MistralLarge4Config(**config_values)
    with torch.device("meta"):
        shell = MistralLarge4ForConditionalGeneration(config)
    mapping = MistralLarge4QModel.resolve_hf_conversion_map_reversed(shell)

    source = tmp_path / "fp8_source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config.to_dict()))
    weight = (
        torch.linspace(-2.0, 2.0, 256 * 256, dtype=torch.float32)
        .reshape(256, 256)
        .to(torch.float8_e4m3fn)
    )
    scales = torch.tensor(
        [[0.5, 1.0], [2.0, 4.0]],
        dtype=torch.float32,
    )
    save_file(
        {
            "layers.0.attention.wq.weight": weight,
            "layers.0.attention.wq.qscale_weight": scales,
        },
        source / "model.safetensors",
        metadata={"format": "pt"},
    )

    expanded = scales.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    expected = (weight.float() * expanded).to(torch.bfloat16)

    checkpoint = CheckpointSource.from_checkpoint(
        model_local_path=str(source),
        config=config,
        hf_conversion_map_reversed=mapping,
        target_model=shell,
    )
    assert checkpoint is not None
    assert set(checkpoint.weight_map) == {
        "layers.0.attention.wq.weight",
        "layers.0.attention.wq.qscale_weight",
    }
    query = shell.model.language_model.layers[0].self_attn.q
    assert query.weight.device.type == "meta"
    tensors = checkpoint.checkpoint_tensors_for_submodule(
        target_model=shell,
        target_submodule=query,
        module_path="model.language_model.layers.0.self_attn.q",
    )
    assert set(tensors) == {"weight", "qscale_weight", "weight_scale"}
    assert query.weight.device.type == "meta"
    assert tensors["weight"].dtype is torch.float8_e4m3fn
    assert torch.equal(tensors["qscale_weight"], scales)
    assert torch.equal(tensors["weight_scale"], scales)

    harness = base_module.BaseQModel.__new__(base_module.BaseQModel)
    torch.nn.Module.__init__(harness)
    harness.model = shell
    harness.checkpoint_source = checkpoint
    decoded = harness._build_decoder_quant_source_module(
        query,
        checkpoint_tensors=tensors,
        target_dtype=torch.bfloat16,
        module_name="model.language_model.layers.0.self_attn.q",
    )
    torch.testing.assert_close(decoded.weight, expected, atol=0, rtol=0)

    forward = harness._build_fp8_forward_module(
        target_submodule=query,
        checkpoint_tensors=tensors,
        device=torch.device("cpu"),
        target_dtype=torch.bfloat16,
    )
    assert isinstance(forward, TorchFP8Linear)
    assert tuple(forward.weight_scale_inv.shape) == (2, 2)
    torch.testing.assert_close(
        forward.dequantize_weight(device="cpu", dtype=torch.float32).T,
        expected.float(),
        atol=0,
        rtol=0,
    )

    dense_config = MistralLarge4Config.from_dict(config.to_dict())
    dense_config.quantization_config = None
    dense_config._attn_implementation = "eager"
    dense = MistralLarge4ForConditionalGeneration(dense_config).eval()
    with torch.no_grad():
        dense.model.language_model.layers[0].self_attn.q.weight.copy_(decoded.weight.float())
    ids = torch.tensor([[1, 7, 12, 3, 9, 5]])
    with torch.inference_mode():
        baseline = dense(ids, use_cache=False).logits
    destination = tmp_path / "dense_saved"
    dense.save_pretrained(destination, save_original_format=True)
    saved = load_file(destination / "model.safetensors")
    assert "layers.0.attention.wq.weight" in saved
    assert "layers.0.attention.wq.qscale_weight" not in saved
    reloaded, info = MistralLarge4QModel.loader.from_pretrained(
        destination,
        output_loading_info=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    torch.testing.assert_close(
        reloaded.model.language_model.layers[0].self_attn.q.weight,
        decoded.weight.float(),
        atol=0,
        rtol=0,
    )
    with torch.inference_mode():
        torch.testing.assert_close(
            reloaded(ids, use_cache=False).logits,
            baseline,
            atol=0,
            rtol=0,
        )


    fp8_source = tmp_path / "fp8_release"
    tiny_processor().save_pretrained(fp8_source)
    saved["layers.0.attention.wq.weight"] = weight
    indexer_name = "layers.0.attention.indexer.wq_b.weight"
    indexer_weight = saved[indexer_name].to(torch.float8_e4m3fn)
    indexer_scale = torch.tensor([[0.75, 1.25]])
    saved[indexer_name] = indexer_weight
    expert_name = "layers.1.experts.2.w1.weight"
    expert_weight = saved[expert_name].to(torch.float8_e4m3fn)
    expert_scale = torch.tensor([[1.5, 0.5]])
    saved[expert_name] = expert_weight
    weight_file = "consolidated-00001-of-00002.safetensors"
    scale_file = "consolidated-00002-of-00002.safetensors"
    scale_name = "layers.0.attention.wq.qscale_weight"
    save_file(saved, fp8_source / weight_file, metadata={"format": "pt"})
    scale_tensors = {
        scale_name: scales,
        "layers.0.attention.indexer.wq_b.qscale_weight": indexer_scale,
        "layers.1.experts.2.w1.qscale_weight": expert_scale,
    }
    save_file(scale_tensors, fp8_source / scale_file, metadata={"format": "pt"})
    weight_map = dict.fromkeys(saved, weight_file)
    weight_map.update(dict.fromkeys(scale_tensors, scale_file))
    (fp8_source / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    fp8_config = dense_config.to_dict()
    fp8_config["quantization_config"] = config_values["quantization_config"]
    fp8_config["transformers_weights"] = "consolidated.safetensors.index.json"
    (fp8_source / "config.json").write_text(json.dumps(fp8_config))

    loaded = GPTQModel.load(
        str(fp8_source),
        offload_dir=str(tmp_path / "loader-scratch"),
        backend=BACKEND.TORCH, device="cpu",
        dtype=torch.bfloat16, attn_implementation="eager",
    )
    projection = loaded.model.model.language_model.layers[0].self_attn.q
    assert isinstance(projection, TorchFP8Linear)
    torch.testing.assert_close(
        projection.dequantize_weight(device="cpu", dtype=torch.float32).T,
        expected.float(),
        atol=0,
        rtol=0,
    )


    layer = loaded.model.model.language_model.layers[0]
    assert isinstance(layer.self_attn.indexer.q, TorchFP8Linear)
    assert isinstance(layer.self_attn.indexer.k, torch.nn.Linear)
    assert isinstance(layer.mlp.gate, torch.nn.Linear)
    expected_indexer = indexer_weight.float() * indexer_scale.repeat_interleave(128, dim=1)
    torch.testing.assert_close(
        layer.self_attn.indexer.q.dequantize_weight(device="cpu", dtype=torch.float32).T,
        expected_indexer, atol=0, rtol=0,
    )

    loaded_experts = loaded.model.model.language_model.layers[1].mlp.experts
    expected_expert = expert_weight.float() * expert_scale.repeat_interleave(128, dim=1)
    assert isinstance(loaded_experts[2].gate, TorchFP8Linear)
    assert isinstance(loaded_experts[2].up, torch.nn.Linear)
    torch.testing.assert_close(
        loaded_experts[2].gate.dequantize_weight(device="cpu", dtype=torch.float32).T,
        expected_expert, atol=0, rtol=0,
    )

    dense = dense.to(torch.bfloat16)
    dense.model.language_model.layers[0].self_attn.indexer.weights_proj.float()
    dense.model.language_model.layers[1].mlp.router.float()
    with torch.no_grad():
        dense.model.language_model.layers[0].self_attn.indexer.q.weight.copy_(expected_indexer)
        expert_bank = dense.model.language_model.layers[1].mlp.experts.gate_up_proj
        expert_bank[2, :expert_weight.shape[0]].copy_(expected_expert)
    with torch.inference_mode():
        torch.testing.assert_close(
            loaded.model(ids, use_cache=False).logits,
            dense(ids, use_cache=False).logits,
            atol=0.008, rtol=0.008,
        )
        assert loaded.model(ids, use_cache=False).image_hidden_states is None
        image = torch.randn(1, 3, 8, 16, dtype=torch.bfloat16)
        actual_features = loaded.model.get_image_features(image).pooler_output
        expected_features = dense.get_image_features(image).pooler_output
        assert len(actual_features) == len(expected_features) == 1
        torch.testing.assert_close(actual_features[0], expected_features[0], atol=0, rtol=0)


    source_model = GPTQModel.load(
        str(fp8_source),
        quantize_config=QuantizeConfig(
            bits=4, group_size=16, desc_act=False, offload_to_disk=False, device="cpu",
            offload_to_disk_path=str(tmp_path / "offload"),
        ),
        backend=BACKEND.TORCH, dtype=torch.bfloat16, attn_implementation="eager",
    )
    assert source_model.checkpoint_source is not None
    source_model.quantize(
        CalibrationConfig(dataset=[{"input_ids": ids}], batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    assert isinstance(source_model.model.model.language_model.layers[0].self_attn.q, TorchLinear)
    with torch.inference_mode():
        assert torch.isfinite(source_model.model(ids, use_cache=False).logits).all()

    output_dir = tmp_path / "requantized"
    source_model.save(str(output_dir))
    reopened = GPTQModel.load(
        str(output_dir),
        offload_dir=str(tmp_path / "loader-scratch"),
        backend=BACKEND.TORCH, device="cpu",
        dtype=torch.bfloat16, attn_implementation="eager",
    )
    assert isinstance(reopened.model.model.language_model.layers[0].self_attn.q, TorchLinear)
    with torch.inference_mode():
        torch.testing.assert_close(
            reopened.model(ids, use_cache=False).logits,
            source_model.model(ids, use_cache=False).logits,
            atol=0, rtol=0,
        )


@torch.no_grad()
def test_shared_padding_mask_matches_explicit_batch_during_cached_decode():
    model = tiny_model()
    ids = torch.tensor([[0, 1, 3, 5], [0, 1, 4, 6]])
    shared = torch.tensor([[0, 1, 1, 1]])
    explicit = shared.repeat(2, 1)

    def run(mask):
        prefix = model(ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True)
        step = model(ids[:, -1:], attention_mask=mask, cache=prefix.cache, use_cache=True)
        return torch.cat((prefix.logits[:, 1:], step.logits), dim=1)

    torch.testing.assert_close(run(shared), run(explicit))
