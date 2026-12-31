# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig
from gptqmodel.models.definitions.molmo3 import Molmo3QModel
from gptqmodel.models.ports.molmo3.configuration_molmo3 import Molmo3Config
from gptqmodel.models.ports.molmo3.grounding import GroundingState
from gptqmodel.models.ports.molmo3.image_processing_molmo2 import Molmo2ImageProcessor
from gptqmodel.models.ports.molmo3.modeling_molmo3 import Molmo3ForConditionalGeneration
from gptqmodel.models.ports.molmo3.processing_molmo3 import Molmo3Processor
from gptqmodel.models.ports.molmo3.video_processing_molmo3 import Molmo3VideoProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.weight_loader.source import CheckpointSource


def tiny_molmo3_config():
    return Molmo3Config(
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "vocab_size": 64, "eos_token_id": 63, "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
            "head_dim": 8, "image_size": [4, 4], "patch_size": 2,
        },
        adapter_config={
            "hidden_size": 32, "text_hidden_size": 32, "intermediate_size": 64, "vision_feature_layer": [1, 0],
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8,
        },
        image_start_token_id=53, image_end_token_id=54, image_patch_id=55, low_res_image_start_token_id=56,
        image_low_res_id=57, frame_start_token_id=58, frame_end_token_id=59, point_patch_id=60,
        point_subpatch_id=61, point_loc_id=62, seg_mask_id=50, center_patch_id=51,
        subpatch_hidden_size=16, patch_position_embedding_size=12, point_query_dims=[16, 16, 8],
    )


def _released_parameter_name(name):
    if ".vision_tower." in name:
        name = name.replace(".input_layernorm.", ".layer_norm1.")
        name = name.replace(".post_attn_layernorm.", ".layer_norm2.")
        name = name.replace(".mlp.up.", ".mlp.fc1.")
        name = name.replace(".mlp.down.", ".mlp.fc2.")
    else:
        name = name.replace(".mlp.gate.", ".mlp.gate_proj.")
        name = name.replace(".mlp.up.", ".mlp.up_proj.")
        name = name.replace(".mlp.down.", ".mlp.down_proj.")
    name = name.replace("language_model.token_embedding", "language_model.embed_tokens")
    if ".self_attn." in name or ".image_pooling_2a." in name or ".image_pooling_2d." in name:
        name = name.replace(".q.", ".q_proj.").replace(".k.", ".k_proj.")
        name = name.replace(".v.", ".v_proj.").replace(".out.", ".o_proj.")
    name = name.replace(".image_projector.gate.", ".image_projector.gate_proj.")
    name = name.replace(".image_projector.up.", ".image_projector.up_proj.")
    name = name.replace(".image_projector.down.", ".image_projector.down_proj.")
    return name


@torch.inference_mode()
def test_molmo3_reference_logits_cached_generation_and_grounding_keys():
    reference = Path(__file__).parent / "fixtures/ports/molmo3/upstream_parity.json"
    expected = json.loads(reference.read_text())
    model = Molmo3ForConditionalGeneration.build(tiny_molmo3_config(), attn_implementation="eager").eval()
    generator = torch.Generator().manual_seed(414)
    for _, weight in sorted(model.named_parameters(), key=lambda item: _released_parameter_name(item[0])):
        weight.copy_(torch.rand(weight.shape, generator=generator) * .3 - .15)
    text = model(torch.tensor([[3, 6, 11, 10]]), use_cache=False).logits[0, -2:, :8]
    torch.testing.assert_close(text, torch.tensor(expected["text_logits"]), atol=2e-6, rtol=1e-5)

    media = {
        "input_ids": torch.tensor([[4, 53, 55, 55, 54, 6, 7]]),
        "mm_token_type_ids": torch.tensor([[0, 1, 1, 1, 1, 0, 0]]),
        "pixel_values": torch.linspace(-1, 1, 48).reshape(1, 4, 12),
        "image_token_pooling": torch.tensor([[0, 1, -1, -1], [2, 3, -1, -1]]),
        "image_grids": torch.tensor([[0, 0, 1, 2]]),
        "image_num_crops": torch.tensor([1]),
        "image_position_ids": torch.tensor([[[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]]),
    }
    state = GroundingState()
    result = model(**media, grounding_state=state, use_cache=False)
    torch.testing.assert_close(result.logits[0, -2:, :8], torch.tensor(expected["image_logits"]), atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(state.image.patch_keys[0, :, :8], torch.tensor(expected["pooled_patch_keys"]), atol=2e-6, rtol=1e-5)
    output = model.generate(**media, max_new_tokens=3, do_sample=False, return_dict_in_generate=True)
    assert output.sequences.tolist() == expected["generated_ids"]
    assert len(output.grounding) == 1


@torch.inference_mode()
def test_molmo3_read_original_gqa_and_gated_mlp_weights(tmp_path):
    config = tiny_molmo3_config()
    model = Molmo3ForConditionalGeneration.build(config, attn_implementation="eager").eval()
    config.save(tmp_path)
    state = {_released_parameter_name(name): value for name, value in model.state_dict().items()}
    decoder_prefix = "model.language_model.layers.0."
    original_prefix = "model.transformer.blocks.0."
    state[original_prefix + "att_proj.weight"] = torch.cat([
        state.pop(decoder_prefix + f"self_attn.{name}_proj.weight") for name in ("q", "k", "v")
    ])
    state[original_prefix + "ff_proj.weight"] = torch.cat([
        state.pop(decoder_prefix + f"mlp.{name}_proj.weight") for name in ("up", "gate")
    ])
    names = {
        "model.vision_tower.layers.0.self_attn.k_proj.weight": "model.vit.transformer.resblocks.0.attention.wk.weight",
        "model.multi_modal_projector.positional_embeddings.bias": "model.connector.positional_embeddings.bias",
        "model.language_model.layers.0.input_layernorm.weight": "model.transformer.blocks.0.attn_norm.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight": "model.transformer.blocks.0.q_norm.weight",
        "model.grounding.image_encoder.subpatch_conv.proj.weight": "model.subpatch_conv.proj.weight",
    }
    for current, original in names.items():
        state[original] = state.pop(current)
    emb = state.pop("model.language_model.embed_tokens.weight")
    state["model.transformer.wte.embedding"] = emb[:60].contiguous()
    state["model.transformer.wte.new_embedding"] = emb[60:].contiguous()
    SafeTensors.save(tmp_path / "model.safetensors", state, metadata={"format": "pt"})

    loaded, info = Molmo3ForConditionalGeneration.load(
        tmp_path, attn_implementation="eager", output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    for key, param in model.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], param, atol=0, rtol=0)

    input_ids = torch.tensor([[6, 7, 13, 9]])
    warm = loaded(input_ids=input_ids[:, :3], use_cache=True)
    decode = loaded(input_ids=input_ids[:, 3:], cache=warm.cache, use_cache=True).logits
    baseline = model(input_ids=input_ids, use_cache=False).logits[:, -1:]
    torch.testing.assert_close(decode, baseline)

    with torch.device("meta"):
        shell = Molmo3ForConditionalGeneration(config).eval()
    source = CheckpointSource.load(
        src=str(tmp_path), config=config, target_model=shell,
        module_tree=Molmo3QModel.module_tree,
        checkpoint_map=Molmo3QModel.resolve_checkpoint_map(shell),
    )
    for path in ("model.language_model.token_embedding", "model.language_model.layers.0", "model.vision_tower.layers.0"):
        subtree = shell.get_submodule(path)
        source.materialize_submodule(
            target_model=shell, target_submodule=subtree, module_path=path,
            device=torch.device("cpu"), show_progress=False,
        )
        expected = model.get_submodule(path).state_dict()
        for key, value in subtree.state_dict().items():
            torch.testing.assert_close(value, expected[key], atol=0, rtol=0)


def test_molmo3_awq_plain_quantization_packs_the_language_decoder(tmp_path):
    config = tiny_molmo3_config()
    Molmo3ForConditionalGeneration(config).half().save(tmp_path)
    special = {
        "center_patch_token": "51", "image_token": "52", "image_start_token": "53",
        "image_end_token": "54", "image_patch_token": "55", "low_res_image_start_token": "56",
        "image_low_res_token": "57", "frame_start_token": "58", "frame_end_token": "59",
        "point_patch_token": "60", "video_token": "61", "image_col_token": "62",
    }
    backend = Tokenizer(WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    tokenizer = TokenizersBackend(tokenizer_object=backend, unk_token="0", pad_token="0", extra_special_tokens=special)
    Molmo3Processor(
        image_processor=Molmo2ImageProcessor(), video_processor=Molmo3VideoProcessor(), tokenizer=tokenizer,
    ).save(tmp_path)

    quantize_config = AWQConfig(bits=4, group_size=-1, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fallback=None)
    model = GPTQModel.load(
        str(tmp_path), quantization=quantize_config, dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.AWQ_TORCH, attn=EagerAttn(),
    )
    expected = {
        name for name, module in model.model.named_modules()
        if name.startswith("model.language_model.layers.") and isinstance(module, torch.nn.Linear)
    }
    assert len(expected) == 14
    ids = torch.randint(3, 50, (4, 32), generator=torch.Generator().manual_seed(55))
    dataset = [{"input_ids": row.tolist(), "attention_mask": [1] * 32} for row in ids]
    model.quantize(CalibrationConfig(dataset=dataset, min_length=1), backend=BACKEND.AWQ_TORCH)
    assert {name for name, module in model.model.named_modules() if isinstance(module, BaseQuantLinear)} == expected
    with torch.inference_mode():
        assert torch.isfinite(model.model(input_ids=ids[:1, :8], use_cache=False).logits).all()


@pytest.mark.parametrize("keep", [0, 2])
def test_aligned_loss_and_accumulation_count(keep):
    model = Molmo3ForConditionalGeneration.build(tiny_molmo3_config(), attn_implementation="eager").eval()
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)
