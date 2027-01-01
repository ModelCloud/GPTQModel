# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.molmo2 import Molmo2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.molmo2.configuration import Molmo2Config
from gptqmodel.models.ports.molmo2.modeling import Molmo2ForConditionalGeneration
from gptqmodel.models.ports.molmo2.processing import Molmo2ImageProcessor, Molmo2Processor, Molmo2VideoProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend, VideoMetadata
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "molmo2"
_LAYER = "model.language_model.layers"
_PACKED = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
_VISUAL_TOKENS = [
    "<|image|>", "<|video|>", "<im_patch>", "<im_col>", "<im_start>", "<low_res_im_start>",
    "<frame_start>", "<im_end>", "<frame_end>", "<im_low>",
]


def tiny_config(patch_token_id=67, vocab=64):
    return {
        "image_patch_id": patch_token_id,
        "text_config": {
            "vocab_size": vocab, "additional_vocab_size": 16, "num_hidden_layers": 2, "hidden_size": 64,
            "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "max_position_embeddings": 256, "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000.0,
            },
        },
        "vision_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 8, "image_size": [8, 8], "patch_size": 4,
        },
        "adapter_config": {
            "hidden_size": 16, "text_hidden_size": 64, "intermediate_size": 32,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "vision_feature_layer": [-1, -2],
        },
    }


def test_molmo2_release_plan():
    with torch.device("meta"):
        config = Molmo2Config.load(_RELEASE)
        model = Molmo2ForConditionalGeneration(config)
    schema = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(schema) == 813
    assert schema["model.language_model.token_embedding.weight"] == [152064, 2560]
    assert schema["lm_head.weight"] == [151936, 2560]
    # Keep the original reference digest across the runtime norm rename.
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    reference = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
                 for k, shape in schema.items()}
    for name, shape in reference.items():
        if ".post_attention_layernorm." in name:
            assert schema[canonicalize_checkpoint_leaf(name)] == shape
    assert hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest() == "6c57d26c0490690ac59e2497289e9922398a5e6e6534553f65cd3fd10a204169"
    plan = ModulePlan.from_tree(Molmo2QModel.module_tree)
    assert len(model.model.language_model.layers) == 36
    for layer in model.model.language_model.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        dense = {"input_layernorm", "post_attn_layernorm", "self_attn.q_norm", "self_attn.k_norm"}
        assert owners == _PACKED | dense
        assert all(plan.find(owner).quantize for owner in _PACKED)
        assert all(not plan.find(owner).quantize for owner in dense)
        assert Molmo2QModel.awq_fold_declarations(None, layer) == []


def _released_weights(state, vocab):
    translated = dict(state)
    embeddings = translated.pop("model.language_model.token_embedding.weight")
    translated["model.transformer.wte.embedding"] = embeddings[:vocab].clone()
    translated["model.transformer.wte.new_embedding"] = embeddings[vocab:].clone()
    translated["model.vision_backbone.image_pooling_2d.wo.weight"] = translated.pop(
        "model.multi_modal_projector.image_pooling_2d.out.weight"
    )
    for i in range(2):
        runtime = f"{_LAYER}.{i}"
        published = f"model.transformer.blocks.{i}"
        translated[f"{published}.self_attn.att_proj.weight"] = torch.cat([
            translated.pop(f"{runtime}.self_attn.{part}.weight") for part in ("q", "k", "v")
        ])
        translated[f"{published}.mlp.ff_proj.weight"] = torch.cat([
            translated.pop(f"{runtime}.mlp.{part}.weight") for part in ("up", "gate")
        ])
        translated[f"{published}.self_attn.attn_out.weight"] = translated.pop(f"{runtime}.self_attn.out.weight")
        translated[f"{published}.mlp.ff_out.weight"] = translated.pop(f"{runtime}.mlp.down.weight")
    return translated


@pytest.fixture
def tiny_release(tmp_path):
    folder = tmp_path / "source" / "selected"
    folder.mkdir(parents=True)
    write_tiny_tokenizer(folder, vocab_size=64, texts=["describe the image", "0.0 0.5"])
    tokenizer = TokenizersBackend.load(folder)
    vocab = len(tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": _VISUAL_TOKENS})
    config = Molmo2Config(**tiny_config(tokenizer.convert_tokens_to_ids("<im_patch>"), vocab))
    with torch.random.fork_rng():
        torch.manual_seed(6221)
        model = Molmo2ForConditionalGeneration(config).eval()
    config.save(folder)
    save_file(_released_weights(model.state_dict(), vocab), folder / "model.safetensors")
    Molmo2Processor(
        Molmo2ImageProcessor(size={"height": 8, "width": 8}, patch_size=4, overlap_margins=[0, 0], max_crops=2),
        Molmo2VideoProcessor(size={"height": 8, "width": 8}, patch_size=4, pooling_size=[2, 2]),
        tokenizer,
    ).save(folder)
    return folder, model


def _inputs(processor):
    image = np.arange(8 * 16 * 3).reshape(8, 16, 3).astype(np.uint8)
    yield processor(text="<|image|> describe the image", images=image, return_tensors="pt")
    video = np.stack((image, image[:, ::-1]))
    yield processor(
        text="<|video|> describe the image", videos=[video], return_tensors="pt",
        videos_kwargs={"do_sample_frames": False, "video_metadata": [VideoMetadata(total_num_frames=2, fps=2)]},
    )


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_molmo2_nested_assets_and_quantized_reload(tiny_release, tmp_path, method):
    source, expected = tiny_release
    options = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': SDPAttn()}
    hub = HubConfig(offline=True, subfolder=source.name)
    dense = GPTQModel.load(source.parent, hub=hub, placement=PlacementConfig(device="cpu"), **options)
    for key, weight in dense.model.state_dict().items():
        torch.testing.assert_close(weight, expected.state_dict()[key].to(weight), atol=0, rtol=0)
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapper = GPTQModel.load(source.parent, hub=hub, quantization=quant, **options)
    calibration = [dict(example) for example in _inputs(wrapper.processor)]
    wrapper.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert {key for key, node in packed.model.named_modules() if isinstance(node, BaseQuantLinear)} == {
        f"{_LAYER}.{i}.{name}" for i in range(2) for name in _PACKED
    }
    for batch, expected_inputs in zip(_inputs(packed.processor), calibration, strict=True):
        torch.testing.assert_close(dict(batch), expected_inputs)
        result = packed(**batch, logits_to_keep=1)
        assert torch.isfinite(result.logits).all()
        options = {"max_new_tokens": 2, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
        torch.testing.assert_close(packed.generate(**batch, **options), packed.generate(**batch, **options, use_cache=False))


def _reference_key(key):
    for source, target in (
        (".embed_tokens.", ".token_embedding."), (".layer_norm1.", ".input_layernorm."),
        (".layer_norm2.", ".post_attn_layernorm."), (".mlp.fc1.", ".mlp.up."),
        (".mlp.fc2.", ".mlp.down."), (".q_proj.", ".q."), (".k_proj.", ".k."),
        (".v_proj.", ".v."), (".o_proj.", ".out."), (".gate_proj.", ".gate."),
        (".up_proj.", ".up."), (".down_proj.", ".down."),
    ):
        key = key.replace(source, target)
    return key


@torch.inference_mode()
def test_molmo2_visual_residual_and_cached_logits_match_oracle(tiny_release):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    source, model = tiny_release
    opts = tiny_config(model.config.image_patch_id, model.config.text_config.vocab)
    oracle = reference.Molmo2ForConditionalGeneration(
        reference.Molmo2Config(**opts, attn_implementation="eager"),
    ).eval()
    model.load_state_dict({_reference_key(key): tensor for key, tensor in oracle.state_dict().items()}, strict=True)
    model.set_attn_implementation("eager")
    processor = Molmo2QModel.loader.load_processor(source, local_files_only=True)
    for batch in _inputs(processor):
        expected = oracle(**batch, use_cache=True, logits_to_keep=1)
        result = model(**batch, use_cache=True, logits_to_keep=1)
        if result.image_outputs is not None:
            assert result.image_outputs.hidden_states is None
        torch.testing.assert_close(result.logits, expected.logits, atol=3e-6, rtol=2e-5)
        token = expected.logits.argmax(dim=-1)
        arguments = {"input_ids": token, "attention_mask": torch.nn.functional.pad(batch.attention_mask, (0, 1), value=1)}
        step = model(**arguments, cache=result.cache)
        expected_step = oracle(**arguments, cache=expected.cache)
        torch.testing.assert_close(step.logits, expected_step.logits, atol=3e-6, rtol=2e-5)
        assert step.cache.get_seq_length() == batch.input_ids.shape[-1] + 1
        greedy = {"max_new_tokens": 2, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
        torch.testing.assert_close(
            model.generate(**batch, **greedy),
            model.generate(**batch, **greedy, cache_implementation="static", disable_compile=True),
        )


@pytest.mark.parametrize("keep", [0, 2])
def test_molmo2_aligned_loss_and_accumulation_count(keep):
    model = Molmo2ForConditionalGeneration(Molmo2Config(**tiny_config())).eval()
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)
