# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pegasus-X released tensor layout, staggered encoder blocks, and packing."""

import hashlib
import json
from pathlib import Path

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
)
from gptqmodel.models.definitions.pegasus_x import PegasusXQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.pegasus_x.checkpoint import checkpoint_key
from gptqmodel.models.ports.pegasus_x.configuration import PegasusXConfig
from gptqmodel.models.ports.pegasus_x.modeling import PegasusXForConditionalGeneration
from gptqmodel.weight_loader import safe_open
from tests.tiny_tokenizer import write_tiny_tokenizer


FIXTURE = Path(__file__).parents[1] / "fixtures" / "ports" / "pegasus_x" / "base_config.json"
PACKED = {
    "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "cross_attn.q", "cross_attn.k", "cross_attn.v",
    "cross_attn.out", "mlp.up", "mlp.down",
}
TIED = {"model.encoder.token_embedding.weight", "model.decoder.token_embedding.weight", "lm_head.weight"}
RELEASED_DIGEST = "2131b65c87abe9f6ea45d909cefea9cd34dfcf634116fb856d03462452d958bd"


def tiny_geometry():
    return {
        "d_model": 32, "vocab_size": 64, "encoder_layers": 2, "decoder_layers": 2,
        "encoder_attention_heads": 4, "decoder_attention_heads": 4, "encoder_ffn_dim": 64, "decoder_ffn_dim": 64,
        "num_global_tokens": 3, "block_size": 4, "max_position_embeddings": 48,
        "architectures": ["PegasusXForConditionalGeneration"], "attn_implementation": "eager",
    }


def released_name(name):
    leaves = {
        "global_embedding": "embed_global",
        "token_embedding": "embed_tokens",
        "input_layernorm": "self_attn_layer_norm",
        "global_input_layernorm": "global_self_attn_layer_norm",
        "pre_mlp_layernorm": "final_layer_norm",
        "final_layernorm": "layer_norm",
        "cross_attn": "encoder_attn",
        "cross_attn_layer_norm": "encoder_attn_layer_norm",
    }
    for projection in ("q", "k", "v", "out"):
        leaves[projection] = projection + "_proj"
    return ".".join(leaves.get(part, part) for part in name.split(".")).replace(
        ".mlp.up.", ".fc1.",
    ).replace(".mlp.down.", ".fc2.")


def sample():
    rows = torch.tensor([[7, 2, 18, 9, 11, 13, 1, 0, 0], [0, 19, 13, 5, 2, 14, 17, 31, 1]])
    return {"input_ids": rows, "attention_mask": rows.ne(0)}


def test_published_tensor_inventory_and_decoder_plan():
    config = PegasusXConfig.from_dict(json.loads(FIXTURE.read_text()))
    assert config.global_tokens == 128
    assert PegasusXConfig.from_dict(config.to_dict()).global_tokens == 128
    with torch.device("meta"):
        model = PegasusXForConditionalGeneration(config)
    state = model.state_dict()
    inventory = sorted([released_name(name), list(value.shape)] for name, value in state.items())
    digest = hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest()
    assert len(inventory) == 393
    assert digest == RELEASED_DIGEST
    assert {checkpoint_key(name) for name, _ in inventory} == set(state)
    layer = model.model.decoder.layers[-1]
    assert all(isinstance(layer.get_submodule(name), torch.nn.Linear) for name in PACKED)
    names = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
    plan = ModulePlan.from_tree(PegasusXQModel.module_tree)
    assert {name for name in names if plan.find(name).quantize} == PACKED
    assert names - PACKED == {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm"}
    assert all("!" in plan.find(name).flags for name in names - PACKED)


@torch.no_grad()
def test_finite_half_precision_teacher_forced_loss():
    model = PegasusXForConditionalGeneration(PegasusXConfig(**tiny_geometry())).eval().half()
    # Project both signs of each normalized decoder component. The per-token
    # losses fit in half precision, but their sum exceeds its finite range.
    basis = torch.eye(32, dtype=torch.float16) * 1024
    model.lm_head.weight.copy_(torch.cat((basis, -basis)))
    labels = torch.full((32, 4), 3, dtype=torch.long)
    labels[:, -1] = -100
    output = model(input_ids=torch.ones(32, 4, dtype=torch.long), labels=labels)
    losses = torch.nn.functional.cross_entropy(
        output.logits.double().flatten(0, 1), labels.flatten(), reduction="none",
    )
    assert torch.isfinite(losses).all() and losses.sum() > torch.finfo(torch.float16).max
    expected = losses.sum() / labels.ne(-100).sum()
    torch.testing.assert_close(output.loss.double(), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("stagger", [False, True])
def test_staggered_encoder_and_cached_decoder_match_transformers(stagger):
    reference_module = pytest.importorskip("transformers.models.pegasus_x.modeling_pegasus_x")
    geometry = {**tiny_geometry(), "stagger_local_blocks": stagger}
    torch.manual_seed(103)
    reference = reference_module.PegasusXForConditionalGeneration(reference_module.PegasusXConfig(**geometry)).eval()
    model = PegasusXForConditionalGeneration(PegasusXConfig(**geometry)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()})
    inputs = sample()
    decoder = torch.tensor([[0, 61, 4, 17], [0, 8, 16, 21]])
    with torch.inference_mode():
        traced = model(
            **inputs, decoder_input_ids=decoder, use_cache=False, output_attentions=True, output_hidden_states=True,
        )
        oracle = reference(
            **inputs, decoder_input_ids=decoder, use_cache=False, output_attentions=True, output_hidden_states=True,
        )
        prefix = model(**inputs, decoder_input_ids=decoder[:, :-1], use_cache=True)
        continuation = model(
            encoder_outputs=(prefix.encoder_last_hidden_state,),
            attention_mask=inputs["attention_mask"], decoder_input_ids=decoder[:, -1:], cache=prefix.cache, use_cache=True,
        )
        supplied = model(
            inputs_embeds=model.get_input_embeddings()(inputs["input_ids"]),
            attention_mask=inputs["attention_mask"], decoder_input_ids=decoder, use_cache=False,
        )
        uncached = model.generate(**inputs, max_new_tokens=4, use_cache=False)
        cached = model.generate(**inputs, max_new_tokens=4, use_cache=True)
        static = model.generate(**inputs, max_new_tokens=4, cache_implementation="static")
    torch.testing.assert_close(traced.logits, oracle.logits, rtol=0, atol=5e-7)
    torch.testing.assert_close(continuation.logits, traced.logits[:, -1:], rtol=0, atol=5e-7)
    torch.testing.assert_close(supplied.logits, traced.logits, rtol=0, atol=0)
    torch.testing.assert_close(traced.encoder_hidden_states, oracle.encoder_hidden_states, rtol=0, atol=8e-7)
    torch.testing.assert_close(traced.encoder_attentions, oracle.encoder_attentions, rtol=0, atol=3e-7)
    assert traced.encoder_attentions[0]["local"].shape[-3:] == (3, 4, 7)
    assert traced.encoder_attentions[1]["local"].shape[-3:] == (4 if stagger else 3, 4, 7)
    assert traced.encoder_attentions[1]["global"].shape[-2:] == (3, 19 if stagger else 15)
    assert torch.equal(uncached, cached) and torch.equal(static, cached)
    with pytest.raises(ValueError, match="nonempty"):
        model.get_encoder()(inputs["input_ids"][:, :0])


@pytest.mark.parametrize(("quant_type", "device"), [
    (GPTQConfig, "cpu"),
    (AWQConfig, "cpu"),
    pytest.param(GPTQConfig, "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_nested_released_namespace_decoder_round_trip(tmp_path, quant_type, device):
    torch.manual_seed(82)
    config = PegasusXConfig(**tiny_geometry())
    dense = PegasusXForConditionalGeneration(config).eval()
    root = tmp_path / "input"
    subfolder = "published/variant"
    source = root / subfolder
    source.mkdir(parents=True)
    config.save(source)
    config_path = source / "config.json"
    metadata = json.loads(config_path.read_text())
    metadata["auto_map"] = {"AutoModelForSeq2SeqLM": "untrusted.Model"}
    config_path.write_text(json.dumps(metadata))
    write_tiny_tokenizer(source)
    raw = {released_name(name): value.contiguous() for name, value in dense.state_dict().items() if name not in TIED}
    save_file(raw, source / "model.safetensors")
    inputs = sample()
    labels = torch.tensor([[21, 8, 1, -100], [8, 7, 23, 1]])
    direct = PegasusXQModel.loader.load(source, dtype=torch.float32, local_files_only=True, attn_implementation="eager")
    nested = PegasusXQModel.loader.load(root, subfolder=subfolder, dtype=torch.float32, local_files_only=True, attn_implementation="eager")
    torch.testing.assert_close(direct(**inputs, labels=labels).logits, dense(**inputs, labels=labels).logits, rtol=0, atol=0)
    torch.testing.assert_close(nested(**inputs, labels=labels).logits, direct(**inputs, labels=labels).logits, rtol=0, atol=0)
    config = quant_type(bits=4, group_size=16, placement=PlacementConfig(device=device), fallback=None, offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(
        root, hub=HubConfig(subfolder=subfolder, offline=True), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH,
    )
    assert wrapper.checkpoint_source.resolve_tensor_source("model.encoder.global_embedding", "weight")[0] == (
        "model.encoder.embed_global.weight"
    )
    direct_tokenizer = PegasusXQModel.loader.load_tokenizer(source, local_files_only=True)
    assert wrapper.tokenizer("hello").input_ids == direct_tokenizer("hello").input_ids
    rows = [
        {key: tensor[index:index + 1] for key, tensor in dict(inputs, labels=labels).items()}
        for index in range(2)
    ]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    expected = wrapper.generate(**inputs, max_new_tokens=3)
    target = tmp_path / "packed"
    wrapper.save(target)
    with safe_open(target / "model.safetensors", framework="pt") as archive:
        owners = {key for key in archive.keys() if key.endswith(".qweight")}
    assert owners == {f"model.decoder.layers.{index}.{part}.qweight" for index in range(2) for part in PACKED}
    restored = GPTQModel.load(target, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    torch.testing.assert_close(restored.generate(**inputs, max_new_tokens=3), expected.cpu(), rtol=0, atol=0)
    for name in ("model.encoder.global_embedding.weight", "model.encoder.layers.0.self_attn.q.weight"):
        actual = restored.model.state_dict()[name]
        torch.testing.assert_close(actual, dense.state_dict()[name].to(actual), rtol=0, atol=0)
    assert restored.model.get_input_embeddings().weight is restored.model.lm_head.weight
