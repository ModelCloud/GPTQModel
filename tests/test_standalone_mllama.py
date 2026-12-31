# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(
    scope="module",
    params=[("text", "convert"), ("image", "convert"), ("text", "convert_gptq_v2"), ("image", "convert_gptq_v2")],
    ids=["text-awq", "image-awq", "text-gptqv2", "image-gptqv2"],
)
def checkpoint(request, tmp_path_factory):
    from gptqmodel import SaveConfig, ShardConfig
    from gptqmodel.models.ports.native.mllama.configuration_mllama import (
        MllamaConfig,
        MllamaTextConfig,
        MllamaVisionConfig,
    )
    from gptqmodel.models.ports.native.mllama.modeling_mllama import MllamaForCausalLM, MllamaForConditionalGeneration
    from tests.test_standalone_rwkv import write_tokenizer

    family, conversion = request.param
    root = tmp_path_factory.mktemp(family)
    source = root / "source"
    torch.manual_seed(985)
    text = MllamaTextConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        cross_attention_layers=[1],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    if family == "text":
        model = MllamaForCausalLM(text)
    else:
        vision = MllamaVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_global_layers=1,
            attention_heads=4,
            vision_output_dim=64,
            image_size=8,
            patch_size=4,
            max_num_tiles=2,
            supported_aspect_ratios=[[1, 1], [1, 2], [2, 1]],
            intermediate_layers_indices=[0],
        )
        model = MllamaForConditionalGeneration(
            MllamaConfig(text_config=text, vision_config=vision, image_token_index=96)
        )
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "gate" in name and "proj" not in name:
                value.fill_(0.8)
            if name.startswith("model.multi_modal_projector"):
                value.normal_(std=0.2)
    model.half().eval().save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")))
    write_tokenizer(source)
    if family == "image":
        serialized = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
        assert {
            "language_model.lm_head.weight",
            "language_model.token_embedding.weight",
            "vision_model.patch_embedding.weight",
        } <= serialized.keys()
        from transformers import MllamaImageProcessor, MllamaProcessor, PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast.from_pretrained(source)
        tok.add_special_tokens({"additional_special_tokens": ["<|image|>"]})
        proc = MllamaProcessor(
            image_processor=MllamaImageProcessor(size={"height": 8, "width": 8}, max_image_tiles=2), tokenizer=tok
        )
        proc.save_pretrained(source)
        from safetensors.torch import save_file

        image = torch.arange(3 * 8 * 16).remainder(256).reshape(3, 8, 16).byte()
        prompt = proc(images=[[image]], text=["A<|image|>BC"], return_tensors="pt", max_image_tiles=2)
        save_file(dict(prompt), root / "prompt.safetensors")
    _worker(conversion, source, "cpu", root / "packed")
    return family, root / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_packed_mllama(checkpoint, tmp_path, device):
    from safetensors.torch import load_file

    family, packed = checkpoint
    if family == "text":
        compare_decoding(packed, tmp_path, device)
        return
    for mode in ("reference", "standalone"):
        subprocess.run(
            [sys.executable, "-m", "tests.test_standalone_mllama", mode, str(packed), str(tmp_path), device],
            check=True,
            timeout=180,
        )
    actual, expected = (load_file(tmp_path / (m + ".safetensors")) for m in ("standalone", "reference"))
    for key in actual:
        torch.testing.assert_close(actual[key], expected[key], atol=1e-3, rtol=2e-3, msg=lambda msg: key + " " + msg)


@torch.inference_mode()
def media_worker(mode, packed, output, device):
    from safetensors.torch import load_file, save_file

    if mode == "standalone":
        from tests.test_standalone_llama import _block_model_dependencies

        _block_model_dependencies()
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(packed, device=device, dtype=torch.float16)
    else:
        from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig

        model = GPTQModel.load(
            str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
        ).model.eval()
    inputs = load_file(packed.parent / "prompt.safetensors", device=str(device))
    ids = inputs.pop("input_ids")
    pixels = inputs.pop("pixel_values")
    visible = inputs["cross_attention_mask"]
    results = {}
    generated = []
    for index, media in enumerate((pixels, pixels.flip(-1))):
        y = model(input_ids=ids, pixel_values=media, **inputs, use_cache=True)
        results[f"prefill{index}"] = y.logits
        tokens = [int(y.logits[0, -1].argmax())]
        results[f"scheduled{index}_0"] = y.logits[:, -1].clone()
        for step in range(2):
            token = torch.tensor([[tokens[-1]]], device=device)
            y = model(input_ids=token, cache=y.cache, use_cache=True, cross_attention_mask=visible[:, -1:])
            results[f"decode{index}_{step}"] = y.logits
            tokens.append(int(y.logits[0, -1].argmax()))
            results[f"scheduled{index}_{step + 1}"] = y.logits[:, -1].clone()
        generated.append(tokens)
    assert not torch.equal(results["prefill0"], results["prefill1"])
    if mode == "standalone":
        engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        generated = [[], []]
        contexts = {}
        steps = [0, 0]
        forward_step = engine.conditional.forward_step

        def record_step(**kwargs):
            ctx = kwargs["context"]
            idx = contexts.setdefault(id(ctx), len(contexts))
            logits = forward_step(**kwargs)
            results[f"scheduled{idx}_{steps[idx]}"] = logits.clone()
            steps[idx] += 1
            return logits

        engine.conditional.forward_step = record_step
        for i, media in enumerate((pixels, pixels.flip(-1))):
            engine.submit(
                i,
                ids[0].tolist(),
                processor_inputs={"input_ids": ids, "pixel_values": media, **inputs},
                max_new_tokens=3,
            )
            for key, token, _ in engine.step():
                generated[key].append(token)
        while len(generated[1]) < 3:
            for key, token, _ in engine.step():
                generated[key].append(token)
    results["greedy"] = torch.tensor(generated)
    save_file({k: v.cpu().contiguous() for k, v in results.items()}, output / (mode + ".safetensors"))


if __name__ == "__main__":
    mode, packed, output, device = sys.argv[1:]
    media_worker(mode, Path(packed), Path(output), device)


def test_11b_release_checkpoint_schema():
    import hashlib

    from gptqmodel_torch.checkpoint import CheckpointIndexView, _model_index, _source_shapes
    from gptqmodel_torch.mllama import StandaloneMllama

    cfg = {
        "model_type": "mllama",
        "vision_config": {"image_size": 560, "patch_size": 14},
        "text_config": {
            "rope_theta": 500000,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "high_freq_factor": 4.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192,
            },
        },
        "quantization_config": {"bits": 4, "group_size": 64, "quant_method": "awq", "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneMllama(cfg)
    shapes, _ = _source_shapes(model)
    assert shapes["model.language_model.token_embedding.weight"] == (128264, 4096)
    assert shapes["lm_head.weight"] == (128256, 4096)
    assert shapes["model.vision_model.gated_positional_embedding.embedding"] == (1601, 1280)
    assert shapes["model.multi_modal_projector.weight"] == (4096, 7680)
    released = {}
    released_names = {
        "token_embedding": "embed_tokens",
        "q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj",
        "gate": "gate_proj", "up": "up_proj", "down": "down_proj",
    }
    vision_names = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj"}
    for name, shape in shapes.items():
        if name.startswith("lm_head."):
            key = "language_model." + name
        elif name.startswith("model.language_model."):
            key = "language_model.model." + name.removeprefix("model.language_model.")
        else:
            key = name.removeprefix("model.")
        key = key.replace(".post_attn_layernorm.", ".post_attention_layernorm.")
        names = vision_names if key.startswith("vision_model.") else released_names
        released[".".join(names.get(part, part) for part in key.split("."))] = shape
    # unsloth/Llama-3.2-11B-Vision-Instruct@677b0c1b7008230a0fb88708c5550748e72b9a83
    # SHA-256 of the sorted, newline-joined names in model.safetensors.index.json's weight_map.
    assert len(released) == 906
    assert hashlib.sha256("\n".join(sorted(released)).encode()).hexdigest() == (
        "f82d12b996e8393ee238c98f0126cee47725e12a934920bed856f94368fa439d"
    )
    assert _model_index(CheckpointIndexView(released), model).refs == shapes
