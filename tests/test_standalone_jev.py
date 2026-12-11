# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Published JEV slot and D3 readout formats with an independent packed-weight oracle."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from tests.test_standalone_beam import unpack_weights


def _write(path, filename, payload):
    (path / filename).write_text(json.dumps(payload), encoding="utf-8")


def _text_options():
    return {
        "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "pad_token_id": 0,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4, "layer_types": ["linear_attention", "full_attention"],
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
    }


def _source(root, multimodal):
    from transformers import Qwen3_5Config, Qwen3_5ForCausalLM, Qwen3_5Model, Qwen3_5TextConfig

    torch.manual_seed(153)
    text = _text_options()
    if multimodal:
        config = Qwen3_5Config(
            text_config=text,
            vision_config={
                "hidden_size": 32, "depth": 1, "num_heads": 4, "intermediate_size": 64, "out_hidden_size": 64,
                "num_position_embeddings": 16, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
            },
            image_token_id=3, video_token_id=4, vision_start_token_id=5, vision_end_token_id=6,
        )
        model = Qwen3_5Model(config)
    else:
        config = Qwen3_5TextConfig(**text)
        model = Qwen3_5ForCausalLM(config)
    model = model.eval()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if name.endswith("A_log"):
                weight.fill_(-0.5 + 2**-12)
            elif name.endswith("linear_attn.norm.weight"):
                weight.fill_(1 + 2**-12)
            else:
                weight.normal_(std=0.13)

    root.mkdir()
    raw = config.to_dict() | {"architectures": [type(model).__name__], "auto_map": {"AutoModel": "remote.Hostile"}}
    _write(root, "config.json", raw)
    dense = {
        key: (value.contiguous() if key.endswith(("A_log", "linear_attn.norm.weight")) else value.bfloat16().contiguous())
        for key, value in model.state_dict().items()
    }
    save_file(dense, root / "model.safetensors")
    head = torch.randn(7, 64) * 0.2
    head[0, 0] = 1 + 2**-12
    if multimodal:
        save_file({"weight": head}, root / "readout.safetensors")
        _write(root, "decision_config.json", {
            "codes": list("ABCDEFG"), "temperature": 1.7, "attention_mode": "noncausal_full_attention", "pooling": "last",
        })
        config.text_config.is_causal = False
        for layer in model.language_model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.is_causal = False
        ortho = model
    else:
        save_file({"proj.weight": head, "proj.bias": torch.linspace(-0.2, 0.7, 7)}, root / "head.safetensors")
        _write(root, "judge_config.json", {
            "hidden_size": 64, "weights_mode": "unmerged", "adapter_subfolder": "adapter", "softcap": 0.8,
            "slots": {"num_slots": 7, "verbalizers": list("ABCDEFG"), "ranges": {"noul": [0, 2], "choice": [4, 7], "score": [2, 4]}},
        })
        _write(root, "calibration.json", {"per_kind": {"noul": 1.1, "choice": 0.45, "score": 2.3}})
        (root / "adapter").mkdir()
        _write(root / "adapter", "adapter_config.json", {
            "peft_type": "LORA", "r": 3, "lora_alpha": 7, "target_modules": ["up_proj"],
        })
        factors = {}
        for key, weight in dense.items():
            if key.endswith(".up_proj.weight"):
                prefix = "base_model.model." + key.removesuffix(".weight")
                factors[prefix + ".lora_A.weight"] = torch.randn(3, weight.size(1)) * 0.07
                factors[prefix + ".lora_B.weight"] = torch.randn(weight.size(0), 3) * 0.07
        save_file(factors, root / "adapter/adapter_model.safetensors")
        ortho = model.model
    return ortho.bfloat16(), dense


def _request(modality):
    ids = torch.tensor([[8, 5, 3, 6, 9, 12, 15], [11, 8, 5, 4, 6, 13, 14]])
    request = {
        "input_ids": ids, "marks": torch.tensor([[2, 6], [2, 5]]),
        "num_options": torch.tensor([[2, 3], [2, 2]]), "question_type_ids": torch.tensor([[0, 1], [2, 0]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]]),
    }
    if modality:
        request["mm_token_type_ids"] = torch.where(ids == 3, 1, torch.where(ids == 4, 2, 0))
        request.update(
            pixel_values=torch.linspace(-0.6, 1.1, 96, dtype=torch.bfloat16).reshape(4, 24),
            pixel_values_videos=torch.linspace(0.9, -0.3, 96, dtype=torch.bfloat16).reshape(4, 24),
            image_grid_thw=torch.tensor([[1, 2, 2]]), video_grid_thw=torch.tensor([[1, 2, 2]]),
        )
    return request


@pytest.mark.parametrize("multimodal,fmt", [(False, "gemm"), (False, "gptq_v2"), (True, "gemm"), (True, "gptq_v2")])
@torch.inference_mode()
def test_decision_conversion_and_readout(tmp_path, multimodal, fmt):
    from safetensors.torch import load_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
    from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint

    source, packed = tmp_path / "source", tmp_path / "packed"
    reference, dense = _source(source, multimodal)
    options = {}
    if fmt == "gptq_v2":
        options["calibration_data"] = [[8, 9, 14, 15, 19], [4, 5, 6, 7, 11]]
        if multimodal:
            media = _request(True)
            options["calibration_data"].append({
                key: value for key, value in media.items()
                if key not in ("marks", "num_options", "question_type_ids", "attention_mask")
            })
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt, **options)
    assert inspect_checkpoint(packed).model_type == "jev"
    assert not (packed / "adapter").exists()
    assert not (packed / "readout.safetensors").exists()
    actual = load_checkpoint(packed)
    saved = dict(checkpoint_tensors(packed))
    direct = unpack_weights(saved, fmt, 16, torch.bfloat16)
    prefix = "backbone.model."
    state = {key.removeprefix(prefix): value for key, value in direct.items() if key.startswith(prefix)}
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    released_keys = ["backbone.model." + key for key in reference.state_dict()]
    inverse = {
        runtime.removeprefix("backbone.model."): released.removeprefix("backbone.model.")
        for released, runtime in runtime_checkpoint_key_map(actual, released_keys).items()
    }
    state = {inverse.get(key, key): value for key, value in state.items()}
    if not multimodal and fmt == "gemm":
        factors = load_file(source / "adapter/adapter_model.safetensors")
        owner = "model.layers.0.mlp.up_proj"
        adapter = "base_model.model." + owner
        base = dense[owner + ".weight"]
        folded = (base.float() + (factors[adapter + ".lora_B.weight"] @ factors[adapter + ".lora_A.weight"]) * (7 / 3))
        expected_pack = quantize_awq_weight(folded.to(base.dtype), group_size=16)
        assert not torch.equal(expected_pack["qweight"], quantize_awq_weight(base, group_size=16)["qweight"])
        saved_owner = "backbone." + owner.replace(".up_proj", ".up")
        for key, value in expected_pack.items():
            torch.testing.assert_close(saved[saved_owner + "." + key], value, rtol=0, atol=0)
    reference.load_state_dict(state, strict=True, assign=True)
    request = _request(multimodal)
    decoder_args = {key: value for key, value in request.items() if key not in ("marks", "num_options", "question_type_ids")}
    output = actual(**request)
    hidden = reference(**decoder_args, use_cache=False).last_hidden_state
    expected_logits, expected_probabilities = [], []
    start = (0, 0, 0) if multimodal else (0, 4, 2)
    temp = (1.7, 1.7, 1.7) if multimodal else (1.1, 0.45, 2.3)
    for row, (marks, counts, kinds) in enumerate(zip(request["marks"], request["num_options"], request["question_type_ids"])):
        for mark, count, kind in zip(marks, counts, kinds):
            scores = F.linear(hidden[row, mark - 1].float(), direct["proj.weight"], direct.get("proj.bias"))
            scores = scores if multimodal else (scores / 0.8).tanh() * 0.8
            scores = scores[start[kind]:start[kind] + count]
            expected_logits.append(scores)
            expected_probabilities.append((scores / temp[kind]).softmax(-1))
    torch.testing.assert_close(output.logits, torch.cat(expected_logits), rtol=0.02, atol=0.02)
    torch.testing.assert_close(output.probabilities, torch.cat(expected_probabilities), rtol=0.02, atol=0.02)
    assert actual.proj.weight[0, 0].item() == 1 + 2**-12
    delta = actual.calibration_decoder.model.layers[0].linear_attn
    assert delta.A_log[0].item() == -0.5 + 2**-12
    assert delta.norm.weight[0].item() == 1 + 2**-12

    # A global layer sees later tokens for D3 only. A following request has no state to inherit.
    plain = {k: v for k, v in request.items() if k in ("input_ids", "marks", "num_options", "question_type_ids", "attention_mask")}
    changed = {**plain, "input_ids": plain["input_ids"].clone()}
    changed["input_ids"][:, -1] = 72
    first = actual(**plain).logits
    second = actual(**changed).logits
    if multimodal:
        assert (first - second).abs().max() > 0.01
    else:
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(actual(**plain).logits, first, rtol=0, atol=0)


def test_rejects_incompatible_decision_artifacts(tmp_path):
    from safetensors.torch import load_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    source, packed = tmp_path / "source", tmp_path / "packed"
    _source(source, False)
    file = source / "adapter/adapter_model.safetensors"
    data = load_file(file)
    data.pop(next(iter(data)))
    temporary = source / "adapter/corrupt.safetensors"
    save_file(data, temporary)
    temporary.replace(file)
    with pytest.raises(ValueError, match="missing JEV LoRA factors"):
        quantize_checkpoint(source, packed, group_size=16)
    assert not packed.exists()
    path = source / "judge_config.json"
    judge = json.loads(path.read_text(encoding="utf-8"))
    _write(source, "judge_config.json", {**judge, "adapter_subfolder": "../adapter"})
    with pytest.raises(ValueError, match="path components"):
        quantize_checkpoint(source, packed, group_size=16)
    _write(source, "judge_config.json", {**judge, "weights_mode": "merged"})
    quantize_checkpoint(source, packed, group_size=16)
    actual = load_checkpoint(packed)
    request = _request(False)
    with pytest.raises(ValueError, match="slot range"):
        actual(**{**request, "num_options": torch.full((2, 2), 5)})
    with pytest.raises(ValueError, match="unpadded tokens"):
        actual(**{**request, "marks": torch.ones((2, 2), dtype=torch.long)})
