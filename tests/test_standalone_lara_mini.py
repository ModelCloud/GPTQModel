# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint layout and recurrent, sliding, and global Lara Mini decoding."""

import json
import math
import subprocess
import sys
from collections import defaultdict

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies, convert_sharded


_LAYOUT = ["linear_attention", "sliding_attention", "full_attention"]


def _make_source(directory, *, fused_delta, split_experts=False):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    from tests.test_lara_minicpm5_ports import dimensions

    config = {
        **dimensions("lara_mini"),
        "vocab_size": 96,
        "num_hidden_layers": 3,
        "layer_types": _LAYOUT,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 64,
        "attention_bias": True,
    }
    torch.manual_seed(918)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("lara_mini", **config)).eval().half()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if name.endswith(("norm.weight", "layernorm.weight")):
                weight.add_(0.1 * torch.randn_like(weight))
    weights = model.state_dict()
    weights.pop("lm_head.weight")
    if fused_delta:
        prefix = "model.layers.0.linear_attn."
        weights[prefix + "in_proj.weight"] = torch.cat(
            [weights.pop(prefix + f"in_proj_{part}.weight") for part in ("qkv", "z", "b", "a")],
        )
        weights[prefix + "out_norm.weight"] = weights.pop(prefix + "norm.weight")
    if split_experts:
        for layer in range(3):
            prefix = f"model.layers.{layer}.mlp.experts"
            gu, down = (weights.pop(prefix + "." + key) for key in ("gate_up_proj", "down_proj"))
            for index, (packed, projection) in enumerate(zip(gu, down, strict=True)):
                gate, up = packed.chunk(2)
                for key, value in (("gate_proj", gate), ("up_proj", up), ("down_proj", projection)):
                    weights[f"{prefix}.{index}.{key}.weight"] = value.clone()

    directory.mkdir()
    config = {**model.config.to_dict(), "architectures": ["LaraMiniForCausalLM"]}
    (directory / "config.json").write_text(json.dumps(config))
    names = sorted(weights)
    weight_map = {}
    for shard in range(2):
        filename = f"model-{shard:05d}.safetensors"
        contents = {name: weights[name] for name in names[shard::2]}
        save_file(contents, directory / filename)
        weight_map.update(dict.fromkeys(contents, filename))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(config["vocab_size"])}, unk_token="0")),
        unk_token="0", pad_token="0", bos_token="1", eos_token="2",
    ).save_pretrained(directory)


@pytest.fixture(scope="module", params=["gemm", "gptq_v2"])
def checkpoint(request, tmp_path_factory):
    gemm = request.param == "gemm"
    root = tmp_path_factory.mktemp("lara_mini")
    source = root / "source"
    _make_source(source, fused_delta=gemm, split_experts=not gemm)
    return convert_sharded(source, root / "packed", "convert" if gemm else "convert_gptq_v2")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_lara_mini_packed_mixed_masks_and_radix(checkpoint, device, tmp_path):
    outputs = {}
    for mode in ("reference", "standalone"):
        path = tmp_path / f"{mode}.safetensors"
        _run(mode, checkpoint, device, path)
        outputs[mode] = load_file(path)
    assert outputs["standalone"].keys() == outputs["reference"].keys()
    for key, actual in outputs["standalone"].items():
        torch.testing.assert_close(actual, outputs["reference"][key], atol=3e-3, rtol=5e-3)


def test_lara_mini_release_dimension_counts_and_calibration_plan():
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.lara_mini import StandaloneLaraMini

    config = {"model_type": "lara_mini", "quantization_config": {
        "bits": 4, "group_size": 128, "quant_method": "gptq", "format": "gptq_v2",
    }}
    with torch.device("meta"):
        model = StandaloneLaraMini(config)
    shapes, projections = _source_shapes(model)
    del shapes["lm_head.weight"]
    # Published public Hub parameter metadata at revision 48c46224189dca89b77e75a5a32c3beaa747d61d.
    assert sum(math.prod(shape) for shape in shapes.values()) == 7_281_684_672
    kinds = model.config["layer_types"]
    assert [kinds.count(kind) for kind in _LAYOUT] == [14, 13, 7]
    assert len(projections) == 13_280
    assert calibration_plan("lara_mini").projection_keys(model) == projections


def test_lara_mini_calibrates_recurrent_and_shared_projections(tmp_path):
    source = tmp_path / "source"
    _make_source(source, fused_delta=True)
    _run("calibration", source, "cpu", tmp_path / "calibrated")


def _run(mode, checkpoint, device, output):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_lara_mini", mode, str(checkpoint), device, str(output)],
        check=True, timeout=180,
    )


def _verify_dispatch(model, ids):
    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=4)))
    prompts = {"a": ids[0, :9].tolist(), "b": ids[0, [0, 1, 9, 3, 10, 5, 6, 7]].tolist()}
    expected = {}
    for key, tokens in prompts.items():
        prefix = ids.new_tensor([tokens])
        for _ in range(3):
            prefix = torch.cat((prefix, model(prefix).logits[:, -1:].argmax(-1)), dim=1)
        expected[key] = prefix[0, -3:].tolist()
    actual = defaultdict(list)
    dispatch.submit("a", prompts["a"], max_new_tokens=3)
    dispatch.step()
    dispatch.submit("b", prompts["b"], max_new_tokens=3)
    for _ in range(15):
        for key, token, _ in dispatch.step():
            actual[key].append(token)
    assert dict(actual) == expected
    assert dispatch._prefix
    dispatch.submit("repeat", prompts["a"], max_new_tokens=3)
    dispatch._admit()
    assert dispatch._active["repeat"].position >= 2
    events = [token for _ in range(15) for _, token, _ in dispatch.step()]
    assert events == expected["a"]


def _verify_calibration(source, destination):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import _checkpoint_index, quantize_checkpoint
    from tests.test_standalone_moe_calibration import _SAMPLES, _capture_inputs, _check_shared_grams, _column_groups

    quantize_checkpoint(
        source, destination, group_size=16, checkpoint_format="gptq_v2", calibration_data=_SAMPLES, desc_act=True,
    )
    model = load_checkpoint(destination)
    for layer in model.model.layers:
        assert layer.mlp.router.weight.dtype == torch.float32
    gdn = ("model.layers.0.linear_attn.in_proj_qkv", "model.layers.0.linear_attn.in_proj_z", "model.layers.0.linear_attn.out_proj")
    grams = _capture_inputs(model, gdn)
    for key in gdn:
        assert torch.equal(model.get_submodule(key).g_idx, _column_groups(grams[key])), key
    weights = {
        name: ref.load() for name, ref in _checkpoint_index(source).refs.items() if ".shared_expert." in name
    }
    _check_shared_grams(model, weights)
    _verify_dispatch(model, torch.arange(1, 16).unsqueeze(0))


@torch.inference_mode()
def _worker(mode, source, device, output):
    torch.set_num_threads(1)
    if mode == "reference":
        from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig, SDPAttn

        model = GPTQModel.load(
            source, backend=BACKEND.TORCH, placement=PlacementConfig(device=device), dtypes=DtypeConfig(compute=torch.float16), attn=SDPAttn(),
        ).model.eval()
    else:
        _block_model_dependencies()
        if mode == "calibration":
            _verify_calibration(source, output)
            return
        from gptqmodel_torch import load_checkpoint

        model = load_checkpoint(source, device=device, dtype=torch.float16)

    ids = torch.tensor([[3, 6, 14, 23, 9, 10, 7, 20, 11, 9, 26, 5]], device=device)
    if mode == "standalone":
        _verify_dispatch(model, ids)
    padded = ids.repeat(2, 1)
    padded[0, :3] = 0
    mask = padded.ne(0)
    prefill = model(padded[:, :5], attention_mask=mask[:, :5], use_cache=True)
    tail = model(padded[:, 5:], attention_mask=mask, cache=prefill.cache, use_cache=True)
    positions = (torch.arange(ids.size(1), device=device) * 3)[None]
    outputs = {
        "prefill": model(ids, use_cache=False).logits,
        "positioned": model(ids, position_ids=positions, attention_mask=torch.ones_like(ids), use_cache=False).logits,
        "padded_append": torch.cat((prefill.logits, tail.logits), dim=1)[mask],
    }
    if mode == "standalone":
        assert tail.cache.get_conv_state(0).size(-1) == 4
        assert tail.cache.layers[1][0].size(-2) == 2
        assert tail.cache.layers[2][0].size(-2) == padded.size(1)
    save_file({name: tensor.float().cpu().contiguous() for name, tensor in outputs.items()}, output)


if __name__ == "__main__":
    _worker(*sys.argv[1:])
