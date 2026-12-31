# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Re-saving a loaded checkpoint must publish the dtype it read (#4379).

The export shell is built in the model dtype. Accelerate's ``dtype=None`` load
copies each checkpoint tensor into that shell slot, so a legacy checkpoint that
stores a non-quantized buffer (a bias, or EXL3's ``suh``/``svh`` sign vectors)
at another dtype was narrowed to the model dtype on re-save. The loader and the
export shell now restore every such buffer from the checkpoint at its stored
dtype.
"""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, OffloadConfig, PlacementConfig, SaveConfig, ShardConfig
from gptqmodel.models.writer import _quantization_config_for_model_config
from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization.config import EXL3Config, QuantizeConfig


CALIBRATION = [
    {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
        "attention_mask": torch.ones((1, 8), dtype=torch.long),
    }
]


def _save_tokenizer(directory):
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(
        ["tiny calibration text", "another dtype round trip"],
        trainer=trainers.WordLevelTrainer(
            special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
            vocab_size=64,
        ),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    ).save_pretrained(directory)


def _tiny_source(directory):
    directory.mkdir(parents=True, exist_ok=True)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        dtype=torch.bfloat16,
        attention_bias=True,
        mlp_bias=True,
    )
    LlamaForCausalLM(config).to(dtype=torch.bfloat16).save_pretrained(directory)
    _save_tokenizer(directory)
    return directory


def _shard_tensors(directory):
    """Map every stored tensor name to (dtype, raw bytes)."""

    tensors = {}
    for filename in sorted(directory.iterdir()):
        if not filename.name.endswith(".safetensors"):
            continue
        with safe_open(str(filename), framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                tensors[name] = (
                    tensor.dtype,
                    tensor.contiguous().view(torch.uint8).clone(),
                )
    return tensors


def _rewrite_biases_as_fp16(directory):
    """Turn a bf16 checkpoint into a legacy fp16-bias checkpoint."""

    changed = 0
    for filename in directory.iterdir():
        if not filename.name.endswith(".safetensors"):
            continue
        tensors = load_file(str(filename))
        updated = False
        for name, tensor in list(tensors.items()):
            if name.endswith(".bias") and tensor.dtype != torch.float16:
                tensors[name] = tensor.to(torch.float16)
                changed += 1
                updated = True
        if updated:
            save_file(tensors, str(filename), metadata={"format": "pt"})
    return changed


def test_gptq_resave_preserves_fp16_biases_under_bf16_config(tmp_path):
    source = _tiny_source(tmp_path / "source")
    quantized = tmp_path / "quantized"
    resaved = tmp_path / "resaved"

    model = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu")
        ),
        backend=BACKEND.TORCH,
    )
    model.quantize(
        CalibrationConfig(
            dataset=CALIBRATION,
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )
    model.save(str(quantized))
    del model

    # The legacy checkpoint stores fp16 biases next to a bf16 model config.
    assert _rewrite_biases_as_fp16(quantized) == 7
    before = _shard_tensors(quantized)
    biases = {
        name: payload for name, payload in before.items() if name.endswith(".bias")
    }
    assert len(biases) == 7
    assert all(dtype is torch.float16 for dtype, _ in biases.values())

    loaded = GPTQModel.load(str(quantized), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    loaded.save(str(resaved))
    del loaded

    after = _shard_tensors(resaved)
    assert set(after) == set(before)
    for name, (dtype, payload) in biases.items():
        assert after[name][0] is torch.float16, (name, after[name][0])
        assert torch.equal(after[name][1], payload), name


def _write_synthetic_exl3_checkpoint(directory, *, source_projection):
    """Write a dense bf16 Llama whose q_proj is an fp16 EXL3 payload."""

    directory.mkdir(parents=True, exist_ok=True)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        dtype=torch.bfloat16,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).to(dtype=torch.bfloat16).save_pretrained(directory)
    _save_tokenizer(directory)

    module_name = f"model.layers.0.self_attn.{source_projection}"
    generator = torch.Generator().manual_seed(4379)
    tensors = {
        # 48 columns / 16 == 3 bits per weight.
        "trellis": torch.randint(
            -32768, 32767, (8, 8, 64), dtype=torch.int16, generator=generator
        ),
        "suh": (torch.rand(128, generator=generator) * 0.02 + 0.001).to(
            torch.float16
        ),
        "svh": (torch.rand(128, generator=generator) * 0.02 + 0.001).to(
            torch.float16
        ),
    }
    module = ExllamaV3TorchLinear.from_tensors(
        in_features=128,
        out_features=128,
        name=module_name,
        tensors=tensors,
    )
    qcfg = EXL3Config(bits=4.0, placement=PlacementConfig(device="cpu"))
    qcfg.tensor_storage = {
        module_name: {
            "stored_tensors": {
                f"{module_name}.{name}": {
                    "shape": list(tensor.shape),
                    "torch_dtype": str(tensor.dtype).split(".")[-1],
                }
                for name, tensor in tensors.items()
            },
            "quant_format": "exl3",
            "bits_per_weight": 4,
        }
    }

    shard = directory / "model.safetensors"
    state = load_file(str(shard))
    state.pop("model.layers.0.self_attn.q_proj.weight")
    state.pop("model.layers.0.self_attn.q_proj.bias", None)
    for name, tensor in module.state_dict().items():
        state[f"{module_name}.{name}"] = tensor
    save_file(state, str(shard), metadata={"format": "pt"})

    qcfg.save(directory)
    config_path = directory / "config.json"
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    saved_config["quantization_config"] = _quantization_config_for_model_config(
        qcfg, FORMAT.EXL3
    )
    config_path.write_text(json.dumps(saved_config, indent=2), encoding="utf-8")
    return directory


@pytest.mark.parametrize("source_projection", ["q_proj", "q"])
def test_exl3_resave_preserves_fp16_sign_vectors(tmp_path, source_projection):
    checkpoint = _write_synthetic_exl3_checkpoint(tmp_path / "exl3", source_projection=source_projection)
    resaved = tmp_path / "resaved"

    before = _shard_tensors(checkpoint)
    sign_vectors = {
        name: payload
        for name, payload in before.items()
        if name.endswith((".suh", ".svh"))
    }
    assert len(sign_vectors) == 2
    assert all(dtype is torch.float16 for dtype, _ in sign_vectors.values())

    loaded = GPTQModel.load(
        str(checkpoint), backend=BACKEND.EXL3_TORCH, placement=PlacementConfig(device="cpu")
    )
    loaded_buffers = dict(loaded.model.named_buffers())
    runtime = "model.layers.0.self_attn.q"
    assert isinstance(loaded.model.get_submodule(runtime), ExllamaV3TorchLinear)
    for name, (_, payload) in sign_vectors.items():
        runtime_key = f"{runtime}.{name.rsplit('.', 1)[-1]}"
        assert loaded_buffers[runtime_key].dtype is torch.float16, runtime_key
        assert torch.equal(
            loaded_buffers[runtime_key].contiguous().view(torch.uint8).cpu(), payload
        ), runtime_key

    loaded.save(str(resaved))
    del loaded

    after = _shard_tensors(resaved)
    for name, (dtype, payload) in sign_vectors.items():
        runtime_key = f"{runtime}.{name.rsplit('.', 1)[-1]}"
        assert after[runtime_key][0] is dtype is torch.float16, runtime_key
        assert torch.equal(after[runtime_key][1], payload), runtime_key

    original_trellis = before[f"model.layers.0.self_attn.{source_projection}.trellis"]
    saved_trellis = after[f"{runtime}.trellis"]
    assert saved_trellis[0] is original_trellis[0] is torch.int16
    assert torch.equal(saved_trellis[1], original_trellis[1])

    # The re-saved artifact must remain loadable.
    GPTQModel.load(str(resaved), backend=BACKEND.EXL3_TORCH, placement=PlacementConfig(device="cpu"))


def test_rejected_save_options_preserve_existing_checkpoint(tmp_path):
    import pytest

    source = _tiny_source(tmp_path / "source")
    qcfg = QuantizeConfig(bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(source), quantization=qcfg, backend=BACKEND.GPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1), backend=BACKEND.GPTQ_TORCH)

    destination = tmp_path / "published"
    model.model.generation_config.eos_token_id = 2
    model.save(str(destination), config=SaveConfig(shard=ShardConfig(layout="single"), meta={"author": "ModelCloud"}))
    with safe_open(destination / "model.safetensors", framework="pt") as handle:
        assert handle.metadata()["author"] == "ModelCloud"
    names = ("generation_config.json", "config.json", "quantize_config.json", "model.safetensors")
    before = {name: (destination / name).read_bytes() for name in names}
    assert json.loads(before["generation_config.json"])["eos_token_id"] == 2

    model.model.generation_config.eos_token_id = 17
    for invalid, error in (
        ({"shard": "invalid"}, "shard"),
        ({"meta": 42}, "meta"),
    ):
        with pytest.raises((TypeError, ValueError), match=error):
            model.save(str(destination), **invalid)
        assert {name: (destination / name).read_bytes() for name in names} == before

    model.save(str(destination), config=SaveConfig(shard=ShardConfig(layout="single")))
    assert json.loads((destination / "generation_config.json").read_text())["eos_token_id"] == 17


def test_quantized_save_keeps_live_decoder_configuration_shared(tmp_path):
    source = _tiny_source(tmp_path / "source")
    qcfg = QuantizeConfig(bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(source), quantization=qcfg, backend=BACKEND.GPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1), backend=BACKEND.GPTQ_TORCH)
    live = model.model
    runtime_config = live.config
    assert runtime_config is live.model.config
    ids = torch.tensor([[1, 3, 5, 7]])

    runtime_config.use_cache = True
    with torch.inference_mode():
        assert live(ids).cache is not None
    target = tmp_path / "published"
    model.save(str(target), config=SaveConfig(shard=ShardConfig(layout="single")))

    live.config.use_cache = False
    with torch.inference_mode():
        assert live(ids).cache is None
    assert live.config is live.model.config is runtime_config
    saved = json.loads((target / "config.json").read_text(encoding="utf-8"))
    assert saved["quantization_config"]["bits"] == 4
    assert saved["use_cache"] is True
