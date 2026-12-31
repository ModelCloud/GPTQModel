# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FTQ model looper, checkpoint and post-quantization inference."""

import json
import shutil

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel import DtypeConfig, FTQConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear.ftq import FTQModelLinear
from gptqmodel.quantization.ftq import _canonical_fine_delta, _rate_layout
from gptqmodel.weight_loader import safe_open
from tests.tiny_tokenizer import write_tiny_tokenizer


_SCALE_KEY = "model.layers.0.self_attn.q.ftq_scales"


def _projections(model):
    return {name: layer for name, layer in model.model.named_modules() if isinstance(layer, FTQModelLinear)}


def _logits(wrapper, ids):
    with torch.inference_mode():
        return wrapper.model(input_ids=ids, use_cache=False).logits.cpu()


@pytest.fixture(scope="module")
def tiny_ftq_checkpoint(tmp_path_factory):
    from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
    from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    torch.manual_seed(410)
    root = tmp_path_factory.mktemp("ftq-row-scales")
    source = root / "source"
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    Qwen2ForCausalLM(config).save(source)
    write_tiny_tokenizer(source, vocab_size=config.vocab_size)
    qcfg = FTQConfig(bits=3.125, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    wrapper.quantize()
    saved = root / "quantized"
    wrapper.save(str(saved))
    return saved


def _rewrite_ftq_scale(source, target, value, *, sharded=False):
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.safetensors"))
    checkpoint = source / "model.safetensors"
    with safe_open(checkpoint, framework="pt", device="cpu") as reader:
        tensors = {key: reader.get_tensor(key).clone() for key in reader.keys()}
        metadata = reader.metadata()
    scales = tensors[_SCALE_KEY]
    assert scales.dtype == torch.int32
    scales.view(torch.float32)[0] = value
    if not sharded:
        SafeTensors.save(target / checkpoint.name, tensors, metadata=metadata, durable=True)
        return

    keys = sorted(tensors)
    split = len(keys) // 2
    weight_map = {}
    for index, subset in enumerate((keys[:split], keys[split:])):
        filename = f"model-{index + 1:05d}-of-00002.safetensors"
        SafeTensors.save(
            target / filename,
            {key: tensors[key] for key in subset},
            metadata=metadata,
            durable=True,
        )
        weight_map.update(dict.fromkeys(subset, filename))
    (target / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("scale", [float("nan"), -1.0])
def test_ftq_load_rejects_invalid_row_scales(tmp_path, tiny_ftq_checkpoint, scale, sharded):
    target = tmp_path / "invalid"
    _rewrite_ftq_scale(tiny_ftq_checkpoint, target, scale, sharded=sharded)

    with pytest.raises(ValueError, match="FTQ scales must be finite and nonnegative"):
        GPTQModel.load(str(target), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("scale", [0.0, 1.0])
def test_ftq_load_accepts_finite_nonnegative_row_scales(tmp_path, tiny_ftq_checkpoint, scale, sharded):
    target = tmp_path / "valid"
    _rewrite_ftq_scale(tiny_ftq_checkpoint, target, scale, sharded=sharded)

    reloaded = GPTQModel.load(str(target), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    module = reloaded.model.model.layers[0].self_attn.q
    assert isinstance(module, FTQModelLinear)
    assert module.ftq_scales.dtype == torch.int32
    assert module.ftq_scales.view(torch.float32)[0].item() == scale
    assert torch.isfinite(_logits(reloaded, torch.tensor([[1, 5, 9, 8, 3, 7]]))).all()


def test_ftq_tiny_model_looper(tmp_path):
    from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
    from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    torch.manual_seed(410)
    source = tmp_path / "source"
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    dense = Qwen2ForCausalLM(config)
    expected_bias = torch.linspace(-0.125, 0.125, 32)
    with torch.no_grad():
        dense.model.layers[0].self_attn.q.bias.copy_(expected_bias)
    dense.save(source)
    write_tiny_tokenizer(source, vocab_size=config.vocab_size)
    qcfg = FTQConfig(bits=3.125, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), dynamic={"+:.*self_attn\\.q$": {"bits": 4.25}})
    wrapper = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    wrapper.quantize()
    modules = _projections(wrapper)
    assert len(modules) == 7
    q_proj = "model.layers.0.self_attn.q"
    assert modules[q_proj]._rate == 34
    assert modules["model.layers.0.self_attn.k"]._rate == 25
    for layer in modules.values():
        assert layer._fine_delta == pytest.approx(_canonical_fine_delta(*_rate_layout(layer._rate)))
    torch.testing.assert_close(modules[q_proj].bias, expected_bias, rtol=0, atol=0)
    ids = torch.tensor([[1, 5, 9, 8, 3, 7]])
    expected = _logits(wrapper, ids)
    saved = tmp_path / "quantized"
    wrapper.save(str(saved))

    descriptor = json.loads((saved / "config.json").read_text())["quantization_config"]
    assert descriptor["quant_method"] == descriptor["checkpoint_format"] == "ftq"
    reloaded = GPTQModel.load(str(saved), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert isinstance(reloaded.quantize_config, FTQConfig)
    assert reloaded.quantize_config.fine_delta_mode == "canonical"
    assert set(_projections(reloaded)) == set(modules)
    torch.testing.assert_close(_projections(reloaded)[q_proj].bias, expected_bias, rtol=0, atol=0)
    for name, layer in _projections(reloaded).items():
        torch.testing.assert_close(layer.payload, modules[name].payload, rtol=0, atol=0)
    torch.testing.assert_close(_logits(reloaded, ids), expected, rtol=0, atol=0)


def test_ftq_legacy_model_checkpoint_uses_legacy_fine_step(tmp_path):
    from gptqmodel.models.ports.native.qwen2.configuration_qwen2 import Qwen2Config
    from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    torch.manual_seed(411)
    source = tmp_path / "source"
    config = Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    Qwen2ForCausalLM(config).save(source)
    write_tiny_tokenizer(source, vocab_size=config.vocab_size)

    qcfg = FTQConfig(bits=8, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), fine_delta_mode="legacy")
    wrapper = GPTQModel.load(str(source), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    wrapper.quantize()
    ids = torch.tensor([[1, 5, 9, 8, 3, 7]])
    expected = _logits(wrapper, ids)
    saved = tmp_path / "legacy"
    wrapper.save(str(saved))

    quantize_config_path = saved / "quantize_config.json"
    quantize_config = json.loads(quantize_config_path.read_text())
    del quantize_config["fine_delta_mode"]
    quantize_config_path.write_text(json.dumps(quantize_config))
    config_path = saved / "config.json"
    model_config = json.loads(config_path.read_text())
    model_config["quantization_config"].pop("fine_delta_mode")
    config_path.write_text(json.dumps(model_config))

    reloaded = GPTQModel.load(str(saved), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert reloaded.quantize_config.fine_delta_mode == "legacy"
    modules = _projections(reloaded)
    assert modules
    for layer in modules.values():
        _, fine_bits = _rate_layout(layer._rate)
        expected_delta = 1 / (1 << fine_bits) if fine_bits else 0.0
        assert layer._fine_delta == pytest.approx(expected_delta)
    torch.testing.assert_close(_logits(reloaded, ids), expected, rtol=0, atol=0)


@pytest.mark.integration
def test_ftq_llama32_1b_gb10(tmp_path):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("NVIDIA GB10 (SM 12.1) required")
    try:
        source = snapshot_download("unsloth/Llama-3.2-1B", local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("unsloth/Llama-3.2-1B checkpoint is not cached locally")

    qcfg = FTQConfig(bits=4, placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(source, quantization=qcfg, dtypes=DtypeConfig(compute=torch.bfloat16))
    wrapper.quantize()
    modules = _projections(wrapper)
    assert len(modules) == 112
    sample_name, sample = next(iter(modules.items()))
    expected_payload = sample.payload.cpu().clone()

    saved = tmp_path / "llama32-1b-ftq"
    wrapper.save(str(saved))
    reloaded = GPTQModel.load(str(saved), placement=PlacementConfig(device="cuda:0"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert isinstance(reloaded.quantize_config, FTQConfig)
    restored_modules = _projections(reloaded)
    assert set(restored_modules) == set(modules)
    torch.testing.assert_close(restored_modules[sample_name].payload.cpu(), expected_payload, rtol=0, atol=0)
    torch.testing.assert_close(restored_modules[sample_name].signs_in.cpu(), sample.signs_in.cpu(), rtol=0, atol=0)

    ids = reloaded.tokenizer("The capital city of France is", return_tensors="pt").input_ids.cuda()
    assert torch.isfinite(_logits(reloaded, ids)).all()
    with torch.inference_mode():
        generated = reloaded.model.generate(input_ids=ids, max_new_tokens=8, do_sample=False)
    assert generated.shape[1] > ids.shape[1] + 1
    assert reloaded.tokenizer.decode(generated[0, ids.shape[1] : ids.shape[1] + 1]).strip() == "Paris"
