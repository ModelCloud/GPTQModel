# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQConfig, GPTQModel, JointQConfig, LPCDConfig, QEPConfig
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.quantization.qep import corrected_weight
from tests.tiny_remote_models import build_wordlevel_tokenizer


@pytest.mark.parametrize("beta", [0.0, 0.7])
def test_propagation_matches_augmented_least_squares(beta):
    generator = torch.Generator().manual_seed(23)
    replay = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    replay[:, -1] = replay[:, 0] + replay[:, 1]  # rank deficient
    delta = torch.randn(12, 5, generator=generator, dtype=torch.float64)
    residual = torch.randn(12, 3, generator=generator, dtype=torch.float64)
    weight = torch.randn(3, 5, generator=generator, dtype=torch.float64)
    alpha, damp = 0.5, 0.03
    gram = replay.T @ replay
    estimate = corrected_weight(
        weight, gram, delta.T @ replay, replay.T @ residual, alpha=alpha, beta=beta, damp=damp
    )
    root_damp = (damp * gram.diagonal().mean()).sqrt()
    design = torch.cat((replay, root_damp * torch.eye(5, dtype=torch.float64)))
    response = torch.cat((alpha * delta @ weight.T + beta * residual, torch.zeros_like(weight.T)))
    expected = weight + torch.linalg.lstsq(design, response).solution.T
    torch.testing.assert_close(estimate, expected, rtol=1e-10, atol=1e-10)


def test_propagation_config_round_trip():
    original = GPTQConfig(qep=QEPConfig(perccorr=0.37, exclude_layer_keywords=["mlp.down"]),
                          lpcd=LPCDConfig(percdamp=0.02), offload_to_disk=False)
    restored = QuantizeConfig.from_quant_config(original.to_dict())
    assert restored.qep == original.qep
    assert restored.lpcd == original.lpcd
    with pytest.raises(ValueError, match="sequential"):
        GPTQConfig(qep=QEPConfig(), true_sequential=False)
    with pytest.raises(ValueError, match="GPTQ projector"):
        GPTQConfig(lpcd=LPCDConfig(), jointq=JointQConfig())


@pytest.mark.parametrize(("mode", "family"), [
    ("qep", "llama"), ("qep_jointq", "llama"), ("lpcd", "llama"), ("qep_lpcd", "llama"),
    ("lpcd", "qwen3"),
])
def test_propagation_quantize_save_reload(tmp_path, mode, family):
    if family == "llama":
        from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig as Config
        from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM as Model
    else:
        from gptqmodel.models.ports.native.qwen3.configuration_qwen3 import Qwen3Config as Config
        from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3ForCausalLM as Model

    source = tmp_path / "tiny"
    torch.manual_seed(83)
    Model(Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0,
        max_position_embeddings=256, head_dim=8,
    )).to(torch.bfloat16).save(source)
    build_wordlevel_tokenizer().save(source)

    generator = torch.Generator().manual_seed(27)
    dataset = [
        {"input_ids": torch.randint(4, 128, (length,), generator=generator),
         "attention_mask": torch.ones(length, dtype=torch.long)}
        for length in (21, 24, 25, 28)
    ]
    options = {
        "qep": QEPConfig() if "qep" in mode else None,
        "lpcd": LPCDConfig() if "lpcd" in mode else None,
        "jointq": JointQConfig() if "jointq" in mode else None,
    }

    def quantize(**params):
        config = GPTQConfig(bits=4, group_size=32, device="cpu", offload_to_disk=False, **params)
        model = GPTQModel.load(str(source), quant=config, backend=BACKEND.TORCH, dtype=torch.bfloat16)
        model.quantize(CalibrationConfig(dataset=dataset, batch_size=2, min_length=1), backend=BACKEND.TORCH)
        return model

    baseline = quantize(jointq=options["jointq"])
    model = quantize(**options)
    baseline_states = baseline.model.state_dict()
    changed = {name for name, tensor in model.model.state_dict().items()
               if name.endswith(("qweight", "scales")) and not torch.equal(tensor, baseline_states[name])}
    assert changed
    if mode == "lpcd":
        assert any(".self_attn.out." in name for name in changed)
        assert any(".mlp.down." in name for name in changed)

    output = tmp_path / "quantized"
    model.save(output)
    loaded = GPTQModel.load(str(output), device="cpu", backend=BACKEND.TORCH, dtype=torch.bfloat16)
    assert loaded.quantize_config.qep == options["qep"]
    assert loaded.quantize_config.lpcd == options["lpcd"]
    ids = dataset[0]["input_ids"].unsqueeze(0)
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(ids).logits, model.model(ids).logits, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")),
])
def test_mdbf_packed_factors_match_dense_oracle(dtype, device):
    from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear

    generator = torch.Generator().manual_seed(18)
    source = torch.nn.Linear(67, 65, bias=True, dtype=dtype)
    with torch.no_grad():
        source.weight.copy_(torch.randn(65, 67, generator=generator) / 16)
        source.bias.copy_(torch.randn(65, generator=generator) / 16)
    module = MDBFLinear(1, 67, 65, bias=True, target_bits=2.5, paths=2, admm_steps=2)
    module.pack_original(source, device=device)
    state = module.state_dict()
    payload = sum(t.numel() * t.element_size() for name, t in state.items() if name != "bias")
    assert 8 * payload / source.weight.numel() <= 2.5

    oracle = torch.zeros_like(source.weight, dtype=torch.float64)
    for path in range(2):
        factors = []
        for side in ("u", "v"):
            rows = state[f"mdbf_{side}_row"][path].double()
            inner = state[f"mdbf_{side}_rank"][path].double()
            data = state[f"mdbf_{side}_signs"][path].tolist()
            decoded = torch.tensor([
                -1 if data[index // 8] & (1 << (index % 8)) else 1
                for index in range(rows.shape[0] * inner.shape[0])
            ]).reshape(rows.shape[0], inner.shape[0])
            factors.append(decoded * (rows @ inner.T))
        oracle += factors[0] @ factors[1].T

    # The pre-forward activation dtype can change without narrowing envelopes.
    module.to(device=device, dtype=torch.bfloat16)
    torch.testing.assert_close(module.dequantize_weight().cpu().double(), oracle, atol=1e-6, rtol=1e-6)
    for tokens in (0, 1, 512):
        inputs = torch.randn(tokens, 67, generator=generator).to(dtype)
        expected = torch.nn.functional.linear(inputs.double(), oracle, source.bias.double()).to(dtype)
        actual = module(inputs.to(device))
        assert actual.dtype == inputs.dtype
        assert actual.device.type == device
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-3, rtol=2e-3)
    assert set(module.state_dict()) == set(state)
    for name, value in module.state_dict().items():
        assert value.dtype == state[name].dtype
        assert torch.equal(value.cpu(), state[name])


def test_mdbf_retains_the_best_fp16_candidate():
    from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear

    source = torch.nn.Linear(87, 93, bias=False, dtype=torch.float32)
    generator = torch.Generator().manual_seed(601)
    with torch.no_grad():
        source.weight.copy_(torch.randn(source.weight.shape, generator=generator))
    errors = []
    for steps in (0, 4):
        layer = MDBFLinear(1, 87, 93, target_bits=1.75, admm_steps=steps, admm_reg=1.0)
        layer.pack_original(source)
        error = torch.linalg.vector_norm(layer.dequantize_weight().double() - source.weight.detach().double())
        errors.append(float(error))
    assert errors[1] < errors[0]


def test_mdbf_quantize_save_reload(tmp_path):
    from gptqmodel import CheckpointConfig, MDBFConfig
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
    from gptqmodel.weight_loader import safe_open

    source = tmp_path / "tiny"
    torch.manual_seed(81)
    LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=128, intermediate_size=192, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=4, pad_token_id=0,
        max_position_embeddings=256, attention_bias=True,
    )).to(torch.bfloat16).save(source)
    build_wordlevel_tokenizer().save(source)
    config = MDBFConfig(
        target_bits=1.75, admm_steps=1, device="cpu", offload_to_disk=True,
        offload_to_disk_path=str(tmp_path / "offload"),
    )
    model = GPTQModel.load(str(source), quant=config, dtype=torch.bfloat16)
    checkpoint = tmp_path / "progress"
    model.quantize(backend=BACKEND.TORCH, checkpoint=CheckpointConfig(checkpoint, interval="subset:1"))
    resumed = GPTQModel.load(str(source), quant=config, dtype=torch.bfloat16)
    resumed.quantize(
        backend=BACKEND.TORCH, checkpoint=CheckpointConfig(checkpoint, interval="subset:1", resume="required")
    )
    for name, tensor in model.model.state_dict().items():
        assert torch.equal(resumed.model.state_dict()[name], tensor)
    output = tmp_path / "packed"
    model.save(output)

    loaded = GPTQModel.load(str(output), device="cpu", dtype=torch.bfloat16)
    assert loaded.quantize_config.target_bits == config.target_bits
    assert loaded.quantize_config.envelope_rank == config.envelope_rank
    modules = {name: mod for name, mod in loaded.model.named_modules() if isinstance(mod, MDBFLinear)}
    assert len(modules) == 7
    with safe_open(str(output / "model.safetensors"), framework="pt") as file:
        assert file.metadata()["checkpoint_format"] == "mdbf_v1"
        stored_bytes = 0
        covered_weights = 0
        for name, mod in modules.items():
            for buffer, tensor in mod.named_buffers():
                if buffer.startswith("mdbf_"):
                    saved = file.get_tensor(f"{name}.{buffer}")
                    assert saved.dtype == tensor.dtype
                    assert torch.equal(saved, tensor)
                    stored_bytes += saved.numel() * saved.element_size()
            covered_weights += mod.in_features * mod.out_features
    assert stored_bytes == 30416
    assert covered_weights == 139264
    assert 8 * stored_bytes / covered_weights <= config.target_bits
    ids = torch.tensor([[1, 7, 9, 5]])
    with torch.inference_mode():
        torch.testing.assert_close(loaded.model(ids).logits, model.model(ids).logits, rtol=0, atol=0)
