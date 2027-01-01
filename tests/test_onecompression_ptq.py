# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    JointQConfig,
    LPCDConfig,
    OffloadConfig,
    PlacementConfig,
    QEPConfig,
)
from gptqmodel.measure import kl_divergence
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING, MODEL_FOR_CAUSAL_LM_MAPPING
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("outputs", [7, 37])
@torch.inference_mode()
def test_propagation_reuses_gram_and_preserves_inputs_under_autocast(device, outputs):
    generator = torch.Generator().manual_seed(320)
    replay = torch.randn(48, 16, generator=generator)
    replay[:, -1] = replay[:, 0]
    delta = torch.randn(48, 16, generator=generator)
    residual = torch.randn(48, outputs, generator=generator)
    weight = torch.randn(outputs, 16, generator=generator)
    inputs = (weight, replay.T @ replay, delta.T @ replay, replay.T @ residual)
    local = tuple(t.to(device, copy=True) for t in inputs)
    # The following GPTQ projection consumes the original, undamped Gram.
    for beta in (0.7, 0.0):
        with torch.autocast(device, dtype=torch.bfloat16):
            actual = corrected_weight(*local, alpha=0.5, beta=beta, damp=0.03)
        torch.testing.assert_close(tuple(t.cpu() for t in local), inputs, rtol=0, atol=0)
        root = (0.03 * replay.double().square().sum(0).mean()).sqrt()
        design = torch.cat((replay.double(), root * torch.eye(16, dtype=torch.float64)))
        target = 0.5 * delta.double() @ weight.double().T + beta * residual.double()
        response = torch.cat((target, torch.zeros_like(weight.T)))
        expected = weight.double() + torch.linalg.lstsq(design, response).solution.T
        torch.testing.assert_close(actual.cpu().double(), expected, atol=3e-5, rtol=3e-5)


def test_propagation_uses_gptqmodel_cholesky_dispatch(monkeypatch):
    from gptqmodel.quantization import qep

    calls = []
    real_dispatch = qep.linalg_dispatch

    def dispatch(name, *args, **kwargs):
        calls.append(name)
        return real_dispatch(name, *args, **kwargs)

    monkeypatch.setattr(qep, "linalg_dispatch", dispatch)
    replay = torch.randn(12, 5, dtype=torch.float64)
    delta = torch.randn(12, 5, dtype=torch.float64)
    residual = torch.randn(12, 3, dtype=torch.float64)
    weight = torch.randn(3, 5, dtype=torch.float64)
    gram = replay.T @ replay
    original_gram = gram.clone()
    corrected_weight(
        weight,
        gram,
        delta.T @ replay,
        replay.T @ residual,
        alpha=0.5,
        beta=0.7,
        damp=0.03,
    )
    assert calls == ["cholesky"]
    assert torch.equal(gram, original_gram)


def test_propagation_config_round_trip():
    original = GPTQConfig(qep=QEPConfig(perccorr=0.37, exclude_layer_keywords=["mlp.down"]),
                          lpcd=LPCDConfig(percdamp=0.02), offload=OffloadConfig(enabled=False))
    restored = QuantizeConfig.from_quant_config(original.to_dict())
    assert restored.qep == original.qep
    assert restored.lpcd == original.lpcd
    with pytest.raises(ValueError, match="sequential"):
        GPTQConfig(qep=QEPConfig(), true_sequential=False)
    with pytest.raises(ValueError, match="GPTQ projector"):
        GPTQConfig(lpcd=LPCDConfig(), jointq=JointQConfig())


def _held_out_logits(model):
    generator = torch.Generator().manual_seed(192)
    ids = torch.randint(4, 128, (3, 29), generator=generator)
    with torch.inference_mode():
        return model(ids, use_cache=False).logits


def _assert_kl(reference, candidate, maximum):
    reference_logprob = reference.double().log_softmax(-1)
    candidate_logprob = candidate.double().log_softmax(-1)
    expected = (reference_logprob.exp() * (reference_logprob - candidate_logprob)).sum(-1).mean()
    observed = kl_divergence(reference, candidate)
    assert observed == pytest.approx(float(expected), abs=1e-7)
    assert 0 < observed < maximum
    return observed


@pytest.mark.parametrize(("mode", "family", "fields"), [
    ("qep", "llama", {}), ("qep_jointq", "llama", {}), ("lpcd", "llama", {}), ("qep_lpcd", "llama", {}),
    ("lpcd", "qwen3", {}), ("lpcd", "qwen2", {}), ("lpcd", "mistral", {}),
    ("lpcd", "granite", {"residual_multiplier": 0.65}),
    ("lpcd", "cohere2", {"sliding_window": 32}),
    ("lpcd", "gemma", {}),
    ("lpcd_hybrid", "qwen3_next", {
        "linear_num_key_heads": 2, "linear_num_value_heads": 2,
        "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "full_attention"], "num_experts": 2,
        "num_experts_per_tok": 2, "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64,
        "mlp_only_layers": [0],
    }),
    ("lpcd_no_paths", "gemma2", {}),
    ("qep_lpcd_pairs", "llama", {}),
    ("qep_lpcd_moe", "qwen3_moe", {
        "num_experts": 3, "num_experts_per_tok": 2, "moe_intermediate_size": 64, "mlp_only_layers": [0],
    }),
])
def test_propagation_quantize_save_reload(tmp_path, mode, family, fields, record_property, monkeypatch):
    from gptqmodel.quantization.config import ExpertsRoutingBypass, MoEConfig
    from gptqmodel.quantization.qep import QEP

    config_cls = CONFIG_MAPPING[family]
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[family]
    source = tmp_path / "tiny"
    torch.manual_seed(83)
    teacher = model_cls(config_cls(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0,
        max_position_embeddings=256, head_dim=8, **fields,
    )).to(torch.bfloat16).eval()
    teacher.save(source)
    build_wordlevel_tokenizer().save(source)
    reference = _held_out_logits(teacher)

    observed_tasks = {}
    prepare = QEP._prepare_target

    def track_correction(task):
        if mode == "qep_lpcd_moe":
            observed_tasks[task._named_module.full_name] = (
                task._paired_expert, float(task.dXXT.abs().max())
            )
        prepare(task)

    monkeypatch.setattr(QEP, "_prepare_target", track_correction)
    generator = torch.Generator().manual_seed(27)
    dataset = [
        {"input_ids": torch.randint(4, 128, (length,), generator=generator),
         "attention_mask": torch.ones(length, dtype=torch.long)}
        for length in (21, 24, 25, 28)
    ]
    integrated_pairs = mode == "qep_lpcd_pairs"
    options = {
        "qep": QEPConfig() if "qep" in mode else None,
        "lpcd": LPCDConfig(
            enable_qk=integrated_pairs, enable_vo=integrated_pairs, enable_ud=integrated_pairs,
        ) if "lpcd" in mode else None,
        "jointq": JointQConfig() if "jointq" in mode else None,
    }

    def quantize(**params):
        moe = MoEConfig(routing=ExpertsRoutingBypass(batch_size=2)) if mode == "qep_lpcd_moe" else None
        config = GPTQConfig(
            bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=integrated_pairs),
            desc_act=integrated_pairs, moe=moe, **params,
        )
        model = GPTQModel.load(str(source), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
        model.quantize(CalibrationConfig(dataset=dataset, batch_size=2, min_length=1), backend=BACKEND.TORCH)
        return model

    baseline = quantize(jointq=options["jointq"])
    model = quantize(**options)
    baseline_states = baseline.model.state_dict()
    changed = {name for name, tensor in model.model.state_dict().items()
               if name.endswith(("qweight", "scales")) and not torch.equal(tensor, baseline_states[name])}
    if mode == "lpcd_no_paths":
        assert not changed
    else:
        assert changed
    if mode == "lpcd":
        assert any(".self_attn.out." in name for name in changed)
        assert any(".mlp.down." in name for name in changed)
    if mode == "lpcd_hybrid":
        assert any(".linear_attn.out_proj." in name for name in changed)
        assert any(".self_attn.out." in name for name in changed)
    if mode == "qep_lpcd_moe":
        assert any(paired and magnitude > 0 for paired, magnitude in observed_tasks.values())
        assert any(".experts." in name for name in changed)

    output = tmp_path / "quantized"
    model.save(output)
    loaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    assert loaded.quantize_config.qep == options["qep"]
    assert loaded.quantize_config.lpcd == options["lpcd"]
    candidate = _held_out_logits(model.model)
    restored = _held_out_logits(loaded.model)
    torch.testing.assert_close(restored, candidate, rtol=0, atol=0)
    baseline_logits = _held_out_logits(baseline.model)
    baseline_kl = _assert_kl(reference, baseline_logits, 0.02)
    candidate_kl = _assert_kl(reference, restored, min(0.02, 1.5 * baseline_kl + 1e-6))
    if family == "llama" and mode == "qep":
        assert candidate_kl < baseline_kl
    record_property("baseline_gptq_kld", baseline_kl)
    record_property("candidate_kld", candidate_kl)


def test_lpcd_alternates_both_coordinates_on_the_grid():
    from gptqmodel.quantization.lpcd import GPTQGrid, alternating_projection

    grid = GPTQGrid(torch.ones(1, 1), torch.zeros(1, 1), 7)
    weights = {"left": torch.ones(1, 1), "right": torch.ones(1, 1)}

    def objective(current):
        left, right = current["left"], current["right"]
        return (0.1 * (left * right - 6).square() + (left - 3).square() + (right - 2).square()).mean()

    accepted, initial, final = alternating_projection(
        weights, dict.fromkeys(weights, grid), tuple(weights), [objective],
        LPCDConfig(alt_steps=3, gd_steps=16, gd_base_lr=0.5),
    )
    assert accepted == set(weights)
    assert final == 0 < initial
    assert weights["left"].item() == 3
    assert weights["right"].item() == 2


_ALL_LPCD_PAIRS = ("qk", "vo", "ud")


@pytest.mark.parametrize(("family", "modes", "fields"), [
    ("llama", ("qk",), {}), ("llama", ("vo",), {}), ("llama", ("ud",), {}),
    ("qwen2", _ALL_LPCD_PAIRS, {}),
    ("qwen3", _ALL_LPCD_PAIRS, {}),
    ("gemma", _ALL_LPCD_PAIRS, {}),
    ("granite", _ALL_LPCD_PAIRS, {"residual_multiplier": 0.65}),
    ("olmo", _ALL_LPCD_PAIRS, {"clip_qkv": 0.35}),
    ("olmo3", _ALL_LPCD_PAIRS, {}),
    ("smollm3", _ALL_LPCD_PAIRS, {"no_rope_layers": [1, 0]}),
    ("mistral", _ALL_LPCD_PAIRS, {"sliding_window": 8}),
    ("phi3", _ALL_LPCD_PAIRS, {"sliding_window": 16}),
    ("stablelm", _ALL_LPCD_PAIRS, {"qk_layernorm": True, "use_parallel_residual": True}),
    ("cohere", _ALL_LPCD_PAIRS, {"use_qk_norm": True}),
    ("cohere2", _ALL_LPCD_PAIRS, {"sliding_window": 8, "layer_types": ["sliding_attention", "full_attention"]}),
    ("gemma2", _ALL_LPCD_PAIRS, {}),
    ("olmo2", _ALL_LPCD_PAIRS, {}),
    ("qwen3_next", _ALL_LPCD_PAIRS, {
        "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 8,
        "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "layer_types": ["linear_attention", "full_attention"],
        "num_experts": 2, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64, "mlp_only_layers": [0, 1],
    }),
])
def test_alternating_lpcd_quantize_save_reload(tmp_path, family, modes, fields, monkeypatch, record_property):
    from gptqmodel.looper import lpcd_pairs

    source = tmp_path / "source"
    torch.manual_seed(83)
    config = CONFIG_MAPPING[family](
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0,
        max_position_embeddings=256, head_dim=8, **fields,
    )
    teacher = MODEL_FOR_CAUSAL_LM_MAPPING[family](config).to(torch.bfloat16).eval()
    teacher.save(source)
    build_wordlevel_tokenizer().save(source)
    reference = _held_out_logits(teacher)

    measured = {}
    solve = lpcd_pairs.alternating_projection

    def track(weights, grids, names, losses, recipe):
        accepted, before, after = solve(weights, grids, names, losses, recipe)
        assert after <= before
        assert bool(accepted) == (after < before)
        for name in accepted:
            torch.testing.assert_close(weights[name], grids[name].project(weights[name]), rtol=0, atol=0)
        measured.setdefault(names, set()).update(accepted)
        return accepted, before, after

    monkeypatch.setattr(lpcd_pairs, "alternating_projection", track)
    generator = torch.Generator().manual_seed(27)
    dataset = [
        {"input_ids": torch.randint(4, 128, (length,), generator=generator),
         "attention_mask": torch.ones(length, dtype=torch.long)}
        for length in (15, 16, 19, 22)
    ]

    def quantize(lpcd=None):
        # The KLD bound below compares two single-seed solves, so keep the min/max
        # scales it was set for instead of the automatic weighted search.
        quant = GPTQConfig(
            bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), lpcd=lpcd, mse=0.0,
        )
        model = GPTQModel.load(str(source), quantization=quant, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
        model.quantize(CalibrationConfig(dataset=dataset, batch_size=2, min_length=1), backend=BACKEND.TORCH)
        return model

    baseline = quantize()
    recipe = LPCDConfig(
        enable_residual=False, **{f"enable_{mode}": True for mode in modes},
        alt_steps=2, gd_steps=12, gd_base_lr=0.5, gd_batches=2, gd_tokens=16,
    )
    model = quantize(recipe)
    expected = {lpcd_pairs.PAIRS[mode] for mode in modes}
    assert measured.keys() == expected
    baseline_states = baseline.model.state_dict()
    first_layer_changes = {
        name.removeprefix("model.layers.0.").removesuffix(".qweight")
        for name, weight in model.model.state_dict().items()
        if name.startswith("model.layers.0.") and name.endswith(".qweight")
        and not torch.equal(weight, baseline_states[name])
    }
    expected_paths = {name for pair in expected for name in pair}
    if family == "phi3":
        expected_paths = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}
    assert first_layer_changes <= expected_paths
    if any(measured.values()):
        assert any(
            name.endswith(".qweight") and not torch.equal(weight, baseline_states[name])
            for name, weight in model.model.state_dict().items()
        )

    output = tmp_path / "quantized"
    model.save(output)
    loaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    assert loaded.quantize_config.lpcd == recipe
    restored = _held_out_logits(loaded.model)
    torch.testing.assert_close(restored, _held_out_logits(model.model), rtol=0, atol=0)
    baseline_kl = _assert_kl(reference, _held_out_logits(baseline.model), 0.02)
    candidate_kl = _assert_kl(reference, restored, min(0.02, max(2e-4, 1.5 * baseline_kl)))
    record_property("baseline_gptq_kld", baseline_kl)
    record_property("candidate_kld", candidate_kl)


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


def test_mdbf_next_path_fits_the_stored_winner_residual():
    from gptqmodel import MDBFConfig
    from gptqmodel.quantization.mdbf import decode_factor, encode_mdbf

    # These dimensions use exact SVD throughout, so replaying a path in
    # isolation does not depend on the preceding path's random generator.
    weight = torch.randn(11, 9, generator=torch.Generator().manual_seed(9))
    original = weight.clone()
    config = MDBFConfig(paths=2, admm_steps=2)
    packed = encode_mdbf(weight, 4, config)
    assert torch.equal(weight, original)
    residual = original
    for path in range(2):
        one = encode_mdbf(residual, 4, MDBFConfig(paths=1, admm_steps=2))
        for key, value in one.items():
            assert torch.equal(value[0], packed[key][path]), (path, key)
        left, right = (
            decode_factor(*(one[f"mdbf_{side}_{field}"][0] for field in ("signs", "row", "rank")))
            for side in ("u", "v")
        )
        residual = residual - left @ right.T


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


@pytest.mark.parametrize(("family", "narrow"), [("llama", False), ("mistral", True)])
def test_mdbf_quantize_save_reload(tmp_path, family, narrow, record_property):
    from gptqmodel import CheckpointConfig, MDBFConfig
    from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
    from gptqmodel.weight_loader import safe_open

    source = tmp_path / "tiny"
    torch.manual_seed(81)
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING[family]
    config_cls = CONFIG_MAPPING[family]
    teacher = model_cls(config_cls(
        vocab_size=128, hidden_size=128, intermediate_size=192, num_hidden_layers=1,
        num_attention_heads=8 if narrow else 4, num_key_value_heads=1 if narrow else 4,
        pad_token_id=0, max_position_embeddings=256, attention_bias=True,
    )).to(torch.bfloat16).eval()
    teacher.save(source)
    reference = _held_out_logits(teacher)
    build_wordlevel_tokenizer().save(source)
    config = MDBFConfig(
        target_bits=1.75, admm_steps=1, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
    )
    model = GPTQModel.load(str(source), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16))
    checkpoint = tmp_path / "progress"
    model.quantize(backend=BACKEND.TORCH, checkpoint=CheckpointConfig(checkpoint, interval="subset:1"))
    fresh_recipe = MDBFConfig(
        target_bits=1.75, admm_steps=1, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
    )
    resumed = GPTQModel.load(str(source), quantization=fresh_recipe, dtypes=DtypeConfig(compute=torch.bfloat16))
    resumed.quantize(
        backend=BACKEND.TORCH, checkpoint=CheckpointConfig(checkpoint, interval="subset:1", resume="required")
    )
    for name, tensor in model.model.state_dict().items():
        assert torch.equal(resumed.model.state_dict()[name], tensor)
    output = tmp_path / "packed"
    model.save(output)

    loaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert loaded.quantize_config.target_bits == config.target_bits
    assert loaded.quantize_config.envelope_rank == config.envelope_rank
    modules = {name: mod for name, mod in loaded.model.named_modules() if isinstance(mod, MDBFLinear)}
    assert len(modules) == (5 if narrow else 7)
    if narrow:
        for projection in ("k", "v"):
            name = f"model.layers.0.self_attn.{projection}"
            assert loaded.quantize_config.dynamic_get(name) is False
            assert isinstance(loaded.model.get_submodule(name), torch.nn.Linear)
            assert torch.equal(loaded.model.get_submodule(name).weight, teacher.get_submodule(name).weight)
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
    assert stored_bytes == (23248 if narrow else 30416)
    assert covered_weights == (106496 if narrow else 139264)
    assert 8 * stored_bytes / covered_weights <= config.target_bits
    logits = _held_out_logits(loaded.model)
    torch.testing.assert_close(logits, _held_out_logits(model.model), rtol=0, atol=0)
    record_property("candidate_kld", _assert_kl(reference, logits, 0.10))


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA or ROCm GPU",
)
def test_mdbf_triton_reload_and_model_forward(tmp_path, record_property):
    _test_mdbf_gpu_reload(tmp_path, record_property, BACKEND.MDBF_TRITON)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires a CUDA or ROCm GPU",
)
def test_mdbf_native_reload_and_model_forward(tmp_path, record_property):
    from gptqmodel.utils import mdbf_native

    if not mdbf_native.any_available():
        pytest.skip("requires a native MDBF SM89, SM120, or gfx1201 GPU")
    _test_mdbf_gpu_reload(tmp_path, record_property, BACKEND.AUTO)


def _test_mdbf_gpu_reload(tmp_path, record_property, backend):
    from gptqmodel import CheckpointConfig, MDBFConfig
    from gptqmodel.nn_modules.qlinear.mdbf_native import MDBFNativeLinear
    from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear
    from gptqmodel.quantization.mdbf_triton_kernel import TRITON_AVAILABLE

    kernel_type = MDBFNativeLinear if backend == BACKEND.AUTO else MDBFTritonLinear
    if backend == BACKEND.MDBF_TRITON and not TRITON_AVAILABLE:
        pytest.skip("requires Triton")

    source = tmp_path / "tiny"
    torch.manual_seed(81)
    model_cls = MODEL_FOR_CAUSAL_LM_MAPPING["llama"]
    config_cls = CONFIG_MAPPING["llama"]
    teacher = model_cls(
        config_cls(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=192,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            pad_token_id=0,
            max_position_embeddings=256,
            attention_bias=True,
        )
    ).to(torch.bfloat16).eval()
    teacher.save(source)
    reference = _held_out_logits(teacher)
    build_wordlevel_tokenizer().save(source)
    config = MDBFConfig(
        target_bits=1.75,
        admm_steps=1,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
    )
    model = GPTQModel.load(str(source), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16))
    model.quantize(
        backend=BACKEND.TORCH,
        checkpoint=CheckpointConfig(tmp_path / "progress", interval="subset:1"),
    )
    output = tmp_path / "packed"
    model.save(output)

    loaded = GPTQModel.load(
        str(output), placement=PlacementConfig(device="cuda"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=backend
    )
    reference_kernel = GPTQModel.load(
        str(output),
        placement=PlacementConfig(device="cuda"),
        dtypes=DtypeConfig(compute=torch.bfloat16),
        backend=BACKEND.MDBF_TORCH,
    )
    modules = [
        module
        for module in loaded.model.modules()
        if isinstance(module, kernel_type)
    ]
    assert modules
    ids = torch.randint(4, 128, (3, 29), generator=torch.Generator().manual_seed(192))
    with torch.inference_mode():
        actual = loaded.model(ids.cuda(), use_cache=False).logits
        expected = reference_kernel.model(ids.cuda(), use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    record_property("candidate_kld", _assert_kl(reference, actual.cpu(), 0.10))
