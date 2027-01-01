# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig
from gptqmodel.adapter.adapter import Lora
from gptqmodel.looper.gptq_processor import snapshot_eora_reconstructed_weight
from gptqmodel.quantization import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig


_VOCAB_SIZE = 256
_HIDDEN_SIZE = 128


def _tiny_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        models.WordLevel(
            vocab={f"tok{i}": i for i in range(_VOCAB_SIZE)},
            unk_token="tok0",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="tok0",
        pad_token="tok0",
        bos_token="tok1",
        eos_token="tok2",
    )


def _tiny_qwen3(tmp_path):
    """A local Qwen3 fixture whose projections have AWQ-scale-worthy outliers."""

    torch.manual_seed(6175)
    model_dir = tmp_path / "tiny-qwen3"
    config = Qwen3Config(
        vocab_size=_VOCAB_SIZE,
        hidden_size=_HIDDEN_SIZE,
        intermediate_size=2 * _HIDDEN_SIZE,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        attention_bias=False,
        use_cache=False,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for layer in model.model.layers:
            for projection in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
                layer.mlp.gate_proj,
                layer.mlp.up_proj,
            ):
                factors = torch.exp(
                    torch.randn(projection.weight.shape[1], generator=generator) * 0.9
                ).clamp(0.2, 12.0)
                projection.weight.mul_(factors.to(projection.weight.dtype))
            layer.input_layernorm.weight.copy_(
                torch.randn_like(layer.input_layernorm.weight) * 0.1 + 1.0
            )
            layer.post_attn_layernorm.weight.copy_(
                torch.randn_like(layer.post_attn_layernorm.weight) * 0.1 + 1.0
            )
    model.save_pretrained(model_dir)
    _tiny_tokenizer().save_pretrained(model_dir)
    return model_dir


def _calibration_rows():
    generator = torch.Generator().manual_seed(6175)
    rows = []
    for _ in range(4):
        ids = torch.randint(3, _VOCAB_SIZE, (32,), generator=generator)
        rows.append({"input_ids": ids.tolist(), "attention_mask": [1] * 32})
    return rows


def _quantize_awq(model_dir, out_dir, *, with_eora):
    adapter = (
        Lora(rank=8, path=str(out_dir / "lora"))
        if with_eora
        else None
    )
    config = AWQConfig(
        bits=4,
        group_size=128,
        sym=False,
        placement=PlacementConfig(device="cpu"),
        # The default disk offload is what makes the sequential EoRA pass
        # rematerialize the dense checkpoint into the live parameter storage.
        offload=OffloadConfig(enabled=True, path=str(out_dir / 'offload')),
        adapter=adapter,
    )
    model = GPTQModel.load(
        str(model_dir),
        quantization=config,
        dtypes=DtypeConfig(compute=torch.bfloat16),
        backend=BACKEND.AWQ_TORCH,
    )
    model.quantize(
        CalibrationConfig(dataset=_calibration_rows(), batch_size=1, min_length=1, sort=None),
        backend=BACKEND.AWQ_TORCH,
    )
    return model


def _layer0_state(model):
    state = {}
    for name, module in model.model.named_modules():
        if not name.startswith("model.layers.0."):
            continue
        for key in ("qweight", "qzeros", "scales"):
            tensor = getattr(module, key, None)
            if isinstance(tensor, torch.Tensor):
                state[f"{name}.{key}"] = tensor.detach().cpu().clone()
        if "norm" in name:
            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor):
                state[f"{name}.weight"] = weight.detach().cpu().clone()
    return state


def test_awq_eora_keeps_the_scaled_base_checkpoint(tmp_path):
    """AWQ + EoRA must pack the same scaled base weights as AWQ alone (#6175)."""

    model_dir = _tiny_qwen3(tmp_path)
    base_model = _quantize_awq(model_dir, tmp_path / "base", with_eora=False)
    eora_model = _quantize_awq(model_dir, tmp_path / "eora", with_eora=True)

    base_state = _layer0_state(base_model)
    eora_state = _layer0_state(eora_model)
    assert base_state, "fixture did not produce packed layer-0 tensors"
    assert set(base_state) == set(eora_state)

    # The fixture must actually exercise the norm fold; otherwise equal packed
    # weights would prove nothing.
    source = Qwen3ForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    source_norm = source.model.layers[0].input_layernorm.weight.detach().cpu()
    assert not torch.equal(
        base_state["model.layers.0.input_layernorm.weight"], source_norm
    ), "AWQ did not fold a scale into layer 0"

    for name in sorted(base_state):
        assert torch.equal(base_state[name], eora_state[name]), name

    input_ids = torch.randint(
        3, _VOCAB_SIZE, (1, 16), generator=torch.Generator().manual_seed(99)
    )
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        base_logits = base_model.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits.float().cpu()
        eora_logits = eora_model.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        ).logits.float().cpu()
    torch.testing.assert_close(eora_logits, base_logits, rtol=0, atol=0)


def test_eora_reconstructed_weight_snapshot_survives_dense_rematerialization():
    dense = torch.tensor(
        [[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]],
        dtype=torch.bfloat16,
    )
    reconstructed = torch.tensor(
        [[0.75, -1.5, 2.5], [3.5, 4.5, -5.5]],
        dtype=torch.bfloat16,
    )
    module = torch.nn.Linear(3, 2, bias=False, dtype=torch.bfloat16)
    module.weight.data = reconstructed

    saved = snapshot_eora_reconstructed_weight(module.weight.data)
    expected = reconstructed.clone()

    assert saved.device.type == "cpu"
    assert saved.data_ptr() != module.weight.data.data_ptr()

    # Lazy checkpoint materialization copies the dense tensor into the existing
    # parameter storage. The module and the original reconstructed tensor are
    # overwritten, but EoRA's saved reconstruction must remain unchanged.
    module.weight.data.copy_(dense)

    torch.testing.assert_close(module.weight.data, dense, rtol=0, atol=0)
    torch.testing.assert_close(saved, expected, rtol=0, atol=0)
