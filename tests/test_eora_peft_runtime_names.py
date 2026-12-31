# GPU=-1
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""An EoRA adapter attaches through PEFT under GPT-QModel's run-time names.

GPT-QModel saves quantized checkpoints with canonical run-time module names
(``self_attn.v``, ``mlp.gate``), and the EoRA writer exports the PEFT adapter
under the same names so it matches the base checkpoint. A ``dynamic`` adapter
rule can match either the released checkpoint spelling or the run-time name.
PEFT attaches the adapter to the model returned by ``GPTQModel.load``.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import BACKEND, GPTQConfig, GPTQModel, OffloadConfig, PlacementConfig, Quantize
from gptqmodel.adapter.adapter import HF_ADAPTER_FILE_NAME, HF_ADAPTER_WEIGHT_KEY_PREFIX, Lora
from tests.tiny_tokenizer import write_tiny_tokenizer


pytest.importorskip("peft")

from peft import PeftModel  # noqa: E402
from peft.tuners.lora.gptq import GPTQLoraLinear  # noqa: E402


BASE_RANK = 8
GATE_RANK = 16


@pytest.fixture(scope="module", params=[r".*\.mlp\.gate$", r".*\.mlp\.gate_proj$"], ids=["runtime", "released"])
def quantized(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("eora_peft_runtime_names")
    dense = root / "dense"
    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).save_pretrained(dense)
    write_tiny_tokenizer(str(dense))

    rows = [
        {"input_ids": [(i * 7 + j * 3) % 100 + 4 for j in range(32)], "attention_mask": [1] * 32}
        for i in range(16)
    ]
    out = root / "quantized"
    adapter_dir = out / "eora"
    config = GPTQConfig(
        bits=4,
        group_size=32,
        adapter=Lora(path=str(adapter_dir), rank=BASE_RANK),
        dynamic={request.param: {"adapter": {"rank": GATE_RANK}}},
        offload=OffloadConfig(path=str(root / 'offload')),
    )
    Quantize(config, model=str(dense), data=rows, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH).Run().save(str(out))
    return str(out), str(adapter_dir)


def _lora_a_rank(weights, module):
    return weights[f"{HF_ADAPTER_WEIGHT_KEY_PREFIX}model.layers.0.{module}.lora_A.weight"].shape[0]


def test_adapter_export_uses_runtime_names_and_rule_rank(quantized):
    _, adapter_dir = quantized
    weights = load_file(os.path.join(adapter_dir, HF_ADAPTER_FILE_NAME))
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as handle:
        peft_config = json.load(handle)

    assert not [key for key in weights if "_proj" in key], "adapter keys must use run-time names"
    ranks = {module: _lora_a_rank(weights, module) for module in ("self_attn.v", "mlp.up", "mlp.gate")}
    # Either spelling promotes only mlp.gate.
    assert ranks == {"self_attn.v": BASE_RANK, "mlp.up": BASE_RANK, "mlp.gate": GATE_RANK}
    assert {"v", "gate"} <= set(peft_config["target_modules"])
    assert peft_config["r"] == BASE_RANK
    assert list(peft_config["rank_pattern"].values()) == [GATE_RANK]


def test_peft_attaches_adapter_to_gptqmodel_load(quantized):
    out, adapter_dir = quantized
    weights = load_file(os.path.join(adapter_dir, HF_ADAPTER_FILE_NAME))
    input_ids = torch.tensor([[5, 9, 17, 33, 2]], dtype=torch.long)

    native = GPTQModel.load(
        out, backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"), adapter=Lora(path=adapter_dir, rank=BASE_RANK)
    )
    with torch.inference_mode():
        native_logits = native(input_ids=input_ids).logits
    del native

    model = GPTQModel.load(out, backend=BACKEND.GPTQ_TORCH, placement=PlacementConfig(device="cpu"))
    with torch.inference_mode():
        base_logits = model(input_ids=input_ids).logits

    peft_model = PeftModel.from_pretrained(model.model, adapter_dir, device_map={"": "cpu"})
    # PEFT injects in place, so the GPT-QModel wrapper now runs the adapter.
    assert peft_model.base_model.model is model.model

    layer = model.model.model.layers[0]
    for module, rank in (("self_attn.v", BASE_RANK), ("mlp.gate", GATE_RANK)):
        target = layer.get_submodule(module)
        assert isinstance(target, GPTQLoraLinear), f"{module} was not wrapped by PEFT"
        lora_a = target.lora_A["default"].weight
        lora_b = target.lora_B["default"].weight
        assert lora_a.shape[0] == rank and lora_b.shape[1] == rank
        prefix = f"{HF_ADAPTER_WEIGHT_KEY_PREFIX}model.layers.0.{module}"
        assert torch.equal(lora_a, weights[f"{prefix}.lora_A.weight"].to(lora_a))
        assert torch.equal(lora_b, weights[f"{prefix}.lora_B.weight"].to(lora_b))

    with torch.inference_mode():
        peft_logits = model(input_ids=input_ids).logits

    # The PEFT path and GPT-QModel's own adapter path agree up to bf16 rounding,
    # which is small next to the adapter's own effect on the logits.
    adapter_effect = (native_logits - base_logits).abs().max().item()
    assert adapter_effect > 0
    assert (peft_logits - native_logits).abs().max().item() < 0.25 * adapter_effect
