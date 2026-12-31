# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression for #4697: AWQ must capture a declared MoE root without hooks.

Definitions such as Granite-MoE and gpt-oss declare a ``:moe`` root but have no
``moe_lifecycle_hooks``. The AWQ gate/up scaling group reads the root's
pre-router input, so a missing capture hook left a ``(0,)`` feature and the
whole group was dropped without a log line. These fixtures run a real
``quantize()`` and assert the group was applied to every routed expert.
"""


import pytest
import torch

from gptqmodel import DtypeConfig, GPTQModel
from gptqmodel.quantization.config import FORMAT, AWQConfig, CalibrationConfig
from gptqmodel.utils.load_policy import PlacementConfig


CALIBRATION_ROWS = 32
CALIBRATION_LENGTH = 16
TOTAL_TOKENS = CALIBRATION_ROWS * CALIBRATION_LENGTH


def _write_tokenizer(model_dir) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import PreTrainedTokenizerFast

    texts = ["the quick brown fox jumps over the lazy dog"] * CALIBRATION_ROWS
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        texts,
        trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    ).save_pretrained(model_dir)


def _tiny_config(model_type: str):
    import transformers

    common = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 128,
        "tie_word_embeddings": False,
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 3,
    }
    if model_type == "granitemoe":
        config_cls = getattr(transformers, "GraniteMoeConfig", None)
        if config_cls is None:
            pytest.skip("transformers does not provide GraniteMoeConfig")
        return config_cls(
            **common,
            num_local_experts=8,
            num_experts_per_tok=2,
        )
    if model_type == "gpt_oss":
        config_cls = getattr(transformers, "GptOssConfig", None)
        if config_cls is None:
            pytest.skip("transformers does not provide GptOssConfig")
        return config_cls(
            **common,
            head_dim=16,
            num_local_experts=8,
            num_experts_per_tok=2,
            layer_types=["full_attention", "full_attention"],
            sliding_window=128,
        )
    raise AssertionError(f"unknown fixture {model_type}")


def _build_tiny_model(model_type: str, model_dir):
    from transformers import AutoModelForCausalLM

    config = _tiny_config(model_type)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config)
    if model_type == "gpt_oss":
        with torch.no_grad():
            for layer in model.model.layers:
                layer.mlp.router.bias.copy_(torch.linspace(-0.0625, 0.0625, config.num_local_experts))
    model.save_pretrained(model_dir)
    _write_tokenizer(model_dir)
    return config


def _calibration():
    generator = torch.Generator().manual_seed(0)
    rows = []
    for _ in range(CALIBRATION_ROWS):
        input_ids = torch.randint(5, 128, (1, CALIBRATION_LENGTH), generator=generator)
        rows.append(
            {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }
        )
    return rows


@pytest.mark.parametrize(
    ("model_type", "moe_root", "num_experts"),
    [
        ("granitemoe", "mlp", 8),
        ("gpt_oss", "mlp", 8),
    ],
)
def test_declared_moe_root_capture_drives_gate_up_group(
    tmp_path, model_type, moe_root, num_experts
):
    model_dir = tmp_path / model_type
    config = _build_tiny_model(model_type, model_dir)

    quantize_config = AWQConfig(
        bits=4,
        group_size=32,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(
        str(model_dir),
        quantization=quantize_config,
        dtypes=DtypeConfig(compute=torch.float16),
    )
    model.quantize(CalibrationConfig(dataset=_calibration(), batch_size=4, min_length=1))

    if model_type == "gpt_oss":
        from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssTopKRouter

        bias = torch.linspace(-0.0625, 0.0625, num_experts).half()
        for layer in model.model.model.layers:
            router = layer.mlp.router
            assert isinstance(router, GptOssTopKRouter)
            with torch.inference_mode():
                logits, weights, indices = router(router.weight.new_zeros(1, 3, config.hidden_size))
            expected_indices = bias.argsort(descending=True, stable=True)[:config.num_experts_per_tok]
            torch.testing.assert_close(logits.cpu(), bias.expand(3, -1), rtol=0, atol=0)
            torch.testing.assert_close(indices.cpu(), expected_indices.expand(3, -1))
            torch.testing.assert_close(weights.cpu(), bias[expected_indices].softmax(-1).expand(3, -1))

    rows = {
        (int(row["layer"]), str(row["module"])): row
        for row in model.quant_log
    }
    for layer_index in range(config.num_hidden_layers):
        for expert_index in range(num_experts):
            for projection in ("gate", "up"):
                module_name = f"{moe_root}.experts.{expert_index}.{projection}"
                row = rows[(layer_index, module_name)]
                # The group exists only when the declared root feature was
                # captured. A missing hook leaves ``scale_feature`` pointing at
                # the module itself and drops the group.
                assert row["scale_feature"] == moe_root
                assert row["scale_aggregation"] == "token_rows"
                assert int(row["scale_raw_tokens"]) == TOTAL_TOKENS


def test_empty_declared_root_uses_a_captured_expert(tmp_path):
    """An empty root is not a usable search input, so a captured reader is used.

    The group used to be dropped whenever the root capture was empty. Keeping
    it on a captured member preserves the fold (#6630), and the processor still
    refuses to fold the source if that member later turns out to be starved.
    """

    model_dir = tmp_path / "granitemoe"
    _build_tiny_model("granitemoe", model_dir)
    model = GPTQModel.load(
        str(model_dir),
        quantization=AWQConfig(
            bits=4,
            group_size=32,
            format=FORMAT.GEMM,
            placement=PlacementConfig(device="cpu"),
        ),
        dtypes=DtypeConfig(compute=torch.float16),
    )
    layer = model.model.model.layers[0]
    input_feat = {
        f"mlp.experts.{expert}.{projection}": torch.randn(1, 4, 64)
        for expert in range(8)
        for projection in ("gate", "up", "down")
    }
    # Simulate a missing capture hook: the declared root feature stays empty
    # while every routed projection still has its own (non-empty) capture.
    input_feat["mlp"] = torch.empty(0)

    nodes = model.awq_get_modules_for_scaling(layer, input_feat, {})

    (group,) = [node for node in nodes if node["prev_op"] is layer.post_attn_layernorm]
    assert group["_input_feature_name"] == "mlp.experts.0.gate"
    assert group["inp"] is input_feat["mlp.experts.0.gate"]
    assert len(group["layers"]) == 2 * 8
    grouped = {id(module) for module in group["layers"]}
    for expert in range(8):
        for projection in ("gate", "up"):
            module = layer.get_submodule(
                f"mlp.experts.{expert}.{projection}"
            )
            assert id(module) in grouped
