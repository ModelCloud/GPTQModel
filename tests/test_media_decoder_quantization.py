# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_llama_local_port import save_tokenizer
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization import AWQConfig


def media_config(model_type):
    text = {"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 4, "num_key_value_heads": 2, "pad_token_id": 0, "eos_token_id": 2}
    vision = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "image_size": 32, "patch_size": 4}
    if model_type == "got_ocr2":
        return AutoConfig.for_model(model_type, text_config={"model_type": "qwen2", **text},
                                    vision_config={**vision, "output_channels": 16, "mlp_dim": 64, "window_size": 2},
                                    image_token_index=63, image_seq_length=4)
    return AutoConfig.for_model(
        model_type, **text, vision_config={**vision, "intermediate_size": 64, "crop_size": 32},
        audio_config={"num_blocks": 2, "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4,
                      "ext_pw_out_channel": 32, "depthwise_separable_out_channel": 32, "nemo_conv_channels": 32},
        bos_token_id=1, max_position_embeddings=128,
    )


@pytest.mark.parametrize("model_type", ["got_ocr2", "phi4_multimodal"])
def test_media_decoder_quantization(model_type, tmp_path):
    original = tmp_path / "float"
    torch.manual_seed(729)
    config = media_config(model_type)
    reference = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval().half()
    reference.save_pretrained(original)
    save_tokenizer(original)
    batch = {"input_ids": torch.tensor([[3, 4, 5, 6, 7, 8, 9, 2]])}
    if model_type == "got_ocr2":
        batch["input_ids"][:, 1:5] = 63
        batch["pixel_values"] = torch.randn(1, 3, 32, 32, dtype=torch.float16)
    wrapper = GPTQModel.load(str(original), quantization=AWQConfig(placement=PlacementConfig(device="cpu"), bits=4, group_size=16,
                             offload=OffloadConfig(enabled=False)), dtypes=DtypeConfig(compute=torch.float16), backend=BACKEND.TORCH, attn=EagerAttn())
    with torch.inference_mode():
        torch.testing.assert_close(wrapper.model(**batch).logits, reference(**batch).logits, rtol=1e-3, atol=1e-3)
    wrapper.quantize(CalibrationConfig(dataset=[batch]*4, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    packed = {name for name, mod in wrapper.model.named_modules() if isinstance(mod, BaseQuantLinear)}
    prefix = "model.language_model.layers.0." if model_type == "got_ocr2" else "model.layers.0."
    # got_ocr2 has split q/k/v and gate/up projections; phi4_multimodal fuses
    # both pairs into qkv_proj and gate_up_proj.
    assert len(packed) == (7 if model_type == "got_ocr2" else 4)
    assert all(name.startswith(prefix) for name in packed)
    out = tmp_path / "packed"
    wrapper.save(str(out))
    reloaded = GPTQModel.load(str(out), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16),
                              attn=EagerAttn())
    with torch.inference_mode():
        logits = wrapper.model(**batch).logits
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(reloaded.model(**batch).logits, logits, atol=0, rtol=0)
