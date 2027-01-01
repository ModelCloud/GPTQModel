# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_hybrid_plan_honors_concrete_dynamic_exclusions(tmp_path, monkeypatch):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel
    from gptqmodel.looper import stage_layer
    from gptqmodel.models.local import LocalModelLoader
    from gptqmodel.models.ports.native.auto import NativeForImageTextToText
    from gptqmodel.models.ports.native.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
    )
    from gptqmodel.models.ports.runtime import BatchFeature
    from gptqmodel.quantization.config import CalibrationConfig, QuantizeConfig

    config = Qwen3_5MoeConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 128,
            "partial_rotary_factor": 1.0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_interleaved": True,
                "mrope_section": [1, 1, 2],
            },
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "pad_token_id": 0,
            "eos_token_id": None,
            "bos_token_id": 1,
            "tie_word_embeddings": False,
            "attn_output_gate": True,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=58,
        vision_end_token_id=59,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    NativeForImageTextToText.build(config).eval().save(tmp_path)

    # The loader requires a usable tokenizer even though this test's processor
    # is a stub.
    write_tiny_tokenizer(tmp_path, vocab_size=128)

    class _PaddingProcessor:
        def apply_chat_template(self, batch, tokenize=False, add_generation_prompt=True):
            return [f"sample {index}" for index, _ in enumerate(batch)]

        def __call__(self, *, text, images, videos, padding, return_tensors):
            assert padding is True and return_tensors == "pt"
            lengths = [4 + 3 * index for index in range(len(text))]
            width = max(lengths)
            input_ids = torch.zeros((len(text), width), dtype=torch.long)
            attention_mask = torch.zeros_like(input_ids)
            for row, length in enumerate(lengths):
                input_ids[row, :length] = torch.arange(1, length + 1)
                attention_mask[row, :length] = 1
            return BatchFeature(
                {"input_ids": input_ids, "attention_mask": attention_mask}
            )

    monkeypatch.setattr(
        LocalModelLoader, "load_processor", lambda *args, **kwargs: _PaddingProcessor()
    )
    conversations = [
        [{"role": "user", "content": text}]
        for text in ("A longer row.", "A short row.", "Another sentence.", "A final row.")
    ]

    def quantize(dynamic_pattern):
        model = GPTQModel.load(
            str(tmp_path),
            quantization=QuantizeConfig(
                placement=PlacementConfig(device="cpu"), bits=4, group_size=32, fallback=None,
                offload=OffloadConfig(enabled=False), dynamic={dynamic_pattern: {}},
            ),
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float32),
        )
        layer_entries = []
        replay_entries = []
        pre_quantize = model.pre_quantize
        replay = stage_layer._replay_layer_outputs

        def record_entry(*args, **kwargs):
            layer_entries.append(kwargs.get("module_path", kwargs.get("layer_name")))
            return pre_quantize(*args, **kwargs)

        def record_replay(looper, **kwargs):
            replay_entries.append(kwargs["layer_index"])
            return replay(looper, **kwargs)

        with monkeypatch.context() as scoped:
            scoped.setattr(model, "pre_quantize", record_entry)
            scoped.setattr(stage_layer, "_replay_layer_outputs", record_replay)
            model.quantize(
                CalibrationConfig(dataset=conversations, batch_size=2, min_length=1),
                backend=BACKEND.TORCH,
            )
        packed = {
            name: tensor.cpu().clone()
            for name, tensor in model.model.state_dict().items()
            if name.endswith(("qweight", "qzeros", "scales", "g_idx"))
        }
        return layer_entries, replay_entries, packed

    broad = r"-:^model\.language_model\.layers\.1\."
    live_owners = r"-:^model\.language_model\.layers\.1\.(self_attn|mlp)\."
    control_layers, control_replays, control_packed = quantize(broad)
    layers, replays, packed = quantize(live_owners)
    assert control_layers == layers == ["model.language_model.layers.0"]
    assert control_replays == replays == []
    assert sum(name.endswith(".qweight") for name in packed) == 18
    torch.testing.assert_close(packed, control_packed, rtol=0, atol=0)
