# SPDX-FileCopyrightText: 2027 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn

from gptqmodel.models.ports.minicpm.modeling_minicpm import MiniCPMForCausalLM
from gptqmodel.models.ports.native.smollm3.modeling_smollm3 import SmolLM3Config, SmolLM3Model
from gptqmodel.models.ports.wav2vec2.modeling import (
    Wav2Vec2ForAudioFrameClassification,
    Wav2Vec2ForSequenceClassification,
)
from gptqmodel.models.ports.xverse.modeling_xverse import XverseForCausalLM


@pytest.mark.parametrize("head", [Wav2Vec2ForSequenceClassification, Wav2Vec2ForAudioFrameClassification])
@pytest.mark.parametrize("weighted", [False, True])
@torch.no_grad()
def test_audio_internal_pooling_preserves_public_state_selection(head, weighted):
    config = head.config_class(
        architectures=[head.__name__], hidden_size=32, intermediate_size=48, num_labels=3,
        num_hidden_layers=2, num_attention_heads=4, conv_dim=(8, 8), conv_kernel=(5, 3),
        conv_stride=(2, 2), num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=4,
        classifier_proj_size=16, use_weighted_layer_sum=weighted, attn_implementation="eager",
    )
    model = head(config).eval()
    inputs = torch.linspace(0, 10, 161).sin()[None]
    reference = model(inputs, output_hidden_states=True)
    assert len(reference.hidden_states) == 3
    for selector, indices in ((False, None), (0, [0]), ([1], [1])):
        output = model(inputs, output_hidden_states=selector)
        torch.testing.assert_close(output.logits, reference.logits)
        if indices is None:
            assert output.hidden_states is None
        else:
            torch.testing.assert_close(output.hidden_states, tuple(reference.hidden_states[i] for i in indices))


class PackedProjection(nn.Module):
    """Emulate a packed backend exposing only a callable, without a dense weight property."""

    def __init__(self, linear):
        super().__init__()
        self.register_buffer("transposed", linear.weight.detach().T.contiguous())
        self.register_buffer("bias", linear.bias)

    def forward(self, inputs):
        result = inputs @ self.transposed
        return result if self.bias is None else result + self.bias


@pytest.mark.parametrize("head", [MiniCPMForCausalLM, XverseForCausalLM])
@pytest.mark.parametrize("parts", [1, 2])
@torch.no_grad()
def test_checkpoint_partition_math_with_opaque_projections(head, parts):
    options = {"dim_model_base": 16} if head is MiniCPMForCausalLM else {"max_tokenizer_truncation": 32}
    config = head.config_class(
        vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=32, pretraining_tp=parts, attn_implementation="eager",
        **options,
    )
    model = head(config).eval()
    ids = torch.tensor([[1, 3, 5]])
    hidden = model.model(ids, use_cache=False).last_hidden_state
    scale = 0.5 if head is MiniCPMForCausalLM and parts == 1 else 1.0
    expected = model.lm_head(hidden * scale).float()
    torch.testing.assert_close(model(ids, use_cache=False).logits, expected)
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            model.set_submodule(name, PackedProjection(module))
    torch.testing.assert_close(model(ids, use_cache=False).logits, expected)


@pytest.mark.parametrize("field, value", [
    ("layer_types", ["full_attention"]),
    ("layer_types", ["full_attention"] * 3),
    ("no_rope_layers", [1]),
    ("no_rope_layers", [1, 0, 1]),
])
def test_smollm3_rejects_misaligned_layer_geometry(field, value):
    config = SmolLM3Config(
        vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    # Changes made after parsing bypass checkpoint validation.
    setattr(config, field, value)
    with pytest.raises(ValueError):
        SmolLM3Model(config)


@torch.no_grad()
def test_smollm3_mixed_windows_preserve_cached_decode():
    config = SmolLM3Config(
        vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        use_sliding_window=True, sliding_window=3, no_rope_layers=[1, 0],
        layer_types=["full_attention", "sliding_attention"],
    )
    model = SmolLM3Model(config).eval()
    ids = torch.tensor([[1, 3, 5, 7, 9]])
    expected = model(ids, use_cache=False).last_hidden_state[:, -1:]
    prefix = model(ids[:, :-1], use_cache=True)
    assert prefix.cache is not None
    step = model(ids[:, -1:], use_cache=True, cache=prefix.cache)
    torch.testing.assert_close(step.last_hidden_state, expected)
