# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for generation component compatibility and cache allocation."""

from types import SimpleNamespace as NS

import pytest

from gptqmodel.models.ports.runtime.cache import LayerCacheTraits
from gptqmodel.models.ports.runtime.generation_mixin import GenerationMixin, GenerationMode
from gptqmodel.models.ports.runtime.paged_attention_cache import FULL_ATTN, SLIDING_ATTN, group_layers_by_attn_type


def test_paged_groups_follow_declared_storage():
    full = LayerCacheTraits(storage=FULL_ATTN)
    sliding = LayerCacheTraits(storage=SLIDING_ATTN, window=64)
    config = NS(num_hidden_layers=3, layer_cache_traits=(full, sliding, full))
    assert group_layers_by_attn_type(config) == {FULL_ATTN: [0, 2], SLIDING_ATTN: [1]}


def test_paged_cache_rejects_shared_consumer():
    producer = LayerCacheTraits(storage=FULL_ATTN)
    consumer = LayerCacheTraits(storage=FULL_ATTN, reuse_from=0)
    config = NS(num_hidden_layers=2, layer_cache_traits=(producer, consumer))
    with pytest.raises(ValueError, match="(?i)shared|reuse"):
        group_layers_by_attn_type(config)


@pytest.mark.parametrize(("value_width", "expected"), [(16, (2, 16)), (8, None)])
def test_static_cache_initialization_checks_actual_head_widths(value_width, expected):
    layer = NS(
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_size=64,
        head_dim=16,
        qk_head_dim=16,
        v_head_dim=value_width,
    )
    text = NS(num_hidden_layers=2, per_layer_config=(layer, layer))
    model = NS(config=NS(get_text_config=lambda decoder: text))
    assert GenerationMixin._get_static_cache_init_shape(model) == expected


@pytest.mark.parametrize("assistant_width", [None, 32, 64])
def test_decoder_only_assistant_requires_compatible_encoder_output(assistant_width):
    from gptqmodel_torch.encoder_traits import EncoderOutputTraits

    text = NS(vocab_size=32)
    model = NS(
        config=NS(is_encoder_decoder=True, get_text_config=lambda: text), encoder_output=EncoderOutputTraits(width=64)
    )
    assistant = NS(config=NS(is_encoder_decoder=False, get_text_config=lambda: text))
    if assistant_width is not None:
        assistant.encoder_input = EncoderOutputTraits(width=assistant_width)
    config = NS(assistant_early_exit=None, num_return_sequences=1, speculation_type=None)

    def validate():
        GenerationMixin._validate_generation_mode(
            model, GenerationMode.ASSISTED_GENERATION, config, {"assistant_model": assistant}
        )

    if assistant_width == 64:
        validate()
    else:
        with pytest.raises(ValueError, match="(?i)encoder"):
            validate()


def test_custom_modality_keeps_feature_order_through_beams_and_prefill():
    import torch

    from gptqmodel_torch.encoder_traits import EncoderInputTraits, ModalityBinding

    class Media(GenerationMixin):
        input_modalities = ("depth", "video")
        modality_bindings = (
            ModalityBinding("depth", "depth_inputs", "encode_depth", "depth_marker",
                            lambda output, rows: torch.cat(output.pooler_output)[rows]),
            ModalityBinding("video", "video_inputs", "encode_depth", "clip_marker",
                            lambda output, rows: torch.cat(output.pooler_output)[rows]),
        )
        depth_inputs = EncoderInputTraits("points")
        video_inputs = EncoderInputTraits("clips")
        config = NS(is_encoder_decoder=False, depth_marker=7, clip_marker=9)

        def encode_depth(self, return_dict, **kwargs):
            return NS(pooler_output=next(iter(kwargs.values())))

        def _valid_auto_compile_criteria(self, *args):
            return False

        def prepare_inputs_for_generation(self, ids, **kwargs):
            return {"cache": kwargs["cache"]}

        def __call__(self, cache, mm_encoder_outputs, return_dict):
            seen.append({k: v.flatten().tolist() for k, v in mm_encoder_outputs.items()})
            return NS(cache=cache)

    model = Media()
    model.base_model = model
    ids = torch.tensor([[7, 9, 7, 0], [7, 0, 9, 0]])
    options = model._prepare_multimodal_encoder_kwargs_for_generation({
        "points": list(torch.tensor([[[1]], [[2]], [[3]]])),
        "clips": list(torch.tensor([[[4]], [[5]]])),
    })
    ids, options = model._expand_inputs_for_generation(input_ids=ids, expand_size=2, **options)
    seen = []
    options["cache"] = NS(get_seq_length=lambda: 0)
    model._prefill(ids, NS(prefill_chunk_size=2), options)
    assert seen == [{"depth": [1, 1, 3, 3], "video": [4, 4]}, {"depth": [2, 2], "video": [5, 5]}]
