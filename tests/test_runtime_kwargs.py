# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned multimodal kwargs decorator."""

import transformers.utils.generic as framework

from gptqmodel.models.ports.runtime import accepts_precomputed_kwargs


def _named_probe(self, pixel_values=None, cu_seqlens=None, **kwargs):
    return cu_seqlens, kwargs


def _plain_probe(self, pixel_values=None, **kwargs):
    return kwargs


def _decorate(probe, modality="image"):
    decorated = accepts_precomputed_kwargs(modality)(probe)
    decorated.__name__ = f"get_{modality}_features"
    return decorated


def test_modality_prefix_is_stripped_for_unknown_kwargs():
    assert _decorate(_plain_probe)(None, image_cu_seqlens=1) == {"cu_seqlens": 1}


def test_named_parameters_are_forwarded_unchanged():
    assert _decorate(_named_probe)(None, cu_seqlens=5, image_foo=7) == (5, {"foo": 7})


def test_other_modality_kwargs_are_dropped():
    assert _decorate(_plain_probe)(None, video_cu_seqlens=3, audio_x=4) == {}


def test_unprefixed_flash_varlen_kwargs_are_dropped():
    assert _decorate(_plain_probe)(None, cu_seq_lens_q=1, max_length_k=2, max_seqlen=3) == {"max_seqlen": 3}


def test_wrapper_preserves_the_function_metadata():
    def get_image_features(self, pixel_values=None, **kwargs):
        """Docstring."""
        return None

    wrapped = accepts_precomputed_kwargs("image")(get_image_features)
    assert wrapped.__name__ == "get_image_features"
    assert wrapped.__doc__ == "Docstring."


def test_matches_the_framework_dispatch():
    ours = _decorate(_named_probe)
    theirs = framework.accepts_precomputed_kwargs("image")(_named_probe)
    for kwargs in (
        {"image_cu_seqlens": 1},
        {"video_x": 2},
        {"cu_seqlens": 3},
        {"cu_seq_lens_q": 4},
        {"image_unknown": 5, "max_seqlen": 6},
    ):
        assert ours(None, **kwargs) == theirs(None, **kwargs), kwargs
