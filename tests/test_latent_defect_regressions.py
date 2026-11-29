# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regressions for latent defects found by static analysis.

The bare-``raise`` defect in ``writer._save_generation_config`` is covered
next to the other generation-config writer tests in
``test_generation_config_do_sample.py``. This module covers the two
port-local defects:

* ``assert False`` control flow that silently disappears under ``python -O``.
* ``functools.lru_cache`` on an instance method retaining every tokenizer.
"""

import gc
import io
import json
import weakref
from types import SimpleNamespace

import pytest
import sentencepiece as spm

from gptqmodel.models.ports.deepseek_vl_v2.processing_deepseek_vl_v2 import DeepseekVLV2Processor
from gptqmodel.models.ports.interns1.tokenization_interns1 import InternS1Tokenizer, bytes_to_unicode


def _deepseek_processor_for_role_check():
    """Bypass ``__init__``: the unknown-role branch needs no real tokenizer."""
    processor = object.__new__(DeepseekVLV2Processor)
    processor.sft_format = "deepseek"
    processor.tokenizer = SimpleNamespace(bos_token_id=1)
    processor.mask_prompt = True
    processor.ignore_id = -100
    processor.image_token = "<image>"
    return processor


def test_unknown_message_role_raises_value_error():
    """``assert False`` became ``RuntimeError``-free explicit ``ValueError``."""
    processor = _deepseek_processor_for_role_check()

    with pytest.raises(ValueError, match="Unknown role: tool"):
        processor.format_messages_v2([{"role": "tool", "content": "x"}], [])


def test_reset_classifier_map_without_attention_pool_raises():
    """The branch must raise explicitly, not through a strippable ``assert``."""
    pytest.importorskip("timm", reason="DeepSeek-VL2 vision requires timm")
    from gptqmodel.models.ports.deepseek_vl_v2.siglip_vit import VisionTransformer

    vision = SimpleNamespace(attn_pool=None, embed_dim=4)

    with pytest.raises(NotImplementedError, match=r"global_pool='map'"):
        VisionTransformer.reset_classifier(vision, num_classes=0, global_pool="map")

    assert vision.attn_pool is None


def test_reset_classifier_map_keeps_an_existing_attention_pool():
    """`global_pool="map "` (trailing space) used to delete the pool instead."""
    pytest.importorskip("timm", reason="DeepSeek-VL2 vision requires timm")
    import torch.nn as nn

    from gptqmodel.models.ports.deepseek_vl_v2.siglip_vit import VisionTransformer

    pool = nn.Identity()
    vision = SimpleNamespace(attn_pool=pool, embed_dim=4)

    VisionTransformer.reset_classifier(vision, num_classes=0, global_pool="map")

    assert vision.attn_pool is pool
    assert vision.global_pool == "map"


def test_reset_classifier_rejects_an_unknown_global_pool():
    """An unknown name must raise under `python -O` too, so not via `assert`."""
    pytest.importorskip("timm", reason="DeepSeek-VL2 vision requires timm")
    import torch.nn as nn

    from gptqmodel.models.ports.deepseek_vl_v2.siglip_vit import VisionTransformer

    pool = nn.Identity()
    vision = SimpleNamespace(attn_pool=pool, embed_dim=4)

    with pytest.raises(ValueError, match="Unsupported global_pool"):
        VisionTransformer.reset_classifier(vision, num_classes=0, global_pool="maps")

    assert vision.attn_pool is pool


@pytest.fixture(scope="module")
def interns1_tokenizer_assets(tmp_path_factory):
    """Real byte-BPE vocab plus three SentencePiece domain models, offline."""
    root = tmp_path_factory.mktemp("interns1_tokenizer_assets")
    buffer = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["CCO carbon acid MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY"] * 4),
        model_writer=buffer,
        vocab_size=32,
        hard_vocab_limit=False,
        num_threads=1,
        minloglevel=2,
        add_dummy_prefix=False,
    )
    for name in ("SMILES", "IUPAC", "FASTA"):
        (root / f"tokenizer_{name}.model").write_bytes(buffer.getvalue())
    (root / "vocab.json").write_text(
        json.dumps({value: index for index, value in enumerate(bytes_to_unicode().values())})
    )
    (root / "merges.txt").write_text("#version: 0.2\n")
    return root


def test_extra_tokenizer_offset_does_not_retain_tokenizer_instances(interns1_tokenizer_assets):
    """``lru_cache`` on the method kept every instance alive through ``self``."""
    root = interns1_tokenizer_assets
    # Original byte vocabulary plus the leading special-token block.
    expected_offset = len(bytes_to_unicode()) + 26

    refs = []
    offsets = []
    for _ in range(4):
        tokenizer = InternS1Tokenizer(
            vocab_file=str(root / "vocab.json"),
            merges_file=str(root / "merges.txt"),
        )
        offsets.append(tokenizer._extra_tokenizer_offset("tokenizer_SMILES"))
        # Repeated calls must keep returning the memoized value.
        assert tokenizer._extra_tokenizer_offset("tokenizer_SMILES") == offsets[-1]
        refs.append(weakref.ref(tokenizer))
        del tokenizer

    assert offsets == [expected_offset] * len(refs)
    gc.collect()
    assert [ref() for ref in refs] == [None] * len(refs)
