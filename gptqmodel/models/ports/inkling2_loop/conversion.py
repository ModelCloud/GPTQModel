# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Checkpoint-key conversion for Inkling 2 Mini.

The released checkpoint is a pre-quantized export: the language model lives
under ``model.llm`` and keeps the exporter's projection names (``wq_du``,
``wo_ud``, ``k_sconv``, ...), while the routed experts are packed block-scaled
tensors (NVFP4 on layers 0-19, MXFP8 on layers 20-23). Every rule below is a
pure rename, so the packed expert payload lands in
:class:`~gptqmodel.models.ports.inkling2_loop.experts.Inkling2LoopPackedExperts`
untouched and no weight is re-quantized or decoded to bf16.
"""

from __future__ import annotations

from typing import Optional

import pcre
from transformers.core_model_loading import ConversionOps, WeightConverter, WeightRenaming

from gptqmodel_torch.inkling2_checkpoint_names import _ATTENTION_RENAMES, _GATE_AND_EXPERT_RENAMES, _VISION_RENAMES


_INDEX_GROUP = r"(\d+)"
_INDEX_TEMPLATE = "\\1"


def _key_template(pattern: str) -> str:
    r"""Turn a rename pattern into the key template it describes.

    ``layers\.(\d+)\.input_layernorm\.`` becomes ``layers.\1.input_layernorm.``: anchors and regex
    escapes are dropped, and the index capture becomes the ``\\1`` template.
    """

    template = pattern.removeprefix("^").removesuffix("$")
    template = template.replace(_INDEX_GROUP, _INDEX_TEMPLATE)
    return template.replace("\\.", ".")


def _key_pattern(template: str) -> str:
    """Regex matching ``template`` literally, with ``\\1`` as a capture group."""

    return pcre.escape(template).replace(pcre.escape(_INDEX_TEMPLATE), _INDEX_GROUP)


class CheckpointRename(WeightRenaming):
    """A pure rename that also reverses into a usable save mapping.

    Transformers reverses a rename by swapping the two pattern strings, but a
    source pattern is a regex (anchors, escaped dots) while a target pattern is a
    key template. Swapping them verbatim made ``save_pretrained`` write keys such
    as ``...embed.weight$``; the reverse direction is built from the templates
    instead.
    """

    def reverse_transform(self) -> WeightRenaming:
        source = self.source_patterns[0]
        target = _key_pattern(_key_template(self.target_patterns[0]))
        template = _key_template(source)
        # Mirror the anchor: a prefix rule must stay a prefix rule, or the save
        # side would only rewrite keys that end at the prefix.
        if source.startswith("^") and not source.endswith("$"):
            return CheckpointRename(source_patterns="^" + target, target_patterns=template)
        if source.endswith("$"):
            return CheckpointRename(source_patterns=target + "$", target_patterns=template)
        return CheckpointRename(source_patterns=target, target_patterns=template)


class IndexShiftRename(WeightRenaming):
    """Rename with a captured index shifted by ``offset``.

    The checkpoint lists the per-layer attention-residual queries from layer 1
    (layer 0 has no such input), so ``attn_queries.i`` belongs to ``layers.i+1``.
    ``reverse_transform`` (used by ``save_pretrained`` to write checkpoint names
    back) needs its own patterns: the reverse of a ``\\1`` template is not a
    valid regex, so the reverse direction is spelled out explicitly.
    """

    def __init__(
        self,
        source_patterns: str,
        target_patterns: str,
        offset: int = 1,
        reverse_source_patterns: Optional[str] = None,
        reverse_target_patterns: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(source_patterns, target_patterns, **kwargs)
        self.offset = offset
        self.reverse_source_patterns = reverse_source_patterns
        self.reverse_target_patterns = reverse_target_patterns

    @staticmethod
    def _template(pattern: str, index: int) -> str:
        return _key_template(pattern).replace("\\1", str(index), 1)

    def rename_source_key(self, source_key: str):
        match = pcre.search(self.source_patterns[0], source_key)
        if match is None:
            return source_key, None
        self._was_used = True
        target = self._template(self.target_patterns[0], int(match.group(1)) + self.offset)
        return source_key.replace(match.group(0), target, 1), self.source_patterns[0]

    def reverse_transform(self) -> WeightRenaming:
        if self.reverse_source_patterns is None:
            return super().reverse_transform()
        return IndexShiftRename(
            source_patterns=self.reverse_source_patterns,
            target_patterns=self.reverse_target_patterns,
            offset=-self.offset,
            reverse_source_patterns=self.source_patterns[0],
            reverse_target_patterns=self.target_patterns[0],
        )


def build_checkpoint_mapping():
    mapping = [
        CheckpointRename(source_patterns=r"^model\.llm\.unembed\.weight$", target_patterns=r"lm_head.weight"),
        CheckpointRename(source_patterns=r"^model\.llm\.", target_patterns=r"model.language_model."),
        # Keep both rules anchored: the loader applies every rule repeatedly
        # until none matches, and an unanchored `.embed_norm.` rule would keep
        # re-wrapping its own output.
        CheckpointRename(
            source_patterns=r"^model\.language_model\.embed_norm\.",
            target_patterns=r"model.language_model.token_embedding.embed_norm.",
        ),
        CheckpointRename(
            source_patterns=r"^embed_norm\.",
            target_patterns=r"token_embedding.embed_norm.",
        ),
        CheckpointRename(source_patterns=r"\.embed\.weight$", target_patterns=r".token_embedding.weight"),
    ]
    mapping += [CheckpointRename(source_patterns=src, target_patterns=dst) for src, dst in _VISION_RENAMES]
    mapping += [CheckpointRename(source_patterns=src, target_patterns=dst) for src, dst in _ATTENTION_RENAMES]
    mapping += [CheckpointRename(source_patterns=src, target_patterns=dst) for src, dst in _GATE_AND_EXPERT_RENAMES]
    mapping += [
        IndexShiftRename(
            source_patterns=r"attn_res\.attn_queries\.(\d+)$",
            target_patterns=r"layers.\1.attention_input.query",
            offset=1,
            reverse_source_patterns=r"layers\.(\d+)\.attention_input\.query$",
            reverse_target_patterns=r"attn_res.attn_queries.\1",
        ),
        IndexShiftRename(
            source_patterns=r"attn_res\.mlp_queries\.(\d+)$",
            target_patterns=r"layers.\1.mlp_input.query",
            offset=0,
            reverse_source_patterns=r"layers\.(\d+)\.mlp_input\.query$",
            reverse_target_patterns=r"attn_res.mlp_queries.\1",
        ),
        CheckpointRename(source_patterns=r"attn_res\.output_query$", target_patterns=r"final_input.query"),
        CheckpointRename(
            source_patterns=r"\.middle_cycle_cross_pass_queries$",
            target_patterns=r".message_input.query",
        ),
        CheckpointRename(
            source_patterns=r"\.middle_cycle_cross_pass_kv_queries$",
            target_patterns=r".message_input.kv_query",
        ),
    ]
    return mapping


__all__ = [
    "build_checkpoint_mapping",
    "CheckpointRename",
    "IndexShiftRename",
]


class _ExpertRowOrder(ConversionOps):
    """The released w13 matrix alternates gate/up rows. The dense decoder stores two contiguous halves."""

    def __init__(self, interleave=False):
        self.interleave = interleave

    def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
        tensor = next(iter(input_dict.values()))
        if isinstance(tensor, list):
            tensor = tensor[0]
        experts, rows, width = tensor.shape
        shape = (experts, 2, rows // 2, width) if self.interleave else (experts, rows // 2, 2, width)
        converted = tensor.reshape(shape).transpose(1, 2).reshape_as(tensor)
        return {target_patterns[0]: converted}

    @property
    def reverse_op(self):
        return _ExpertRowOrder(not self.interleave)


def dense_expert_conversions(text_config):
    mapping = []
    for index in range(text_config.layers_hidden):
        if text_config.experts_format(index) is not None:
            continue
        prefix = f"layers.{index}.mlp.experts."
        mapping.append(WeightConverter(
            source_patterns=prefix + "gate_up_weight",
            target_patterns=prefix + "fused_gate_up",
            operations=[_ExpertRowOrder()],
        ))
        mapping.append(CheckpointRename(
            source_patterns=rf"\.layers\.{index}\.mlp\.experts\.down_weight$",
            target_patterns=f".{prefix}down",
        ))
    return mapping
