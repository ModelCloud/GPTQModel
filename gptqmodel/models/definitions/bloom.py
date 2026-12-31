# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import inspect

import torch

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import apply_checkpoint_key_replacements

from ..base import BaseQModel
from ..local import LocalModelLoader


_BLOOM_DENSE_EXPORT_REPLACEMENTS = (
    ("transformer.token_embedding_layernorm.", "transformer.word_embeddings_layernorm."),
    ("transformer.token_embedding.", "transformer.word_embeddings."),
    (".self_attn.fused_qkv.", ".self_attention.query_key_value."),
    (".self_attn.out.", ".self_attention.dense."),
    (".mlp.up.", ".mlp.dense_h_to_4h."),
    (".mlp.down.", ".mlp.dense_4h_to_h."),
    (".final_layernorm.", ".ln_f."),
)


def _uses_ordered_partial_sums(config):
    return getattr(config, "slow_but_exact", False) and config.pretraining_tp > 1


class BloomQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    @classmethod
    def dense_export_key(cls, name: str) -> str:
        """Publish BLOOM checkpoint spellings for dense HF export."""
        return apply_checkpoint_key_replacements(name, _BLOOM_DENSE_EXPORT_REPLACEMENTS)

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            # BloomGelu between the two projections is not positively homogeneous.
            "mlp": ("up:0:nosrc", "down:1"),
        },
    ]

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        config = getattr(model, "config", None)
        if _uses_ordered_partial_sums(config):
            # Both projections read dense weight shards directly to preserve ordered accumulation.
            tree[-1]["self_attn"] = ("fused_qkv:0", "out:!")
            tree[-1]["mlp"] = ("up:0:nosrc", "down:!")
        return tree

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        config = getattr(getattr(module, "self_attn", None), "config", None)
        if getattr(module, "apply_residual_connection_post_layernorm", False) or _uses_ordered_partial_sums(config):
            return []
        return super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Supply a fixed additive residual, but never guess attention context."""
        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        try:
            parameters = inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return x, module_kwargs
        if "residual" not in parameters and "alibi" not in parameters:
            return x, module_kwargs

        kwargs = dict(module_kwargs)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.dim() != 3:
            raise NotImplementedError("Bloom AWQ replay requires [batch, sequence, hidden] activations")
        if "residual" in parameters and not torch.is_tensor(kwargs.get("residual")):
            kwargs["residual"] = x
        if "alibi" not in parameters:
            return x, kwargs

        batch_size, seq_len = x.shape[:2]
        attn_heads = getattr(module, "attn_heads", None)
        if not isinstance(attn_heads, int) or attn_heads < 1:
            raise NotImplementedError("Bloom AWQ replay requires an explicit attention head count")
        mask = kwargs.get("attention_mask")
        if (
            not torch.is_tensor(mask)
            or mask.dim() != 4
            or mask.shape[0] not in (1, batch_size)
            or mask.shape[1:] != (1, seq_len, seq_len)
        ):
            raise NotImplementedError("Bloom AWQ replay requires a captured, sequence-aligned attention_mask")
        alibi = kwargs.get("alibi")
        position_ids = kwargs.get("position_ids")
        if not torch.is_tensor(position_ids):
            position_ids = kwargs.get("_awq_rotary_position_ids")
        expected_shape = (batch_size * attn_heads, 1, seq_len)
        if torch.is_tensor(position_ids):
            positions = position_ids
            if positions.dim() == 1:
                positions = positions.unsqueeze(0)
            if (
                positions.dim() == 2
                and positions.shape[-1] == seq_len
                and positions.shape[0] in (1, batch_size)
            ):
                if positions.shape[0] == 1 and batch_size > 1:
                    positions = positions.expand(batch_size, -1)
                kwargs["alibi"] = self._awq_rebuild_alibi(
                    alibi, positions, attn_heads, x.dtype, x.device,
                )
                return x, kwargs
        if not torch.is_tensor(alibi) or alibi.shape != expected_shape:
            got = tuple(alibi.shape) if torch.is_tensor(alibi) else None
            raise NotImplementedError(
                "Bloom AWQ replay requires a captured, batch/sequence-aligned "
                f"alibi (expected {expected_shape}, got {got}) or replay "
                "position_ids to rebuild it"
            )
        return x, kwargs

    @staticmethod
    def _awq_rebuild_alibi(alibi, position_ids, attn_heads, dtype, device):
        """Rebuild ALiBi for packed rows from their real positions.

        ``build_alibi_tensor`` is ``slope * position`` per key and is
        query-independent, so a packed replay uses the retained keys'
        positions instead of the captured sample's ``0..S-1`` range.
        """

        from ..ports.native.bloom.modeling_bloom import _get_alibi_slopes

        slopes = _get_alibi_slopes(attn_heads, device)
        # `build_alibi_tensor` multiplies fp32 slopes by the integer position
        # and only then casts to the activation dtype; match that order so the
        # rebuilt tensor is bit-identical to the captured one.
        slopes = slopes.to(device=device, dtype=torch.float32)
        positions = position_ids.to(device=device, dtype=torch.float32)
        batch = int(positions.shape[0])
        packed = slopes.view(1, attn_heads, 1, 1) * positions.view(batch, 1, 1, -1)
        return packed.reshape(batch * attn_heads, 1, int(positions.shape[-1])).to(dtype)

    def awq_module_replay_chunk_kwargs(self, module, module_kwargs, *, start, length, full_batch_size):
        alibi = module_kwargs.get("alibi")
        if not torch.is_tensor(alibi) or "alibi" not in inspect.signature(module.forward).parameters:
            return {}
        attn_heads = alibi.shape[0] // full_batch_size
        return {"alibi": alibi[start * attn_heads : (start + length) * attn_heads]}


__all__ = ["BloomQModel"]
