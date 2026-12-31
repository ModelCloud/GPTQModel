# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import inspect

import torch

from gptqmodel import capabilities as caps

from ..base import AWQFoldDeclaration, BaseQModel, generate_node_for_awq_scaling
from ..local import LocalModelLoader


class QwenQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    awq_groups_from_tree_order = True
    # QWenAttn accepts either a planar padding mask or an explicit
    # [1, 1, T, T] causal keep grid, so the token-row replay can keep packed
    # calibration documents from attending each other.
    awq_replay_accepts_attention_grid = True

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        # Qwen-1 names its FFN up projection ``w2``; the generic FFN aliases
        # treat ``w2`` as the LLaMA-style down projection.
        return name.replace(".mlp.w2.", ".mlp.up.").replace(".mlp.w2", ".mlp.up")

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        # Export the released Qwen-1 spellings; ``w2`` is the up projection.
        return (
            name.replace(".mlp.up.", ".mlp.w2.").replace(".mlp.up", ".mlp.w2")
            .replace(".mlp.gate.", ".mlp.w1.").replace(".mlp.gate", ".mlp.w1")
            .replace(".mlp.down.", ".mlp.c_proj.").replace(".mlp.down", ".mlp.c_proj")
            .replace(".self_attn.fused_qkv.", ".self_attn.c_attn.").replace(".self_attn.fused_qkv", ".self_attn.c_attn")
            .replace(".self_attn.out.", ".self_attn.c_proj.").replace(".self_attn.out", ".self_attn.c_proj")
        )

    loader = LocalModelLoader(
        "gptqmodel.models.ports.qwen.configuration_qwen.QWenConfig",
        "gptqmodel.models.ports.qwen.modeling_qwen.QWenLMHeadModel",
        tokenizer_class="gptqmodel.models.ports.qwen.tokenization_qwen.QWenTokenizer",
    )
    fusable = None

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # The fused_qkv emits Q|K|V, so it never folds into out; drop it.
        nodes = [
            node for node in super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
            if node["prev_op"] is not module.self_attn.fused_qkv
        ]
        # The MLP is down(gate(x) * silu(up(x))). The planner takes the block's
        # last entry (up, behind SiLU) as down's producer; the linear gate
        # branch is the real one, so add that group explicitly.
        inp = input_feat.get("mlp.down")
        if inp is not None and inp.numel() and all(node["prev_op"] is not module.mlp.gate for node in nodes):
            kwargs = module_kwargs
            if isinstance(module_kwargs, dict):
                kwargs = {key: value for key, value in module_kwargs.items() if key != "_awq_feature_kwargs"}
            node, _ = generate_node_for_awq_scaling(
                inp=inp, prev_op=module.mlp.gate, module_kwargs=kwargs, nodes_size=len(nodes),
                subset=[module.mlp.down], module2inspect=None,
            )
            node["_input_feature_name"] = "mlp.down"
            nodes.append(node)
        return nodes

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Rebuild Qwen-1's positional scaffolding for the packed replay rows.

        ``QWenAttn.forward`` takes ``positions`` (one index per token into
        the sequence it is currently running) and ``ntk_alpha`` (one dynamic-NTK
        scale per batch). Both are computed by ``QWenModel.forward`` for the
        calibration batch and passed down as keyword arguments, so the
        first-layer capture stores the last batch's values. AWQ packs rows from
        several documents into one ``[1, tokens, hidden]`` replay tensor;
        replaying the captured ``positions`` against those rows either
        broadcasts the wrong rotary offsets (when the lengths happen to match)
        or raises in ``apply_rotary_pos_emb``.

        The replay is a new synthetic sequence, so ``positions`` must index that
        sequence: ``QWenAttn`` also derives its causal ``allowed`` grid
        from ``positions`` and intersects it with the replay's block-diagonal
        mask. Per-document position ids would leave every later document unable
        to see its own earlier tokens, so the packed rows use ``arange``. RoPE
        is relative, so this keeps each document's rotary geometry intact up to
        the constant shift between documents.
        """

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        try:
            parameters = inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return x, module_kwargs
        if "positions" not in parameters or "ntk_alpha" not in parameters:
            return x, module_kwargs

        if x.dim() >= 3:
            batch, seq_len = int(x.shape[0]), int(x.shape[1])
        elif x.dim() == 2:
            batch, seq_len = 1, int(x.shape[0])
        else:
            return x, module_kwargs

        # `positions` indexes the replay's own key axis, not the source
        # documents: `QWenAttn` builds `arange(key_length) <= positions`
        # and ANDs the replay's block-diagonal mask into it. The packed rows are
        # a fresh dense sequence, so their positions are `arange(rows)`.
        positions = torch.arange(seq_len, device=x.device, dtype=torch.long)

        config = getattr(module, "config", None)
        alpha = torch.ones(batch, device=x.device, dtype=torch.float32)
        seq_length = getattr(config, "seq_length", None)
        if (
            getattr(config, "use_dynamic_ntk", False)
            and isinstance(seq_length, int)
            and seq_length > 0
            and seq_len > seq_length
        ):
            # `QWenModel.forward` scales the rotary base from the number of
            # real tokens in the batch. The replay is one synthetic batch, so
            # its size is the packed row count.
            sizes = torch.full((batch,), float(seq_len), device=x.device)
            alpha = (
                2 ** torch.ceil(torch.log2(sizes / float(seq_length)) + 1) - 1
            ).clamp_min(1)

        module_kwargs = dict(module_kwargs)
        module_kwargs["positions"] = positions.to(device=x.device, dtype=torch.long)
        module_kwargs["ntk_alpha"] = alpha
        return x, module_kwargs

    pre_lm_head_norm_module = "transformer.final_layernorm"

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0:nosrc", "down:1"),
        },
    ]
    # `down(gate(x) * silu(up(x)))` is linear in `gate`; the fused gate role is explicit.
    awq_folds = (AWQFoldDeclaration("mlp.gate", "mlp.down"),)
