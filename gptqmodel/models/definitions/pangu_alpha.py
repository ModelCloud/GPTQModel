# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch

from ...utils.model import has_cpu_offload_hooks, move_to
from ..base import AWQFoldDeclaration, BaseQModel
from ..local import LocalModelLoader


class PanguAlphaQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.pangu_alpha.GPTPanguConfig",
        model_class="gptqmodel.models.ports.pangu_alpha.GPTPanguForCausalLM",
        tokenizer_class="gptqmodel.models.ports.pangu_alpha.tokenization_pangu.GPTPanguTokenizer",
    )
    require_trust_remote_code = False
    fusable = None
    pre_lm_head_norm_module = "transformer.final_layernorm"

    # Full tree of quantizable modules
    # `#` str will match any number: useful for layers and moe indexing.
    # List[str] for serial linked nodes. List str are linear depth linked modules presented in a linear fashion with no divergence.
    # Dict{str: List[str] | Dict | Tuple[str]} for diverging nodes where a node splits into multiple paths/nodes.
    # Tuple(str) for final targeted modules/nodes: there are only strings representing the final targeted modules
    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("attn:!", "q:0", "k:0", "v:0", "c_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            # `GPTPanguMLP.forward` is `c_proj(act(c_fc(x)))` with GELU, which is
            # not positively homogeneous. Using `c_fc` as a fold *source*
            # (`c_fc -> c_proj`) changes the MLP output (1.2e-2 on a tiny
            # model), so it is `nosrc`. Folding `post_attention_layernorm`'s output *into* `c_fc`
            # is neutral and stays in the generic planner.
            "mlp": ("c_fc:0:nosrc", "c_proj:1"),
        },
    ]

    awq_hand_declared_folds = True

    def awq_fold_declarations(self, layer):
        """Declare the qualified folds of PanGu's two block variants.

        ``GPTPanguModel.forward`` applies ``final_layernorm`` before the last block and
        passes it ``custom_query = wqe(position_ids)``, so that block's
        ``q`` reads query embeddings rather than ``input_layernorm``'s output.
        Scaling it with the ``input_layernorm`` group would change the attention output
        (q is multiplied by the scale while its input is not divided), so the
        top-query variant declares only k/v for that norm. The ordinary block
        declares q/k/v.

        Every declared fold is neutral on a real forward; the non-neutral
        ``c_fc -> c_proj`` fold is suppressed by the tree's ``nosrc`` flag.
        """

        transformer = getattr(self.model, "transformer", None)
        blocks = getattr(transformer, "h", None)
        top_query = bool(blocks) and blocks[-1] is layer
        norm_targets = (
            ("self_attn.k", "self_attn.v")
            if top_query
            else ("self_attn.q", "self_attn.k", "self_attn.v")
        )
        return [
            AWQFoldDeclaration(source="input_layernorm", targets=norm_targets),
            AWQFoldDeclaration(source="self_attn.v", targets=("self_attn.c_proj",)),
            AWQFoldDeclaration(source="post_attention_layernorm", targets=("mlp.c_fc",)),
        ]

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Rebuild PanGu's top-query ``custom_query`` for the replayed rows.

        AWQ captures only the first decoder layer's kwargs and packs rows from
        several calibration documents into one ``[1, tokens, hidden]`` replay
        tensor. PanGu's top-query block reads
        ``custom_query = wqe(position_ids)`` instead of the hidden states, so
        the captured tensor describes one document only (and is ``None`` when
        layer 0 is an ordinary block). Replaying that tensor against the packed
        rows made the query's token count disagree with the hidden states: a
        9-token query was reshaped with the 15-token hidden-state length
        (``[1, 15, heads, head_dim]`` for a 288-element tensor). Recompute the
        query from the positions that belong to the replayed rows so both
        tensors describe the same tokens.
        """

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)

        transformer = getattr(self.model, "transformer", None)
        blocks = getattr(transformer, "h", None)
        if not blocks:
            return x, module_kwargs
        top_block = blocks[-1]
        if module is not top_block and module is not top_block.self_attn:
            return x, module_kwargs

        position_ids = module_kwargs.get("position_ids")
        if not torch.is_tensor(position_ids):
            return x, module_kwargs

        if x.dim() >= 3:
            seq_len = int(x.shape[-2])
        else:
            seq_len = int(x.shape[0])
        if int(position_ids.shape[-1]) != seq_len:
            raise NotImplementedError(
                "PanGu AWQ replay requires position ids aligned with the replayed rows: "
                f"got {int(position_ids.shape[-1])} positions for {seq_len} rows"
            )

        # ``wqe`` sits outside the quantized layer tree and may still be a meta
        # shell (lazy loading) or an offloaded placeholder; materialize it the
        # same way the GPTQ layer replay does.
        wqe = self._materialize_replay_module(transformer.wqe, device=x.device)
        query = wqe(position_ids.to(device=x.device, dtype=torch.long))
        if x.dim() >= 3:
            query = query.expand(int(x.shape[0]), -1, -1)

        module_kwargs = dict(module_kwargs)
        module_kwargs["custom_query"] = query
        return x, module_kwargs

    def prepare_layer_replay_kwargs(
        self,
        layer,
        layer_input,
        additional_inputs,
        target_device,
    ):
        """Replay PanGu's "top query" layer with the input HF actually gives it.

        ``GPTPanguModel.forward`` applies ``final_layernorm`` before the last block and
        passes it ``custom_query = wqe(position_ids)``, so that block's
        ``q`` reads query embeddings rather than the hidden states. Without
        this hook GPTQModel replayed layer 0's kwargs (``custom_query=None``)
        and chained the raw output, calibrating the last layer on the wrong
        input (last-layer arg0 rel diff 0.953, GPTQ error 0.114 vs RTN 0.097).
        """

        additional_inputs = super().prepare_layer_replay_kwargs(
            layer=layer,
            layer_input=layer_input,
            additional_inputs=additional_inputs,
            target_device=target_device,
        )

        transformer = getattr(self.model, "transformer", None)
        blocks = getattr(transformer, "h", None)
        if transformer is None or not blocks or blocks[-1] is not layer:
            return additional_inputs

        # In a one-block model the captured block is already the top-query block.
        if additional_inputs.get("custom_query") is not None:
            return additional_inputs

        if layer_input:
            hidden_states = layer_input[0]
            norm = self._materialize_replay_module(
                transformer.final_layernorm, device=hidden_states.device
            )
            layer_input[0] = norm(hidden_states)
            hidden_states = layer_input[0]
        else:
            hidden_states = None

        position_ids = additional_inputs.get("position_ids")
        if not torch.is_tensor(position_ids):
            if not torch.is_tensor(hidden_states):
                return additional_inputs
            seq_len = int(hidden_states.shape[-2]) if hidden_states.dim() >= 2 else int(hidden_states.shape[0])
            batch = int(hidden_states.shape[0]) if hidden_states.dim() >= 3 else 1
            position_ids = (
                torch.arange(seq_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0).expand(batch, -1)
            )

        replay_device = target_device
        if replay_device is None:
            replay_device = hidden_states.device if torch.is_tensor(hidden_states) else position_ids.device
        # ``wqe`` is not part of the quantized layer tree: lazy loading leaves it
        # on meta and disk offload leaves a meta placeholder behind an
        # dispatch hook. Place it next to the replayed query before the
        # embedding lookup so the index and weight devices agree (#5135).
        wqe = self._materialize_replay_module(transformer.wqe, device=replay_device)
        query = wqe(position_ids.to(replay_device))
        if torch.is_tensor(hidden_states) and hidden_states.ndim == 3:
            query = query.expand(hidden_states.shape[0], -1, -1)
        additional_inputs["custom_query"] = query
        return additional_inputs

    def _materialize_replay_module(self, module, device):
        """Put a non-layer replay module on ``device`` from its loaded source.

        ``final_layernorm`` and ``wqe`` live outside the decoder-layer module tree, so the
        quantizer never materializes them. With lazy loading they stay meta
        shells; with ``offload_to_disk`` they are meta placeholders behind an
        dispatch hook (possibly wrapped in ``SequentialHook``). ``move_to``
        alone cannot handle either: it refuses a meta module whose hook it does
        not recognize, and a lazy shell has no hook to restore from. Use the
        same helpers the looper uses, then relocate the materialized module.
        """
        from ...utils.offload import is_meta_module, undo_offload_to_disk

        if is_meta_module(module):
            if has_cpu_offload_hooks(module):
                module = undo_offload_to_disk(module, device=device)
            else:
                materialize = getattr(self, "shell_module_materialize", None)
                if getattr(self, "checkpoint_source", None) is not None and callable(
                    materialize
                ):
                    module = materialize(module, device=device)
        return move_to(module, device=device)
