# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import inspect
from collections.abc import Mapping
from copy import deepcopy

import torch

from ...utils.device import get_device
from ...utils.model import move_to
from ..base import BaseQModel
from ..local import LocalModelLoader


def _uses_value_residual(model_def, module) -> bool:
    """Whether ``module`` is a Ricursive block that consumes the value residual."""

    config = getattr(getattr(model_def, "model", None), "config", None)
    if not getattr(config, "use_valres", False):
        return False
    try:
        return "value_residual" in inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return False


def _reconstruct_value_residual(model_def, input_ids, target_device):
    """Rebuild the layer-0 embedding residual for ``input_ids``.

    ``RicursiveModel.forward`` seeds ``value_residual`` from the scaled input
    embeddings and passes it to every layer, so the same embedding lookup gives
    the exact tensor the original forward used for these token rows.
    """

    embedding = model_def.get_input_embeddings()
    if embedding is None:
        raise NotImplementedError(
            "Ricursive replay cannot rebuild `value_residual`: the input embedding is unavailable."
        )
    weight = getattr(embedding, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise NotImplementedError(
            "Ricursive replay cannot rebuild `value_residual`: the input embedding has no weight."
        )
    if weight.device.type == "meta":
        # Disk-offloaded embeddings keep meta placeholders until materialized.
        embedding = model_def.shell_module_materialize(
            target_submodule=embedding,
            device=target_device,
            module_path=model_def.get_input_embeddings_name(),
        )
        weight = getattr(embedding, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise NotImplementedError(
                "Ricursive replay cannot rebuild `value_residual`: the input embedding stayed meta."
            )

    ids = move_to(input_ids, device=get_device(embedding))
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.dtype != torch.long:
        ids = ids.long()
    with torch.no_grad():
        residual = embedding(ids)

    config = getattr(getattr(model_def, "model", None), "config", None)
    embed_scale = getattr(config, "embed_scale", None)
    if embed_scale is not None:
        residual = residual * embed_scale
    return move_to(residual, device=target_device)


def _align_replay_residual(residual, like):
    """Reshape the reconstructed residual onto the replayed activation layout."""

    if not torch.is_tensor(like):
        return residual
    target = tuple(like.shape)
    if len(target) == 2 and residual.dim() == 3 and residual.shape[0] == 1:
        # AWQ promotes a 2-D capture to `[1, tokens, hidden]` after the hook.
        target = (1, *target)
    if tuple(residual.shape) == target:
        return residual
    if residual.numel() == like.numel() and residual.shape[-1] == target[-1]:
        return residual.reshape(target)
    raise NotImplementedError(
        "Ricursive replay cannot align the value residual "
        f"{tuple(residual.shape)} with the replayed activation {tuple(like.shape)}."
    )


class RicursiveQModel(BaseQModel):
    """Ricursive Ripple: thin-and-deep Gemma-3N-like hybrid-attention model.

    The package owns Ripple's config, modeling and generation preparation.
    Checkpoint Python and trust flags never select the implementation.
    The module layout is Llama-like with four additions:

    * **PeriNorm** adds ``pre_feedforward_layernorm`` and
      ``post_feedforward_layernorm`` around the MLP, on top of the usual
      input/post-attention norms.
    * **Gated attention** adds ``g_proj``, a colwise projection of the same
      hidden states that feeds the sigmoid gate on the attention output.
    * **Per-head Q/K RMSNorm** adds ``q_norm`` / ``k_norm`` inside attention.
    * **Value residual** (``use_valres``) makes ``v_proj`` read a blend of the
      first layer's hidden states and the current ones, so ``v_proj`` is the one
      attention projection that does *not* share the q/k/g input tensor.

    Every fifth layer is ``full_attention`` (NoPE); the rest are
    ``sliding_attention``. That switch is runtime behaviour, so it does not
    change which weights are quantized.
    """

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        "gptqmodel.models.ports.ricursive.configuration_ricursive.RicursiveConfig",
        "gptqmodel.models.ports.ricursive.modeling_ricursive.RicursiveForCausalLM",
        tokenizer_class="gptqmodel.models.ports.ricursive.tokenization_ricursive.RicursiveTokenizer",
    )
    fusable = None  # The executor is unqualified for value residuals and MLP chunks.

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            # With `use_valres` `v_proj` reads
            # `lerp(value_residual, input_layernorm(h), ...)`: folding a scale
            # into this norm changes only the lerp's normalized half, which no
            # single v_proj weight scale can undo. The norm therefore may not
            # be a fold source (the effective tree lifts this without valres).
            "input_layernorm": ("input_layernorm:!:norm:nosrc",),
            # `value_res_lambda` is a direct parameter on the attention
            # container when value residuals are enabled.
            "self_attn:!": (
                "q_norm:!:norm",
                "k_norm:!:norm",
                # `q_proj`, `k_proj` and `g_proj` all read the input norm.
                # `g_proj` is a sigmoid gate applied to the attention output,
                # not `o_proj`'s input, so it may not be a fold source.
                # With `use_valres` `v_proj` reads
                # `lerp(value_residual, normed, sigmoid(value_res_lambda))`,
                # which is not the norm output; keep it in its own stage so it
                # is quantized without an input-norm fold. `v_proj -> o_proj`
                # stays a valid fold: the sigmoid gate is per channel.
                "q_proj:0:q:in=x",
                "k_proj:0:k:in=x",
                "g_proj:0:in=x:nosrc",
                "v_proj:1:v",
                "o_proj:2:o",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
            "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!:norm",),
            "mlp": ("gate_proj:0:gate:in=x", "up_proj:0:up:in=x", "down_proj:1:down"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!:norm",),
        },
    ]

    # Quantized projections whose output never reaches another quantized
    # projection's input unchanged: q/k feed the per-head norms and RoPE, g_proj
    # feeds the sigmoid gate. The planner may otherwise pick the last of them as
    # the "previous op" of the next stage (e.g. `k_proj -> v_proj` when g_proj
    # is absent), which is not a data-flow edge.
    _AWQ_NON_PRODUCERS = frozenset({"self_attn.q_proj", "self_attn.k_proj", "self_attn.g_proj"})

    def capture_first_layer_input_kwargs(self, args, kwargs, batch_device, layer_input_kwargs):
        """Persist the token rows that seed Ricursive's value residual.

        ``RicursiveModel.forward`` seeds ``value_residual`` from the input
        embeddings and passes it to each decoder layer positionally. The cached
        layer replay keeps only positional ``hidden_states``, so the residual
        would be lost and attention would read the current hidden state for
        ``v_proj``. The residual is exactly the (scaled) embedding of these
        token ids, so keep the small ids instead of a second hidden-state-sized
        tensor per calibration batch.
        """

        layer_input_kwargs = super().capture_first_layer_input_kwargs(
            args, kwargs, batch_device, layer_input_kwargs
        )
        if not getattr(getattr(self.model, "config", None), "use_valres", False):
            return layer_input_kwargs

        source = getattr(self, "_layer_type_replay_source", None)
        input_ids = source.get("input_ids") if isinstance(source, Mapping) else None
        # `inputs_embeds` overrides the token lookup in the native forward, so
        # only rebuild from ids when the model actually embedded those tokens.
        uses_inputs_embeds = (
            isinstance(source, Mapping) and source.get("inputs_embeds") is not None
        )
        if torch.is_tensor(input_ids) and not uses_inputs_embeds:
            layer_input_kwargs["input_ids"] = move_to(input_ids, device=batch_device)
            return layer_input_kwargs

        # Calibration supplied `inputs_embeds`: keep the already-computed
        # residual rather than silently replaying without it.
        residual = args[1] if len(args) > 1 else kwargs.get("value_residual")
        if torch.is_tensor(residual):
            layer_input_kwargs["value_residual"] = move_to(residual, device=batch_device)
        return layer_input_kwargs

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        """Restore the value residual for the cached decoder-layer replay."""

        additional_inputs = super().prepare_layer_replay_kwargs(
            layer, layer_input, additional_inputs, target_device
        )
        if not _uses_value_residual(self, layer):
            return additional_inputs

        captured = additional_inputs.get("value_residual")
        if torch.is_tensor(captured):
            additional_inputs["value_residual"] = move_to(captured, device=target_device)
            return additional_inputs

        input_ids = additional_inputs.pop("input_ids", None)
        if not torch.is_tensor(input_ids):
            raise NotImplementedError(
                "Ricursive calibration replay captured neither `input_ids` nor `value_residual`; "
                "replaying without it would feed `v_proj` the wrong hidden state."
            )
        residual = _reconstruct_value_residual(self, input_ids, target_device)
        hidden = layer_input[0] if layer_input else None
        additional_inputs["value_residual"] = _align_replay_residual(residual, hidden)
        return additional_inputs

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        """Rebuild the value residual for an AWQ attention-block replay."""

        x, module_kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        if not _uses_value_residual(self, module):
            return x, module_kwargs
        if torch.is_tensor(module_kwargs.get("value_residual")):
            return x, module_kwargs

        input_ids = module_kwargs.pop("input_ids", None)
        if not torch.is_tensor(input_ids):
            raise NotImplementedError(
                "Ricursive AWQ replay captured neither `input_ids` nor `value_residual` for "
                f"`{type(module).__name__}`; the scale search cannot read the wrong v_proj input."
            )
        residual = _reconstruct_value_residual(self, input_ids, x.device)
        module_kwargs["value_residual"] = _align_replay_residual(residual, x)
        return x, module_kwargs

    @classmethod
    def _resolve_effective_module_tree(cls, model, quantize_config, detector=None):
        tree = super()._resolve_effective_module_tree(model, quantize_config, detector=detector)
        config = getattr(model, "config", None)
        gated = getattr(config, "use_gated_attention", True)
        valres = getattr(config, "use_valres", True)
        if gated and valres:
            return tree
        tree = deepcopy(tree)
        layer = tree[-1]
        attention = layer["self_attn:!"]
        if not gated:
            attention = tuple(spec for spec in attention if not spec.startswith("g_proj:"))
        if not valres:
            # Without the value residual `v_proj` reads the input norm output
            # exactly like q/k/g, so the norm is a valid fold source for all of
            # them and `v_proj` joins their shared-input stage.
            layer["input_layernorm"] = ("input_layernorm:!:norm",)
            attention = tuple(
                "v_proj:0:v:in=x" if spec.startswith("v_proj:") else spec for spec in attention
            )
        layer["self_attn:!"] = attention
        return tree

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # The generic planner emits input_layernorm -> q/k/v(/g) (only without
        # the value residual, see `_resolve_effective_module_tree`),
        # v_proj -> o_proj (the sigmoid gate multiplies per channel, so it
        # commutes with a channel scale), pre_feedforward_layernorm -> gate/up
        # and up_proj -> down_proj. Drop the groups that are not neutral:
        # * a source among q/k/g is a stage-ordering artefact, not a producer;
        # * `ffn_clamp_threshold` clamps `up_proj`'s output before the product,
        #   so a channel scale on `up_proj` does not commute with the clamp.
        clamp = getattr(getattr(self.model, "config", None), "ffn_clamp_threshold", None)
        kept = []
        for node in super().awq_get_modules_for_scaling(module, input_feat, module_kwargs):
            prev_op = node.get("prev_op")
            source = next((name for name, child in module.named_modules() if child is prev_op), None)
            if source in self._AWQ_NON_PRODUCERS:
                continue
            if clamp and source == "mlp.up_proj":
                continue
            kept.append(node)
        return kept


__all__ = ["RicursiveQModel"]
