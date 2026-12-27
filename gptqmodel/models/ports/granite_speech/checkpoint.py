# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Translate released Granite Speech tensor owners at the checkpoint boundary."""

_ENCODER_ALIASES = {
    "ff1": "mlp_before", "ff2": "mlp", "pre_norm": "norm", "attn": "self_attn",
    "up_proj": "up", "down_proj": "down", "to_q": "q", "to_kv": "kv",
    "to_out": "out", "rel_pos_emb": "relative_embedding",
}
_PROJECTOR_ALIASES = {
    "attention.attention.query": "self_attn.q",
    "attention.attention.key": "self_attn.k",
    "attention.attention.value": "self_attn.v",
    "attention.output.dense": "self_attn.out",
    "attention.output.LayerNorm": "self_attn.norm",
    "crossattention.attention.query": "cross_attn.q",
    "crossattention.attention.key": "cross_attn.k",
    "crossattention.attention.value": "cross_attn.v",
    "crossattention.output.dense": "cross_attn.out",
    "crossattention.output.LayerNorm": "cross_attn.norm",
    "intermediate_query.dense": "mlp.up",
    "output_query.dense": "mlp.down",
    "output_query.LayerNorm": "mlp.norm",
}


def checkpoint_key(key):
    if key.startswith(("encoder.", "projector.", "language_model.")):
        key = "model." + key
    if key.startswith("model.encoder."):
        key = "model.audio_tower." + key.removeprefix("model.encoder.")
        prefix, _, name = key.rpartition(".")
        owner = prefix.removeprefix("model.audio_tower.")
        top = {"out": "ctc", "out_mid": "ctc_feedback"}.get(owner)
        if top is not None:
            return f"model.audio_tower.{top}.{name}"
        parts = prefix.replace("depth_conv.conv", "depth_conv").split(".")
        return ".".join([*(_ENCODER_ALIASES.get(part, part) for part in parts), name])
    if key.startswith("model.projector.qformer."):
        owner, _, slot = key.removeprefix("model.projector.qformer.").rpartition(".")
        if owner == "layernorm":
            return f"model.projector.query_norm.{slot}"
        if owner.startswith("encoder.layer."):
            index, _, path = owner.removeprefix("encoder.layer.").partition(".")
            return f"model.projector.layers.{index}.{_PROJECTOR_ALIASES[path]}.{slot}"
    if key.startswith("model.language_model."):
        decoder = key.removeprefix("model.language_model.").removeprefix("model.").removeprefix("model.")
        if decoder.startswith("lm_head."):
            return decoder
        key = "model.language_model." + decoder
    aliases = {
        "embed_tokens": "token_embedding",
        "q_proj": "q",
        "k_proj": "k",
        "v_proj": "v",
        "o_proj": "out",
        "gate_proj": "gate",
        "up_proj": "up",
        "down_proj": "down",
    }
    parts = [aliases.get(part, part) for part in key.split(".")]
    if len(parts) >= 3 and parts[-3] == "self_attn" and parts[-2] in ("q", "v") and key.startswith("model.language_model."):
        parts.insert(-1, "base_layer")
    return ".".join(parts)


def load_speech_adapter(model, directory):
    """Install the release's separate LoRA matrices in the speech projections."""
    import json
    from pathlib import Path

    from torch import nn

    from gptqmodel.weight_loader import safe_open

    root = Path(directory)
    config = model.config
    settings = json.loads((root / "adapter_config.json").read_text())
    if (
        settings["r"] != config.adapter_rank or settings["lora_alpha"] != config.adapter_alpha
        or set(settings["target_modules"]) != {"q_proj", "v_proj"}
        or settings.get("rank_pattern") or settings.get("alpha_pattern") or settings.get("use_dora")
    ):
        raise ValueError("Granite Speech adapter metadata does not match the decoder")
    owners = {}
    for index, layer in enumerate(model.model.language_model.layers):
        for source, projection in (("q_proj", layer.self_attn.q), ("v_proj", layer.self_attn.v)):
            prefix = f"language_model.model.layers.{index}.self_attn.{source}"
            owners[f"{prefix}.lora_A.weight"] = projection.lora_a
            owners[f"{prefix}.lora_B.weight"] = projection.lora_b
    with safe_open(root / "adapter_model.safetensors", framework="pt") as archive:
        if set(archive.keys()) != owners.keys():
            raise ValueError("Granite Speech adapter does not supply the expected query and value matrices")
        for name, owner in owners.items():
            tensor = archive.get_tensor(name)
            if tensor.shape != owner.weight.shape:
                raise ValueError(f"Unexpected Granite Speech adapter tensor shape for {name}")
            device = "cpu" if owner.weight.is_meta else owner.weight.device
            owner.weight = nn.Parameter(tensor.to(device=device, dtype=owner.weight.dtype), requires_grad=False)
    config.speech_adapter_embedded = True
