# SPDX-License-Identifier: Apache-2.0
"""Names in the Tencent Hy4 safetensors index and in the package-owned model."""

from ..inkling2_loop.conversion import CheckpointRename


def checkpoint_mapping(*, multimodal=True):
    names = {}
    if multimodal:
        names.update({
            r"^vit\.layers\.(\d+)\.input_layernorm\.": r"model.vision_tower.layers.\1.layer_norm1.",
            r"^vit\.layers\.(\d+)\.post_attention_layernorm\.": r"model.vision_tower.layers.\1.layer_norm2.",
            r"^vit\.": "model.vision_tower.",
        })
        for owner in ("layers", "norm", "embed_tokens", "hc_head"):
            names[rf"^model\.{owner}\."] = f"model.language_model.{owner}."
    for src, dst in (("hc_attn_layer", "attn_hc"), ("hc_mlp_layer", "ffn_hc")):
        for field in ("fn", "base", "scale"):
            names[rf"\.hc_pre\.{src}\.hc_{field}$"] = f".{dst}.{field}"
            names[rf"\.{src}\.hc_pre\.hc_{field}$"] = f".{dst}.{field}"
    for field in ("fn", "base", "scale"):
        names[rf"\.hc_head\.hc_pre\.hc_head_{field}$"] = f".hc_head.hc_{field}"
        names[rf"\.hc_head\.hc_head_{field}$"] = f".hc_head.hc_{field}"
    names.update(
        {
            r"\.learnable_sink_param$": ".sinks",
            r"\.linear_gate\.": ".gate_proj.",
            r"\.mlp\.dense_h_to_4h\.": ".mlp.fc1.",
            r"\.mlp\.dense_4h_to_h\.": ".mlp.fc2.",
            r"\.perceive\.image_newline$": ".patch_merger.image_newline",
            r"\.perceive\.norm\.": ".patch_merger.before_rms.",
            r"\.perceive\.proj\.0\.": ".patch_merger.proj_conv.",
            r"\.perceive\.proj\.2\.": ".patch_merger.proj_out.",
        }
    )
    return [CheckpointRename(source_patterns=source, target_patterns=dest) for source, dest in names.items()]
