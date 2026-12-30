# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json


TINY = {
    "projection_dim": 32,
    "text_config": {"hidden_size": 32, "num_hidden_layers": 1, "intermediate_size": 64, "num_attention_heads": 4,
                    "max_position_embeddings": 8, "vocab_size": 64, "eos_token_id": 2},
    "vision_config": {"hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4,
                      "image_size": 64, "patch_size": 8},
}
TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def write_clip_tokenizer(source):
    vocab = {"!": 0, "a</w>": 1, "b</w>": 2, "<|startoftext|>": 62, "<|endoftext|>": 63}
    vocab.update({f"token{i}": i for i in range(3, 62)})
    (source / "vocab.json").write_text(json.dumps(vocab))
    (source / "merges.txt").write_text("#version: 0.2\n")
    (source / "tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "CLIPTokenizer", "pad_token": "!", "model_max_length": 8}
    ))
