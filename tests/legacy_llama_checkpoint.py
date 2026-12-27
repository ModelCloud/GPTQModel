# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Write the published Llama names used by pre-canonical GPTQ checkpoints."""

from safetensors.torch import load_file, save_file


def write_legacy_llama_weights(source, destination):
    names = {
        "token_embedding": "embed_tokens",
        "q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj",
        "gate": "gate_proj", "up": "up_proj", "down": "down_proj",
    }
    state = load_file(source)
    legacy = {".".join(names.get(part, part) for part in key.split(".")): tensor for key, tensor in state.items()}
    assert len(legacy) == len(state)
    assert "model.layers.0.self_attn.q_proj.qweight" in legacy
    save_file(legacy, destination, metadata={"format": "pt"})
