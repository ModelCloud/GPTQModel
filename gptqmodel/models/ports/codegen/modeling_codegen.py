# Copyright 2022 Salesforce authors, The EleutherAI, and HuggingFace Teams. All rights reserved.
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CodeGen2 TPU-v3 attention with current Transformers cache/generation APIs.

Adapted from Salesforce/codegen2-1B_P, revision
47f05cd3c1b357745fbead74202fc1efe87b6d25.
Four-partition checkpoints retain the native Transformers implementation.
"""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..inkling2_loop.conversion import CheckpointRename
from ..native.codegen.modeling_codegen import (
    CodeGenAttn as NativeCodeGenAttn,
)
from ..native.codegen.modeling_codegen import (
    CodeGenBlock as NativeCodeGenBlock,
)
from ..native.codegen.modeling_codegen import (
    CodeGenForCausalLM as NativeCodeGenForCausalLM,
)
from ..native.codegen.modeling_codegen import (
    CodeGenMLP,
    CodeGenRotaryEmbedding,
)
from ..native.codegen.modeling_codegen import (
    CodeGenModel as NativeCodeGenModel,
)
from ..native.codegen.modeling_codegen import (
    CodeGenModelBase as NativeCodeGenModelBase,
)
from ..runtime import (
    GradientCheckpointingLayer,
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)
from .configuration_codegen import CodeGenConfig


_CHECKPOINT_CONVERSION_MAPPING = [
    CheckpointRename(source_patterns=r"\.attn\.qkv_proj\.", target_patterns=r".self_attn.fused_qkv."),
    CheckpointRename(source_patterns=r"\.attn\.out_proj\.", target_patterns=r".self_attn.out."),
    CheckpointRename(source_patterns=r"\.mlp\.fc_in\.", target_patterns=r".mlp.up."),
    CheckpointRename(source_patterns=r"\.mlp\.fc_out\.", target_patterns=r".mlp.down."),
    CheckpointRename(source_patterns=r"\.ln_1\.", target_patterns=r".input_layernorm."),
    CheckpointRename(source_patterns=r"\.wte\.", target_patterns=r".token_embedding."),
    CheckpointRename(source_patterns=r"\.ln_f\.", target_patterns=r".final_layernorm."),
]
if get_checkpoint_conversion_mapping("codegen") is None:
    register_checkpoint_conversion_mapping("codegen", _CHECKPOINT_CONVERSION_MAPPING)


class CodeGen2Attn(NativeCodeGenAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        # TPU-v3 stores fused [Q, V, K] rows across eight model-parallel shards.
        self.mp_num = 8


class CodeGen2Block(NativeCodeGenBlock):
    def __init__(self, config, layer_idx):
        # Inherit native parallel-residual forward and checkpointing machinery.
        GradientCheckpointingLayer.__init__(self)
        self.input_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.self_attn = CodeGen2Attn(config, layer_idx)
        self.mlp = CodeGenMLP(config.n_inner if config.n_inner is not None else 4 * config.n_embd, config)


class CodeGen2Model(NativeCodeGenModel):
    no_split_modules = ["CodeGen2Block"]

    def __init__(self, config):
        NativeCodeGenModelBase.__init__(self, config)
        self.embed_dim = config.n_embd
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(config.vocab, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(CodeGen2Block(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.rotary_emb = CodeGenRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class CodeGenForCausalLM(NativeCodeGenForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = CodeGenConfig
    no_split_modules = ["CodeGenBlock", "CodeGen2Block"]
    # Original checkpoints persist this deterministic triangular buffer. Current
    # Transformers regenerates the causal mask from positions and cache state.
    _keys_to_ignore_on_load_unexpected = [r"transformer\.h\.\d+\.attn\.causal_mask"]

    def __init__(self, config):
        config.validate_layout()
        NativeCodeGenModelBase.__init__(self, config)
        model_class = CodeGen2Model if config.qkv_partitions == 8 else NativeCodeGenModel
        self.transformer = model_class(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab)
        self.post_init()

    def _reset_rotary_positions(self):
        # These nonpersistent buffers are derived state, not learned weights.
        # Recompute from an explicit FP32 base: .float() cannot recover values
        # rounded by .half()/.bfloat16() or a low-default-dtype construction.
        rotary = self.transformer.rotary_emb
        target = rotary.embed_positions.device
        device = "meta" if target.type == "meta" else "cpu"
        dim = rotary.pos_embd_dim
        inverse = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        angles = torch.arange(rotary.max_positions, dtype=torch.float32, device=device)[:, None] * inverse
        rotary.embed_positions = torch.cat((angles.sin(), angles.cos()), dim=-1).to(target)

    def initialize_weights(self):
        # HF also calls this after materializing missing nonpersistent buffers
        # from meta during from_pretrained. Leave every trained tensor to HF.
        super().initialize_weights()
        self._reset_rotary_positions()

    def _apply(self, fn, recurse=True):
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            # Preserve the table even if a conversion fails partway through;
            # a subsequent dtype/device retry must not reuse rounded phases.
            self._reset_rotary_positions()
