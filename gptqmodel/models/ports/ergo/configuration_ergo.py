
from ..configuration import ModelingConfig


# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


class ErgoConfig(ModelingConfig):
    model_type = "ergo"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self, vocab_size=262144, hidden_size=8192, num_hidden_layers=64,
        num_attention_heads=64, num_key_value_heads=8, first_dense_intermediate_size=32768,
        num_dense_blocks=1, moe_intermediate_size=4096, shared_intermediate_size=8192,
        num_experts=256, num_experts_per_tok=8, moe_routed_scaling_factor=8**0.5,
        head_dim=None, max_position_embeddings=524288, initializer_range=0.02, rms_norm_eps=1e-12,
        use_cache=True, rope_parameters=None, sliding_window=512, global_attention_every_n_layers=4,
        global_attention_scale=None, layer_types=None, mlp_layer_types=None,
        pad_token_id=0, eos_token_id=1, bos_token_id=2, tie_word_embeddings=False, expert_format="dense", **kwargs,
    ):
        quantization = kwargs.get("quantization_config")
        if isinstance(quantization, dict) and quantization.get("quant_method") == "mxfp4":
            # Only the routed expert matrices in the Amazon release use MXFP4.
            kwargs.pop("quantization_config")
            expert_format = "mxfp4"
        if expert_format not in ("dense", "mxfp4"):
            raise ValueError("Ergo expert_format must be dense or mxfp4")
        self.expert_format = expert_format
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        # Ergo reuses gemma3's rotary embedding, which reads ``config.head_dim`` directly.
        # Normalize it here (matching ErgoAttention) so the config always exposes it.
        self.head_dim = head_dim or hidden_size // num_attention_heads
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.num_dense_blocks = num_dense_blocks
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_parameters = rope_parameters or {
            "sliding_attention": {"rope_type": "default", "rope_theta": kwargs.pop("rope_theta", 1000000.0)},
            "full_attention": None,
        }
        self.sliding_window = sliding_window
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.global_attention_scale = global_attention_scale
        self.layer_types = layer_types if layer_types is not None else [
            "full_attention" if (i + 1) % global_attention_every_n_layers == 0 else "sliding_attention"
            for i in range(num_hidden_layers)
        ]
        self.mlp_layer_types = mlp_layer_types if mlp_layer_types is not None else [
            "dense" if i < num_dense_blocks else "sparse" for i in range(num_hidden_layers)
        ]
        super().__init__(tie_word_embeddings=tie_word_embeddings, pad_token_id=pad_token_id,
                         eos_token_id=eos_token_id, bos_token_id=bos_token_id, **kwargs)
