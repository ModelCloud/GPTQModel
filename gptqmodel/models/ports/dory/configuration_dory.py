# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel_torch.dory import dory_layer_visits, dory_layout

from ..configuration import ModelingConfig


class DoryConfig(ModelingConfig):
    model_type = "dory"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self, vocab_size=131072, hidden_size=2560, intermediate_size=7168,
        num_hidden_layers=36, num_attention_heads=16, num_key_value_heads=4,
        head_dim=256, hidden_act="silu", max_position_embeddings=8192,
        initializer_range=0.0177, use_cache=True, rope_parameters=None,
        attention_bias=False, attention_dropout=0.0, mlp_bias=False, sliding_window=1024,
        layer_types=None, ngpt_alpha_init=0.05, n_input_layers=8,
        n_recurrent_layers=None, n_output_layers=8, n_recurrent_loops=2,
        recurrent_kv_cache_mode="per_loop", tie_word_embeddings=False, pad_token_id=None,
        bos_token_id=None, eos_token_id=None, **kwargs,
    ):
        if n_recurrent_layers is None:
            n_recurrent_layers = num_hidden_layers - n_input_layers - n_output_layers
        layer_types, num_hidden_layers, n_input_layers, n_recurrent_layers, n_output_layers = dory_layout(
            layer_types, num_hidden_layers, n_input_layers, n_recurrent_layers, n_output_layers,
        )
        if n_recurrent_loops < 1 or recurrent_kv_cache_mode not in ("last_loop", "per_loop"):
            raise ValueError("Invalid Dory loop count or cache mode")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.rope_parameters = rope_parameters or {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 10000000.0},
        }
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.sliding_window = sliding_window
        self.layer_types = layer_types if layer_types is not None else [
            "full_attention" if i % 4 == 3 else "sliding_attention" for i in range(num_hidden_layers)
        ]
        self.ngpt_alpha_init = ngpt_alpha_init
        self.n_input_layers = n_input_layers
        self.n_recurrent_layers = n_recurrent_layers
        self.n_output_layers = n_output_layers
        self.n_recurrent_loops = n_recurrent_loops
        self.recurrent_kv_cache_mode = recurrent_kv_cache_mode
        super().__init__(tie_word_embeddings=tie_word_embeddings, pad_token_id=pad_token_id,
                         bos_token_id=bos_token_id, eos_token_id=eos_token_id, **kwargs)

    def layer_visits(self):
        """Yield the physical layer, its cache slot, and whether this visit commits K/V."""
        return dory_layer_visits(
            self.n_input_layers, self.n_recurrent_layers, self.num_hidden_layers, self.n_recurrent_loops,
            self.recurrent_kv_cache_mode == "per_loop",
        )
