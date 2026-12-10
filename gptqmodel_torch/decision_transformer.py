# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed GPT-2 trajectory scoring for Decision Transformer checkpoints."""

from dataclasses import dataclass

import torch
from torch import nn

from .dimensions import StandaloneConfigBoundary
from .checkpoint import CheckpointIndexView
from .gpt2 import _normalize_conv1d_checkpoint, StandaloneGPT2
from .model_config import _positive_int


@dataclass
class DecisionTrajectory:
    state_preds: torch.Tensor
    action_preds: torch.Tensor
    return_preds: torch.Tensor
    last_hidden_state: torch.Tensor


class _TrajectoryEncoder(StandaloneGPT2):
    backbone_only = True


class StandaloneDecisionTransformer(nn.Module, metaclass=StandaloneConfigBoundary):
    calibration_embedding_key = "embed_timestep.weight"

    def __init__(self, config):
        super().__init__()
        if config.get("architectures") not in (None, [], ["DecisionTransformerModel"]):
            raise ValueError("Expected a DecisionTransformerModel checkpoint")
        self.config = {
            "hidden_size": 128, "state_dim": 17, "act_dim": 4, "max_ep_len": 4096,
            "action_tanh": True, "vocab": 1, "n_positions": 1024, "layers_hidden": 3,
            "attention_heads": 1, "activation_function": "relu", **config,
        }
        settings = self.config
        for field in ("hidden_size", "state_dim", "act_dim", "max_ep_len"):
            _positive_int(settings[field], field)
        if type(settings["action_tanh"]) is not bool:
            raise ValueError("action_tanh must be a boolean")
        width, state_dim, action_dim = settings["hidden_size"], settings["state_dim"], settings["act_dim"]
        encoder = _TrajectoryEncoder({
            **settings, "model_type": "gpt2", "architectures": None, "n_embd": width, "tie_word_embeddings": False,
        })
        self.encoder = encoder.transformer
        self._encode = encoder.forward
        self.embed_timestep = nn.Embedding(settings["max_ep_len"], width)
        self.embed_return = nn.Linear(1, width)
        self.embed_state = nn.Linear(state_dim, width)
        self.embed_action = nn.Linear(action_dim, width)
        self.embed_ln = nn.LayerNorm(width)
        self.predict_state = nn.Linear(width, state_dim)
        self.predict_action = nn.Sequential(nn.Linear(width, action_dim))
        if settings["action_tanh"]:
            self.predict_action.append(nn.Tanh())
        self.predict_return = nn.Linear(width, 1)
        self.eval()

    @property
    def calibration_decoder(self):
        return self._encode.__self__

    def trajectory_embeddings(self, states, actions, returns_to_go, timesteps, attention_mask):
        if timesteps.ndim != 2 or not timesteps.numel() or timesteps.dtype not in (torch.int32, torch.int64):
            raise ValueError("timesteps must be a nonempty [batch, steps] integer tensor")
        if (states.shape != (*timesteps.shape, self.config["state_dim"])
                or actions.shape != (*timesteps.shape, self.config["act_dim"])
                or returns_to_go.shape != (*timesteps.shape, 1)):
            raise ValueError("Trajectory states, actions and returns must match the timestep batch and sequence")
        if attention_mask is not None and (
            attention_mask.shape != timesteps.shape or not ((attention_mask == 0) | (attention_mask == 1)).all()
        ):
            raise ValueError("attention_mask must contain a binary value for every timestep")
        time = self.embed_timestep(timesteps)
        values = (self.embed_return(returns_to_go.to(time)), self.embed_state(states.to(time)),
                  self.embed_action(actions.to(time)))
        hidden = self.embed_ln(torch.stack(values, dim=2).flatten(1, 2) + time.repeat_interleave(3, dim=1))
        mask = attention_mask.repeat_interleave(3, dim=1) if attention_mask is not None else None
        return hidden, mask

    def forward(self, states, actions, rewards=None, returns_to_go=None, timesteps=None, attention_mask=None, *, return_dict=None):
        if returns_to_go is None or timesteps is None:
            raise ValueError("Decision Transformer requires returns_to_go and timesteps")
        hidden, mask = self.trajectory_embeddings(states, actions, returns_to_go, timesteps, attention_mask)
        positions = torch.zeros((1, hidden.size(1)), dtype=torch.long, device=hidden.device)
        encoded = self._encode(inputs_embeds=hidden, position_ids=positions, attention_mask=mask).last_hidden_state
        state_context = encoded[:, 1::3]
        action_context = encoded[:, 2::3]
        outputs = (self.predict_state(action_context), self.predict_action(state_context), self.predict_return(action_context))
        structured = self.config.get("return_dict", True) if return_dict is None else return_dict
        return DecisionTrajectory(*outputs, encoded) if structured else outputs

    def normalize_checkpoint_index(self, index):
        layers = len(self.encoder.h)
        refs = _normalize_conv1d_checkpoint(index, "encoder", layers).refs
        # Early publisher archives stored the fixed causal mask as a persistent buffer.
        for layer in range(layers):
            root = f"encoder.h.{layer}.attn"
            mask = refs.pop(f"{root}.bias", None)
            if mask is not None:
                actual = mask.load()
                size = self.config["n_positions"]
                if (actual.shape != (1, 1, size, size) or actual.dtype not in (torch.bool, torch.uint8)
                        or not torch.equal(actual[0, 0], torch.ones((size, size), dtype=actual.dtype).tril())):
                    raise ValueError(f"Unexpected legacy causal mask at {root}.bias")
            sentinel = refs.pop(f"{root}.masked_bias", None)
            if sentinel is not None and (sentinel.shape or sentinel.load().item() != -10000.0):
                raise ValueError(f"Unexpected legacy mask sentinel at {root}.masked_bias")
        return CheckpointIndexView(refs)
