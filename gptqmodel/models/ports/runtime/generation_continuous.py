# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Continuous-batching entry points for the package generation mixin.

The package owns the standard ``generate`` decode loop. Framework continuous
batching is still the serving manager, so these methods resolve the framework
``ContinuousMixin`` lazily only when a continuous-batching entry point is
actually called. ``runtime.generation`` still imports the framework
``ContinuousBatchingConfig`` base for the compatibility subclass.
"""

from __future__ import annotations

import torch

from .generation_config import GenerationConfig


def _framework_continuous_mixin():
    from transformers.generation.continuous_batching import ContinuousMixin as FrameworkContinuousMixin

    return FrameworkContinuousMixin


class ContinuousMixin:
    """Delegating adapter around the framework continuous-batching manager."""

    generation_config: GenerationConfig

    @torch.no_grad()
    def init_continuous_batching(
        self,
        generation_config: GenerationConfig | None = None,
        continuous_batching_config=None,
        workload_hints=None,
    ):
        return _framework_continuous_mixin().init_continuous_batching(
            self,
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
            workload_hints=workload_hints,
        )

    def destroy_cached_continuous_batching_manager(self) -> None:
        _framework_continuous_mixin().destroy_cached_continuous_batching_manager(self)

    def continuous_batching_context_manager(
        self,
        generation_config: GenerationConfig | None = None,
        block: bool = True,
        timeout: float | None = None,
        continuous_batching_config=None,
        persistent_manager: bool = False,
        warmup: bool = True,
        workload_hints=None,
    ):
        return _framework_continuous_mixin().continuous_batching_context_manager(
            self,
            generation_config=generation_config,
            block=block,
            timeout=timeout,
            continuous_batching_config=continuous_batching_config,
            persistent_manager=persistent_manager,
            warmup=warmup,
            workload_hints=workload_hints,
        )

    @torch.no_grad()
    def generate_batch(
        self,
        inputs,
        generation_config: GenerationConfig | None = None,
        continuous_batching_config=None,
        record_timestamps: bool = False,
        progress_bar: bool = False,
        persistent_manager: bool = False,
        warmup: bool = True,
        **kwargs,
    ):
        return _framework_continuous_mixin().generate_batch(
            self,
            inputs=inputs,
            generation_config=generation_config,
            continuous_batching_config=continuous_batching_config,
            record_timestamps=record_timestamps,
            progress_bar=progress_bar,
            persistent_manager=persistent_manager,
            warmup=warmup,
            **kwargs,
        )


__all__ = ["ContinuousMixin"]
