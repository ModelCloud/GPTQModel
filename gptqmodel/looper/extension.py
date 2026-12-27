# SPDX-License-Identifier: Apache-2.0
"""Synchronous execution-boundary extensions, independent of persistence.

Boundary objects are borrowed for the duration of on_boundary only. An
extension must quiesce before treating results as complete. Retaining a
boundary or using it from a worker thread is an error. No tensor serialization
or checkpoint format belongs in this module.
"""

from concurrent.futures import Future, wait
from dataclasses import dataclass
from threading import get_ident
from typing import Protocol


@dataclass(frozen=True)
class LoopStep:
    """An execution identity, separate from transformer-layer indices."""

    kind: str
    index: int
    name: str


@dataclass(frozen=True)
class LoopPlan:
    steps: tuple[LoopStep, ...]

    def __post_init__(self):
        if type(self.steps) is not tuple or len(set(self.steps)) != len(self.steps):
            raise ValueError(
                "execution plan requires an immutable sequence of unique steps"
            )

    def after(self, step):
        return self.steps.index(step) + 1


class LoopExecution(Protocol):
    """Placement identity and scheduler continuation owned by the looper."""

    def execution_device_pools(self) -> dict[str, list[str]]: ...

    def execution_state_dict(self) -> dict: ...

    def load_execution_state_dict(self, state: dict) -> None: ...


@dataclass(frozen=True)
class LoopContext:
    plan: LoopPlan
    model: object
    processors: tuple
    shared_state: dict
    execution: LoopExecution | None = None


class LoopBoundary:
    def __init__(self, step: LoopStep, futures: tuple[Future, ...], pending=None):
        self.step = step
        # Modules of the running layer that are processed but not finalized yet
        # (subset steps only), keyed by full module name.
        self.pending = pending or {}
        self._futures = futures
        self._owner = get_ident()
        self._active = True

    def quiesce(self) -> tuple[object, ...]:
        """Drain all preceding finalizers, then return results or raise.

        Waiting for every future before raising prevents one failed worker
        from leaving other workers mutating state during recovery.
        """
        if get_ident() != self._owner:
            raise RuntimeError("Loop boundaries belong to the orchestration thread")
        if not self._active:
            raise RuntimeError("Loop boundary is no longer active")
        if self._futures:
            wait(self._futures)
        return tuple(future.result() for future in self._futures)


class LoopExtension(Protocol):
    def on_boundary(self, boundary: LoopBoundary) -> None:
        """Observe a step before the next step can mutate continuation state."""
        ...


class LoopExtensions:
    """Own extension dispatch and outstanding work on the coordinator thread."""

    def __init__(self, extensions=()):
        self._extensions = tuple(extensions)
        self._pending: list[Future] = []

    def __bool__(self):
        return bool(self._extensions)

    def start(self, context: LoopContext) -> int:
        """Let extensions install continuation before any planned step runs."""
        cursors = []
        for extension in self._extensions:
            callback = getattr(extension, "on_start", None)
            if callback is not None:
                cursor = callback(context)
                if cursor is not None:
                    if type(cursor) is not int or not 0 <= cursor <= len(
                        context.plan.steps
                    ):
                        raise ValueError(
                            "extension returned an invalid execution cursor"
                        )
                    cursors.append(cursor)
        if len(set(cursors)) > 1:
            raise ValueError("extensions returned conflicting execution cursors")
        return cursors[0] if cursors else 0

    @property
    def subset_steps(self) -> bool:
        """Whether an extension needs one planned step per module subset."""
        return any(getattr(e, "subset_steps", False) for e in self._extensions)

    @property
    def module_results(self):
        """The extension that stores per-module results, or None."""
        return next(
            (e for e in self._extensions if hasattr(e, "restored_result")), None
        )

    def publish(self, step: LoopStep, futures=(), pending=None) -> None:
        if not self:
            return
        self._pending.extend(futures)
        boundary = LoopBoundary(step, tuple(self._pending), pending)
        try:
            for extension in self._extensions:
                extension.on_boundary(boundary)
        finally:
            boundary._active = False
        # Retain failures/cancellations until quiesce surfaces them. Successful
        # completed futures no longer need to be held across later boundaries.
        self._pending = [
            future
            for future in self._pending
            if not future.done() or future.cancelled() or future.exception() is not None
        ]
