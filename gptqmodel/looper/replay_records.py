# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""One owner for the capture-to-replay record identity.

A looped decoder executes the same physical layer several times per forward.
The capture-to-replay handoff used to be a set of parallel per-layer lists plus
private keyword arguments and positional counters, so every participant
reconstructed the ``(batch, physical layer, visit)`` association on its own.
That distributed association is what allowed a replay submission order, a
private batch index or a per-layer counter to pair a final residual bank with
the wrong batch.

This module gives one capture run a single owner for those records. Each
record carries an immutable :class:`ReplayRecordIdentity` together with the
hidden input, replay kwargs, mask, positions and architecture-owned positional
state for exactly one invocation. Scheduling carries the record itself, so a
replay of a subset refers to the same identity and the final-layer producer and
the head consumer read the same object.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch

from ..utils.inspect import get_supported_kwargs


class ReplayRecordError(RuntimeError):
    """Base error for replay-record ownership violations."""


class ReplayRecordReleasedError(ReplayRecordError):
    """The capture run that owned a record has released its state."""


class MissingReplayRecordStateError(ReplayRecordError):
    """A consumer required architecture state the producer never recorded."""


class AmbiguousReplayRecordOwnerError(ReplayRecordError):
    """A plain-list consumer cannot be attributed to one live capture run."""


@dataclass(frozen=True, order=True)
class ReplayRecordIdentity:
    """Immutable identity of one captured layer invocation.

    ``run`` namespaces one capture run, ``calibration_batch`` is the position
    of the sample in the calibration dataset, ``physical_layer`` is the index
    of the reused decoder layer and ``visit`` is the zero-based invocation of
    that layer inside the batch's forward.
    """

    run: int
    calibration_batch: int
    physical_layer: int
    visit: int


@dataclass
class ReplayRecord:
    """Everything one captured invocation hands to replay and its consumers."""

    identity: ReplayRecordIdentity
    hidden_inputs: List[torch.Tensor]
    layer_input_kwargs: Dict[str, Any]
    position_ids: Optional[torch.Tensor]
    attention_mask: Optional[torch.Tensor]
    # Architecture-owned positional state (for example Inkling 2's residual
    # bank and loop messages). The definition writes and reads it through its
    # replay hooks; the owner only transports it.
    positional_state: Dict[str, Any] = field(default_factory=dict)
    # State a definition needs after the final decoder layer, such as the
    # residual bank the head transform consumes. Keyed by architecture name.
    head_state: Dict[str, Any] = field(default_factory=dict)
    _released: bool = False

    @property
    def run(self) -> int:
        return self.identity.run

    @property
    def calibration_batch(self) -> int:
        return self.identity.calibration_batch

    @property
    def physical_layer(self) -> int:
        return self.identity.physical_layer

    @property
    def visit(self) -> int:
        return self.identity.visit

    @property
    def released(self) -> bool:
        return self._released

    def set_positional_state(self, key: str, value: Any) -> None:
        """Attach architecture-owned positional state to this invocation."""

        self._require_live()
        self.positional_state[key] = value

    def set_head_state(self, key: str, value: Any) -> None:
        """Attach state a downstream head consumer needs for this invocation."""

        self._require_live()
        self.head_state[key] = value

    def require_head_state(self, key: str) -> Any:
        """Return required head state or raise before a head is calibrated."""

        self._require_live()
        if key not in self.head_state:
            raise MissingReplayRecordStateError(
                "Replay record "
                f"{self.identity} is missing required head state `{key}`; "
                "replay the producer that owns this identity before preparing "
                "the head inputs."
            )
        return self.head_state[key]

    def release(self) -> None:
        """Drop every payload and head tensor; the identity stays inspectable."""

        if self._released:
            return
        self.release_payload()
        self.head_state = {}
        self._released = True

    def release_payload(self) -> None:
        """Drop activation tensors after the last replay consumer.

        Architecture head state survives: the final decoder layer is normally
        the last *activation* consumer, while the head stage runs after it.
        The run owner clears the head state when the whole run is released.
        """

        self.hidden_inputs = []
        self.layer_input_kwargs = {}
        self.position_ids = None
        self.attention_mask = None
        self.positional_state = {}

    def _require_live(self) -> None:
        if self._released:
            raise ReplayRecordReleasedError(
                f"Replay record {self.identity} belongs to a released capture run."
            )


class ReplayRecordSequence(Sequence[Any]):
    """A list-like view over one payload field of a layer's records.

    Existing processors index ``cache.layer_inputs[batch]`` and friends, so the
    view preserves that contract while ``record_at(batch)`` exposes the
    identity and architecture state for the same slot.
    """

    __slots__ = ("_records", "_field", "_owner")

    def __init__(
        self,
        records: Sequence[ReplayRecord],
        field: str,
        owner: Optional["ReplayRecordOwner"] = None,
    ) -> None:
        self._records: Tuple[ReplayRecord, ...] = tuple(records)
        self._field = field
        self._owner = owner

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._payload(record) for record in self._records[index]]
        return self._payload(self._records[index])

    def __setitem__(self, index: int, value: Any) -> None:
        record = self._records[index]
        record._require_live()
        if self._field == "hidden_inputs":
            record.hidden_inputs = value
        elif self._field == "layer_input_kwargs":
            record.layer_input_kwargs = value
        elif self._field == "position_ids":
            record.position_ids = value
        elif self._field == "attention_mask":
            record.attention_mask = value
        else:  # pragma: no cover - every view is constructed with a known field
            raise ReplayRecordError(f"unknown replay-record field `{self._field}`")

    def __iter__(self) -> Iterator[Any]:
        for record in self._records:
            yield self._payload(record)

    def __bool__(self) -> bool:
        return bool(self._records)

    def _payload(self, record: ReplayRecord) -> Any:
        if self._field == "hidden_inputs":
            return record.hidden_inputs
        if self._field == "layer_input_kwargs":
            return record.layer_input_kwargs
        if self._field == "position_ids":
            return record.position_ids
        if self._field == "attention_mask":
            return record.attention_mask
        raise ReplayRecordError(f"unknown replay-record field `{self._field}`")  # pragma: no cover

    def record_at(self, index: int) -> ReplayRecord:
        """Return the record backing one batch index."""

        return self._records[index]

    @property
    def field(self) -> str:
        """Return the record attribute this view exposes."""

        return self._field

    @property
    def identities(self) -> Tuple[ReplayRecordIdentity, ...]:
        """Return the identity of every record in view order."""

        return tuple(record.identity for record in self._records)

    @property
    def records(self) -> Tuple[ReplayRecord, ...]:
        return self._records

    @property
    def owner(self) -> Optional["ReplayRecordOwner"]:
        return self._owner

    def release_batch(self, index: int) -> None:
        """Drop one batch's payload after its final consumer."""

        self._records[index].release_payload()

    def release(self) -> None:
        for record in self._records:
            record.release_payload()


_RUN_LOCK = threading.Lock()
_RUN_COUNTER = 0
_RESERVED_RUNS: set[int] = set()


def _mint_run_id() -> int:
    """Mint a process-unique run id that never reuses an explicit id."""

    global _RUN_COUNTER
    with _RUN_LOCK:
        while True:
            _RUN_COUNTER += 1
            if _RUN_COUNTER not in _RESERVED_RUNS:
                _RESERVED_RUNS.add(_RUN_COUNTER)
                return _RUN_COUNTER


def _reserve_run_id(run: int) -> int:
    """Reserve an explicit run id and advance the default sequence past it.

    Continuation restore legitimately rebuilds an owner with the id of the
    capture it is restoring, so an already-reserved id is accepted. What must
    never happen is a *later default* owner minting that same id and producing
    colliding record identities.
    """

    global _RUN_COUNTER
    if run < 1:
        raise ValueError("replay record run ids must be positive")
    with _RUN_LOCK:
        _RESERVED_RUNS.add(run)
        _RUN_COUNTER = max(_RUN_COUNTER, run)
        return run


class ReplayRecordOwner:
    """Run-scoped owner of every replay record captured for one model forward."""

    def __init__(
        self,
        *,
        run: Optional[int] = None,
        final_layer_index: Optional[int] = None,
    ) -> None:
        self.run = _mint_run_id() if run is None else _reserve_run_id(int(run))
        self.final_layer_index = final_layer_index
        self._records: Dict[ReplayRecordIdentity, ReplayRecord] = {}
        self._per_layer: Dict[int, List[ReplayRecord]] = {}
        self._visits: Dict[Tuple[int, int], int] = {}
        self._released = False
        self._lock = threading.Lock()

    def __getstate__(self) -> Dict[str, Any]:
        """Make the owner deepcopy/pickle-able by dropping the runtime lock."""

        state = self.__dict__.copy()
        state.pop("_lock", None)
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @property
    def released(self) -> bool:
        return self._released

    def __len__(self) -> int:
        return len(self._records)

    def begin_record(
        self,
        *,
        calibration_batch: int,
        physical_layer: int,
        hidden_inputs: List[torch.Tensor],
        layer_input_kwargs: Dict[str, Any],
        position_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        positional_state: Optional[Dict[str, Any]] = None,
    ) -> ReplayRecord:
        """Create the next visit record for one layer and calibration batch."""

        with self._lock:
            if self._released:
                raise ReplayRecordReleasedError(
                    f"Capture run {self.run} has already released its replay records."
                )
            key = (int(physical_layer), int(calibration_batch))
            visit = self._visits.get(key, 0)
            self._visits[key] = visit + 1
            identity = ReplayRecordIdentity(
                run=self.run,
                calibration_batch=int(calibration_batch),
                physical_layer=int(physical_layer),
                visit=visit,
            )
            record = ReplayRecord(
                identity=identity,
                hidden_inputs=list(hidden_inputs),
                layer_input_kwargs=dict(layer_input_kwargs),
                position_ids=position_ids,
                attention_mask=attention_mask,
                positional_state=dict(positional_state or {}),
            )
            self._records[identity] = record
            self._per_layer.setdefault(identity.physical_layer, []).append(record)
            return record

    def records_for_layer(self, physical_layer: int) -> Tuple[ReplayRecord, ...]:
        """Return every captured visit of one physical layer in capture order."""

        if self._released:
            raise ReplayRecordReleasedError(
                f"Capture run {self.run} has already released its replay records."
            )
        return tuple(self._per_layer.get(int(physical_layer), ()))

    def final_layer_records(self) -> Tuple[ReplayRecord, ...]:
        """Return the records of the last physical decoder layer."""

        if self.final_layer_index is None:
            raise ReplayRecordError(
                "This replay-record owner was not given a final physical layer."
            )
        return self.records_for_layer(self.final_layer_index)

    def require_record(self, identity: ReplayRecordIdentity) -> ReplayRecord:
        """Return one record by identity, rejecting prior-run or released state."""

        if self._released:
            raise ReplayRecordReleasedError(
                f"Capture run {self.run} has already released its replay records."
            )
        if identity.run != self.run:
            raise ReplayRecordError(
                f"Replay record {identity} belongs to capture run {identity.run}, "
                f"not the live run {self.run}."
            )
        record = self._records.get(identity)
        if record is None:
            raise ReplayRecordError(f"Unknown replay record {identity}.")
        return record

    def release(self) -> None:
        """Release every captured payload. Idempotent and safe under failure."""

        with self._lock:
            if self._released:
                return
            self._released = True
            for record in self._records.values():
                record.release()
            self._records.clear()
            self._per_layer.clear()
            self._visits.clear()

    def continuation_state(self) -> Dict[str, Any]:
        """Return a plain-data snapshot for the continuation codec.

        Runtime-only state (the record lock) is excluded. Records are ordered
        by identity so two snapshots of the same capture encode identically.
        """

        with self._lock:
            records = []
            for identity in sorted(self._records):
                record = self._records[identity]
                records.append(
                    {
                        "identity": (
                            record.identity.run,
                            record.identity.calibration_batch,
                            record.identity.physical_layer,
                            record.identity.visit,
                        ),
                        "hidden_inputs": list(record.hidden_inputs),
                        "layer_input_kwargs": dict(record.layer_input_kwargs),
                        "position_ids": record.position_ids,
                        "attention_mask": record.attention_mask,
                        "positional_state": dict(record.positional_state),
                        "head_state": dict(record.head_state),
                        "released": record.released,
                    }
                )
            return {
                "run": self.run,
                "final_layer_index": self.final_layer_index,
                "released": self._released,
                "visits": [
                    [physical_layer, calibration_batch, visit]
                    for (physical_layer, calibration_batch), visit in sorted(
                        self._visits.items()
                    )
                ],
                "records": records,
            }

    @classmethod
    def from_continuation_state(cls, state: Dict[str, Any]) -> "ReplayRecordOwner":
        """Rebuild an owner and its records from :meth:`continuation_state`.

        The restored run id is reserved in the process-wide sequence so a
        later capture can never mint the same identity again.
        """

        owner = cls(
            run=int(state["run"]),
            final_layer_index=state["final_layer_index"],
        )
        owner._released = bool(state["released"])
        if owner._released:
            return owner
        for physical_layer, calibration_batch, visit in state["visits"]:
            owner._visits[
                (int(physical_layer), int(calibration_batch))
            ] = int(visit)
        for item in state["records"]:
            run, calibration_batch, physical_layer, visit = item["identity"]
            identity = ReplayRecordIdentity(
                run=int(run),
                calibration_batch=int(calibration_batch),
                physical_layer=int(physical_layer),
                visit=int(visit),
            )
            if identity.run != owner.run:
                raise ValueError(
                    "continuation replay record belongs to another capture run"
                )
            if identity in owner._records:
                raise ValueError("duplicate continuation replay record identity")
            record = ReplayRecord(
                identity=identity,
                hidden_inputs=list(item["hidden_inputs"]),
                layer_input_kwargs=dict(item["layer_input_kwargs"]),
                position_ids=item["position_ids"],
                attention_mask=item["attention_mask"],
                positional_state=dict(item["positional_state"]),
                head_state=dict(item["head_state"]),
                _released=bool(item["released"]),
            )
            owner._records[identity] = record
            owner._per_layer.setdefault(identity.physical_layer, []).append(record)
        return owner


def replay_record_at(layer_inputs: Any, index: int) -> Optional[ReplayRecord]:
    """Return the record backing ``layer_inputs[index]`` when it is identified."""

    record_at = getattr(layer_inputs, "record_at", None)
    if not callable(record_at):
        return None
    return record_at(index)


def prepare_layer_replay_kwargs_with_record(
    gptq_model: Any,
    *,
    layer: torch.nn.Module,
    layer_input: List[torch.Tensor],
    additional_inputs: Dict[str, Any],
    target_device: torch.device,
    record: Optional[ReplayRecord],
) -> Dict[str, Any]:
    """Call the definition's replay hook with the identified record.

    Definitions that predate replay records keep their four-argument hook and
    are called exactly as before when no record is attached. A definition that
    overrides the hook must accept the keyword-only ``record`` argument before
    it can consume an identified capture.
    """

    prepare = gptq_model.prepare_layer_replay_kwargs
    if record is None:
        return prepare(
            layer=layer,
            layer_input=layer_input,
            additional_inputs=additional_inputs,
            target_device=target_device,
        )
    _, allowed = get_supported_kwargs(prepare)
    if allowed is not None and "record" not in allowed:
        raise TypeError(
            f"{type(gptq_model).__name__}.prepare_layer_replay_kwargs must accept a "
            "keyword-only `record` argument to consume identified replay records."
        )
    return prepare(
        layer=layer,
        layer_input=layer_input,
        additional_inputs=additional_inputs,
        target_device=target_device,
        record=record,
    )


__all__ = [
    "MissingReplayRecordStateError",
    "ReplayRecord",
    "ReplayRecordError",
    "ReplayRecordIdentity",
    "ReplayRecordOwner",
    "ReplayRecordReleasedError",
    "ReplayRecordSequence",
    "prepare_layer_replay_kwargs_with_record",
    "replay_record_at",
]
