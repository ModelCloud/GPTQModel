# SPDX-License-Identifier: Apache-2.0
"""Checkpoint policy composed with looper boundaries and a state adapter."""

import hashlib
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import torch

from ..utils.device_telemetry import emit_device_telemetry
from .checkpoint_devices import checkpoint_identity_without_physical_gpu_ids
from .checkpoint_store import (
    CheckpointConfig,
    CheckpointError,
    CheckpointStore,
    _json,
)
from .continuation import ContinuationCodec
from .extension import LoopBoundary, LoopPlan


def _tensor_sha256(tensor) -> str:
    data = tensor.detach().to(device="cpu").contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(data.numpy()).hexdigest()


class CheckpointAdapter(Protocol):
    """Adapters own model/processor schema, never scheduling or publication.

    capture() returns full continuation and a complete artifact mapping; blobs
    may be reused by digest across generations. restore() must validate its
    schema before mutating live state. Unsupported processors fail in prepare,
    before the looper runs, not halfway through a checkpoint.
    """

    def capture(self) -> tuple[object, dict[str, bytes | Path]]: ...

    def restore(self, continuation: object, artifacts: dict[str, Path]) -> None: ...


class CheckpointStopped(CheckpointError):
    """A requested stop was committed at a safe boundary; restart can resume."""


class CheckpointExtension:
    """The store lease must enclose prepare, execution, and finalization.

    No signal handlers are installed globally. A caller's SIGINT/SIGTERM handler
    may call request_stop(); it does no I/O or synchronization. Hard kills need
    no handler and recover using the store's published generations.
    """

    def __init__(
        self,
        config: CheckpointConfig,
        adapter: CheckpointAdapter,
        *,
        calibration_batch_size: int | None = None,
        adapter_calibration_batch_size: int | None = None,
    ):
        self.store = CheckpointStore(
            config,
            identity_projection=checkpoint_identity_without_physical_gpu_ids
            if not config.strict_device_check
            else None,
        )
        self.adapter = adapter
        self._calibration_batch_size = calibration_batch_size
        self._adapter_calibration_batch_size = adapter_calibration_batch_size
        self.plan = None
        self.next_step = 0
        self._committed_cursor = 0
        self._stop_requested = False

    def __enter__(self):
        self.store.__enter__()
        return self

    def __exit__(self, *args):
        return self.store.__exit__(*args)

    def prepare(self, plan: LoopPlan, identity: dict) -> int:
        if self.plan is not None:
            raise CheckpointError("checkpoint extension cannot be prepared twice")
        self.identity = {
            **identity,
            "execution_plan": [asdict(step) for step in plan.steps],
        }
        emit_device_telemetry(
            "checkpoint_prepare",
            root=str(self.store.root),
            device_topology=identity.get("device_topology"),
        )
        try:
            manifest = self.store.load(
                self.identity,
                identity_compat=getattr(
                    self.adapter, "compatible_identity", None
                ),
            )
        except CheckpointError as exc:
            emit_device_telemetry(
                "checkpoint_prepare_rejected",
                root=str(self.store.root),
                reason=str(exc),
            )
            raise
        if manifest is not None:
            if manifest["cursor"] > len(plan.steps):
                raise CheckpointError("checkpoint cursor is outside the execution plan")
            physical_identity_matched = manifest["identity"].get(
                "device_topology"
            ) == identity.get("device_topology")
            if not self.store.config.strict_device_check:
                logging.getLogger(__name__).warning(
                    "Checkpoint strict device UUID/serial checks explicitly disabled; "
                    "GPU count, indices, pools, model and capability checks remain enforced. "
                    "Bit-exact quantization across different hardware is not guaranteed."
                )
            emit_device_telemetry(
                "checkpoint_topology_validated",
                cursor=manifest["cursor"],
                expected_topology=manifest["identity"].get("device_topology"),
                actual_topology=identity.get("device_topology"),
                matched=True,
                strict_device_check=self.store.config.strict_device_check,
                physical_identity_matched=physical_identity_matched,
            )
            emit_device_telemetry(
                "checkpoint_restore_begin",
                cursor=manifest["cursor"],
                continuation=manifest["continuation"],
            )
            try:
                continuation = ContinuationCodec.load_file(
                    self.store.continuation_path(manifest["continuation"]),
                    object_resolver=self.store.object_path,
                )
                artifacts = {
                    name: self.store.object_path(ref)
                    for name, ref in manifest["artifacts"].items()
                }
                self.adapter.restore(continuation, artifacts)
            except Exception as exc:
                emit_device_telemetry(
                    "checkpoint_restore_failed",
                    cursor=manifest["cursor"],
                    error_type=type(exc).__name__,
                )
                raise
            self.next_step = self._committed_cursor = manifest["cursor"]
            emit_device_telemetry("checkpoint_restore_complete", cursor=self.next_step)
        self.plan = plan
        return self.next_step

    @property
    def subset_steps(self) -> bool:
        return self.store.config.subset_steps

    def on_start(self, context):
        if self.subset_steps and not (
            len(context.processors) == 1
            and context.processors[0].checkpoint_subset_boundaries
        ):
            raise NotImplementedError(
                "checkpoint interval 'subset:<n>' needs a single processor that "
                "declares checkpoint_subset_boundaries"
            )
        return self.prepare(context.plan, self.adapter.bind(context))

    def restored_result(self, name: str):
        """Pop the result of a module whose subset finished before the resumed step."""
        return getattr(self.adapter, "restored_results", {}).pop(name, None)

    def result_key(self, processor, named_module) -> str | None:
        """Address a module result by everything ``process()`` reads.

        The key covers the run identity, the module, its input weight and the
        processor statistic (for GPTQ the Hessian), so a changed calibration
        or an earlier change to the layer can never reuse a stale result.
        """
        if not self.store.config.module_results:
            return None
        statistic = processor.module_result_statistic(named_module)
        if statistic is None:
            return None
        material = [
            hashlib.sha256(_json(self.identity)).hexdigest(),
            named_module.full_name,
            _tensor_sha256(named_module.module.weight),
            _tensor_sha256(statistic),
        ]
        return hashlib.sha256(_json(material)).hexdigest()

    def load_result(self, key: str):
        path = self.store.result_path(key)
        return None if path is None else ContinuationCodec.load_file(path)

    def save_result(self, key: str, state) -> None:
        self.store.put_result(key, ContinuationCodec.dumps(state))

    def request_stop(self):
        self._stop_requested = True

    def on_boundary(self, boundary: LoopBoundary):
        if self.plan is None:
            raise CheckpointError("prepare the checkpoint extension before execution")
        cursor = self.plan.after(boundary.step)
        if cursor != self.next_step + 1:
            raise CheckpointError("boundary does not follow the execution cursor")
        due = (
            cursor - self._committed_cursor >= self.store.config.interval_steps
            or cursor == len(self.plan.steps)
            or self._stop_requested
        )
        if due:
            boundary.quiesce()
            emit_device_telemetry("checkpoint_capture_begin", cursor=cursor)
            continuation, artifacts = (
                self.adapter.capture(boundary.pending)
                if self.subset_steps
                else self.adapter.capture()
            )
            with self.store.stage() as staged:
                shards = ContinuationCodec.dump_file(continuation, staged)
                continuation_ref = self.store.put_file(staged)
            # Spilled calibration shards are checkpoint-owned objects, so a
            # resume never depends on a temporary spill directory surviving.
            shard_refs = {}
            for digest, source in shards:
                # dump_file already hashed the shard; let put_file reuse a
                # verified object without rewriting unchanged bytes (#7899).
                stored = self.store.put_file(source, digest=digest)
                if stored != digest:
                    raise CheckpointError(
                        "spilled calibration shard changed during checkpoint"
                    )
                shard_refs[f"__spill__/{digest}"] = digest
            artifact_refs = {
                name: self.store.put_file(data)
                if isinstance(data, Path)
                else self.store.put(data)
                for name, data in artifacts.items()
            }
            # Listing the shards as artifacts makes them reachable for the
            # store's garbage collection and integrity checks.
            artifact_refs.update(shard_refs)
            self.store.commit(
                identity=self.identity,
                cursor=cursor,
                continuation=continuation_ref,
                artifacts=artifact_refs,
                calibration_batch_size=self._calibration_batch_size,
                adapter_calibration_batch_size=self._adapter_calibration_batch_size,
            )
            self._committed_cursor = cursor
            emit_device_telemetry(
                "checkpoint_committed",
                cursor=cursor,
                continuation=continuation_ref,
                artifact_count=len(artifact_refs),
            )
            callback = getattr(self.adapter, "committed", None)
            if callback is not None:
                callback(
                    {
                        name: self.store.root / "objects" / ref
                        for name, ref in artifact_refs.items()
                    }
                )
            try:
                if self.store.config.module_results:
                    # This commit holds every result the cache could serve.
                    self.store.drop_results()
                self.store.collect()
            except (OSError, CheckpointError):
                # Publication already succeeded; retry cleanup later.
                logging.getLogger(__name__).warning(
                    "Checkpoint committed but object cleanup failed", exc_info=True
                )
        self.next_step = cursor
        if self._stop_requested:
            emit_device_telemetry("checkpoint_stopped", cursor=cursor)
            raise CheckpointStopped(f"checkpoint committed; resume from step {cursor}")
