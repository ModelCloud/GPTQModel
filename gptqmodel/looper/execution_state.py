# SPDX-License-Identifier: Apache-2.0
"""Shared quantization-device scheduler for calibration and weight-only execution."""

from typing import List

import torch

from ..utils.device_telemetry import emit_device_telemetry
from ..utils.looper_helpers import normalize_device_like
from .named_module import NamedModule


class DeviceAssignmentState:
    #: Prefix of the ``quant_device_*`` telemetry events this looper emits.
    _quant_device_event_prefix = ""

    def _cross_device_pool(self) -> List[torch.device]:
        """Return the de-duplicated union of all device pools that move tensors."""

        pool: List[torch.device] = []
        for device in (*self._quant_devices, *self._dense_quant_devices, *self._moe_quant_devices):
            if device.type != "cuda":
                continue
            if device not in pool:
                pool.append(device)
        return pool

    def _assign_quant_device_for_module(self, named_module: NamedModule, fallback_device: torch.device) -> torch.device:
        """Pick and memoize the quantization device for one named module."""

        event = self._quant_device_event_prefix + "quant_device_"
        key = getattr(named_module, "full_name", None) or named_module.name
        with self._quant_device_lock:
            cached = self._module_device_map.get(key)
            if cached is not None:
                emit_device_telemetry(event + "cache_hit", module=key, target_device=cached)
                return cached

            preferred_device = normalize_device_like(named_module.state.get("preferred_quant_device"))
            if preferred_device is not None and any(device == preferred_device for device in self._quant_devices):
                device = preferred_device
                emit_device_telemetry(event + "preferred_hint", module=key, target_device=device)
            elif len(self._quant_devices) <= 1:
                device = self._quant_devices[0]
            else:
                device = self._quant_devices[self._quant_device_rr % len(self._quant_devices)]
                self._quant_device_rr += 1

            if device is None:
                device = fallback_device

            self._module_device_map[key] = device
            emit_device_telemetry(
                event + "assign",
                module=key,
                target_device=device,
                fallback_device=fallback_device,
            )
            return device

    def execution_state_dict(self) -> dict:
        with self._quant_device_lock:
            return {
                "version": 1,
                "next_device": self._quant_device_rr,
                "module_devices": {name: str(device) for name, device in self._module_device_map.items()},
            }

    def load_execution_state_dict(self, state: dict) -> None:
        if (
            not isinstance(state, dict) or state.get("version") != 1
            or type(state.get("next_device")) is not int or state["next_device"] < 0
        ):
            raise ValueError("invalid execution scheduler continuation")
        devices = state.get("module_devices")
        allowed = {str(device) for device in self._quant_devices} | {"cpu"}
        if not isinstance(devices, dict) or any(
            not isinstance(name, str) or not isinstance(device, str) or device not in allowed
            for name, device in devices.items()
        ):
            raise ValueError("execution continuation contains an unavailable device")
        restored = {name: torch.device(device) for name, device in devices.items()}
        with self._quant_device_lock:
            self._quant_device_rr = state["next_device"]
            self._module_device_map = restored
