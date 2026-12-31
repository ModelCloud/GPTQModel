# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import threading
from typing import Callable, Dict, Optional, Tuple

import torch
from torch.nn import Module

from ..looper.loop_processor import (
    ForwardConfig,
    LoopProcessor,
    ProcessorLifecycleConfig,
)
from ..looper.named_module import NamedModule
from ..models import BaseQModel
from ..models.moe_lifecycle import is_all_token_expert_replay
from ..quantization.config import (
    METHOD,
    CalibrationConfig,
    QEPConfig,
    QuantizeConfig,
    ResCompConfig,
    native_correction_config_for_module,
    native_correction_requested,
)
from ..utils.attn_mask import align_single_head_capture
from ..utils.logger import setup_logger
from ..utils.torch import CPU, DEVICE_1
from .lpcd_pairs import PAIR_CAPTURE_STATE_KEY, PairCapture, available_pairs
from .residual_capture import (
    NATIVE_RESIDUAL_STATE_KEY,
    RESIDUAL_PATH_STATE_KEY,
    ResidualCapture,
    resolve_residual_path,
)


log = setup_logger()

NATIVE_INPUTS_STATE_KEY = "native_inp"

# v2 requires that we also need to capture/store non-quantized inputs
class NativeProcessor(LoopProcessor):
    """Caches raw module inputs for later native or GPTAQ-style processing."""

    native_capture = True

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=False,
            all_modules_in_single_pass=True,
            # This pass only records raw inputs. No quantization task follows
            # it, so a packed AUTO_NF12 wrapper would stay in the model tree and
            # the quantizer would find a parameterless module instead of the
            # dense source.
            allow_auto_dtype_cast=False,
        ),
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        forward: Optional[ForwardConfig] = None,
    ):
        """Initializes the processor and enables single-pass input capture."""

        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )

        self.native_inp_caches = {}
        self._native_devices = {}
        self._routed_qep_targets = set()
        self._residual_capture = ResidualCapture()
        self._residual_targets = {}
        self._residual_inputs = {}
        self._residual_module_count = 0
        self._pair_capture = None
        self._pair_layer_counts = {}
        # GPTAQ and FOEM (alpha > 0) consume one native entry per *sample*:
        # GPTQProcessor preserves the batch keep-mask and calls `add_batch`
        # once per sample, while this processor captures one entry per
        # forward batch. Capturing per sample here keeps the two lists
        # aligned; other quantizers still receive one entry per batch.
        # A per-module ``dynamic`` rule can enable GPTAQ/FOEM where the global
        # options do not, and the capture layout must match what those tasks
        # consume (#5762).
        self._native_per_sample = native_correction_requested(qcfg)
        # Preserve the raw [B, S, H] input so the per-sample keep-mask can be
        # applied here exactly as GPTQProcessor applies it to its own input.
        self.preserve_batch_keep_mask = self._native_per_sample
        # Sibling modules (q/k/v, gate/up) receive the same source activation in
        # the same forward pass, so their per-sample masked entries are
        # bitwise-identical copies. Keep one entry per (batch, source tensor,
        # mask) and hand the same storage to every sibling. Capture hooks run on
        # data-parallel workers, so each capture thread owns its own cache slot,
        # keyed by thread id. The slot is replaced as soon as that thread moves
        # to another batch/mask, and ``process()``/``finalize()`` drop every
        # slot at once so a finished layer's activations are not pinned after
        # its forward pass or after ``quantize()`` returns.
        self._native_share_lock = threading.Lock()
        self._native_share_caches: Dict[int, Tuple[tuple, dict]] = {}

    def _native_share_cache(self, batch_index: Optional[int], keep_mask) -> dict:
        """Return the calling thread's sibling-share cache for (batch, mask).

        The token changes when the capture moves to another calibration batch
        or another keep-mask. Replacing the slot at that point releases the
        previous entries instead of keeping them alive for the rest of the
        layer.
        """

        token = (batch_index, id(keep_mask) if keep_mask is not None else None)
        thread_id = threading.get_ident()
        with self._native_share_lock:
            slot = self._native_share_caches.get(thread_id)
            if slot is None or slot[0] != token:
                slot = (token, {})
                self._native_share_caches[thread_id] = slot
        return slot[1]

    def _release_native_share_cache(self) -> None:
        """Drop every thread's sibling-share cache.

        Called once a forward pass has captured every module of the layer, and
        again when the processor finalizes. After this, the only references to
        the captured entries are the per-module ``native_inp_caches`` lists
        handed to the consumers, so the source activations and keep-masks the
        cache held for address stability are released. A recycled source
        address in a later layer cannot match a stale entry either, because no
        entry survives the release.
        """

        with self._native_share_lock:
            self._native_share_caches.clear()

    def _split_batch_samples(
        self,
        inp: torch.Tensor,
        keep_mask,
        target_device,
        batch_index: Optional[int] = None,
    ) -> list:
        """Split one forward batch into per-sample masked native entries.

        ``keep_mask`` is the ``[B, S]`` sequence mask GPTQProcessor uses for
        the same forward pass. Both input layouts GPTQProcessor splits per
        sample are split the same way here: a ``[B, S, H]`` input yields
        ``inp[b][mask[b]]`` and a flattened ``[B*S, H]`` input yields
        ``inp[b*S:(b+1)*S][mask[b]]``. Samples with no kept tokens are skipped,
        which mirrors GPTQProcessor's per-sample `add_batch` calls. A missing
        or non-matching mask keeps the historical one-entry-per-batch layout.

        Siblings fed by the same source tensor and mask in the same batch reuse
        one entry, because their masked slices are bitwise-identical. This is
        the same aliasing the ``batch_size=1`` path already has. Consumers
        (GPTAQ/FOEM) only read the entry through ``.to``/``reshape``/``t`` and
        never mutate it in place, so the shared storage stays read-only. The
        source activation is likewise assumed to be unchanged between sibling
        hooks, which is the same assumption the ``batch_size=1`` alias path
        already makes.
        """

        if not torch.is_tensor(inp) or not torch.is_tensor(keep_mask) or keep_mask.ndim != 2:
            return [inp.to(device=target_device)]
        # The native side of GPTAQ/FOEM must split the same rows the quantized
        # side does; an MLA `kv_b_proj` capture is a single-head 4-D latent.
        inp = align_single_head_capture(inp, keep_mask)
        if inp.dim() >= 3 and tuple(keep_mask.shape) == tuple(inp.shape[:2]):
            flattened = False
        elif inp.dim() == 2 and inp.shape[0] == keep_mask.numel():
            # HF qwen2_moe's ``shared_expert`` (and any module fed
            # ``hidden_states.view(-1, H)``) sees flattened ``[B*S, H]`` rows.
            # GPTQProcessor's hook slices the same rows per sample with the
            # same keep mask, so the native side must do the same or GPTAQ/FOEM
            # pair a ``B*S``-row native entry with an ``S_kept``-row sample.
            flattened = True
        else:
            return [inp.to(device=target_device)]

        cache = self._native_share_cache(batch_index, keep_mask)
        key = (
            inp.untyped_storage().data_ptr(),
            inp.storage_offset(),
            tuple(inp.shape),
            tuple(inp.stride()),
            inp.dtype,
            inp.device,
            target_device,
        )
        shared = cache.get(key)
        if shared is None:
            mask = keep_mask.to(device=inp.device, dtype=torch.bool)
            seq_len = int(mask.shape[1])
            sample_counts = mask.sum(dim=1).tolist()
            target = torch.device(target_device)
            same_device = inp.device == target
            entries = []
            for sample_index, sample_count in enumerate(sample_counts):
                if sample_count == 0:
                    entries.append(None)
                    continue
                if flattened:
                    start = sample_index * seq_len
                    sample_rows = inp[start:start + seq_len]
                else:
                    sample_rows = inp[sample_index]
                if sample_count == seq_len:
                    # Fully kept sample: copy it directly to the consumer
                    # device.  It still owns storage (a later layer must not
                    # pin or alias the live source activation), but the old
                    # path built an intermediate masked GPU copy first.
                    entry = sample_rows.to(
                        device=target,
                        copy=same_device,
                    )
                else:
                    entry = sample_rows[mask[sample_index]].to(device=target)
                entries.append(entry)
            # Hold the source and mask so the storage/data_ptr in ``key`` cannot
            # be recycled by a later allocation while the entry is cached.
            shared = (inp, mask, tuple(entries))
            cache[key] = shared
        return [entry for entry in shared[2] if entry is not None]

    def set_calibration_dataset(self, calibration_dataset):
        """Rejects dataset replacement because capture setup is fixed at construction."""

        raise NotImplementedError("NativeProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule):
        """Allocates a cache only for modules whose correction task reads it.

        Routed experts are marked by the module plan before this runs. Their
        native inputs cannot be paired with the quantized-path inputs (the
        router sends a different token subset), so GPTAQ/FOEM fall back to
        ``dXXT = 0`` for them and the capture is skipped to save memory. The
        empty list keeps ``module.state`` shape-compatible for the consumers.
        """

        lpcd = getattr(self.qcfg, "lpcd", None)
        path = None
        if lpcd is not None and lpcd.enable_residual and lpcd.perccorr > 0:
            path = resolve_residual_path(module)
        consumer, device = native_correction_config_for_module(
            self.qcfg, module.full_name, residual_path=path,
        )
        if isinstance(consumer, ResCompConfig) and isinstance(module.module, torch.nn.Embedding):
            consumer, device = None, None
        routed = module.state.get("is_routed_expert", False)
        paired_expert = routed and isinstance(consumer, QEPConfig) and self.qcfg.moe_routing_bypass()
        if paired_expert:
            self._routed_qep_targets.add(module.name)
        else:
            self._routed_qep_targets.discard(module.name)
        self.native_inp_caches[module.name] = [] if consumer is not None and (not routed or paired_expert) else None
        if path is not None and not routed and consumer is not None:
            module.state[RESIDUAL_PATH_STATE_KEY] = path

        # Module short names repeat across layers; discard an earlier rule's device.
        if device is None:
            self._native_devices.pop(module.name, None)
        else:
            self._native_devices[module.name] = device

    def install_residual_capture_hooks(self, layer_module, subset, handles):
        self._residual_targets = {
            name: named.state[RESIDUAL_PATH_STATE_KEY] for name, named in subset.items()
            if RESIDUAL_PATH_STATE_KEY in named.state
        }
        self._residual_capture.install(layer_module, handles, self._residual_targets.values())
        self._pair_capture = None
        lpcd = getattr(self.qcfg, "lpcd", None)
        if lpcd is not None and lpcd.pair_modes:
            modes = available_pairs(layer_module, subset, lpcd)
            if modes:
                self._pair_capture = PairCapture(lpcd, modes, teacher=True)
                self._pair_capture.install(self, layer_module, handles)
                for mode in modes:
                    self._pair_layer_counts[mode] = self._pair_layer_counts.get(mode, 0) + 1

    def is_skipped(self, module: NamedModule) -> bool:
        """Keep dense replay enabled even when this module does not store inputs."""

        # TODO: Add skipping certain modules
        return False

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Builds the forward hook that captures detached native inputs for a module."""

        def tmp(module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            """Copies the module input to the configured GPTAQ staging device."""

            if self.native_inp_caches.get(name) is None:
                # No native-input consumer, or routed expert with different token routing.
                return
            if name in self._routed_qep_targets and not is_all_token_expert_replay():
                return

            # gptq is mutable.
            inp = inp[0].detach()

            if self.qcfg.gptaq is not None:
                gptaq_device = self.qcfg.gptaq.device
            elif self.qcfg.qronos is not None:
                gptaq_device = self.qcfg.qronos.device
            elif self.qcfg.foem is not None:
                gptaq_device = self.qcfg.foem.device
            elif getattr(self.qcfg, "rescomp", None) is not None:
                gptaq_device = self.qcfg.rescomp.device
            elif getattr(self.qcfg, "method", None) == METHOD.TSGO:
                gptaq_device = getattr(self.qcfg, "drift_device", "cpu")
            else:
                gptaq_device = "auto"
            gptaq_device = self._native_devices.get(name, gptaq_device)
            if gptaq_device == "auto":
                target_device = DEVICE_1
            elif gptaq_device == "cpu":
                # slower but >= 4x vram memory reduction
                target_device = CPU
            elif isinstance(gptaq_device, str):
                target_device = torch.device(gptaq_device)
            elif isinstance(gptaq_device, torch.device):
                target_device = gptaq_device
            else:
                target_device = DEVICE_1

            if self._native_per_sample:
                keep_mask = getattr(getattr(self, "_mask_tls", None), "value", None)
                batch_index = self.current_batch_index()
                entries = self._split_batch_samples(
                    inp, keep_mask, target_device, batch_index=batch_index
                )
                # Tag each per-sample entry with the calibration batch it came
                # from. GPTAQ/FOEM replay batches can complete out of order
                # across devices, so the consumer must pair by this key rather
                # than by list position.
                self.native_inp_caches[name] += [(batch_index, entry) for entry in entries]
                if name in self._residual_targets:
                    residual = self._residual_capture.take(self._residual_targets[name])
                    residual_entries = self._split_batch_samples(
                        residual, keep_mask, target_device, batch_index=batch_index
                    )
                    self._residual_inputs.setdefault(name, []).extend(
                        (batch_index, entry) for entry in residual_entries
                    )
            else:
                self.native_inp_caches[name] += [inp.to(device=target_device)]
            del inp, out

        return tmp

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        """Moves the captured input list into module state for downstream use."""

        # A forward pass has finished capturing every module of this layer, so
        # the sibling cache for that pass is no longer needed.
        self._release_native_share_cache()
        module.state[NATIVE_INPUTS_STATE_KEY] = self.native_inp_caches.pop(module.name) or []
        if module.name in self._residual_targets:
            captures = self._residual_inputs.pop(module.name, [])
            module.state[NATIVE_RESIDUAL_STATE_KEY] = captures
            if captures:
                with self._native_share_lock:
                    self._residual_module_count += 1
        if self._pair_capture is not None and any(
            module.name in self._pair_capture.projection_names(mode) for mode in self._pair_capture.modes
        ):
            module.state[PAIR_CAPTURE_STATE_KEY] = self._pair_capture

    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Clears cached native inputs after module finalization."""

        module.state.pop(NATIVE_INPUTS_STATE_KEY, None)
        module.state.pop(NATIVE_RESIDUAL_STATE_KEY, None)
        module.state.pop(RESIDUAL_PATH_STATE_KEY, None)
        module.state.pop(PAIR_CAPTURE_STATE_KEY, None)

    def finalize(self, model: BaseQModel, **kwargs):
        """Releases processor-level caches once the full loop has completed.

        This override must chain to ``LoopProcessor.finalize``: the base drops
        ``inputs_cache``/``_results``, closes the device-smi handles, releases
        the shared Hessian workspace and removes the processor log. Skipping it
        kept the last layer's captured native inputs alive in the
        ``ModuleLooper -> processors`` reference cycle, so ``quantize()``
        returned with hundreds of MiB still allocated on the GPU until a cyclic
        GC ran (#4747).
        """

        self._release_native_share_cache()
        # Capture may never have run (a plan without a native step, a failure
        # before the first layer), so do not require the cache to exist.
        self.native_inp_caches = {}
        self._native_devices = {}
        self._routed_qep_targets.clear()
        self._residual_inputs.clear()
        self._residual_targets.clear()
        self._pair_capture = None
        lpcd = getattr(self.qcfg, "lpcd", None)
        if lpcd is not None and lpcd.enable_residual and lpcd.perccorr > 0:
            if self._residual_module_count:
                log.info("LPCD captured residuals for %d projections.", self._residual_module_count)
            else:
                log.warn("LPCD found no active affine residual paths; using the base quantization recipe.")
        if lpcd is not None:
            for mode in lpcd.pair_modes:
                count = self._pair_layer_counts.get(mode, 0)
                if count:
                    log.info("LPCD %s captured calibration for %d decoder blocks.", mode.upper(), count)
                else:
                    log.warn("LPCD %s found no eligible decoder blocks.", mode.upper())
        self._pair_layer_counts.clear()
        super().finalize(model=model, **kwargs)

    calibration_dataset_owner = "NativeProcessor"

    def name(self) -> str:
        """Returns the processor label used in logs and lifecycle reporting."""

        return "native"
