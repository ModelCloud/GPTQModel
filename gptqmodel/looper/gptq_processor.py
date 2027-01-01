# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import math
import threading
import time
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch.nn import Module

from ..looper.checkpoint_modules import is_packed_module
from ..looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
    active_padding_mask,
    bind_resolved_module_config,
    install_moe_padding_zero_hook,
    snapshot_eora_reconstructed_weight,
)
from ..looper.named_module import NamedModule
from ..looper.shared_input import SharedInputCaptureProcessor
from ..models import BaseQModel
from ..models._const import CPU
from ..models.module_plan import _model_module_plan
from ..models.writer import PROCESS_USED_MEMORY
from ..nn_modules.qlinear.torch import TorchQuantEmbeddings
from ..nn_modules.qlinear.w4a_boundary import layer_mlp_policy
from ..quantization import ADMMQ, FOEM, G2PTQ, GPTAQ, GPTQ, JointQ, Qronos, QuantEase, ResComp, SignRound, VQRound
from ..quantization.activation_floatx import (
    NVFP4ActivationHeadroom,
    fp8_token_qdq,
    normalize_nvfp4_recipe,
    nvfp4_block_qdq,
    nvfp4_global_scale,
    nvfp4_uses_headroom,
)
from ..quantization.admmq import (
    admmq_diagnostics_alert,
    summarize_admmq_diagnostics,
)
from ..quantization.config import (
    METHOD,
    CalibrationConfig,
    GPTQConfig,
    HessianConfig,
    QuantizeConfig,
    ResolvedModuleConfig,
    _normalize_astro,
    _normalize_drq,
    _normalize_foem,
    _normalize_g2ptq,
    _normalize_gptaq,
    _normalize_iterative_gptq,
    _normalize_jointq,
    _normalize_magr,
    _normalize_osaq,
    _normalize_qronos,
    _normalize_rescomp,
    apply_scalar_module_overrides,
    normalize_gsq_config,
    propagation_config_for_module,
)
from ..quantization.gptq import SharedHessianFactorCache
from ..quantization.iterative_gptq import IterativeGPTQ
from ..quantization.qep import QEP, QEPJointQ
from ..quantization.tsgo import TSGO
from ..utils.attn_mask import align_single_head_capture
from ..utils.device import get_device
from ..utils.fallback import normalize_fallback
from ..utils.logger import log_time_block, setup_logger
from ..utils.model import pack_module
from ..utils.module_locks import parent_module_lock
from ..utils.torch import HAS_NPU
from .feed_runtime import FeedRuntime
from .lpcd_pairs import PAIR_CAPTURE_STATE_KEY, PairCapture, refine_pairs
from .native_processor import NATIVE_INPUTS_STATE_KEY
from .residual_capture import RESIDUAL_PATH_STATE_KEY, ResidualCapture


log = setup_logger()
lock = threading.Lock()


def enable_w4afp8_replay(linear: torch.nn.Module) -> None:
    """Apply input FP8 QDQ after the target GPTQ weight has been solved.

    The instance is replaced by a packed qlinear during finalization. Its
    original forward is left intact until then so Hessian capture sees the
    unquantized input of the current target.
    """
    if not isinstance(linear, torch.nn.Linear):
        raise NotImplementedError("W4AFP8 replay currently supports torch.nn.Linear targets only.")
    if getattr(linear, "_w4afp8_replay_enabled", False):
        return
    original_forward = linear.forward

    def quantized_input_forward(self, x):
        # Version 2 replay installs a pre-hook before GPTQ Hessian capture.
        # Applying another QDQ here would round the same input twice.
        return original_forward(x if getattr(self, "_w4a_stream_replay_pre_hook", False) else fp8_token_qdq(x))

    linear.forward = MethodType(quantized_input_forward, linear)
    linear._w4afp8_replay_enabled = True


def enable_w4a_nvfp4_replay(linear: torch.nn.Module, global_scale: float,
                             recipe: str = "least_squares") -> None:
    """Replay a solved target's input with calibrated NVFP4 block rounding."""
    if not isinstance(linear, torch.nn.Linear):
        raise NotImplementedError("W4A NVFP4 replay currently supports torch.nn.Linear targets only.")
    if getattr(linear, "_w4a_nvfp4_replay_enabled", False):
        return
    original_forward = linear.forward

    def quantized_input_forward(self, x):
        return original_forward(
            x if getattr(self, "_w4a_stream_replay_pre_hook", False)
            else nvfp4_block_qdq(x, global_scale, recipe)
        )

    linear.forward = MethodType(quantized_input_forward, linear)
    linear._w4a_nvfp4_replay_enabled = True


def clone_gptq_config_for_module(
    qcfg: QuantizeConfig,
    module_full_name: str,
    *,
    fallback=None,
    resolved_cfg: Optional[ResolvedModuleConfig] = None,
) -> Optional[QuantizeConfig]:
    """Clones and applies per-module GPTQ dynamic overrides, or skips the module."""

    resolved_cfg = resolved_cfg or qcfg.resolve_module_config(module_full_name)
    if resolved_cfg.excluded:
        return None

    qcfg_clone = copy.deepcopy(qcfg)

    # Only the packer consumes the reflected zero points. Even projections
    # opted out via dynamic rules must start from the original GPTQ grid.
    if (
        (getattr(qcfg, "meta", None) or {}).get("iterative_gptq_symmetric_init")
        and "mirror" in qcfg.iterative_gptq_export_modes()
    ):
        qcfg_clone.sym = True
    apply_scalar_module_overrides(qcfg_clone, resolved_cfg)

    # The processor-level fallback is the *default* for this run: a per-module
    # `dynamic` override outranks it. Applying it after the override (as this
    # function used to) silently discarded the override in every real run,
    # because the looper always passes `quantize_config.fallback`.
    base_fallback = normalize_fallback(fallback, qcfg.fallback)
    qcfg_clone.fallback = base_fallback

    # Method-specific dynamic fields stay with GPTQ.
    if qcfg.dynamic is not None:
        fallback_override = resolved_cfg.get("fallback", None)
        if fallback_override is not None:
            qcfg_clone.fallback = normalize_fallback(fallback_override, base_fallback)
        hessian_override = resolved_cfg.get("hessian", None)
        if hessian_override is not None:
            if isinstance(hessian_override, dict):
                qcfg_clone.hessian = HessianConfig(**hessian_override)
            elif isinstance(hessian_override, HessianConfig):
                qcfg_clone.hessian = hessian_override
            else:
                raise ValueError("QuantizeConfig: dynamic `hessian` must be a HessianConfig or dict.")
        gptaq_override = resolved_cfg.get("gptaq", None)
        foem_override = resolved_cfg.get("foem", None)
        rescomp_override = resolved_cfg.get("rescomp", None)
        g2ptq_override = resolved_cfg.get("g2ptq", None)
        qcfg_clone.gsq = normalize_gsq_config(resolved_cfg.get("gsq", qcfg_clone.gsq))
        if gptaq_override is not None:
            qcfg_clone.gptaq = _normalize_gptaq(gptaq_override)
        if foem_override is not None:
            qcfg_clone.foem = _normalize_foem(foem_override)
        if rescomp_override is not None:
            qcfg_clone.rescomp = _normalize_rescomp(rescomp_override)
        if g2ptq_override is not None:
            qcfg_clone.g2ptq = _normalize_g2ptq(g2ptq_override)
            if qcfg_clone.g2ptq is not None and qcfg.g2ptq is None:
                raise ValueError("QuantizeConfig: dynamic `g2ptq` requires run-level `g2ptq`.")
        qcfg_clone.iterative = _normalize_iterative_gptq(
            resolved_cfg.get("iterative", qcfg_clone.iterative)
        )
        qcfg_clone.jointq = _normalize_jointq(resolved_cfg.get("jointq", qcfg_clone.jointq))
        qcfg_clone.magr = _normalize_magr(resolved_cfg.get("magr", qcfg_clone.magr))
        qcfg_clone.astro = _normalize_astro(resolved_cfg.get("astro", qcfg_clone.astro))
        qcfg_clone.osaq = _normalize_osaq(resolved_cfg.get("osaq", qcfg_clone.osaq))
        qcfg_clone.qronos = _normalize_qronos(
            resolved_cfg.get("qronos", qcfg_clone.qronos)
        )
        qcfg_clone.drq = _normalize_drq(resolved_cfg.get("drq", qcfg_clone.drq))

        qcfg_clone.validate_g2ptq()
        qcfg_clone.validate_gsq()
        qcfg_clone.validate_iterative_gptq()
        qcfg_clone.validate_jointq()
        qcfg_clone.validate_magr()
        qcfg_clone.validate_astro()
        qcfg_clone.validate_osaq()
        qcfg_clone.validate_qronos()
        qcfg_clone.validate_drq()
        qcfg_clone.validate_rescomp()
        qcfg_clone.validate_feed()
        if qcfg_clone.qep is not None or qcfg_clone.lpcd is not None:
            qcfg_clone.validate_propagation()

    return qcfg_clone


def _drq_requested(config: Any) -> bool:
    """Whether the run-level config or any active dynamic rule enables DRQ."""

    if getattr(config, "drq", None) is not None:
        return True
    dynamic = getattr(config, "dynamic", None)
    if not isinstance(dynamic, dict):
        return False
    for pattern, values in dynamic.items():
        if str(pattern).startswith("-:") or not isinstance(values, dict):
            continue
        if values.get("drq") not in (None, False):
            return True
    return False


def _osaq_requested(config: Any) -> bool:
    """Whether the run-level config or any active dynamic rule enables OSAQ."""

    if getattr(config, "osaq", None) is not None:
        return True
    dynamic = getattr(config, "dynamic", None)
    if not isinstance(dynamic, dict):
        return False
    for pattern, values in dynamic.items():
        if str(pattern).startswith("-:") or not isinstance(values, dict):
            continue
        if values.get("osaq") not in (None, False):
            return True
    return False


def _capture_payload(value: Any) -> Any:
    """Detach one captured tensor for a quantizer; pass ``None`` through.

    The capture hook hands ``add_batch`` the module input and, only for a task
    that asks for it, the forward output. ``None`` means "this task does not
    read an output" and must reach ``add_batch`` unchanged (#5724).
    """

    return value.data if torch.is_tensor(value) else value


class GPTQProcessor(SharedInputCaptureProcessor):
    """Captures activations and quantizes modules with GPTQ, GPTAQ, FOEM or ADMM-Q."""

    reuses_native_capture = True
    offloads_finalized_modules = True
    preprocess_receives_loop_fallback = True
    supports_attn_sink_weight = True

    lifecycle = ProcessorLifecycleConfig(
        forward=ForwardConfig(
            required=True,
            replay_after_process=True,
            subset_early_stop=True,
        ),
        calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
        checkpointing=CheckpointSupport.PRIMARY,
    )

    def __init__(
        self,
        tokenizer,
        qcfg: QuantizeConfig,
        calibration: CalibrationConfig,
        forward: Optional[ForwardConfig] = None,
        calculate_w_wq_diff: bool = False,
    ):
        """Initializes GPTQ processing and optional weight-delta tracking."""

        super().__init__(
            tokenizer=tokenizer,
            qcfg=qcfg,
            calibration=calibration,
            forward=forward,
        )

        self.calculate_w_wq_diff = calculate_w_wq_diff
        self.avg_losses = []
        self.iterative_gptq_diagnostics: Dict[str, dict] = {}
        # Resolve the checkpoint policy once. The module constructor applies
        # each projection's existing dynamic overrides.
        self._signed_kwargs = qcfg.signed_scale_init_kwargs() if isinstance(qcfg, GPTQConfig) else {}
        self.admmq_diagnostics: Dict[str, dict] = {}
        self.tsgo_diagnostics: Dict[str, dict] = {}
        # Preserve per-sample keep-mask semantics when batch quantization uses
        # padded calibration rows. GPTQ then consumes the original [B, S, H]
        # activations and applies the current batch mask itself.
        self.preserve_batch_keep_mask = True

        self._init_shared_input_capture()
        self._activation_amax: Dict[str, torch.Tensor] = {}
        self._activation_headroom: Dict[str, NVFP4ActivationHeadroom] = {}
        self._activation_global_scales: Dict[str, float] = {}
        self._activation_headroom_probe = False
        self._moe_affinity = None
        moequant = getattr(qcfg, "moequant", None)
        if moequant is not None and moequant.agq:
            from ..utils.moe_affinity import MoEAffinityCapture

            self._moe_affinity = MoEAffinityCapture()
            if calibration.has_attn_sink_weight:
                raise ValueError(
                    "Weighted SinkTokenPolicy cannot be combined with MoEQuant AGQ, "
                    "which sets its own calibration row weights."
                )
        self._routed_sink_weight_warned = False
        feed = getattr(qcfg, "feed", None)
        self._feed_runtime = FeedRuntime(feed) if feed is not None else None
        self.feed_diagnostics = self._feed_runtime.diagnostics if self._feed_runtime is not None else {}

    @staticmethod
    def _activation_key(name: str, module: torch.nn.Module | None = None) -> str:
        return (getattr(module, "_w4a_activation_key", None)
                or getattr(module, "module_name", None) or name)

    def _target_recipe(self, name: str, module: torch.nn.Module | None = None) -> Optional[str]:
        """Resolve the effective NVFP4 recipe for one projection target.

        A mixed stream may stage attention and MLP boundaries with different
        recipes, so the top-level recipe is not authoritative. Return ``None``
        for a target that carries an FP8 carrier and owns no NVFP4 scale.
        """
        if self.qcfg.activation_mode != "w4a_nvfp4":
            return None
        recipe = self.qcfg.activation_recipe
        full_name = name
        if "layers." not in full_name:
            full_name = (getattr(module, "full_name", None)
                         or getattr(module, "module_name", None) or name)
        if ".mlp." in full_name:
            mlp_fp8_layers = tuple(getattr(self.qcfg, "activation_mlp_fp8_layers", None) or ())
            try:
                layer_index = int(full_name.split(".")[2])
            except (IndexError, ValueError):
                layer_index = -1
            mlp_mode, mlp_recipe = layer_mlp_policy(
                layer_index, self.qcfg.activation_mode, recipe, mlp_fp8_layers
            )
            return mlp_recipe if mlp_mode == "w4a_nvfp4" else None
        if ".self_attn." in full_name:
            attention_mode = (getattr(self.qcfg, "activation_attn_mode", None)
                              or self.qcfg.activation_mode)
            if attention_mode != "w4a_nvfp4":
                return None
            attention_recipe = getattr(self.qcfg, "activation_attn_recipe", None)
            if attention_recipe is None:
                attention_recipe = recipe
            return normalize_nvfp4_recipe(attention_recipe)
        return recipe

    def _record_activation_amax(self, name: str, inp: torch.Tensor,
                                module: torch.nn.Module | None = None) -> None:
        recipe = self._target_recipe(name, module)
        if recipe is None or not torch.is_tensor(inp):
            return
        # Activation ranges must cover every token inference will see, the
        # BOS sinks included, so only padding is removed here.
        keep_mask = active_padding_mask(self)
        if not isinstance(module, torch.nn.Conv2d):
            inp = align_single_head_capture(inp, keep_mask)
        if (
            torch.is_tensor(keep_mask) and inp.ndim >= 3 and keep_mask.ndim == 2
            and keep_mask.shape == inp.shape[:2]
        ):
            mask_tls = getattr(self, "_mask_tls", None)
            padding_present = (
                getattr(mask_tls, "mask_has_padding", None)
                if mask_tls is not None
                else None
            )
            if padding_present is None:
                padding_present = not bool(keep_mask.all())
            if padding_present:
                inp = inp[keep_mask.to(device=inp.device, dtype=torch.bool)]
        if inp.numel() == 0:
            return
        key = self._activation_key(name, module)
        if nvfp4_uses_headroom(recipe):
            if self._activation_headroom_probe:
                collector = self._activation_headroom.get(key)
                if collector is None:
                    raise RuntimeError(f"Missing NVFP4 headroom collector for `{key}`.")
                collector.collect(inp)
            return
        # Keep the running maximum on the device. Reading it back per batch
        # synchronized the calibration stream for every module and batch; the
        # finiteness check moves to the single consumer read at quantization.
        current = inp.detach().abs().amax()
        with self.lock:
            previous = self._activation_amax.get(key)
            if previous is None:
                self._activation_amax[key] = current
            else:
                if previous.device != current.device or previous.dtype != current.dtype:
                    current = current.to(device=previous.device, dtype=previous.dtype)
                torch.maximum(previous, current, out=previous)

    def begin_activation_scale_probe(self, subset, layer=None) -> bool:
        """Start the calibration-only pass required by NVIDIA headroom scales."""
        del layer
        self._activation_headroom_probe = False
        for name, named in subset.items():
            target = named.module if isinstance(named, NamedModule) else named
            full_name = getattr(named, "full_name", None) or name
            recipe = self._target_recipe(full_name, target)
            if recipe is None or not nvfp4_uses_headroom(recipe):
                continue
            key = getattr(named, "full_name", None) or self._activation_key(name, target)
            target._w4a_activation_key = key
            self._activation_headroom[key] = NVFP4ActivationHeadroom()
            target._w4a_headroom_probe = True
            target._w4a_activation_global_scale = None
            self._activation_headroom_probe = True
        return self._activation_headroom_probe

    def end_activation_scale_probe(self, subset, layer=None) -> None:
        """Freeze the probed scale before the GPTQ Hessian capture pass."""
        if not self._activation_headroom_probe:
            return
        for name, named in subset.items():
            target = named.module if isinstance(named, NamedModule) else named
            full_name = getattr(named, "full_name", None) or name
            recipe = self._target_recipe(full_name, target)
            if recipe is None or not nvfp4_uses_headroom(recipe):
                continue
            key = getattr(named, "full_name", None) or self._activation_key(name, target)
            collector = self._activation_headroom.pop(key, None)
            if collector is None:
                raise RuntimeError(f"Missing NVFP4 headroom statistics for `{key}`.")
            scale = float(nvfp4_global_scale(collector.compute_amax(), recipe=recipe))
            self._activation_global_scales[key] = scale
            target._w4a_activation_global_scale = scale
            target._w4a_headroom_probe = False
        del layer
        self._activation_headroom_probe = False

    def set_calibration_dataset(self, calibration_dataset):
        """Rejects dataset replacement because GPTQ capture is fixed at construction."""

        raise NotImplementedError("GPTQProcessor's calibration_dataset cannot be modified")

    def preprocess(self, module: NamedModule, fallback=None, **kwargs):
        """Builds the per-module GPTQ/GPTAQ/FOEM/ADMM-Q task after applying dynamic overrides."""

        resolved_cfg = self.qcfg.resolve_module_config(module.full_name)
        qcfg_clone = clone_gptq_config_for_module(
            self.qcfg,
            module.full_name,
            fallback=fallback,
            resolved_cfg=resolved_cfg,
        )
        if qcfg_clone is None:
            return
        bind_resolved_module_config(module, resolved_cfg)
        routed = module.state.get("is_routed_expert", False)
        if qcfg_clone.rescomp is not None and (
            not qcfg_clone.rescomp.active or routed or isinstance(module.module, torch.nn.Embedding)
        ):
            qcfg_clone.rescomp = None
        moe_affinity = getattr(self, "_moe_affinity", None)
        if moe_affinity is not None and module.state.get("is_routed_expert"):
            container = module.state.get("moe_container")
            expert_index = module.state.get("moe_expert_index")
            if container is None or expert_index is None:
                raise RuntimeError(
                    f"MoEQuant AGQ: routed expert `{module.name}` has no resolved "
                    "container or expert index."
                )
            moe_affinity.register_expert(module.name, container, expert_index)

        # store last used qcfg_dynamic
        self.qcfg_dynamic = qcfg_clone

        region_timer = kwargs.get("region_timer", None)

        residual_path = module.state.get(RESIDUAL_PATH_STATE_KEY)
        qep, lpcd = propagation_config_for_module(qcfg_clone, module.full_name, residual_path=residual_path)
        paired_expert = routed and bool(module.state.get(NATIVE_INPUTS_STATE_KEY))
        if (qep is not None or lpcd is not None) and (
            (not routed or paired_expert) and not isinstance(module.module, torch.nn.Embedding)
        ):
            task_type = QEPJointQ if qcfg_clone.jointq is not None else QEP
            tmp = task_type(
                module, qcfg_clone, region_timer, qep=qep, lpcd=lpcd,
                residual_path=residual_path, paired_expert=paired_expert,
            )
        elif qcfg_clone.qronos is not None:
            tmp = Qronos(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.gptaq is not None:
            tmp = GPTAQ(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.g2ptq is not None:
            tmp = G2PTQ(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.foem is not None:
            tmp = FOEM(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.rescomp is not None:
            tmp = ResComp(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.method == METHOD.ADMMQ:
            tmp = ADMMQ(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.method == METHOD.QUANTEASE:
            tmp = QuantEase(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.method == METHOD.SIGNROUND:
            tmp = SignRound(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.method == METHOD.VQROUND:
            tmp = VQRound(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.method == METHOD.TSGO:
            tmp = TSGO(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.iterative is not None:
            tmp = IterativeGPTQ(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        elif qcfg_clone.jointq is not None:
            tmp = JointQ(module=module, qcfg=qcfg_clone, region_timer=region_timer)
        else:
            tmp = GPTQ(module=module, qcfg=qcfg_clone, region_timer=region_timer)
            tmp.fallback = qcfg_clone.fallback
        if self.calibration.has_attn_sink_weight and type(tmp) is not GPTQ:
            raise ValueError(
                "Weighted SinkTokenPolicy applies to plain GPTQ only; "
                f"`{module.full_name}` resolves to {type(tmp).__name__}."
            )

        # Percentage fallback thresholds resolve against the calibration token
        # count for every selector. GPTAQ and FOEM inherited the GPTQ default
        # ``None`` here, so ``"50%"`` was resolved against a base of one and a
        # sparsely routed expert never fell back (#5755).
        tmp.expected_nsamples = getattr(self, "total_calibration_tokens", None)

        tmp.quantizer.configure(
            perchannel=True,
        )
        self.tasks[module.name] = tmp
        if self._feed_runtime is not None and routed:
            container = module.state.get("moe_container")
            expert_index = module.state.get("moe_expert_index")
            roles = module.state.get("projection_roles") or ()
            if container is not None and expert_index is not None:
                self._feed_runtime.register_task(
                    layer_index=int(module.layer_index),
                    container=container,
                    expert_index=int(expert_index),
                    roles=roles,
                    task_name=module.name,
                    task=tmp,
                )

    def install_residual_capture_hooks(self, layer_module, subset, handles):
        targets = [
            task.residual_path for name in subset
            if isinstance(task := self.tasks.get(name), QEP) and task.lpcd is not None
        ]
        if targets:
            self._residual_capture = ResidualCapture()
            self._residual_capture.install(layer_module, handles, targets)

    def refine_layer_before_replay(self, layer, processed, replay):
        lpcd = getattr(self.qcfg, "lpcd", None)
        if lpcd is None or not lpcd.pair_modes:
            return
        teacher = None
        for named in processed.values():
            capture = named.state.pop(PAIR_CAPTURE_STATE_KEY, None)
            if capture is not None:
                teacher = capture
        if teacher is None:
            return
        modes = tuple(
            mode for mode in teacher.modes
            if all(name in processed and "q_scales" in processed[name].state for name in teacher.projection_names(mode))
        )
        if not modes:
            return
        def capture(modes):
            live = PairCapture(lpcd, modes, teacher=False)
            with live.installed(self, layer):
                replay(lpcd.gd_batches)
            return live

        live = capture(modes)
        if "ud" in modes and len(modes) > 1:
            live.modes = tuple(mode for mode in modes if mode != "ud")
            if refine_pairs(layer, processed, teacher, live, lpcd):
                # Attention changes the sequential MLP input and its residual.
                live = capture(("ud",))
            else:
                live.modes = ("ud",)
        return refine_pairs(layer, processed, teacher, live, lpcd)

    def install_moe_affinity_hooks(self, layer_module, subset, handles, *, model) -> None:
        """Capture routes and observe the input projections of experts in this subset."""

        moe_affinity = getattr(self, "_moe_affinity", None)
        if moe_affinity is None:
            return
        module_plan = _model_module_plan(model)
        installed_containers = set()
        installed_experts = set()
        for named_module in subset.values():
            state = named_module.state
            if not state.get("is_routed_expert"):
                continue
            container_name = state["moe_container"]
            expert_index = state["moe_expert_index"]
            expert_path = f"{container_name}.{expert_index}"
            if expert_path in installed_experts:
                continue
            installed_experts.add(expert_path)

            container = layer_module.get_submodule(container_name)
            if container_name not in installed_containers:
                installed_containers.add(container_name)
                handles.append(
                    container.register_forward_pre_hook(
                        moe_affinity.make_pre_hook(container_name), with_kwargs=True
                    )
                )
                handles.append(
                    container.register_forward_hook(
                        moe_affinity.make_post_hook(container_name), with_kwargs=True, always_call=True
                    )
                )

            if module_plan is None:
                raise RuntimeError("MoEQuant AGQ: routed experts require a module plan.")
            expert = container.get_submodule(str(expert_index))
            observed = False
            for child_name, child in expert.named_children():
                roles = module_plan.roles(f"{expert_path}.{child_name}")
                if "gate" in roles or "up" in roles:
                    # A down-only subset still executes the input projections.
                    handles.append(
                        child.register_forward_pre_hook(
                            moe_affinity.make_expert_input_hook(container_name, expert_index),
                            with_kwargs=True,
                        )
                    )
                    observed = True
            if not observed:
                raise RuntimeError(
                    f"MoEQuant AGQ: expert `{expert_path}` has no declared input projection."
                )

    def complete_feed_capture(
        self,
        *,
        layer_module,
        subset,
        layer_index,
        model,
    ) -> None:
        """Inject FEED synthetic rows after a subset's native forward."""

        if self._feed_runtime is None:
            return
        self._feed_runtime.complete_subset(
            layer_module=layer_module,
            subset=subset,
            layer_index=layer_index,
            model=model,
        )

    def clear_cache_data(self):
        """Release the completed layer's FEED state alongside its capture tasks."""

        super().clear_cache_data()
        if self._feed_runtime is not None:
            self._feed_runtime.clear()

    def is_skipped(self, module: NamedModule) -> bool:
        """Reports whether preprocessing omitted this module from GPTQ work."""

        # gptq has no dynamic method of full override (removal)
        t = self.tasks.get(module.name, False)
        if t is False:
            return True
        else:
            return False

    @staticmethod
    def _hessian_accumulation_settings(task: GPTQ) -> Tuple[Any, ...]:
        """Settings that alter the numerical result of Hessian accumulation; members must match to share `H`."""
        hessian = task.qcfg.hessian
        return (
            str(hessian.staging_dtype),
            hessian.chunk_size,
            hessian.chunk_bytes,
            # The sink-row cap rescales rows before `X^T X` (issue #4742).
            # Compare the *effective* cap, not the configured one: `desc_act`
            # and `act_group_aware` decide whether the cap applies at all, so
            # equal configured caps can still accumulate different Hessians
            # (#5855).
            task.sink_row_cap_median_multiple(),
        )

    def _shared_input_task_signature(self, task: Any) -> Optional[Tuple[Any, ...]]:
        """Numerical capture contract; ``None`` excludes the task from sharing.

        GPTQ and ADMM-Q accumulate the same Hessian. GPTAQ and FOEM each
        require their own signature and the same native-delta mode within
        the group because ``dXXT`` must be adopted together with ``H``. JointQ
        gets its own signature because it keeps the finalized Hessian across
        its warm start and refinement, and it adopts ``H`` only. Every
        signature includes the effective sink-row cap because it rescales
        the activations before both ``H`` and ``dXXT`` (#5855).
        """

        if getattr(task.qcfg, "drq", None) is not None:
            # DRQ keeps its own bounded calibration-row reservoir, so a shared
            # Hessian capture would leave the follower without rows.
            return None
        if type(task) is SignRound:
            # SignRound keeps its own calibration row reservoir, so siblings
            # with the same input still capture their own rows.
            return None
        if type(task) in (GPTQ, ADMMQ, QuantEase, VQRound):
            return ("gptq", task.columns, *self._hessian_accumulation_settings(task))
        if isinstance(task, QEP) and task.lpcd is None:
            return (type(task), task.columns, task._paired_expert, task.sink_row_cap_median_multiple())
        if type(task) is GPTAQ:
            return ("gptaq", task.columns, bool(task._use_native_delta), task.sink_row_cap_median_multiple())
        if type(task) is Qronos:
            return ("qronos", task.columns, bool(task._use_native_delta), task.sink_row_cap_median_multiple())
        if type(task) is FOEM:
            return ("foem", task.columns, bool(task.gptaq), task.sink_row_cap_median_multiple())
        if type(task) is ResComp:
            return ("rescomp", task.columns, bool(task._use_native_delta), task.sink_row_cap_median_multiple())
        if type(task) is IterativeGPTQ:
            return ("iterative", task.columns, *self._hessian_accumulation_settings(task))
        if type(task) is JointQ:
            # JointQ accumulates the same ``X^T X`` as GPTQ, but it keeps the
            # finalized Hessian across its warm start and refinement. Give it
            # its own cohort so a shared capture never spans the two kinds.
            return ("jointq", task.columns, *self._hessian_accumulation_settings(task))
        return None

    def _shared_input_task_enabled(self, task: Any) -> bool:
        if getattr(task.qcfg, "drq", None) is not None:
            return False
        return bool(task.qcfg.hessian.dedup_shared_inputs)

    def _shared_input_begin_cohort(self, tasks: Dict[str, Any], subset_names: List[str]) -> None:
        # A factor cache belongs to one capture cohort.  Never let a later
        # layer or subset reuse artifacts from a prior cohort.
        for name in subset_names:
            task = tasks.get(name)
            if type(task) is GPTQ:
                task.clear_shared_hessian_cache()

    def _shared_input_task_adopt(self, follower: Any, leader: Any) -> None:
        follower.adopt_hessian_from(leader)
        if type(leader) is GPTQ and type(follower) is GPTQ:
            # Publish the factor cache only after the follower owns its Hessian
            # copy. The leader's cache was cleared when this cohort began, so
            # its first follower creates the cache and the rest join it.
            cache = leader._shared_hessian_cache
            if cache is None:
                cache = SharedHessianFactorCache(
                    self._shared_input_capture_generation,
                    leader.name,
                    leader=leader.name,
                )
                leader.attach_shared_hessian_cache(cache)
            follower.attach_shared_hessian_cache(cache)

    def pre_process_fwd_hook(self, name: str) -> Callable[[Module, Tuple[torch.Tensor, ...], torch.Tensor], None]:
        """Returns the forward hook that feeds captured batches into the GPTQ task."""

        capture_nvfp4 = getattr(getattr(self, "qcfg", None), "activation_mode", None) == "w4a_nvfp4"
        if self.shared_input_leader(name) is not None:
            def skip(module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
                """Follower of a shared-input group: the leader collects this module's Hessian."""

                if capture_nvfp4:
                    self._record_activation_amax(name, inp[0], module)
                del module, inp, out
            return skip

        def tmp(module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor):
            """Records one activation batch for GPTQ Hessian/statistics accumulation."""

            g = self.tasks[name]  # noqa: F821
            # GPTQ, GPTAQ and FOEM accumulate only `X^T X` from the module
            # input; none of them reads the forward output, so slicing,
            # gathering and copying `out` once per sample was work thrown away:
            # a `kept_tokens x out_features` copy per sample per hooked module,
            # plus a `nonzero` sync for every boolean index on CUDA (#5724).
            # A task that needs the output opts in with `needs_module_output`.
            needs_out = bool(getattr(g, "needs_module_output", False))
            if isinstance(g, QEP) and g.lpcd is not None:
                out = self._residual_capture.take(g.residual_path)
            elif not needs_out:
                out = None
            batch_idx = self.current_batch_index()
            inp_tensor = inp[0]
            mask_tls = getattr(self, "_mask_tls", None)
            keep_mask = getattr(mask_tls, "value", None)
            all_kept = getattr(mask_tls, "all_kept", None) if mask_tls is not None else None
            sample_all_kept = getattr(mask_tls, "sample_all_kept", None) if mask_tls is not None else None
            moe_affinity = getattr(self, "_moe_affinity", None)
            if moe_affinity is not None and moe_affinity.has_expert(name):
                # The padding flag can be false even when the calibration
                # mask excludes real attention-sink tokens.
                if (
                    getattr(mask_tls, "padding_value", None) is keep_mask
                    and getattr(mask_tls, "mask_has_padding", None) is False
                ):
                    keep_mask = None
                rows, row_weights = moe_affinity.calibration_rows(
                    name,
                    inp_tensor,
                    keep_mask,
                    all_kept=all_kept is True,
                )
                g.add_batch(rows.data, None, batch_index=batch_idx, row_weights=row_weights)
                return
            if capture_nvfp4:
                self._record_activation_amax(name, inp_tensor, module)
                if self._activation_headroom_probe:
                    del inp, out
                    return
            # MLA attention feeds `kv_b_proj` a single-head 4-D latent, whose
            # `shape[:2]` never matches the `[B, S]` mask; drop the unit head
            # axis so the padding/sink branches below apply to it too (#5389).
            # A 4-D Conv2d capture keeps its layout: its channel axis is not a
            # head axis and the unfold branch below owns it.
            if not isinstance(getattr(g, "module", None), torch.nn.Conv2d):
                inp_tensor = align_single_head_capture(inp_tensor, keep_mask)
                if torch.is_tensor(out):
                    out = align_single_head_capture(out, keep_mask)

            if (
                isinstance(getattr(g, "module", None), torch.nn.Embedding)
                and torch.is_tensor(inp_tensor)
                and torch.is_tensor(keep_mask)
                and inp_tensor.dim() == 2
                and keep_mask.ndim == 2
                and keep_mask.shape == inp_tensor.shape
            ):
                if all_kept is None:
                    all_kept = bool(keep_mask.all())
                if all_kept:
                    selected_ids = inp_tensor if inp_tensor.is_contiguous() else inp_tensor.contiguous()
                    if torch.is_tensor(out) and out.shape[:2] == inp_tensor.shape:
                        selected_out = out if out.is_contiguous() else out.contiguous()
                    else:
                        selected_out = out
                else:
                    keep_on_input = keep_mask.to(device=inp_tensor.device, dtype=torch.bool)
                    selected_ids = inp_tensor[keep_on_input].contiguous()
                    if torch.is_tensor(out) and out.shape[:2] == inp_tensor.shape:
                        selected_out = out[keep_on_input].contiguous()
                    else:
                        selected_out = out
                g.add_batch(
                    selected_ids.data, _capture_payload(selected_out), batch_index=batch_idx
                )  # noqa: F821
            elif (
                torch.is_tensor(inp_tensor)
                and torch.is_tensor(keep_mask)
                and inp_tensor.dim() >= 3
                and keep_mask.ndim == 2
                and keep_mask.shape[:2] == inp_tensor.shape[:2]
            ):
                out_tensor = out if torch.is_tensor(out) else None
                sink_weights = (
                    self._sink_row_weights(batch_idx, keep_mask.shape, inp_tensor.device)
                    if inp_tensor.dim() == 3
                    else None
                )
                # Keep per-sample boundaries here so batched calibration
                # accumulates GPTQ stats with the same semantics as batch_size=1.
                mask_tls = getattr(self, "_mask_tls", None)
                sample_has_tokens = getattr(mask_tls, "sample_has_tokens", None)
                if sample_all_kept is None:
                    sample_all_kept = keep_mask.all(dim=1).tolist()
                if sample_has_tokens is None:
                    sample_has_tokens = keep_mask.any(dim=1).tolist()
                for sample_index, has_tokens in enumerate(sample_has_tokens):
                    if not has_tokens:
                        continue

                    all_kept_sample = bool(sample_all_kept[sample_index])
                    if all_kept_sample:
                        sample_inp = inp_tensor[sample_index : sample_index + 1]
                        if not sample_inp.is_contiguous():
                            sample_inp = sample_inp.contiguous()
                        input_keep = None
                    else:
                        sample_keep = keep_mask[sample_index]
                        input_keep = sample_keep.to(device=inp_tensor.device)
                        sample_inp = inp_tensor[sample_index : sample_index + 1, input_keep, :].contiguous()
                    if out_tensor is not None and out_tensor.dim() >= 3 and out_tensor.shape[:2] == inp_tensor.shape[:2]:
                        if all_kept_sample:
                            sample_out = out_tensor[sample_index : sample_index + 1]
                            if not sample_out.is_contiguous():
                                sample_out = sample_out.contiguous()
                        else:
                            output_keep = sample_keep.to(device=out_tensor.device)
                            sample_out = out_tensor[sample_index : sample_index + 1, output_keep, :].contiguous()
                    else:
                        sample_out = out
                    # Without sink weights the call stays exactly the unweighted one.
                    if sink_weights is None:
                        weighted = {}
                    else:
                        weights = sink_weights[sample_index]
                        if input_keep is not None:
                            weights = weights[input_keep]
                        weighted = {"row_weights": weights}
                    g.add_batch(sample_inp.data, _capture_payload(sample_out), batch_index=batch_idx, **weighted)  # noqa: F821
            elif (
                torch.is_tensor(inp_tensor)
                and torch.is_tensor(keep_mask)
                and inp_tensor.dim() == 2
                and keep_mask.ndim == 2
                and inp_tensor.shape[0] == keep_mask.numel()
            ):
                # Routed experts reached through the MoE bypass and HF qwen2_moe's
                # shared expert are called on flattened `[B*S, H]` rows, so the
                # padded positions are not a separate batch dimension and the
                # `dim() >= 3` branch above never sees them. Filter the rows with
                # the same keep mask, one `add_batch` per sample, so a batched run
                # accumulates exactly the rows (and the same summation order) as
                # `batch_size=1`.
                out_tensor = out if torch.is_tensor(out) else None
                out_rows = (
                    out_tensor
                    if (
                        out_tensor is not None
                        and out_tensor.dim() >= 2
                        and out_tensor.shape[0] == inp_tensor.shape[0]
                    )
                    else None
                )
                mask_tls = getattr(self, "_mask_tls", None)
                sample_has_tokens = getattr(mask_tls, "sample_has_tokens", None)
                if sample_all_kept is None:
                    sample_all_kept = keep_mask.all(dim=1).tolist()
                if sample_has_tokens is None:
                    sample_has_tokens = keep_mask.any(dim=1).tolist()
                seq_len = int(keep_mask.shape[1])
                sink_weights = self._sink_row_weights(batch_idx, keep_mask.shape, inp_tensor.device)
                for sample_index, has_tokens in enumerate(sample_has_tokens):
                    if not has_tokens:
                        continue
                    start = sample_index * seq_len
                    all_kept_sample = bool(sample_all_kept[sample_index])
                    sample_keep = None
                    if all_kept_sample:
                        sample_inp = inp_tensor[start : start + seq_len]
                        if not sample_inp.is_contiguous():
                            sample_inp = sample_inp.contiguous()
                    else:
                        sample_keep = keep_mask[sample_index].to(device=inp_tensor.device, dtype=torch.bool)
                        sample_inp = inp_tensor[start : start + seq_len][sample_keep].contiguous()
                    if out_rows is not None:
                        if all_kept_sample:
                            sample_out = out_rows[start : start + seq_len]
                            if not sample_out.is_contiguous():
                                sample_out = sample_out.contiguous()
                        else:
                            sample_out = out_rows[start : start + seq_len][sample_keep].contiguous()
                    else:
                        sample_out = out
                    if sink_weights is None:
                        weighted = {}
                    else:
                        weights = sink_weights[sample_index]
                        if sample_keep is not None:
                            weights = weights[sample_keep]
                        weighted = {"row_weights": weights}
                    g.add_batch(
                        sample_inp.data,
                        _capture_payload(sample_out),
                        batch_index=batch_idx,
                        **weighted,
                    )  # noqa: F821
            elif (
                torch.is_tensor(inp_tensor)
                and torch.is_tensor(keep_mask)
                and inp_tensor.dim() == 2
                and keep_mask.ndim == 2
                and inp_tensor.shape[0] != keep_mask.numel()
            ):
                # Natively routed experts are called on `[routed_rows, H]`
                # rows: the router selected a subset of the batch, so the row
                # count is unrelated to the keep mask. ``register_moe_root_capture_hook``
                # zeroed the padded rows before routing, but the router still
                # routed and counted them. Drop every all-zero row here so a
                # padding-only expert never reaches GPTQ with a zero Hessian
                # (which would let ``_neutralize_dead_columns`` zero its whole
                # weight), and so `nsamples` counts only real calibration rows.
                self._warn_routed_sink_weight(name)
                mask_tls = getattr(self, "_mask_tls", None)
                padding_present = getattr(mask_tls, "mask_has_padding", None)
                if padding_present is None:
                    padding_present = not bool(keep_mask.all())
                if padding_present:
                    # ``torch.any`` reduces directly on the captured rows; the
                    # previous ``(inp_tensor != 0).any`` materialized a full
                    # boolean plane before the same reduction.
                    keep_rows = torch.any(inp_tensor, dim=-1)
                    kept_inp = inp_tensor[keep_rows].contiguous()
                    if (
                        torch.is_tensor(out)
                        and out.dim() >= 2
                        and out.shape[0] == inp_tensor.shape[0]
                    ):
                        kept_out = out[keep_rows.to(device=out.device)].contiguous()
                    else:
                        kept_out = out
                    g.add_batch(
                        kept_inp.data,
                        _capture_payload(kept_out),
                        batch_index=batch_idx,
                    )  # noqa: F821
                else:
                    g.add_batch(
                        inp_tensor.data,
                        _capture_payload(out),
                        batch_index=batch_idx,
                    )  # noqa: F821
            else:
                g.add_batch(
                    inp_tensor.data,
                    _capture_payload(out),
                    batch_index=batch_idx,
                )  # noqa: F821
            del inp, out
        return tmp

    def _sink_row_weights(self, batch_index, grid_shape, device) -> Optional[torch.Tensor]:
        """Return this batch's ``[B, S]`` attention-sink row weights on ``device``, or ``None``.

        ``None`` when ``CalibrationConfig.has_attn_sink_weight`` is off, the batch has no
        BOS token, or the keep-mask grid does not match the calibration rows
        (for example a VLM whose forward expands image placeholders); such
        batches keep weight 1, as ``SinkTokenPolicy(exclude=False)`` keeps
        their rows. The weights are indexed with the same row mask as the
        captured rows.
        """

        weights = self.calibration_row_weights(batch_index)
        if weights is None or tuple(weights.shape) != tuple(grid_shape):
            return None
        return weights.to(device=device)

    def _warn_routed_sink_weight(self, name: str) -> None:
        """Warn once that natively routed expert rows keep weight 1."""

        calibration = getattr(self, "calibration", None)
        if (
            calibration is None
            or not calibration.has_attn_sink_weight
            or getattr(self, "_routed_sink_weight_warned", False)
        ):
            return
        self._routed_sink_weight_warned = True
        log.warn(
            "Calibration: Weighted SinkTokenPolicy does not reach natively routed experts such as "
            f"`{name}`: their rows are not token positions, so they keep weight 1."
        )

    def register_moe_root_capture_hook(self, moe_block: Module, moe_block_name: str, handles: List[Any]) -> bool:
        """Zero calibration padding rows on the MoE block input.

        Natively routed experts run through the model's own router, so their
        forward hooks see `[routed_rows, H]` rows whose count is unrelated to the
        calibration keep mask and the padding cannot be filtered there. Zeroing
        the padded rows of the MoE input makes them contribute exactly nothing to
        every expert Hessian while leaving real rows untouched.
        """

        del moe_block_name
        if not getattr(self, "preserve_batch_keep_mask", False):
            return False
        return install_moe_padding_zero_hook(self, moe_block, handles)

    def _w_wq_diff(self, module: NamedModule, wq: torch.Tensor) -> torch.Tensor:
        """Build the FP32 ``w - wq`` EoRA consumes.

        When AUTO_NF12 kept the packed source alive, fuse the widening decode
        with the subtraction so the source is never materialized as FP32. The
        packed bytes are released in all cases; an unavailable native path falls
        back to the dense expression.
        """

        packed_source = module.state.pop("auto_dtype_cast_packed_source", None)
        if packed_source is not None:
            fused = None
            try:
                from ..utils.auto_dtype_cast import fused_w_minus_wq

                # ``wq`` is GPTQ's reconstruction in the source dtype; the
                # fused op needs an FP32 operand. The original tensor stays
                # untouched for replay and packing.
                wq_fp32 = wq if wq.dtype == torch.float32 else wq.to(dtype=torch.float32)
                fused = fused_w_minus_wq(packed_source, wq_fp32)
            except Exception:  # noqa: BLE001 - fall back to the dense expression
                fused = None
            finally:
                from ..utils.auto_dtype_cast import release_packed_source_storage

                release_packed_source_storage(packed_source)
            if fused is not None:
                return fused
        return module.weight.data.to(dtype=torch.float32) - wq.to(dtype=torch.float32)

    def process(
        self,
        module: NamedModule,
        device: torch.device = None,
        subset: Optional[Dict[str, NamedModule]] = None,
        previous_subset: Optional[Dict[str, NamedModule]] = None,
        subset_index: Optional[int] = None,
        subset_total: Optional[int] = None,
    ):
        """Runs GPTQ quantization for one module and stores pack-ready tensors."""

        # Reset peak memory stats
        #torch.cuda.reset_peak_memory_stats()
        base_title = f"Quantizing {module.name} in layer"
        self.draw_progress(base_title)

        # logger.info(f"Quantizing module START: {name}, {gptq[name].shape()}")
        ## Need to return the quantized_weight for offloading
        with self.lock:
            g = self.tasks[module.name]

        expected_device = getattr(module, "target_device", None)
        if expected_device is None:
            expected_device = getattr(module.module, "target_device", None)
        if expected_device is None:
            expected_device = get_device(module.module)

        if expected_device is not None:
            expected_device = torch.device(expected_device)

            module_weight = getattr(module.module, "weight", None)
            if module_weight is not None:
                assert module_weight.device == expected_device, (
                    f"Module '{module.full_name}' weight device {module_weight.device} does not match "
                    f"assigned target device {expected_device}."
                )
                assert module_weight.data.device == expected_device, (
                    f"Module '{module.full_name}' weight.data device {module_weight.data.device} does not match "
                    f"assigned target device {expected_device}."
                )

            g_module = getattr(g, "module", None)
            g_weight = getattr(g_module, "weight", None) if g_module is not None else None
            if g_weight is not None:
                assert g_weight.device == expected_device, (
                    f"GPTQ task for module '{module.full_name}' expected device {expected_device}, "
                    f"but found weight on {g_weight.device}."
                )
                assert g_weight.data.device == expected_device, (
                    f"GPTQ task for module '{module.full_name}' weight.data on {g_weight.data.device} "
                    f"does not match target device {expected_device}."
                )

            # Read the Hessian's device through the task instead of binding it
            # to a local: GPTAQ/FOEM hand their `[C, C]` accumulator to the
            # quantizer and rebind it to a permuted copy, so a local reference
            # kept the original unpermuted fp32 Hessian alive across
            # `g.quantize()` and its peak (#5026).
            if getattr(g, "H", None) is not None:
                cpu_retry = (
                    expected_device.type == "cuda" and g.H.device.type == "cpu"
                    and getattr(g, "hessian_on_cpu_after_oom", False)
                )
                assert torch.device(g.H.device) == expected_device or cpu_retry, (
                    f"GPTQ Hessian tensor for '{module.full_name}' lives on {g.H.device}, expected {expected_device}."
                )
                # No local may be bound here. GPTAQ/FOEM release the task
                # Hessian themselves and then rebind `H` to the permutation,
                # so a surviving reference keeps the original unpermuted
                # [C, C] fp32 copy alive across the whole quantize -- including
                # the peak, where `H`, `dXXT` and the inverse are all live
                # (#5026). 784 MiB for an 8B down_proj.

            if expected_device.type == "cuda" and torch.cuda.is_available():
                current_cuda_device = torch.device("cuda", torch.cuda.current_device())
                assert current_cuda_device == expected_device, (
                    f"CUDA thread context {current_cuda_device} does not match expected device {expected_device} "
                    f"while processing '{module.full_name}'."
                )
            if expected_device.type == "npu" and HAS_NPU:
                current_npu_device = torch.device("npu", torch.npu.current_device())
                assert current_npu_device == expected_device, (
                    f"NPU thread context {current_npu_device} does not match expected device {expected_device} "
                    f"while processing '{module.full_name}'."
                )

        try:
            wq, q_scales, q_zeros, q_g_idx, duration, avg_loss, damp_percent, nsamples = g.quantize()
        except BaseException:
            # `free()` below is the success-path teardown. A failing quantize
            # must still drop the `[C, C]` accumulator, or the task pins it
            # until the processor is torn down. Only the Hessian state is
            # released: the module and quantizer are left intact for the
            # failed-run cleanup (#5026).
            release = getattr(g, "release_hessian_state", None)
            if release is not None:
                try:
                    release()
                except Exception:  # pragma: no cover - teardown must not mask
                    log.warning(
                        "GPTQProcessor: releasing the Hessian for '%s' failed after a "
                        "quantize error; the original exception is re-raised.",
                        module.full_name,
                    )
            release_handoff = getattr(g, "release_replay_pack", None)
            if release_handoff is not None:
                release_handoff()
            raise

        # The block pass publishes its replay tensor and the exact packing
        # source together. Consume that handoff once, after the last
        # calibration forward and before writing any module state: a missing
        # handoff is not a lossless replay, it means the solver bypassed the
        # finalization boundary (#5960), so the refusal must leave the module
        # untouched. Only a distinct exact source is offloaded; a lossless
        # pass packs the installed replay copy.
        handoff = g.take_replay_pack()

        gsq_diagnostics = getattr(g, "gsq_diagnostics", None)
        if gsq_diagnostics is not None:
            module.state["gsq_diagnostics"] = gsq_diagnostics
        iterative = getattr(g, "iterative_gptq_diagnostics", None)
        if iterative:
            module.state["iterative_gptq_diagnostics"] = iterative
            with self.lock:
                self.iterative_gptq_diagnostics[module.full_name] = iterative
        jointq_diagnostics = getattr(g, "jointq_diagnostics", None)
        if jointq_diagnostics:
            module.state["jointq_diagnostics"] = jointq_diagnostics
        admmq_diagnostics = getattr(g, "admmq_diagnostics", None)
        if admmq_diagnostics is not None:
            entry = dict(admmq_diagnostics)
            entry["module"] = module.full_name
            entry["layer_index"] = module.layer_index
            module.state["admmq_diagnostics"] = entry
            with self.lock:
                self.admmq_diagnostics[module.full_name] = entry
        tsgo_diagnostics = getattr(g, "tsgo_diagnostics", None)
        if tsgo_diagnostics:
            entry = dict(tsgo_diagnostics)
            entry["module"] = module.full_name
            entry["layer_index"] = module.layer_index
            module.state["tsgo_diagnostics"] = entry
            with self.lock:
                self.tsgo_diagnostics[module.full_name] = entry
        drq_diagnostics = getattr(g, "drq_diagnostics", None)
        if drq_diagnostics is not None:
            entry = dict(drq_diagnostics)
            entry["module"] = module.full_name
            entry["layer_index"] = module.layer_index
            module.state["drq_diagnostics"] = entry
        osaq_diagnostics = getattr(g, "osaq_diagnostics", None)
        if osaq_diagnostics is not None:
            entry = dict(osaq_diagnostics)
            entry["module"] = module.full_name
            entry["layer_index"] = module.layer_index
            module.state["osaq_diagnostics"] = entry

        if PAIR_CAPTURE_STATE_KEY in module.state:
            module.state["lpcd_pair_bits"] = int(g.qcfg.bits)

        workspace_summary = getattr(g, "_borrow_workspace_last_summary", None)
        workspace_totals = getattr(g, "_borrow_workspace_totals", None)

        module.stream_state_payload_to_cpu(
            {
                "q_scales": q_scales,
                "q_zeros": q_zeros,
                "q_g_idx": q_g_idx,
            },
        )
        del q_scales, q_zeros, q_g_idx

        if not handoff.pack_source_is_replay:
            module.stream_state_payload_to_cpu({"pack_wq": handoff.pack_source})
        del handoff

        ## Assign the quantized weight to the weight
        #gptq[name].layer.weight.data = q_full_weight.to(device=gptq[name].device)

        ## Offload the quantized weight to CPU for EoRA
        #quantized_weights['model.layers.%d.%s' % (module_index, name)] = q_full_weights.cpu()

        # if task is not None:
        #     task.get_logger().report_scalar(
        #         title='Quantization Loss',
        #         series=f'layer_{module_index}_loss',
        #         value=avg_loss,
        #         iteration=name_index,
        #     )
        #
        #     task.get_logger().report_scalar(
        #         title='Quantization Time',
        #         series=f'layer_{module_index}_time',
        #         value=duration,
        #         iteration=name_index,
        #     )



        extra = {PROCESS_USED_MEMORY: self.device_memory_report()}
        if workspace_summary:
            requests = int(workspace_summary.get("requests", 0) or 0)
            if requests:
                hit_rate = float(workspace_summary.get("hit_rate", 0.0) or 0.0)
                chunk_rows = workspace_summary.get("chunk_rows")
                extra["workspace_cache_requests"] = str(requests)
                extra["workspace_cache_hit_rate"] = f"{hit_rate:.1%}"
                extra["workspace_stage_dtype"] = workspace_summary.get("staging_dtype", "")
                if chunk_rows is not None:
                    extra["workspace_chunk_rows"] = str(chunk_rows)
        if workspace_totals:
            total_requests = int(workspace_totals.get("requests", 0) or 0)
            if total_requests:
                cumulative_hit_rate = (
                    float(workspace_totals.get("materialized_hits", 0) or 0.0) / total_requests
                )
                extra["workspace_total_requests"] = str(total_requests)
                extra["workspace_total_hit_rate"] = f"{cumulative_hit_rate:.1%}"

        self.record_stat_row(
            module, loss=avg_loss, nsamples=nsamples, damp=f"{damp_percent:.5f}", duration=duration, extra=extra
        )

        g.log_workspace_stats(context="gptq_process")

        if self.calculate_w_wq_diff:
            # diff in float32
            w_wq_diff = self._w_wq_diff(module, wq)
            # assert module.weight.data.dtype in (torch.float16, torch.bfloat16)

            with self.lock:
                module.state.update({
                    "w_wq_diff": w_wq_diff,
                })

        with self.lock:
            self.tasks[module.name].free()

            # logger.info(f"Quantizing module END: {name}, {gptq[name].shape()}")
            if self.calculate_w_wq_diff:
                module.state.update({
                    # The following EoRA pass rematerializes the dense module.
                    # Preserve GPTQ's reconstructed weight in independent
                    # storage before exposing ``wq`` through the parameter.
                    "wq": snapshot_eora_reconstructed_weight(wq),
                })

        # single largest deallocation of vram happens here
        module.weight.data = wq
        if self.qcfg.activation_mode == "w4afp8":
            enable_w4afp8_replay(module.module)
        elif self.qcfg.activation_mode == "w4a_nvfp4":
            recipe = self._target_recipe(module.full_name, module.module)
            if recipe is not None and nvfp4_uses_headroom(recipe):
                try:
                    scale = self._activation_global_scales.pop(module.full_name)
                except KeyError as exc:
                    raise RuntimeError(
                        f"Missing calibrated NVFP4 headroom scale for `{module.full_name}`."
                    ) from exc
            else:
                observed = self._activation_amax.get(
                    module.full_name, self._activation_amax.get(module.name)
                )
                if observed is None:
                    observed = 0.0
                elif torch.is_tensor(observed):
                    observed = float(observed.item())
                    if not math.isfinite(observed):
                        raise ValueError(
                            f"NVFP4 calibration input for `{module.full_name}` "
                            "contains NaN or infinity."
                        )
                scale = float(nvfp4_global_scale(
                    observed, recipe=recipe or self.qcfg.activation_recipe or "least_squares"
                ))
            module.state["activation_global_scale"] = scale
            enable_w4a_nvfp4_replay(
                module.module, scale, recipe or self.qcfg.activation_recipe or "least_squares"
            )

    @property
    def checkpoint_subset_boundaries(self) -> bool:
        """Plain GPTQ leaves its whole result in the weight and ``module.state``.

        EoRA diffs, W4A activation replay and GSQ/ADMM-Q diagnostics keep
        state elsewhere, so those runs stay on layer boundaries.
        """
        return (
            self.qcfg.method == METHOD.GPTQ
            and self.qcfg.activation_mode is None
            and getattr(self.qcfg, "gsq", None) is None
            and not _drq_requested(self.qcfg)
            and not _osaq_requested(self.qcfg)
            and not self.calculate_w_wq_diff
        )

    def module_result_statistic(self, module: NamedModule) -> Optional[torch.Tensor]:
        """The normalized Hessian ``process()`` will solve against."""
        task = self.tasks.get(module.name)
        if not self.checkpoint_subset_boundaries or type(task) is not GPTQ:
            return None
        return task.snapshot_hessian(target_device=CPU)

    def module_result_state_dict(self, module: NamedModule) -> Optional[Dict[str, Any]]:
        if not self.checkpoint_subset_boundaries:
            return None
        module.stream_sync()
        state = {
            key: module.state[key]
            for key in ("q_scales", "q_zeros", "q_g_idx", "pack_wq")
            if key in module.state
        }
        state["weight"] = module.module.weight.data
        state["stat"] = self.module_stat_row(module)
        return state

    def load_module_result_state_dict(self, module: NamedModule, state: Dict[str, Any]) -> None:
        with self.lock:
            task = self.tasks.get(module.name)
            if task is not None:
                task.free()
        weight = module.module.weight
        weight.data = state["weight"].to(device=weight.device)
        for key in ("q_scales", "q_zeros", "q_g_idx", "pack_wq"):
            if key in state:
                module.state[key] = state[key]
        self.restore_stat_row(state["stat"])

    # submodule_finalized is called in reverse after all next sequential processes are called
    def submodule_finalize(self, module: NamedModule, model: BaseQModel, **kwargs):
        """Creates the quantized module and packs the saved GPTQ tensors into it."""

        # generate complete, safe to move to cpu
        # module.weight.data = move_to(module.state.pop("wq"), device=CPU) # large weights is slow to init on cpu

        # cleanup all memory or states vars persistently added by this processor
        module.stream_sync()
        # Finalization is already isolated per module. Do not hold the
        # processor-wide lock while accessing NamedModule wrappers: they take
        # the parent module lock, while create_quant_module/pack_module take
        # these locks in the opposite order. EoRA enables this path through
        # calculate_w_wq_diff, so the mixed order can deadlock multi-GPU runs.
        if self.calculate_w_wq_diff:
            module.weight.data = module.state.pop("wq").to(CPU)

        module.state.pop("lpcd_pair_bits", None)
        module.state.pop("w", None)  #
        module.state.pop("w_wq_diff", None)

        # A module that never reached the EoRA diff step (skipped process or an
        # error path) may still hold the packed source.
        packed_source = module.state.pop("auto_dtype_cast_packed_source", None)
        if packed_source is not None:
            from ..utils.auto_dtype_cast import release_packed_source_storage

            release_packed_source_storage(packed_source)

        # need to clone to due to steamed pinned memory and access on diff thread
        q_zeros = module.state.pop("q_zeros").clone()
        q_scales = module.state.pop("q_scales").clone()
        q_g_idx = module.state.pop("q_g_idx").clone()

        assert q_zeros.device == CPU
        assert q_scales.device == CPU
        assert q_g_idx.device == CPU

        packed_layer = model.model.get_submodule(module.full_name)
        # Exact FP32 reconstruction kept by the quantizer when the replay copy
        # cannot round-trip the packing codes (#5721).
        pack_wq = module.state.pop("pack_wq", None)
        module_label = getattr(module, "full_name", getattr(module, "name", ""))
        parent_key = getattr(module, "full_name", getattr(module, "name", None))

        timer = getattr(model, "quant_region_timer", None)

        # Build and pack the kernel off-model and publish it only once packing
        # has returned. Installing the empty kernel first left a projection
        # without `qweight`/`qzeros`/`scales` in the tree when a Ctrl-C or an
        # exception landed in `pack_module`, and every later forward then
        # raised `AttributeError` (issue #5089).
        create_start = time.perf_counter() if timer is not None else None
        with parent_module_lock(parent_key):
            options = {"init_kwargs": self._signed_kwargs} if getattr(self, "_signed_kwargs", None) else {}
            qmodule = self.build_quant_module(module, model, model.qlinear_kernel, **options)
        if timer is not None and create_start is not None:
            timer.record(
                "submodule_finalize_create",
                time.perf_counter() - create_start,
                source=module_label,
            )

        if qmodule is None:
            # The resolved config excluded this module from quantization.
            return

        # pack module
        if self.qcfg.activation_mode == "w4a_nvfp4":
            qmodule.activation_global_scale.fill_(module.state.pop("activation_global_scale"))
        if not isinstance(qmodule, (model.qlinear_kernel, TorchQuantEmbeddings)):
            raise TypeError(f"Unexpected packing kernel for `{module.full_name}`: {type(qmodule).__name__}")
        pack_start = time.perf_counter() if timer is not None else None
        with log_time_block(
            "pack",
            logger=log,
            module_name=module_label,
        ):
            with parent_module_lock(parent_key):
                replay_weight = packed_layer.weight.data
                if pack_wq is not None:
                    # Pack from the exact reconstruction, not the narrowed
                    # replay copy, so the stored codes match the quantizer's.
                    packed_layer.weight.data = pack_wq
                try:
                    packer_label = pack_module(
                        module=qmodule,
                        layer=packed_layer,
                        name=module.full_name,
                        scales=q_scales,
                        zeros=q_zeros,
                        g_idx=q_g_idx,
                        quantization=self.qcfg,
                        device=module.state.get("quant_device"),
                    )
                finally:
                    # The exact source is only a packing input. Drop it even
                    # when packing fails so a dense FP32 buffer never survives
                    # the handoff (#5960).
                    if pack_wq is not None:
                        packed_layer.weight.data = replay_weight
        if timer is not None and pack_start is not None:
            timer.record(
                "submodule_finalize_pack",
                time.perf_counter() - pack_start,
                source=f"{module_label} [{packer_label or 'module.pack_original'}]",
            )

        del q_scales, q_zeros, q_g_idx
        self.publish_quant_module(module, model, qmodule)

    def finalize(self, model: BaseQModel, **kwargs):
        """Marks the model as GPTQ-quantized and runs shared finalization logic."""

        # print("finalize")
        # print_module_tree(model.model)
        if self._feed_runtime is not None:
            self._feed_runtime.clear()

        if self.iterative_gptq_diagnostics:
            model.iterative_gptq_diagnostics = {"layers": dict(self.iterative_gptq_diagnostics)}
        self._publish_feed_diagnostics(model)
        self._publish_admmq_diagnostics(model)
        self._publish_tsgo_diagnostics(model)

        # set quantized state
        model.quantized = True
        # Every module can be excluded. Such a run has nothing to save.
        model._quantized_no_module = not any(is_packed_module(child) for child in model.model.modules())
        # GPTAQ and FOEM are GPTQ options, so their artifacts are plain
        # GPTQ checkpoints. ADMM-Q is its own method whose tensors still
        # use the GPTQ packing contract; keeping the method lets the
        # checkpoint restore the solver settings it recorded in `meta`.
        # OSTQuant is also its own method that exports the GPTQ layout; keep
        # it so the checkpoint records the fused transformation provenance.
        if model.quantize_config.method not in (
            METHOD.ADMMQ,
            METHOD.QUANTEASE,
            METHOD.SIGNROUND,
            METHOD.VQROUND,
            METHOD.OSTQUANT,
            METHOD.OMNIQUANT,
            METHOD.QESC,
            METHOD.TSGO,
            METHOD.TWLA,
        ):
            model.quantize_config.method = METHOD.GPTQ

        super().finalize(model=model, **kwargs)

    def _publish_admmq_diagnostics(self, model: BaseQModel) -> None:
        """Publish per-module ADMM-Q telemetry on the model.

        The solver keeps diagnostics on each task, which disappears when the
        layer is packed. Aggregating here preserves the run's early-stop,
        max-iteration, RTN-fallback and refinement history for the caller. The
        payload is runtime-only: it is never written to the checkpoint config.
        One info line reports the float64 factorization cost, and one warning
        is logged only when a layer was skipped, fell back to RTN, or produced
        a non-finite condition number.
        """

        with self.lock:
            entries = dict(self.admmq_diagnostics)
        if not entries:
            return

        summary = summarize_admmq_diagnostics(entries)
        model.admmq_diagnostics = {"layers": entries, "summary": summary}

        eigh = summary["eigh_seconds"]
        if eigh["max"] is not None:
            log.info(
                "ADMM-Q: float64 eigh %.2fs summed across layers (median %.3fs, max %.3fs).",
                summary["eigh_seconds_total"],
                eigh["median"],
                eigh["max"],
            )

        alert = admmq_diagnostics_alert(summary)
        if alert is not None:
            log.warn(
                "ADMM-Q diagnostics: %s; per-module records are on "
                "model.admmq_diagnostics",
                alert,
            )

    def _publish_feed_diagnostics(self, model: BaseQModel) -> None:
        if self._feed_runtime is None:
            return
        with self.lock:
            entries = {key: dict(value) for key, value in self.feed_diagnostics.items()}
        if entries:
            model.feed_diagnostics = {"layers": entries}

    def _publish_tsgo_diagnostics(self, model: BaseQModel) -> None:
        with self.lock:
            entries = dict(self.tsgo_diagnostics)
        if entries:
            model.tsgo_diagnostics = {"layers": entries}

    calibration_dataset_owner = "GPTQProcessor"

    def name(self) -> str:
        """Returns `gptaq` when GPTAQ overrides are active, otherwise `gptq`."""

        # TODO fix me..this hacks inherited base class logic, why not override name in gptaq?
        qcfg = self.qcfg_dynamic if self.qcfg_dynamic is not None else self.qcfg
        if qcfg.gptaq is not None:
            return "gptaq"
        if qcfg.qronos is not None:
            return "qronos"
        if qcfg.foem is not None:
            return "foem"
        if qcfg.rescomp is not None:
            return "rescomp"
        if qcfg.method == METHOD.ADMMQ:
            return "admmq"
        if qcfg.method == METHOD.QUANTEASE:
            return "quantease"
        if qcfg.method == METHOD.SIGNROUND:
            return "signround"
        if qcfg.method == METHOD.VQROUND:
            return "vqround"
        if qcfg.method == METHOD.TSGO:
            return "tsgo"
        if qcfg.method == METHOD.OSTQUANT:
            return "ostquant"
        if qcfg.iterative is not None:
            return "iterative_gptq"
        if qcfg.jointq is not None:
            return "jointq"
        if qcfg.magr is not None:
            return "magr"
        if qcfg.astro is not None:
            return "astro"
        if qcfg.osaq is not None:
            return "osaq"
        return "gptq"

    def _release_host_buffers(self, *tensors: torch.Tensor) -> None:
        """Retain the old cleanup hook for streaming tests and external callers.

        Host buffers are now owned by the stream ticket lifecycle instead of a
        dedicated GPTQProcessor pool, so release is intentionally a no-op.
        """
        _ = tensors

    def has_captured_input_ids(self, name: str) -> bool:
        """Reports whether the module saw at least one captured forward batch."""

        return self.tasks[name].fwd_counter > 0
