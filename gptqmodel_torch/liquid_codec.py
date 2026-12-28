# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone waveform analysis, finite scalar quantization and speech synthesis."""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .attention_keys import canonicalize_attention_key
from .checkpoint import _checkpoint_index, rename_checkpoint_keys
from .checkpoint_metadata import checkpoint_config, source_file
from .lfm2 import import_lfm_mlp_key
from .lfm_audio import dense_lfm_backbone
from .llama import _positive_int


_DEFAULTS = {
    "encoder_dim": 512, "encoder_conv_dim": 256, "stft_n_fft": 1280, "stft_hop_length": 320,
    "stft_win_length": 1280, "stft_frame_stack": 6, "quantizer_dim": 256, "n_q": 12,
    "decoder_window": 30, "sampling_rate": 24000,
}
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _lfm_config(width, window):
    attention = "full_attention" if window is None else "sliding_attention"
    return {
        "model_type": "lfm3", "hidden_size": width, "intermediate_size": 2304, "layers_hidden": 8,
        "attention_heads": 8, "key_value_heads": 2, "head_dim": 64,
        "layer_types": [attention if index in (2, 4, 6) else "conv" for index in range(8)],
        "rope_parameters": {attention: {"rope_type": "default", "rope_theta": 1e6}},
        "vocab": 1, "max_position_embeddings": 131072, "sliding_window": window,
    }


def _checkpoint_name(name):
    for old, new in (("_frontend.", "frontend."), ("quantizer.fsq.", "quantizer.")):
        if name.startswith(old):
            return new + name[len(old):]
    name = import_lfm_mlp_key(name.replace(".feed_forward.", ".mlp."))
    name = canonicalize_attention_key(name)
    return name.replace(".self_attn.gate.", ".self_attn.g_proj.").replace(".self_attn.gate_proj.", ".self_attn.g_proj.")


class _FrontEnd(nn.Module):
    def __init__(self, bins, channels, width, stack):
        super().__init__()
        self.in_proj = nn.Conv1d(3 * bins, channels, 1)
        self.conv = nn.Conv1d(channels, channels, 3)
        self.out = nn.Conv1d(channels, width, stack, stride=stack)

    def forward(self, features):
        hidden = F.silu(self.in_proj(features.to(dtype=self.in_proj.weight.dtype)))
        return self.out(F.silu(self.conv(F.pad(hidden, (2, 0))))).mT


class _ScalarCodebooks(nn.Module):
    def __init__(self, width, num_codebooks, levels):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.int32, device="cpu"), persistent=False)
        bases = [math.prod(levels[:i]) for i in range(len(levels))]
        self.register_buffer("basis", torch.tensor(bases, dtype=torch.int32, device="cpu"), persistent=False)
        lattice_width = num_codebooks * len(levels)
        self.project_in = nn.Identity() if width == lattice_width else nn.Linear(width, lattice_width)
        self.project_out = nn.Identity() if width == lattice_width else nn.Linear(lattice_width, width)

    def encode(self, latents):
        latents = self.project_in(latents).float().unflatten(-1, (self.num_codebooks, -1))
        if not torch.isfinite(latents).all():
            raise ValueError("Non-finite codec latents")
        radius = (self.levels - 1) * 1.001 / 2
        offset = (self.levels % 2 == 0).float() * 0.5
        level = ((latents + (offset / radius).atanh()).tanh() * radius - offset).round().long()
        return ((level + self.levels // 2) * self.basis).sum(dim=-1).transpose(1, 2)

    def decode(self, codes):
        radix = codes.transpose(1, 2).unsqueeze(-1) // self.basis
        half = self.levels // 2
        latents = ((radix % self.levels - half) / half).flatten(-2)
        if isinstance(self.project_out, nn.Linear):
            latents = latents.to(self.project_out.weight.dtype)
        return self.project_out(latents)


class _OverlapAdd(nn.Module):
    def __init__(self, window_size, hop):
        super().__init__()
        self.hop = hop
        self.register_buffer("window", torch.hann_window(window_size, dtype=torch.float32))

    def forward(self, spectrum):
        window = self.window.float()
        window_size = window.numel()
        frames = spectrum.size(-1)
        frame_waves = torch.fft.irfft(spectrum, n=window_size, dim=1) * window[:, None]
        output_size = (1, window_size + (frames - 1) * self.hop)
        audio = F.fold(frame_waves, output_size, (1, window_size), stride=(1, self.hop))[:, 0, 0]
        envelope = F.fold(
            window.square().reshape(1, -1, 1).expand(1, -1, frames),
            output_size, (1, window_size), stride=(1, self.hop),
        )[0, 0, 0]
        return audio, envelope


@dataclass
class _CodecStream:
    owner: object
    cache: object = None
    audio: torch.Tensor | None = None
    envelope: torch.Tensor | None = None
    batch_size: int | None = None
    finished: bool = False


class LiquidCodec(nn.Module):
    """Convert normalized PCM and grouped codec frames on a single resident device."""

    def __init__(self, config):
        super().__init__()
        settings = {**config, **config.get("model", {})}
        options = {k: _positive_int(settings.get(k, default), k) for k, default in _DEFAULTS.items()}
        levels = settings.get("fsq_levels")
        if levels is None:
            levels = [8, 7, 6, 6]
        if not isinstance(levels, (list, tuple)) or not levels or any(type(n) is not int or n < 2 for n in levels):
            raise ValueError("Liquid Codec scalar codebooks require an integer level count of at least two per axis")
        self.codebook_size = math.prod(levels)
        if self.codebook_size >= 2**31:
            raise ValueError("Liquid Codec codebook size exceeds the supported range")
        self.sampling_rate = options["sampling_rate"]
        self.num_codebooks = options["n_q"]
        self.hop = options["stft_hop_length"]
        self.stack = options["stft_frame_stack"]
        self.frame_size = self.hop * self.stack
        self.fft_size = options["stft_n_fft"]
        self.tail = self.fft_size - self.hop
        if (
            self.fft_size != options["stft_win_length"] or self.tail < 2
            or self.frame_size <= (self.tail + 1) // 2
        ):
            raise ValueError("Invalid Liquid Codec FFT, window, or hop geometry")
        self.register_buffer(
            "analysis_window", torch.hann_window(self.fft_size, dtype=torch.float32, device="cpu"), persistent=False,
        )
        bins = self.fft_size // 2 + 1
        width = options["encoder_dim"]
        latent = options["quantizer_dim"]
        self.frontend = _FrontEnd(bins, options["encoder_conv_dim"], width, self.stack)
        self.encoder = nn.Module()
        self.encoder.lfm = dense_lfm_backbone(_lfm_config(width, None))
        self.to_quantizer = nn.Linear(width, latent)
        self.quantizer = _ScalarCodebooks(latent, self.num_codebooks, levels)
        self.decoder = nn.Module()
        self.decoder.lfm = dense_lfm_backbone(_lfm_config(width, options["decoder_window"]))
        self.decoder.lin = nn.Linear(width, 2 * bins)
        self.decoder.istft = _OverlapAdd(self.fft_size, self.hop)
        self.from_quantizer = nn.Linear(latent, width)
        self._stream_owner = object()

    @classmethod
    @torch.no_grad()
    def load(cls, src, *, device="cpu", dtype=None):
        """Load a released codec directory or its parent Omni checkpoint."""
        src = Path(src)
        metadata = checkpoint_config(src)
        if metadata.get("model_type") != "liquid_codec":
            src = source_file(src, "audio_tokenizer")
            metadata = checkpoint_config(src)
        if metadata.get("model_type") != "liquid_codec":
            raise ValueError("Expected a Liquid Codec checkpoint")
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Liquid Codec requires a CPU or CUDA device")

        index = rename_checkpoint_keys(_checkpoint_index(src), _checkpoint_name, "Liquid Codec")
        with torch.device("meta"):
            model = cls(metadata)
        expected = model.state_dict(keep_vars=True)
        missing = expected.keys() - index.keys()
        extra = index.keys() - expected.keys()
        if missing or extra:
            raise ValueError(f"Invalid Liquid Codec tensors: missing={sorted(missing)}, unexpected={sorted(extra)}")
        for name, ref in index.refs.items():
            if ref.shape != tuple(expected[name].shape) or ref.dtype not in _DTYPES:
                raise ValueError(f"Invalid Liquid Codec shape or dtype for {name}")
        dtype = index.refs["frontend.in_proj.weight"].dtype if dtype is None else dtype
        if dtype not in _DTYPES:
            raise ValueError("Liquid Codec dtype must be float16, bfloat16 or float32")
        # This small auxiliary model owns its CPU weights so loading many resident
        # codecs cannot retain a mapping descriptor for each tensor.
        for ref, tensor in index.load(granularity="tensor", zero_copy=False):
            key = ref.name
            owner, _, name = key.rpartition(".")
            cast = torch.float32 if key == "decoder.istft.window" else dtype
            value = tensor.to(device=device, dtype=cast)
            if isinstance(expected[key], nn.Parameter):
                value = nn.Parameter(value, requires_grad=False)
            setattr(model.get_submodule(owner), name, value)
        return model.to(device=device).eval()

    @torch.inference_mode()
    def encode(self, waveform):
        """Encode floating point PCM shaped `[batch, samples]` at `sampling_rate`."""
        if waveform.ndim != 2 or not waveform.numel() or not waveform.is_floating_point():
            raise ValueError("Liquid Codec requires nonempty floating point PCM with shape [batch, samples]")
        waveform = waveform.to(device=self.analysis_window.device, dtype=torch.float32)
        if not torch.isfinite(waveform).all():
            raise ValueError("Non-finite Liquid Codec PCM input")
        waveform = F.pad(waveform, (0, -waveform.size(-1) % self.frame_size))
        left = self.tail // 2
        waveform = F.pad(waveform, (left, self.tail - left), mode="reflect")
        spectrum = torch.stft(
            waveform, self.fft_size, hop_length=self.hop, window=self.analysis_window.float(),
            center=False, return_complex=True,
        )
        magnitude = spectrum.abs()
        scale = magnitude.clamp_min(1e-5)
        features = torch.cat((magnitude.log1p(), spectrum.real / scale, spectrum.imag / scale), dim=1)
        encoded = self.encoder.lfm(inputs_embeds=self.frontend(features)).last_hidden_state
        return self.quantizer.encode(self.to_quantizer(encoded).contiguous())

    def new_stream(self):
        """Create independent decoder state for one sequence or stable batch."""
        return _CodecStream(self._stream_owner)

    def _synthesize(self, codes, stream):
        latents = self.quantizer.decode(codes).to(self.from_quantizer.weight.dtype)
        embeddings = self.from_quantizer(latents).repeat_interleave(self.stack, dim=1)
        decoded = self.decoder.lfm(
            inputs_embeds=embeddings, cache=None if stream is None else stream.cache, use_cache=stream is not None,
        )
        if stream is not None:
            stream.cache = decoded.cache
        magnitude, angle = self.decoder.lin(decoded.last_hidden_state).mT.contiguous().float().chunk(2, dim=1)
        return self.decoder.istft(torch.polar(magnitude.exp(), angle))

    @torch.inference_mode()
    def decode(self, codes, *, stream=None, finalize=True):
        """Decode `[batch, codebooks, frames]` to float32 PCM, optionally chunk by chunk."""
        if (
            codes.ndim != 3 or not codes.size(0) or codes.size(1) != self.num_codebooks
            or codes.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(f"Expected integer Liquid Codec codes with shape [batch, {self.num_codebooks}, frames]")
        if ((codes < 0) | (codes >= self.codebook_size)).any():
            raise ValueError(f"Liquid Codec codes must be in [0, {self.codebook_size})")
        if stream is not None:
            if not isinstance(stream, _CodecStream) or stream.owner is not self._stream_owner:
                raise ValueError("Liquid Codec stream belongs to another codec instance")
            if stream.finished:
                raise ValueError("Liquid Codec stream is finalized")
            if stream.batch_size is not None and stream.batch_size != codes.size(0):
                raise ValueError("Liquid Codec stream batch size changed")
        window = self.decoder.istft.window
        left = self.tail // 2
        right = self.tail - left
        if not codes.size(-1):
            if stream is None or not finalize or stream.batch_size is None:
                if stream is not None and finalize:
                    stream.finished = True
                return window.new_zeros((codes.size(0), 0), dtype=torch.float32)
            audio, envelope = stream.audio, stream.envelope
        else:
            try:
                audio, envelope = self._synthesize(codes.to(window.device), stream)
            except Exception:
                if stream is not None:
                    stream.cache = stream.audio = stream.envelope = None
                    stream.finished = True
                raise
            if stream is None or stream.batch_size is None:
                audio, envelope = audio[:, left:], envelope[left:]
            else:
                audio[:, :self.tail] += stream.audio
                envelope[:self.tail] += stream.envelope

        if stream is None or finalize:
            if stream is not None:
                stream.cache = stream.audio = stream.envelope = None
                stream.finished = True
            audio, envelope = audio[:, :-right], envelope[:-right]
        else:
            stream.batch_size = codes.size(0)
            stream.audio = audio[:, -self.tail:].clone()
            stream.envelope = envelope[-self.tail:].clone()
            audio, envelope = audio[:, :-self.tail], envelope[:-self.tail]
        return audio / envelope
