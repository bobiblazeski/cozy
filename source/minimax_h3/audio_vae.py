"""FP32 BigVGAN audio VAE (decoder + DAC encoder) for MiniMax-H3.

Ported from the donor workflow (which adapts ComfyUI's
``comfy/ldm/minimax/audio_vae.py``) as a standalone component with an explicit
load / decode / unload lifecycle. The decoder side (BigVGAN vocoder) runs the
audio stream of a generation; the encoder side (a DAC-style waveform encoder
with a causal-attention posterior head) prepares reference audio for the
ref2va conditioning, producing the same normalized latents the decoder inverts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn
from safetensors import safe_open

from .config import DEFAULT_MODEL_ROOT, H3Config


DEFAULT_AUDIO_VAE_NAME = H3Config().audio_vae


def _snake(x: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    t = torch.sin(alpha * x)
    return t.mul_(t).mul_((beta + 1e-9).reciprocal()).add_(x)


class SnakeBeta(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(in_features))
        self.beta = nn.Parameter(torch.empty(in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha.to(device=x.device, dtype=x.dtype)).view(1, -1, 1)
        beta = torch.exp(self.beta.to(device=x.device, dtype=x.dtype)).view(1, -1, 1)
        return _snake(x, alpha, beta)


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    a = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if a > 50.0:
        beta = 0.1102 * (a - 8.7)
    elif a >= 21.0:
        beta = 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time = (
        torch.arange(-half_size, half_size) + 0.5
        if even
        else torch.arange(kernel_size) - half_size
    )
    filt = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    filt /= filt.sum()
    return filt.view(1, 1, kernel_size)


class UpSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int = 12):
        super().__init__()
        self.ratio, self.stride = ratio, ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * ratio + (kernel_size - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel_size - ratio + 1) // 2
        # These are stored in the checkpoint: keep them persistent so a strict
        # load_state_dict accepts the file (they are deterministic but saved).
        self.register_buffer(
            "filter",
            kaiser_sinc_filter1d(
                cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=kernel_size
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, _ = x.shape
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        filt = self.filter.expand(channels, -1, -1).to(device=x.device, dtype=x.dtype)
        x = F.conv_transpose1d(x, filt, stride=self.stride, groups=channels).mul_(self.ratio)
        return x[..., self.pad_left : -self.pad_right]


class LowPassFilter1d(nn.Module):
    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        kernel_size: int = 12,
    ):
        super().__init__()
        self.pad_left = kernel_size // 2 - int(kernel_size % 2 == 0)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.register_buffer(
            "filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, _ = x.shape
        x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        filt = self.filter.expand(channels, -1, -1).to(device=x.device, dtype=x.dtype)
        return F.conv1d(x, filt, stride=self.stride, groups=channels)


class DownSample1d(nn.Module):
    def __init__(self, ratio: int = 2, kernel_size: int = 12):
        super().__init__()
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio,
            half_width=0.6 / ratio,
            stride=ratio,
            kernel_size=kernel_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(
        self,
        activation: nn.Module,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


class AMPBlock1(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: tuple[int, ...] = (1, 3, 5),
    ):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    stride=1,
                    dilation=d,
                    padding=_get_padding(kernel_size, d),
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    stride=1,
                    dilation=1,
                    padding=_get_padding(kernel_size, 1),
                )
                for _ in range(len(dilation))
            ]
        )
        self.num_layers = len(self.convs1) + len(self.convs2)
        self.activations = nn.ModuleList(
            [Activation1d(activation=SnakeBeta(channels)) for _ in range(self.num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = conv2(act2(conv1(act1(x))))
            x = xt.add_(x)
        return x


# ---------------------------------------------------------------------------
# DAC encoder (the reference-audio side)
# ---------------------------------------------------------------------------


class Snake1d(nn.Module):
    """Snake activation with a per-channel alpha (encoder side, no exp)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.to(device=x.device, dtype=x.dtype)
        return _snake(x, alpha, alpha)


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1) -> None:
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return y.add_(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int = 16, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            nn.Conv1d(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    """The DAC-style waveform encoder: strided conv stack to ``d_latent`` features."""

    def __init__(
        self,
        d_model: int = 64,
        strides: tuple[int, ...] = (2, 4, 4, 5, 5),
        d_latent: int = 2048,
    ) -> None:
        super().__init__()
        block: list[nn.Module] = [nn.Conv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride=stride))
        block += [Snake1d(d_model), nn.Conv1d(d_model, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*block)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GeGluMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.w2(self.act(self.w0(x)).mul_(self.w1(x)))


class CausalAttention(nn.Module):
    """Causal multi-head attention whose head-mean pools down to the latent width."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int) -> None:
        super().__init__()
        self.head_dim = in_dim // num_heads
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.empty(in_dim))
        self.v_bias = nn.Parameter(torch.empty(in_dim))
        self.register_buffer("zero_k_bias", torch.empty(in_dim))
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, sequence, _ = x.shape
        bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)).to(
            device=x.device, dtype=x.dtype
        )
        qkv = F.linear(x, self.qkv.weight.to(x.dtype), bias)
        # (B, N, 3, heads, head_dim) -> (3, B, heads, N, head_dim)
        q, k, v = (
            part
            for part in qkv.reshape(batch, sequence, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        # mean over heads then pool down to the latent width (in_dim >> out_dim)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        pooled = F.adaptive_avg_pool1d(torch.mean(attended, dim=1), self.out_dim)
        return self.proj(pooled)


class AttnProjection(nn.Module):
    """The encoder posterior head: projection + causal attention + GeGlu MLP."""

    def __init__(self, in_dim: int, out_dim: int, num_heads: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = CausalAttention(in_dim, out_dim, num_heads)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        hidden_dim = int(out_dim * mlp_ratio)
        self.mlp = GeGluMlp(in_features=out_dim, hidden_features=hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, in_dim]
        x = self.proj(self.norm3(x)).add_(self.attn(self.norm1(x)))
        return x.add_(self.mlp(self.norm2(x)))


class BigVGAN(nn.Module):
    def __init__(
        self,
        num_mels: int = 2048,
        upsample_initial_channel: int = 1024,
        upsample_rates: tuple[int, ...] = (5, 5, 2, 2, 2, 2, 2),
        upsample_kernel_sizes: tuple[int, ...] = (9, 9, 4, 4, 4, 4, 4),
        resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11),
        resblock_dilation_sizes: tuple[tuple[int, ...], ...] = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        ),
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(num_mels, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.ModuleList(
                    [
                        nn.ConvTranspose1d(
                            upsample_initial_channel // (2**i),
                            upsample_initial_channel // (2 ** (i + 1)),
                            k,
                            u,
                            padding=(k - u) // 2,
                        )
                    ]
                )
            )
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(AMPBlock1(ch, k, d))
        final_ch = upsample_initial_channel // (2 ** len(self.ups))
        self.activation_post = Activation1d(activation=SnakeBeta(final_ch))
        self.conv_post = nn.Conv1d(final_ch, 1, 7, 1, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            for up in self.ups[i]:
                x = up(x)
            xs = None
            for j in range(self.num_kernels):
                block_out = self.resblocks[i * self.num_kernels + j](x)
                xs = block_out if xs is None else xs + block_out
            x = xs.div_(self.num_kernels)
        x = self.activation_post(x)
        return self.conv_post(x).clamp_(-1.0, 1.0)


class H3AudioVAE(nn.Module):
    """Checkpoint-native FP32 BigVGAN audio VAE with a component lifecycle.

    The decoder side decodes normalized latents ``[B, 32, 2, T]`` to stereo
    waveforms at 32 kHz; the encoder side (ref2va) turns reference waveforms
    into the same normalized latents. ``logs_proj`` exists in the checkpoint
    but is unused at inference (encode returns the posterior mean).
    """

    def __init__(
        self,
        *,
        latent_dim: int = 2048,
        decoder_dim: int = 1024,
        decoder_rates: tuple[int, ...] = (5, 5, 2, 2, 2, 2, 2),
        encoder_dim: int = 64,
        encoder_rates: tuple[int, ...] = (2, 4, 4, 5, 5),
        vae_latent_channels: int = 32,
        sample_rate: int = 32000,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.output_sample_rate = sample_rate
        self.hop_length = 1
        for rate in decoder_rates:
            self.hop_length *= rate
        self.samples_per_latent = self.hop_length
        self.latents_per_second = sample_rate // self.hop_length
        self.device = torch.device(device)

        kernel_sizes = tuple(r * 2 if r % 2 == 0 else r * 2 - 1 for r in decoder_rates)
        self.encoder = Encoder(encoder_dim, encoder_rates, latent_dim)
        self.pre_block = AttnProjection(latent_dim, vae_latent_channels, num_heads=8)
        self.mean_proj = nn.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        self.logs_proj = nn.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        self.dec_in_proj = nn.Conv1d(vae_latent_channels, latent_dim, 1)
        self.decoder = BigVGAN(
            num_mels=latent_dim,
            upsample_initial_channel=decoder_dim,
            upsample_rates=decoder_rates,
            upsample_kernel_sizes=kernel_sizes,
        )
        self.register_buffer("latents_mean", torch.empty(vae_latent_channels))
        self.register_buffer("latents_std", torch.empty(vae_latent_channels))

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path | None = None,
        *,
        device: str | torch.device = "cuda",
    ) -> "H3AudioVAE":
        checkpoint = Path(path) if path else (DEFAULT_MODEL_ROOT / "vae" / DEFAULT_AUDIO_VAE_NAME)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Audio VAE checkpoint not found: {checkpoint}")
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            target = torch.device("cpu")

        with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            meta_json: dict[str, Any] = {}
            if "minimax_h3_audio_vae" in metadata:
                meta_json = json.loads(metadata["minimax_h3_audio_vae"])
            kwargs = meta_json.get("kwargs", {})
            model = cls(
                latent_dim=int(kwargs.get("latent_dim", 2048)),
                decoder_dim=int(kwargs.get("decoder_dim", 1024)),
                decoder_rates=tuple(kwargs.get("decoder_rates", (5, 5, 2, 2, 2, 2, 2))),
                encoder_dim=int(kwargs.get("encoder_dim", 64)),
                encoder_rates=tuple(kwargs.get("encoder_rates", (2, 4, 4, 5, 5))),
                vae_latent_channels=int(
                    kwargs.get("vae_latent_channels", meta_json.get("latent_channels", 32))
                ),
                sample_rate=int(kwargs.get("sample_rate", meta_json.get("sample_rate", 32000))),
                device=target,
            )
            # The encoder rides in the same file (encoder.*, pre_block.*,
            # mean_proj.*, logs_proj.*) next to the decoder's tensors.
            state = {key: handle.get_tensor(key) for key in handle.keys()}
        model.load_state_dict(state, strict=True)
        model.eval()
        model.requires_grad_(False)
        model.to(target)
        return model

    # -- lifecycle / ComponentsManager surface ------------------------------

    def get_memory_footprint(self) -> int:
        total = sum(t.numel() * t.element_size() for t in self.parameters())
        total += sum(
            t.numel() * t.element_size() for t in self.buffers(recurse=True) if t is not None
        )
        return total

    def load(self, device: str | torch.device) -> "H3AudioVAE":
        self.device = torch.device(device)
        return self.to(self.device)

    def unload(self) -> None:
        previous = self.device
        self.to("cpu")
        self.device = torch.device("cpu")
        if previous.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(previous)
            torch.cuda.empty_cache()

    # -- decoding -----------------------------------------------------------

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 4 or z.shape[1:3] != (32, 2):
            raise ValueError(f"H3 audio latent must have shape [B,32,2,T], got {tuple(z.shape)}")
        batch, channels, stereo, frames = z.shape
        z = z.to(device=self.device, dtype=torch.float32)
        z = z.permute(0, 2, 1, 3).reshape(batch * stereo, channels, frames)
        mean = self.latents_mean.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        std = self.latents_std.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        z = z * std + mean
        waveform = self.decoder(self.dec_in_proj(z))
        return waveform.reshape(batch, stereo, -1).cpu()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decode(z)

    # -- encoding -----------------------------------------------------------

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode stereo waveforms ``[B, 2, L]`` at 32 kHz (in ``[-1, 1]``).

        The result is ``[B, 32, 2, T]`` with ``T = ceil(L / hop_length)``, the
        same normalized latent the decoder inverts. ``L`` is right-padded with
        zeros to a multiple of ``hop_length`` (800 samples = 2*4*4*5*5, so 40
        latent frames per second); the posterior mean is used directly (no
        sampling). Mirrors ComfyUI's ``MiniMaxH3AudioVAE.encode``.
        """
        if waveform.ndim != 3:
            raise ValueError(
                f"Reference audio must be [B, 2, L] stereo waveform, got {tuple(waveform.shape)}"
            )
        batch, stereo, length = waveform.shape
        right_pad = math.ceil(length / self.hop_length) * self.hop_length - length
        waveform = F.pad(waveform, (0, right_pad))
        x = waveform.reshape(batch * stereo, 1, -1).to(device=self.device, dtype=torch.float32)
        x = self.encoder(x)  # [b * s, latent_dim, T]
        x = self.pre_block(x.transpose(1, 2)).transpose(1, 2)  # [b * s, 32, T]
        z = self.mean_proj(x)
        mean = self.latents_mean.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        std = self.latents_std.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        z = (z - mean) / std
        return z.reshape(batch, stereo, z.shape[1], z.shape[2]).permute(0, 2, 1, 3)


def resample_waveform(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
) -> torch.Tensor:
    """Bandlimited sinc resampling along the last dimension (TorchAudio's).

    Ported from ComfyUI's ``comfy.audio.resample`` (itself adapted from TorchAudio, BSD-2-Clause):
    reference audio arrives at whatever rate the caller's file is, and the
    audio VAE runs at 32 kHz. Pure torch, so it works on the caller's device.
    """
    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Sample rates must be positive")
    if orig_freq == new_freq:
        return waveform
    if int(orig_freq) != orig_freq or int(new_freq) != new_freq:
        raise ValueError("Sample rates must be integers")
    if not waveform.is_floating_point():
        raise TypeError("Audio waveforms must be floating point")
    if lowpass_filter_width <= 0:
        raise ValueError("Lowpass filter width must be positive")

    divisor = math.gcd(int(orig_freq), int(new_freq))
    orig_freq = int(orig_freq) // divisor
    new_freq = int(new_freq) // divisor
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = (
        torch.arange(-width, width + orig_freq, dtype=waveform.dtype, device=waveform.device)[None, None]
        / orig_freq
    )
    t = (
        torch.arange(0, -new_freq, -1, dtype=waveform.dtype, device=waveform.device)[:, None, None]
        / new_freq
        + idx
    )
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    # sinc_interp_hann
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t *= math.pi
    kernel = torch.where(t == 0, 1.0, t.sin() / t)
    kernel *= window * (base_freq / orig_freq)

    shape = waveform.shape
    length = shape[-1]
    waveform = waveform.reshape(-1, length)
    waveform = F.pad(waveform, (width, width + orig_freq))
    output = F.conv1d(waveform[:, None], kernel, stride=orig_freq)
    output = output.transpose(1, 2).reshape(waveform.shape[0], -1)
    # Match TorchAudio's float32 rounding to preserve existing output lengths.
    target_length = math.ceil(np.float32(new_freq * length / orig_freq))
    output = output[..., :target_length]
    return output.reshape(*shape[:-1], output.shape[-1])
