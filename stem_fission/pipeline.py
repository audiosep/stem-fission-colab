# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Separation of whole songs."""

from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor, nn

from stem_fission.encoder import AudioEncoder
from stem_fission.models import MODELS, load_pretrained
from stem_fission.separator import CHANNELS, SAMPLE_RATE, Separator, SeparatorConfig

CHUNK_LENGTH = 8 * SAMPLE_RATE


def _default_device() -> torch.device:
    """Selects CUDA, then TPU (TorchTPU or PyTorch/XLA), and falls back to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "tpu") and callable(getattr(torch.tpu, "is_available", None)) and torch.tpu.is_available():
        return torch.device("tpu")
    try:
        import torch_xla
        import torch_xla.runtime as xr
    except ImportError:
        return torch.device("cpu")
    try:
        if xr.device_type() == "TPU":
            if hasattr(torch_xla, "device"):
                return torch_xla.device()
            import torch_xla.core.xla_model as xm

            return xm.xla_device()
    except RuntimeError:
        pass
    return torch.device("cpu")


def _default_dtype(device: torch.device) -> torch.dtype:
    """Selects bfloat16 on TPU/XLA and Ampere+ CUDA, float16 on pre-Ampere CUDA (e.g. T4), and float32 otherwise."""
    if device.type in ("xla", "tpu"):
        return torch.bfloat16
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16

# Refinement passes per chunk and number of chunks that cover each sample.
QUALITY = {"medium": (1, 2), "high": (3, 2), "highest": (3, 4)}

# Opt-in presets (off by default; existing medium/high/highest definitions stay unchanged).
# Each entry maps preset name -> (passes, overlap, passes_per_stem).
OPT_IN_PRESETS: dict[str, tuple[int, int, dict[str, int] | None]] = {
    "high-2p": (2, 2, None),
    "highest-2p": (2, 4, None),
    "highest-322": (3, 4, {"vocals": 3, "drums": 2, "bass": 2}),
}
ALL_QUALITY = (*QUALITY, *OPT_IN_PRESETS)


class _TransformProxy(nn.Module):
    """Wraps Separator._transform so torch.func.functional_call can share one compiled graph."""

    def __init__(self, separator: Separator) -> None:
        super().__init__()
        self.sep = separator

    def forward(self, spectrum: Tensor, residuals: list[Tensor], embedding: Tensor | None) -> Tensor:
        return self.sep._transform(spectrum, residuals, embedding)


def _apply_fp8(separators: dict[tuple[str, ...], Separator], device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError("fp8=True requires a CUDA GPU with compute capability >= 8.9 (e.g. L4, RTX 4090, H100).")
    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9):
        raise RuntimeError(
            f"fp8=True requires compute capability >= 8.9 (Ada/Hopper/Blackwell), got sm_{major}{minor}."
        )
    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_
    except ImportError:
        try:
            from torchao.quantization import float8_dynamic_activation_float8_weight, quantize_
        except ImportError as error:
            raise RuntimeError("fp8=True requires torchao with FP8 support (e.g. `pip install torchao`).") from error
        config = float8_dynamic_activation_float8_weight()
    else:
        config = Float8DynamicActivationFloat8WeightConfig()

    def _is_fp8_linear(module: nn.Module, _fqn: str) -> bool:
        return (
            isinstance(module, nn.Linear)
            and module.in_features % 16 == 0
            and module.out_features % 16 == 0
        )

    for separator in separators.values():
        if isinstance(separator, Separator):
            quantize_(separator.layers, config, filter_fn=_is_fp8_linear)


def _compile_separators(separators: dict[tuple[str, ...], Separator], *, shared: bool) -> None:
    groups: dict[SeparatorConfig, list[Separator]] = {}
    for separator in separators.values():
        if isinstance(separator, Separator):
            groups.setdefault(separator.config, []).append(separator)
    for group in groups.values():
        if shared and len(group) > 1:
            proxy = _TransformProxy(group[0])
            compiled_fn = torch.compile(
                lambda state, spectrum, residuals, embedding: torch.func.functional_call(
                    proxy, state, (spectrum, residuals, embedding)
                ),
                mode="default",
            )
            for separator in group:
                state = {
                    **{f"sep.{name}": param for name, param in separator.named_parameters()},
                    **{f"sep.{name}": buf for name, buf in separator.named_buffers()},
                }
                separator._compiled_transform = partial(compiled_fn, state)
        else:
            for separator in group:
                separator._compiled_transform = torch.compile(separator._transform, mode="default")


def _resolve_quality(
    quality: str, passes_per_stem: dict[str, int] | None
) -> tuple[int, int, dict[str, int] | None]:
    if quality in QUALITY:
        passes, overlap = QUALITY[quality]
        return passes, overlap, passes_per_stem
    if quality in OPT_IN_PRESETS:
        passes, overlap, default_pps = OPT_IN_PRESETS[quality]
        return passes, overlap, passes_per_stem if passes_per_stem is not None else default_pps
    raise KeyError(f"unknown quality preset {quality!r}; choose from {', '.join(ALL_QUALITY)}")


class StemSeparator:
    """Separates songs of any length into stems.

    A song is cut into overlapping 8-second chunks that are separated one at a time
    and cross-faded back together.

    Attributes:
        stems: Names of the stems returned by :meth:`separate`.
        passes: Refinement passes per chunk. Only v1-Large refines its estimates.
        overlap: Number of chunks that cover each sample.
    """

    def __init__(
        self,
        encoder: AudioEncoder,
        separators: dict[tuple[str, ...], Separator],
        stems: Iterable[str],
        *,
        residual: str | None = None,
        extend_edges: bool = True,
        passes: int = 1,
        overlap: int = 2,
        passes_per_stem: dict[str, int] | None = None,
        adaptive_exit_db: float | None = None,
        low_vram: bool = False,
    ) -> None:
        self.encoder = encoder
        self.separators = separators
        self.stems = tuple(stems)
        self.residual = residual
        self.extend_edges = extend_edges
        self.passes = passes
        self.overlap = overlap
        self.passes_per_stem = dict(passes_per_stem) if passes_per_stem else None
        self.adaptive_exit_db = adaptive_exit_db
        self.low_vram = low_vram
        self._window_cache: dict[tuple[int, bool, bool], Tensor] = {}

    @classmethod
    def from_pretrained(
        cls,
        model: str = "v1-Large",
        *,
        stems: Iterable[str] | None = None,
        quality: str | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        weights_dir: str | Path | None = None,
        passes_per_stem: dict[str, int] | None = None,
        adaptive_exit_db: float | None = None,
        low_vram: bool = False,
        compile_model: bool = True,
        fp8: bool = False,
    ) -> "StemSeparator":
        """Loads a released model, downloading its weights on first use.

        Args:
            model: One of ``MODELS``: "v1-Large", "v1-Small" or "dereverb-v1-Large".
            stems: Stems to separate, by default all that the model supports.
            quality: "medium", "high" or "highest" (exact defaults), or preset
                "high-2p", "highest-2p" or "highest-322". Defaults to "medium" for v1-Small
                and to "highest" for the other models.
            device: Defaults to CUDA, then TPU/XLA when available, and to the CPU otherwise.
            dtype: Defaults to bfloat16 on TPU/XLA and Ampere+ CUDA, float16 on pre-Ampere CUDA,
                and float32 otherwise.
            weights_dir: Directory that holds the weights or that they are downloaded to,
                by default PyTorch's hub directory.
            passes_per_stem: Optional per-stem refinement pass override (e.g. ``{"vocals": 3, "drums": 2}``).
            adaptive_exit_db: Optional early-exit threshold in dB between refinement passes.
            low_vram: When True, stages encoder offload, runs one separator at a time, and
                micro-batches attention/FFN layers (~2.3 GiB peak VRAM on v1-Large fp16).
            compile_model: When True (default) on CUDA, compiles separator ``_transform`` with
                ``torch.compile(mode="default")`` (shared via ``torch.func.functional_call`` across
                identical-config separators; not combined with ``low_vram`` micro-batching).
            fp8: When True, applies dynamic FP8 W8A8 quantization (via ``torchao``) to axial
                linear layers on CUDA GPUs with compute capability >= 8.9 (Ada/Hopper/Blackwell).
        """
        spec = MODELS[model]
        passes, overlap, resolved_pps = _resolve_quality(
            spec.default_quality if quality is None else quality, passes_per_stem
        )
        stems = spec.stems if stems is None else tuple(stems)
        if not stems:
            raise ValueError("stems must name at least one stem")
        if unknown := set(stems) - set(spec.stems):
            raise ValueError(f"{model} separates {', '.join(spec.stems)}, not {', '.join(sorted(unknown))}")
        if isinstance(device, str) and device.startswith("xla"):
            import torch_xla  # noqa: F401 - registers the xla device type
        device = torch.device(device) if device is not None else _default_device()
        dtype = dtype or _default_dtype(device)

        load = partial(load_pretrained, device=device, dtype=dtype, weights_dir=weights_dir)
        encoder = load(AudioEncoder, spec.encoder, spec.encoder_weights)
        separators = {
            names: load(Separator, spec.separator, weights)
            for names, weights in spec.separator_weights.items()
            if spec.residual in stems or not set(names).isdisjoint(stems)
        }
        if fp8:
            _apply_fp8(separators, device)
        if compile_model and device.type == "cuda" and not low_vram and hasattr(torch, "compile"):
            _compile_separators(separators, shared=not fp8)
        return cls(
            encoder,
            separators,
            stems,
            residual=spec.residual,
            extend_edges=spec.extend_edges,
            passes=passes,
            overlap=overlap,
            passes_per_stem=resolved_pps,
            adaptive_exit_db=adaptive_exit_db,
            low_vram=low_vram,
        )

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @torch.inference_mode()
    def separate(
        self,
        waveform: Tensor,
        sample_rate: int,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Tensor]:
        """Separates ``waveform`` [channels, samples] into stereo stems of the same length and sample rate.

        Mono input is treated as stereo with two equal channels. If provided, ``progress(done, total)``
        is called as separation progresses.
        """
        if waveform.ndim != 2 or waveform.shape[0] not in (1, CHANNELS) or waveform.shape[1] == 0:
            raise ValueError(f"expected a mono or stereo waveform [channels, samples], got {list(waveform.shape)}")
        waveform = waveform.to("cpu", torch.float32).expand(CHANNELS, -1)
        estimates = self._separate_song(self._resample(waveform, sample_rate, SAMPLE_RATE), progress=progress)
        names = list(estimates)
        if names and sample_rate != SAMPLE_RATE:
            stacked = torch.stack([estimates[name] for name in names], dim=0)
            resampled = self._resample(stacked.flatten(0, 1), SAMPLE_RATE, sample_rate).unflatten(
                0, (len(names), CHANNELS)
            )
            stems = {
                name: F.pad(resampled[i], (0, waveform.shape[1] - resampled[i].shape[1]))
                for i, name in enumerate(names)
            }
        else:
            stems = {
                name: F.pad(estimate, (0, waveform.shape[1] - estimate.shape[1]))
                for name, estimate in estimates.items()
            }
        if self.residual in self.stems:
            stems[self.residual] = waveform - sum(stems.values())
        return {stem: stems[stem] for stem in self.stems}

    def _resample(self, waveform: Tensor, source_rate: int, target_rate: int) -> Tensor:
        if source_rate == target_rate:
            return waveform
        resample_device = torch.device("cpu") if self.device.type in ("xla", "tpu") else self.device
        return torchaudio.functional.resample(
            waveform.to(resample_device),
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        ).cpu()

    def _passes_for(self, stems: tuple[str, ...]) -> int:
        if not self.passes_per_stem:
            return self.passes
        return max(self.passes_per_stem.get(stem, self.passes) for stem in stems)

    def _call_separator(self, separator: Separator, chunk: Tensor, features: Tensor | None, stems: tuple[str, ...]) -> Tensor:
        passes = self._passes_for(stems)
        if self.adaptive_exit_db is None and not self.low_vram:
            return separator(chunk, features, passes)
        return separator(
            chunk,
            features,
            passes,
            adaptive_exit_db=self.adaptive_exit_db,
            micro_batch=self.low_vram,
        )

    def _separate_song(
        self,
        mixture: Tensor,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Tensor]:
        """Separates ``mixture`` [channels, samples] at ``SAMPLE_RATE`` into stems of the same shape."""
        samples = mixture.shape[-1]
        hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if self.extend_edges and samples > 2 * margin else 0
        if self.extend_edges:
            starts = [*range(0, padding + samples, hop)]  # chunks that start after the song hold only padding
        else:
            last = max(0, samples - CHUNK_LENGTH)
            starts = [*range(0, last, hop), last]
        mixture = F.pad(mixture, (padding, padding), mode="reflect")

        names = [stem for stems in self.separators for stem in stems]
        total = torch.zeros(len(names), *mixture.shape)
        weight = torch.zeros(mixture.shape[-1])
        device = self.device
        if self.low_vram and device.type == "cuda":
            return self._separate_song_staged(
                mixture, starts, names, total, weight, padding, samples, device, progress=progress
            )
        num_chunks = len(starts)
        if progress is not None:
            progress(0, num_chunks)
        for index, start in enumerate(starts, start=1):
            end = min(start + CHUNK_LENGTH, mixture.shape[-1])
            window = self._window(end - start, first=start == 0, last=end == mixture.shape[-1])
            estimates = self._separate_chunk(mixture[:, start:end].to(device)).cpu()
            total[..., start:end] += window * estimates
            weight[start:end] += window
            if progress is not None:
                progress(index, num_chunks)
        return dict(zip(names, (total / weight)[..., padding : padding + samples]))

    def _separate_song_staged(
        self,
        mixture: Tensor,
        starts: list[int],
        names: list[str],
        total: Tensor,
        weight: Tensor,
        padding: int,
        samples: int,
        device: torch.device,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Tensor]:
        """Low-VRAM two-stage path: encoder offload followed by one separator at a time."""
        total_steps = len(starts) * (1 + len(self.separators))
        step = 0
        if progress is not None:
            progress(0, total_steps)
        try:
            features_list = []
            lengths = []
            for start in starts:
                end = min(start + CHUNK_LENGTH, mixture.shape[-1])
                chunk = mixture[:, start:end].unsqueeze(0).to(device)
                feat = self.encoder(chunk)
                features_list.append(None if feat is None else feat.cpu())
                lengths.append(end - start)
                step += 1
                if progress is not None:
                    progress(step, total_steps)
            self.encoder.to("cpu")
            for separator in self.separators.values():
                separator.to("cpu")
            torch.cuda.empty_cache()

            row = 0
            for stems, separator in self.separators.items():
                separator.to(device)
                try:
                    for idx, start in enumerate(starts):
                        length = lengths[idx]
                        end = start + length
                        chunk = mixture[:, start:end].unsqueeze(0).to(device)
                        mode = "reflect" if self.extend_edges and length > CHUNK_LENGTH // 2 else "constant"
                        chunk = F.pad(chunk, (0, CHUNK_LENGTH - length), mode=mode)
                        feat = features_list[idx]
                        feat_dev = None if feat is None else feat.to(device)
                        estimates = self._call_separator(separator, chunk, feat_dev, stems)[0, ..., :length].cpu()
                        window = self._window(length, first=start == 0, last=end == mixture.shape[-1])
                        total[row : row + len(stems), :, start:end] += window * estimates
                        if row == 0:
                            weight[start:end] += window
                        step += 1
                        if progress is not None:
                            progress(step, total_steps)
                finally:
                    separator.to("cpu")
                    torch.cuda.empty_cache()
                row += len(stems)
        finally:
            self.encoder.to(device)
            for separator in self.separators.values():
                separator.to(device)
        return dict(zip(names, (total / weight)[..., padding : padding + samples]))

    def _window(self, length: int, first: bool, last: bool) -> Tensor:
        """Cached CPU weights of a chunk, which fades in and out except at the ends of the song."""
        key = (length, first, last)
        if key not in self._window_cache:
            fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
            window = torch.ones(length)
            if not first:
                window[:fade] = torch.linspace(0, 1, fade)[:length]
            if not last:
                window[length - fade :] = torch.linspace(1, 0, fade)
            self._window_cache[key] = window
        return self._window_cache[key]

    def _separate_chunk(self, chunk: Tensor) -> Tensor:
        """Separates ``chunk`` [channels, samples] into [stems, channels, samples]."""
        samples = chunk.shape[-1]
        chunk = chunk.unsqueeze(0)
        features = self.encoder(chunk)
        mode = "reflect" if self.extend_edges and samples > CHUNK_LENGTH // 2 else "constant"
        chunk = F.pad(chunk, (0, CHUNK_LENGTH - samples), mode=mode)
        estimates = [
            self._call_separator(separator, chunk, features, stems) for stems, separator in self.separators.items()
        ]
        return torch.cat(estimates, dim=1)[0, ..., :samples]
