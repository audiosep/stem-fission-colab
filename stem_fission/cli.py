# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Command line interface."""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from stem_fission.audio import load_audio, save_wav
from stem_fission.models import MODELS
from stem_fission.pipeline import ALL_QUALITY, StemSeparator


def _parse_passes_per_stem(raw: str | None) -> dict[str, int] | None:
    if not raw:
        return None
    result = {}
    for item in raw.split(","):
        name, _, value = item.partition("=")
        name, value = name.strip(), value.strip()
        if not name or not value:
            raise argparse.ArgumentTypeError(f"expected stem=passes, got {item!r}")
        passes = int(value)
        if passes < 1:
            raise argparse.ArgumentTypeError(f"passes must be >= 1 for {name!r}, got {passes}")
        result[name] = passes
    return result


def _file_id(path: Path) -> tuple[int, int]:
    """Identifies a file across hard links and symbolic links."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stem-fission",
        description="Separate songs into stems, written to OUTPUT_DIR/<song>/<stem>.wav.",
    )
    parser.add_argument("songs", nargs="+", type=Path, help="audio files to separate")
    parser.add_argument("--model", choices=MODELS, default="v1-Large", help="default: %(default)s")
    parser.add_argument("--stems", nargs="+", metavar="STEM", help="stems to write (default: all of the model's)")
    parser.add_argument(
        "--quality",
        choices=ALL_QUALITY,
        help="default: medium for v1-Small, highest for the other models; opt-in presets: high-2p, highest-2p, highest-322",
    )
    parser.add_argument("--passes-per-stem", type=_parse_passes_per_stem, help="override passes, e.g. vocals=3,drums=2,bass=2")
    parser.add_argument("--adaptive-exit-db", type=float, help="opt-in early-exit threshold in dB (e.g. -25)")
    parser.add_argument("--low-vram", action="store_true", help="stage encoder offload and micro-batch layers (~2.3 GiB on v1-Large fp16)")
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile(mode='default') on CUDA")
    parser.add_argument("--output-dir", type=Path, default=Path("separated"), help="default: %(default)s")
    parser.add_argument("--weights-dir", type=Path, help="where weights are read from and downloaded to")
    parser.add_argument("--device", help="PyTorch device (default: cuda, then tpu/xla if available, otherwise cpu)")
    args = parser.parse_args()
    if len({song.stem for song in args.songs}) < len(args.songs):
        parser.error("songs must have distinct file names, ignoring extensions")
    for song in args.songs:
        if not song.is_file():
            parser.error(f"{song} is not a file")
        if song.stem in (".", ".."):
            parser.error(f"{song} needs a file name before the extension")

    inputs = {_file_id(song): song for song in args.songs}
    stems = args.stems or MODELS[args.model].stems
    for song in args.songs:
        for stem in stems:
            output = (args.output_dir / song.stem / f"{stem}.wav").resolve()
            if output.exists() and (source := inputs.get(_file_id(output))) is not None:
                parser.error(f"{source} would be overwritten by {output}")

    separator = StemSeparator.from_pretrained(
        args.model,
        stems=args.stems,
        quality=args.quality,
        device=args.device,
        weights_dir=args.weights_dir,
        passes_per_stem=args.passes_per_stem,
        adaptive_exit_db=args.adaptive_exit_db,
        low_vram=args.low_vram,
        compile_model=not args.no_compile,
    )
    if args.device is None and separator.device.type == "cpu":
        print("Using cpu (no CUDA or TPU device found); pass --device to use another accelerator.", file=sys.stderr)
    for song in args.songs:
        waveform, sample_rate = load_audio(song)
        directory = args.output_dir / song.stem
        directory.mkdir(parents=True, exist_ok=True)
        for stem, separated in separator.separate(waveform, sample_rate).items():
            path = directory / f"{stem}.wav"
            save_wav(path, separated, sample_rate)
            print(path)


if __name__ == "__main__":
    main()
