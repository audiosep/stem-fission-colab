# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Command line interface."""

import argparse
import math
import sys
from pathlib import Path

from tqdm import tqdm

from stem_fission.audio import load_audio, save_flac, save_wav
from stem_fission.models import MODELS
from stem_fission.pipeline import QUALITY, StemSeparator


def _file_id(path: Path) -> tuple[int, int]:
    """Identifies a file across hard links and symbolic links."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stem-fission",
        description="Separate songs into stems, written to OUTPUT_DIR/<song>/<stem>.wav (or .flac with --flac).",
    )
    parser.add_argument("songs", nargs="+", type=Path, help="audio files or folders to separate")
    parser.add_argument("--model", choices=MODELS, default="v1-Large", help="default: %(default)s")
    parser.add_argument("--stems", nargs="+", metavar="STEM", help="stems to write (default: all of the model's)")
    parser.add_argument("--quality", choices=QUALITY, help="default: medium for v1-Small, highest for the other models")
    parser.add_argument("--overlap", type=_positive_int, help="chunks covering each sample (overrides --quality)")
    parser.add_argument("--chunk-size", type=_positive_float, help="chunk size in seconds (default: 8)")
    parser.add_argument(
        "--passes",
        dest="passes",
        type=_positive_int,
        help="refinement passes per chunk (overrides --quality)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("separated"), help="default: %(default)s")
    parser.add_argument("--flac", action="store_true", help="write 16-bit FLAC files instead of 32-bit float WAV files")
    parser.add_argument("--weights-dir", type=Path, help="where weights are read from and downloaded to")
    parser.add_argument("--device", help="PyTorch device (default: cuda if available, otherwise cpu)")
    args = parser.parse_args()
    extension = "flac" if args.flac else "wav"
    save_audio = save_flac if args.flac else save_wav
    songs = []
    for path in args.songs:
        if path.is_dir():
            songs.extend(sorted(file for file in path.iterdir() if file.is_file()))
        elif path.is_file():
            songs.append(path)
        else:
            parser.error(f"{path} is not a file or folder")
    if not songs:
        parser.error("no input files found")
    if len({song.stem for song in songs}) < len(songs):
        parser.error("songs must have distinct file names, ignoring extensions")
    for song in songs:
        if song.stem in (".", ".."):
            parser.error(f"{song} needs a file name before the extension")

    inputs = {_file_id(song): song for song in songs}
    stems = args.stems or MODELS[args.model].stems
    for song in songs:
        for stem in stems:
            output = (args.output_dir / song.stem / f"{stem}.{extension}").resolve()
            if output.exists() and (source := inputs.get(_file_id(output))) is not None:
                parser.error(f"{source} would be overwritten by {output}")

    separator = StemSeparator.from_pretrained(
        args.model,
        stems=args.stems,
        quality=args.quality,
        passes=args.passes,
        overlap=args.overlap,
        chunk_size=args.chunk_size,
        device=args.device,
        weights_dir=args.weights_dir,
    )
    if args.device is None and separator.device.type == "cpu":
        print("Using cpu (no CUDA device found); pass --device to use another accelerator.", file=sys.stderr)
    for song in songs:
        waveform, sample_rate = load_audio(song)
        directory = args.output_dir / song.stem
        directory.mkdir(parents=True, exist_ok=True)
        with tqdm(total=None, desc=song.stem, unit="chunk", disable=None) as progress:
            def update(completed: int, total: int) -> None:
                if progress.total is None:
                    progress.total = total
                    progress.refresh()
                progress.update(completed - progress.n)

            separated_stems = separator.separate(waveform, sample_rate, progress=update)
        for stem, separated in separated_stems.items():
            path = directory / f"{stem}.{extension}"
            save_audio(path, separated, sample_rate)
            print(path)


if __name__ == "__main__":
    main()
