"""Convert a dropped video with the live-action preset in a fresh directory."""

from itertools import count
from pathlib import Path
import sys

from badboy.rom import ROOT
from build import main as build


def convert(source: Path, output_root: Path) -> int:
    if not source.is_file():
        print(f"GBMediaPlayer: No video file at {source}", file=sys.stderr)
        return 1
    # Reserve the directory before encoding so concurrent drops cannot
    # replace each other's cartridge or the accompanying .json and .sym.
    for i in count(1):
        folder = output_root / (source.stem if i == 1 else f"{source.stem}-{i}")
        try:
            folder.mkdir(parents=True)
            break
        except FileExistsError:
            continue
        except OSError as exc:
            print(f"GBMediaPlayer: {exc}", file=sys.stderr)
            return 1
    output = folder / (source.stem + ".gb")
    try:
        return build([str(source.resolve()), "--photo", "--fit", "--crop", "auto",
                      "--seek-seconds", "10", "-o", str(output)])
    finally:
        if not output.exists():
            try:
                folder.rmdir()  # Only if our fresh directory is still empty.
            except OSError:
                pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python tools/drop.py VIDEO")
    sys.exit(convert(Path(sys.argv[1]), ROOT / "bin" / "converted"))
