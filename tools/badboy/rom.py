"""Build MBC5 cartridges with RGBDS. All intermediate files are private to a build."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory

from .codec import BANK, MAX_BANKS, Encoder

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = MAX_BANKS * BANK


def run(command: list[str | Path], cwd: Path) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def check_tools():
    for tool in ("rgbasm", "rgblink", "rgbfix"):
        if not shutil.which(tool):
            raise RuntimeError(f"Could not find {tool}. Install RGBDS and add its bin directory to PATH.")


def check_header(rom: bytes) -> None:
    size = len(rom)
    if not 2 * BANK <= size <= MAX_BYTES or size & (size - 1):
        raise ValueError(f"Invalid cartridge size: {size}")
    if rom[0x147:0x14a] != bytes([0x19, size.bit_length() - 16, 0]):
        raise ValueError("Expected MBC5 without RAM and a matching ROM size code")
    if (sum(rom[0x134:0x14e]) + 25) & 255:
        raise ValueError("Header checksum mismatch")
    total = (sum(rom) - rom[0x14e] - rom[0x14f]) & 65535
    if total != int.from_bytes(rom[0x14e:0x150], "big"):
        raise ValueError("Global checksum mismatch")


def assemble(work: Path, encoder: Encoder, audio: bool, stream: bytes, wide_tables: bytes = b""):
    if len(stream) + BANK > MAX_BYTES:
        raise ValueError(f"Movie needs {len(stream) + BANK:,} bytes, MBC5 allows {MAX_BYTES:,}")
    movie = encoder.movie
    seeks = getattr(encoder, "seeks", {})
    if seeks:
        (work / "chapters.bin").write_bytes(b"".join(
            struct.pack(">HH", bank, address) for bank, address in seeks.values()))
    if wide_tables:
        if len(wide_tables) != 512 or not encoder.high_rate or not audio:
            raise ValueError("Wide audio needs two 256-byte tables and an enhanced stream")
        (work / "wide.bin").write_bytes(wide_tables)
    (work / "movie.inc").write_text(
        f"DEF RASTER EQU {int(encoder.raster)}\n"
        f"DEF HIGH_RATE EQU {int(encoder.high_rate)}\n"
        f"DEF COMMON_COUNT EQU {len(movie.common)}\n"
        f"DEF BORDER EQU {movie.border}\n"
        f"DEF HAS_SOUND EQU {int(audio)}\n"
        + ("DEF CHAPTERS EQU 1\n" if seeks else "")
        + ("DEF WIDE EQU 1\n" if wide_tables else ""), encoding="ascii")
    (work / "common.bin").write_bytes(movie.tiles[movie.common].tobytes())
    (work / "rows.bin").write_bytes(encoder.table)
    if encoder.raster:
        (work / "maps.bin").write_bytes(encoder.maps)
    else:
        (work / "pairs.bin").write_bytes(encoder.pairs)
        (work / "halves.bin").write_bytes(encoder.halves)
    run(["rgbasm", "-I", str(ROOT) + os.sep, "-o", "player.o", ROOT / "main.asm"], work)
    run(["rgblink", "-n", "movie.sym", "-o", "movie.gb", "player.o"], work)
    rom = work / "movie.gb"
    if rom.stat().st_size != BANK:
        raise ValueError("The fixed player must fit in ROM bank 0")
    with rom.open("ab") as output:
        output.write(stream)
    run(["rgbfix", "-v", "-c", "-m", "0x19", "-p", "0", "-j", "-k", "DW",
         "-l", "0x33", "-t", "BADBOY", "movie.gb"], work)


def legacy(work: Path):
    """Accept resources.bin/.inc from the original GameBoyImageConverter."""
    for name in ("resources.bin", "resources.inc"):
        if not (ROOT / name).is_file():
            raise ValueError(f"Legacy build needs {name} in {ROOT}")
    run(["rgbasm", "-I", str(ROOT) + os.sep, "-o", "player.o",
         ROOT / "tools/GameBoyImageConverter/legacy.asm"], work)
    run(["rgblink", "-d", "-n", "movie.sym", "-o", "movie.gb", "player.o"], work)
    run(["rgbfix", "-v", "-m", "0x19", "-p", "0", "-j", "-k", "DW",
         "-t", "badapple", "movie.gb"], work)


def build(output: Path, report: dict, encoder: Encoder | None = None, stream: bytes = b"",
          *, wide_tables: bytes = b""):
    """Replace the output only after RGBDS and both checksums succeed."""
    check_tools()
    output = output.resolve()
    if output.suffix.lower() != ".gb":
        raise ValueError("Output cartridge must have a .gb extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="badboy-", dir=output.parent) as location:
        work = Path(location)
        if encoder is None:
            legacy(work)
        else:
            assemble(work, encoder, report["audio"], stream, wide_tables)
        rom = (work / "movie.gb").read_bytes()
        check_header(rom)
        report["rom_bytes"] = len(rom)
        report["sha256"] = hashlib.sha256(rom).hexdigest()
        (work / "movie.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8")
        for ext in (".sym", ".json", ".gb"):
            (work / ("movie" + ext)).replace(output.with_suffix(ext))
