"""Replay every refresh in PyBoy. Requires the .gb, .json and .sym from build.py."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from badboy.codec import manifest_timing, pack_tiles
from badboy.rom import check_header


def verify(rom: Path, cgb: bool = False, *, capture: np.ndarray | None = None):
    from pyboy import PyBoy

    info = json.loads(rom.with_suffix(".json").read_text(encoding="utf-8"))
    data = rom.read_bytes()
    check_header(data)
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError("The manifest belongs to a different ROM")
    if info.get("legacy"):
        raise ValueError("The original converter has no reference picture digest")

    digest = hashlib.sha256()
    ticks = manifest_timing(info)
    border = info["border"]
    if capture is not None and (capture.shape != (info["frames"], 144 - 2 * border, 160)
                                or capture.dtype != np.uint8):
        raise ValueError("Capture must be an 8-bit buffer covering every active picture")
    screens = (0x91, 0x99 if info.get("raster") else 0x89)
    p = PyBoy(str(rom), symbols=str(rom.with_suffix(".sym")), window="null",
              cgb=cgb, sound_volume=0, sound_emulated=True, log_level="ERROR",
              color_palette=(0xffffff, 0xaaaaaa, 0x555555, 0))
    try:
        p.set_emulation_speed(0)
        bank = p.symbol_lookup("hBank")[1]
        # PyBoy stops on line 0. The buffer selected in VBlank becomes
        # visible in the *next* tick, even for a completely black start.
        initialized = False
        for _ in range(300):
            p.tick()
            lcdc = p.memory[0xff40]
            if p.memory[bank] == 1 and lcdc == screens[1]:
                initialized = True
            if initialized and lcdc == 0x91:
                break
        else:
            raise ValueError("Player did not present its first frame")

        # Both DMG shades (255/170/85/0) and the 5-bit CGB palette.
        shades = (3 - (np.arange(256) + 42) // 85).astype(np.uint8)
        for frame, duration in enumerate(np.diff(ticks)):
            reference = None
            for j in range(duration):
                if p.memory[0xff40] != screens[frame & 1]:
                    raise ValueError(f"Unexpected buffer at frame {frame}, refresh {j}")
                if bool(p.memory[0xff26] & 0x80) != info["audio"]:
                    raise ValueError(f"Unexpected APU state at frame {frame}")
                p.tick()
                image = shades[p.screen.ndarray[:, :, 0]]
                if j == 0:
                    if border and (np.any(image[:border] != 3) or np.any(image[-border:] != 3)):
                        raise ValueError(f"Corrupt letterbox at frame {frame}")
                    reference = image
                    content = image[border:144 - border]
                    digest.update(pack_tiles(content[None]).tobytes())
                    if capture is not None:
                        # Map hardware shade indices to a common linear
                        # ramp, independent of the emulator's LCD palette.
                        capture[frame] = (3 - content) * 85
                elif not np.array_equal(reference, image):
                    raise ValueError(f"Front buffer changed at frame {frame}, refresh {j}")

        if digest.hexdigest() != info["tiles_sha256"]:
            raise ValueError("The displayed pixels differ from the encoder's expected tiles")
        if p.memory[0xff26] & 0x80:
            raise ValueError("Sound is still active after the final frame")
        for _ in range(3):
            p.tick()
            if not np.array_equal(reference, shades[p.screen.ndarray[:, :, 0]]):
                raise ValueError("Picture changed after playback ended")
    finally:
        p.stop(save=False)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path)
    parser.add_argument("--cgb", action="store_true", help="replay in Game Boy Color mode")
    args = parser.parse_args()
    result = verify(args.rom, args.cgb)
    print(f"Verified {result['frames']:,} pictures across {result['lcd_refreshes']:,} "
          f"refreshes on {'CGB' if args.cgb else 'DMG'}.")
