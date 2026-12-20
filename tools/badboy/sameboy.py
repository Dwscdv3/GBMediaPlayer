"""Minimal headless libretro host for SameBoy regression tests."""

from __future__ import annotations

import ctypes as c
from pathlib import Path
import struct

from .codec import REFRESH


class _Game(c.Structure):
    _fields_ = [("path", c.c_char_p), ("data", c.c_void_p),
                ("size", c.c_size_t), ("meta", c.c_char_p)]


class _System(c.Structure):
    _fields_ = [("name", c.c_char_p), ("version", c.c_char_p), ("extensions", c.c_char_p),
                ("need_fullpath", c.c_bool), ("block_extract", c.c_bool)]


class _AV(c.Structure):
    _fields_ = [("width", c.c_uint), ("height", c.c_uint), ("max_width", c.c_uint),
                ("max_height", c.c_uint), ("aspect", c.c_float), ("fps", c.c_double),
                ("rate", c.c_double)]


class _Option(c.Structure):
    _fields_ = [("key", c.c_char_p), ("value", c.c_char_p)]


MODELS = {
    "dmg": "Game Boy", "pocket": "Game Boy Pocket",
    "cgb0": "Game Boy Color 0", "cgba": "Game Boy Color A",
    "cgbb": "Game Boy Color B", "cgbc": "Game Boy Color C",
    "cgbd": "Game Boy Color D", "cgb": "Game Boy Color",
    "agb": "Game Boy Advance", "gbp": "Game Boy Player",
}


class SameBoy:
    """Run one local, trusted SameBoy libretro core. One instance at a time."""

    def __init__(self, library: Path, model: str, audio=False, system_dir: Path | None = None):
        self.model = MODELS[model].encode("ascii")
        if system_dir is not None and not system_dir.is_dir():
            raise FileNotFoundError(system_dir)
        # libretro retains the pointer supplied by GET_SYSTEM_DIRECTORY.
        self.system_dir = str(system_dir.resolve()).encode() if system_dir is not None else None
        self.options = {
            b"sameboy_model": self.model,
            b"sameboy_mono_palette": b"greyscale",
            b"sameboy_color_correction_mode": b"off",
            b"sameboy_high_pass_filter_mode": b"accurate",
            b"sameboy_audio_interference": b"0",
            b"sameboy_border": b"never",
        }
        self.samples = bytearray()
        self.buttons = 0
        self.audio = audio
        self.screen = None
        self.error = None
        self.pixel_format = None
        self.model_requested = False
        self.callbacks = []
        if not library.is_file():
            raise FileNotFoundError(library)
        self.core = c.CDLL(str(library.resolve()))
        self.core.retro_load_game.restype = c.c_bool
        self.core.retro_load_game.argtypes = [c.POINTER(_Game)]
        self.core.retro_get_system_info.argtypes = [c.POINTER(_System)]
        self.core.retro_get_system_av_info.argtypes = [c.POINTER(_AV)]
        self._callback("environment", self._environment, c.c_bool, c.c_uint, c.c_void_p)
        self._callback("video_refresh", self._video, None, c.c_void_p,
                       c.c_uint, c.c_uint, c.c_size_t)
        self._callback("audio_sample", self._sample, None, c.c_int16, c.c_int16)
        self._callback("audio_sample_batch", self._batch, c.c_size_t, c.c_void_p, c.c_size_t)
        self._callback("input_poll", lambda: None, None)
        self._callback("input_state", self._input, c.c_int16, *([c.c_uint] * 4))

    def _callback(self, name, fn, result, *args):
        callback = c.CFUNCTYPE(result, *args)(fn)
        self.callbacks.append(callback)  # keep the native function pointer alive
        setter = getattr(self.core, "retro_set_" + name)
        setter.argtypes = [type(callback)]
        setter.restype = None
        setter(callback)

    def _environment(self, cmd, data):
        # Constants from libretro.h. The core falls back to SET_VARIABLES
        # when newer, frontend-specific option interfaces are unavailable.
        if not data:
            return False
        if cmd == 3:  # GET_CAN_DUPE
            c.c_bool.from_address(data).value = True
        elif cmd == 9 and self.system_dir:  # GET_SYSTEM_DIRECTORY
            c.cast(data, c.POINTER(c.c_char_p))[0] = self.system_dir
        elif cmd == 10:  # SET_PIXEL_FORMAT
            self.pixel_format = c.c_int.from_address(data).value
            return self.pixel_format == 1  # XRGB8888
        elif cmd == 16:  # SET_VARIABLES
            options = c.cast(data, c.POINTER(_Option))
            i = 0
            while options[i].key:
                key, values = options[i].key, options[i].value
                choices = values.split(b"; ")[-1].split(b"|")
                if key == b"sameboy_model" and self.model not in choices:
                    self.error = "Requested model is unavailable in this SameBoy core"
                self.options.setdefault(key, choices[0])
                i += 1
        elif cmd == 15:  # GET_VARIABLE
            option = _Option.from_address(data)
            if option.key not in self.options:
                return False
            if option.key == b"sameboy_model":
                self.model_requested = True
            option.value = self.options[option.key]
        elif cmd == 17:  # GET_VARIABLE_UPDATE
            c.c_bool.from_address(data).value = False
        elif cmd == 0x10000 | 47:  # GET_AUDIO_VIDEO_ENABLE
            c.c_int.from_address(data).value = 3
        else:
            return False
        return True

    def _video(self, data, w, h, pitch):
        if not data:  # duplicate the previous screen
            return
        if self.pixel_format != 1 or (w, h) != (160, 144) or pitch < w * 4:
            self.error = "Expected 160x144 XRGB8888 software video from SameBoy"
        elif pitch == w * 4:
            self.screen = c.string_at(data, pitch * h)
        else:
            self.screen = b"".join(c.string_at(data + i * pitch, w * 4) for i in range(h))

    def _input(self, port, device, index, key):
        if port or device != 1 or index:
            return 0
        if key == 256:  # RETRO_DEVICE_ID_JOYPAD_MASK
            return self.buttons
        return int(key < 16 and bool(self.buttons & (1 << key)))

    def _sample(self, left, right):
        if self.audio:
            self.samples.extend(struct.pack("=hh", left, right))

    def _batch(self, address, count):
        if self.audio:
            self.samples.extend(c.string_at(address, count * 4))
        return count

    def __enter__(self):
        self.loaded = False
        self.core.retro_init()
        return self

    def load(self, path: Path):
        system = _System()
        self.core.retro_get_system_info(c.byref(system))
        if system.name != b"SameBoy" or system.need_fullpath:
            raise RuntimeError("Supply a SameBoy libretro library supporting in-memory ROMs")
        self.version = system.version.decode("ascii", errors="replace")
        self.data = c.create_string_buffer(path.read_bytes())
        self.game = _Game(str(path.resolve()).encode(), c.addressof(self.data), len(self.data) - 1, None)
        self.loaded = self.core.retro_load_game(c.byref(self.game))
        if not self.loaded:
            raise RuntimeError("SameBoy failed to load the cartridge")
        av = _AV()
        self.core.retro_get_system_av_info(c.byref(av))
        if abs(av.fps - float(REFRESH)) > 1e-5:
            raise RuntimeError(f"Unexpected SameBoy refresh rate {av.fps}")
        self.rate = round(av.rate)

    def tick(self, buttons=0):
        """Run one LCD refresh with the given libretro joypad bit mask."""
        self.buttons = buttons
        self.samples.clear()
        self.core.retro_run()
        if self.error or not self.model_requested:
            raise RuntimeError(self.error or "SameBoy did not query the requested model")
        return self.screen

    def __exit__(self, *exc):
        if self.loaded:
            self.core.retro_unload_game()
        self.core.retro_deinit()
        self.callbacks.clear()
