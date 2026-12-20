# GBMediaPlayer · Video and sound on the original Game Boy

[简体中文](README.zh-CN.md) · [Player design](docs/format.md) · [Playback tests](docs/validation.md) · [开发日志](docs/development.zh-CN.md) · [播放器详解](docs/player.zh-CN.md)

GBMediaPlayer turns a video into a self-contained Game Boy cartridge with synchronized mono audio. The original target is [あにら's Bad Apple!! PV](https://www.nicovideo.jp/watch/sm8628149). The encoder also accepts other videos.

The 30 fps test movie fits in an 8 MiB MBC5 ROM. It uses all **6,573 pictures** at 160 × 120, centered on the Game Boy screen. The single-speed DMG player displays the complete four-shade sequence. Game Boy Color can play a higher-rate audio layer from the same ROM.

## Build and play

Install [RGBDS](https://rgbds.gbdev.io/) with `rgbasm`, `rgblink` and `rgbfix` on your PATH, plus Python 3.10 or later. Provide your own source file. Source videos, generated ROMs and emulator binaries are excluded from this repository.

```sh
python -m pip install -r requirements.txt
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 -o bin/badapple.gb
```

With no arguments, `.\.build.cmd` on Windows, `sh .build.sh` on POSIX and `python tools/build.py` all reproduce the command above. Passing any arguments selects the general encoder defaults. The input still defaults to `images/badapple.mp4`. Specify strict mode, headroom and chapter marks explicitly when customizing the build. Keep the generated `.json` and `.sym` with the ROM for verification. Only the `.gb` file is needed to play.

Open the ROM in [SameBoy](https://sameboy.github.io/). Choose Game Boy for the original speed or Game Boy Color for enhanced audio. Use normal emulation speed. On hardware, use a cartridge that supports the full ROM size and MBC5's ninth bank bit. The results below were tested in emulation.

| Control | Action |
| --- | --- |
| Start | Pause, resume, or replay at the end |
| Select | Restart |
| A | Toggle mute |
| Left / Right while playing | Previous / next chapter, when built with `--seek-seconds` |
| Hold B at boot | Force the pulse-channel audio fallback |

GBMediaPlayer grew out of [Dwscdv3/BadBoy](https://github.com/Dwscdv3/BadBoy), the original silent player. It retains the `BADBOY` ROM title for reproducible builds and the `badboy` Python package for compatibility.

## Screen size

Tile mode fits any display aspect ratio inside **160 × 144**. A 10∶9 picture fills the LCD. A 4∶3 picture occupies 160 × 120, widescreen 16∶9 occupies 160 × 90, and portrait 9∶16 occupies 81 × 144. The encoder centers the picture and pads unused space with black. The manifest's `width` and `height` describe the image before padding.

Full screen covers 360 cells. A tile can appear in many cells, so a full-screen image must still meet the tile, timing and ROM limits. Raster mode has a fixed **160 × 120** canvas with 300 independent cells. Automatic selection keeps tile mode when the scaled picture exceeds 120 pixels in height.

To fill the screen with a square-pixel 480 × 360 source, crop 40 pixels from each side before scaling. This discards part of the picture. Omit the crop to keep the full composition.

```sh
python tools/build.py movie.mp4 --mode tiles --crop 400:360:40:0 --fit -o bin/fullscreen.gb
```

## Choose the picture budget

`--strict` preserves every tile **after** resizing, sampling and four-shade conversion. It fails if a picture cannot meet its deadline. The player runs at approximately 59.7275 refreshes per second. At 30 fps, 60 of the 6,573 pictures are shown for one refresh and the remaining 6,513 for two. The final frame ends within 5 ms of the source duration.

For the cleanest silhouettes, keep the default nearest-shade conversion. To see the dim halo around the moon and smoother fades, try the second version below. It uses a fixed dot pattern in broad gradients and keeps sharp outlines clear.

```sh
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 --gradients -o bin/badapple-glow.gb
```

For live action, try `--photo --fit`. The encoder can merge similar tiles, spend more bytes on difficult scenes and reuse tiles already in the next screen buffer. This is lossy. The manifest records the changes and actual cartridge space used.

On Windows with the build dependencies installed, drop one video onto [Convert-Video.cmd](Convert-Video.cmd). It applies the first preset below and creates a fresh folder under `bin/converted`, adding a number if the name already exists. Open the resulting `.gb` file in the emulator.

```sh
python tools/build.py movie.mp4 --photo --fit --crop auto --seek-seconds 10 -o bin/movie.gb
python tools/build.py movie.mp4 --start 10 --duration 15 --mode raster --strict --photo -o bin/clip.gb
python tools/build.py --help
```

- The CLI fits the whole picture without stretching by default. `--crop auto` samples up to 13 pictures in the selected interval for stable, symmetric black bars. It can keep up to three extra display pixels on each side to preserve an integer reduction. The manifest stores the actual rectangle in `crop`. For changing aspect ratios or subtitles near an edge, omit the option or set `--crop W:H:X:Y` in encoded pixels before rotation and scaling.
- `--mode tiles` uses two background maps and a shared tile dictionary. `--reserve-lines N` leaves at least N scanline slots free of video commands in every window.
- `--mode raster` preserves all 300 tiles for 160 × 120 clips up to half the LCD refresh rate. For dense footage, automatic mode can select this path if it fits. Set `--fps` explicitly to require a particular supported rate.
- The tile and raster limits are about 59.7275 and 29.8638 fps respectively. If a requested rate exceeds the limit, the builder prints a warning and records both `requested_fps` and the actual `fps` in the manifest.
- `--cadence nearest` keeps start times as close as possible to the source. Optional `--cadence motion` places irregular holds near quieter pictures, allowing up to 0.6 refreshes of timestamp error. Both keep every sampled picture and the same end time.
- `--seek-seconds N` adds seek points at the closest pictures to multiples of N seconds. Up to 64 points are supported. Press Right in the last chapter to replay from the beginning. Mute survives a jump or restart. Omit this option to minimize size.
- `--merge-rms` groups nearby patterns and `--max-tiles` limits private tiles per frame. Hard limits can require larger changes than the initial RMS tolerance.
- `--audio-mode auto` includes a higher-rate CGB track when it fits. `high` requires that track, `standard` keeps just the base audio and `--no-audio` frees that space for video.
- `--audio-mode wide` uses the same space as `high` and takes longer to encode. It preserves more source treble on compatible CGBs. It can increase noise on the DMG and GBA. For listening comparisons, keep the same model and volume.
- `--legacy` builds the old silent player from `resources.bin` and `resources.inc` produced by [GameBoyImageConverter](tools/GameBoyImageConverter/).

## Verify and compare

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python tools/verify.py bin/badapple.gb
python tools/verify.py bin/badapple.gb --cgb
python tools/measure_video.py images/badapple.mp4 bin/badapple.gb --csv bin/quality/badapple.csv -o bin/quality/badapple.json
```

Open the [frame inspector](tools/inspect_frames.html) locally and drop in one or two CSV reports. You can locate the worst picture for a metric, jump to the largest difference between two builds, zoom and step with the arrow keys. Add `--vmaf 1` to export native-size VMAF and NEG curves with a libvmaf-enabled build of FFmpeg.

For an independent playback check, supply a [SameBoy libretro core](https://docs.libretro.com/library/sameboy/) built for your system. Use `--check-seeks` to test jumps on cartridges with chapter marks and `--check-controls` to test pauses during motion. With `--wav-dir`, the tool saves the emulator output, checks muting in the control test and compares the sound after each operation against continuous playback.

```sh
python tools/verify_sameboy.py bin/badapple.gb --core sameboy_libretro.dll --model dmg cgb agb --wav-dir bin/sound --check-seeks --check-controls
python tools/measure_audio.py images/badapple.mp4 bin/sound/badapple-dmg.wav bin/sound/badapple-cgb.wav
```

The core has built-in boot images. Use `--system-dir bin/SameBoy` to supply a directory of SameBoy boot files. To check ten model and revision settings in one run, pass `--model dmg pocket cgb0 cgba cgbb cgbc cgbd cgb agb gbp`. Here `cgb` selects CGB-E.

The verifier checks the actual emulated screen on every refresh. The quality tool compares the displayed result with both the resized source and the four-shade target. It reports PSNR, SSIM, smoothed luminance and temporal changes. The `sample_hold` measurement also counts how long each pixel displayed a different shade from the reference. See [measuring quality](docs/quality.md) for the flicker control experiment, [validation](docs/validation.md) for the emulation and audio results, and [the player format](docs/format.md) for the cycle and storage budgets.

## Credits

- **[Dwscdv3](https://github.com/Dwscdv3)** created and maintains the project, wrote the original [BadBoy](https://github.com/Dwscdv3/BadBoy) player and converter, designed the double buffering and shared tile dictionary, proposed merging similar tiles, and reported the high-frequency audio artifacts.
- **OpenAI Codex (GPT-6.3 Astra)** carried out most of the redesign and implementation for GBMediaPlayer v1.0.0, including the scanline playback loop, synchronized PCM audio, video encoding and compression, emulator regression tests, picture and sound analysis tools, and technical documentation. The [development conversations](docs/development.zh-CN.md) are available in Chinese.
- **[あにら さん](https://www.nicovideo.jp/watch/sm8628149)** created the Bad Apple!! silhouette video that inspired the original Game Boy port.

The [project license](LICENSE) covers the project code. Music, video and emulator assets belong to their respective authors.
