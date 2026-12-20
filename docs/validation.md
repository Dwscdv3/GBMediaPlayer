# Playback tests

[Build instructions](../README.md) · [Player format](format.md) · [Picture metrics](quality.md)

The default Bad Apple!! cartridge played all **6,573 pictures** at single speed in DMG emulation. Its 13,086 LCD refreshes matched the planned images, including the black margins and repeated pictures. The test covers digital output in emulators. Flash cartridge operation, analog audio and the persistence of an original LCD still require physical hardware.

## Full-screen check

For a separate 160 × 144 test we used the 480 × 360 source below. Cropping removes the outer 40 columns on each side. It changes the composition, so the uncropped version remains the default.

```sh
python tools/build.py images/badapple.mp4 --mode tiles --crop 400:360:40:0 --fit -o bin/fullscreen.gb
python tools/verify_sameboy.py bin/fullscreen.gb --core sameboy_libretro.dll --model dmg cgb
```

The full-screen build uses 8,334,391 bytes and keeps all 6,573 pictures with enhanced audio. Tile merging changes 18 pixels across five pictures compared with the cropped four-shade target. The busiest window has zero spare lines after scheduling. Both SameBoy models matched all 13,086 planned refreshes. The ROM SHA-256 is `c6ea489a91f32995e4fb0f1cc279f1d1ddfed19e6cab77ec81b2881ef0696dde`. The six-build comparisons below exclude this additional test.

## Input and build

The two source files were used locally. Neither the videos nor built cartridges are part of the repository. A different upload or a decoder that rounds luma differently can change the results.

| Source | Input used in this run | SHA-256 of MP4 |
| --- | --- | --- |
| [Bad Apple!! PV by あにら](https://www.nicovideo.jp/watch/sm8628149) · [archived copy](https://archive.org/details/nicovideo-sm8628149) | 480 × 360, 30 fps, 219.1 s | `faf50034a3f0a9bf5f4180e720ecf6aea6b21f0b64972b0104898662dec7442d` |
| [Rick Astley, Never Gonna Give You Up](https://www.youtube.com/watch?v=dQw4w9WgXcQ) · [archived copy](https://archive.org/details/rick-astley-never-gonna-give-you-up-video-d-qw-4w-9-wg-xc-q-1080p) | 1920 × 1080, 25 fps, 212.04 s | `d1b36d4a80446bb148e894660e366038c4e5fb146e9f8a380780af46953cf8d3` |

The reference builds used Python 3.11, PyAV 12.3, NumPy 2.4.6, SciPy 1.15.1 and RGBDS 0.7. Each output uses a single 8 MiB MBC5 ROM. The crop for the second video removes the encoded side bars before reducing the center by a factor of nine.

The complete default ROM, JSON manifest and symbol file also matched byte for byte on the same Windows host with both of the following dependency sets.

| PyAV | NumPy | SciPy | RGBDS |
| --- | --- | --- | --- |
| 12.0.0 | 1.24.0 | 1.10.0 | 0.7.0 |
| 18.1.1 | 2.4.6 | 1.15.1 | 1.0.3 |

The [audio encoder](../tools/badboy/audio.py) fixes the precision of the 99.99th-percentile rank and level. Before that change, the first dependency set changed 12 base bytes, 12 enhancement bytes and six gain fields in the soundtrack, plus one byte of the global checksum. The pictures were identical. This check establishes reproducibility for this source and host. Different CPU instructions or decoder builds can still round values differently.

All three environments passed the original 120 tests each with no skips. The GBMediaPlayer release adds [a full-screen regression](../tests/test_player.py) for a total of 121 tests in the reference environment. A synthetic 160 × 144 clip with distinct edges matched its source pixel for pixel on PyBoy. The same tile cartridge matched all 60 refreshes on both DMG and CGB in SameBoy 1.0.5. Forcing raster mode gave a centered 133 × 120 image.

Run `python -m unittest discover -s tests -v` with the build prerequisites and `requirements-dev.txt` installed. For full integration coverage set these environment variables to local paths before running the tests.

| Variable | File |
| --- | --- |
| `BADBOY_SAMEBOY` | SameBoy libretro core for the host architecture |
| `BADBOY_FFMPEG` | FFmpeg executable with libvmaf and the standard and NEG models |
| `BADBOY_VMAF` | Netflix VMAF command-line executable with the v1 models |

The reference environment rebuilt all six cartridges with byte-identical ROMs, manifests and symbols. A separate extraction of the source archive into a path containing spaces and Chinese characters also reproduced the default cartridge and passed complete DMG and CGB playback checks.

Repeating the full live-action build with `--crop auto` chose the same 1440 × 1080 rectangle and produced the same cartridge SHA-256. It retained about three screen pixels of black at each side to allow exact 9 × 9 averaging. The same detector kept all of the Bad Apple!! source.

```sh
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 -o bin/badapple.gb
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 --gradients -o bin/badapple-glow.gb
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 --audio-mode wide -o bin/badapple-wide.gb
python tools/build.py images/badapple.mp4 --strict --reserve-lines 20 --seek-seconds 10 --cadence motion -o bin/badapple-motion.gb
python tools/build.py images/rick.mp4 --photo --crop 1440:1080:240:0 --fit --reserve-lines 8 --seek-seconds 10 -o bin/rick.gb
python tools/build.py images/rick.mp4 --photo --crop 1440:1080:240:0 --strict --mode raster --duration 63 --audio-mode high --seek-seconds 10 -o bin/rick-preview.gb
```

| Build | Pictures | LCD refreshes | End error | Bytes used | Free bytes | Minimum spare lines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| badapple | 6,573 | 13,086 | −4.945 ms | 8,056,301 | 332,307 | 20 |
| badapple-glow | 6,573 | 13,086 | −4.945 ms | 8,134,930 | 253,678 | 20 |
| badapple-wide | 6,573 | 13,086 | −4.945 ms | 8,056,301 | 332,307 | 20 |
| badapple-motion | 6,573 | 13,086 | −4.945 ms | 8,052,134 | 336,474 | 20 |
| rick | 5,301 | 12,665 | +6.375 ms | 8,365,095 | 23,513 | 8 |
| rick-preview | 1,575 | 3,763 | +2.804 ms | 6,554,716 | 1,833,892 | Raster |

Spare lines count scanlines left for the audio loop after scheduling the video, a flip and a possible bank change. A DMG line lasts 456 / 4,194,304 seconds. Twenty lines are about 2.17 ms. The raster player uses a separate per-row deadline check. Neither measure includes emulator load on the host computer.

<details>
<summary>SHA-256 of the complete padded cartridges</summary>

```text
30b5924559b90e509767aa189eedb7600b97201eb7b22a2dcd2e7eac78939957  badapple.gb
a3862114a01c149fb6a086066299d4b39166d6c2720d850f7b3fd06b89418284  badapple-glow.gb
f07b5a945c118dd4848f57d0e771dafadda3b6db30d1bb6ee63c3c5f9a59236d  badapple-wide.gb
a34e7f6f395df48a8ff0f8ca50011c226702b6232d329073592dffb789e2e6f5  badapple-motion.gb
a45a8e8058b49c88ca5d84fcd3268e70d461a1d2e3db3748cf7d125b9552d2af  rick.gb
5f115fe4caab1ea9b27464ac37491774df50f3162626b8429d9ed21388ae7a76  rick-preview.gb
```

</details>

## What was checked

1. The nearest-shade reference was also computed from the limited-range Y plane independently of the build. Each 3 × 3 block sum maps to four shades with cutoffs 472, 1129 and 1786. All 1,971,900 tiles in screen order matched. Their uncompressed 2bpp SHA-256 is `96a9e93e21d605444f1e73f5bca866bbcf89d7f298884be3480bb48397f1c43e`. The wide build uses exactly the same image stream. The gradient build preserves its own screened target.
2. The LCD runs at about 59.7275 Hz. At 30 fps, displaying every picture for two refreshes would fall behind the music. The player uses two refreshes for 6,513 pictures and one for 60. None have zero duration. The end error excludes boot and preroll.
3. [PyBoy verification](../tools/verify.py) checks the output against the manifest. A second pass through [SameBoy](../tools/verify_sameboy.py) compares full 160 × 144 screen hashes. A single offset accounts for boot. Realigning during playback would hide timing errors and is disallowed.
4. All six builds passed additional per-refresh comparisons in SameBoy 1.0.5 (DMG, CGB and AGB), mGBA `0.11-199-0756cfb` (GB and GBC) and Gambatte `v0.5.0-netlink c0d68b5` (GBC). The libretro comparisons normalize each core's four display shades. There were zero mismatches across 36 runs and 412,632 refreshes. BGB supplied a separate audio regression recording. The full visual matrix did not use BGB.

The optional motion schedule moved 55 of the 60 single-refresh holds. Across those 60 pictures the average of the mean absolute 8-bit luma changes on either side fell from 7.69 to 3.30. The 95th percentile of the neighboring RMS changes fell from 76.7 to 39.2. Maximum picture start error increased from 8.37 to 10.04 ms. All four-shade pixels, the number of refreshes and the audio timeline stayed the same. These measurements describe a timing trade-off. They cannot predict whether a viewer will notice judder.

```sh
python tools/verify.py bin/badapple.gb
python tools/verify.py bin/badapple.gb --cgb
python tools/verify_sameboy.py bin/badapple.gb --core sameboy_libretro.dll --system-dir bin/SameBoy --model dmg pocket cgb agb --check-seeks --check-controls --wav-dir bin/sound
python tools/measure_audio.py images/badapple.mp4 bin/sound/badapple-dmg.wav bin/sound/badapple-cgb.wav
```

Use a trusted SameBoy **libretro** library built for the Python host. The desktop player is available separately from [SameBoy releases](https://github.com/LIJI32/SameBoy/releases/tag/v1.0.5). The test used PyBoy 2.9.1 and SameBoy 1.0.5 revision `90e2899`, with color correction and interference off. The default ROM had exactly one matching boot offset on each model, 89 refreshes for DMG and Pocket and 194 for CGB and AGB.

`--check-seeks` reboots the core after normal playback, holds each direction for eight refreshes and checks 28 consecutive refreshes at each destination when possible. It extends the comparison to as many as 180 refreshes for static or repeated openings. It tests both directions and wrapping at the end. A very short last chapter can end before another keypress. The test reports `ambiguous_seeks` for non-unique prefixes such as solid black. The [control tests](../tests/test_sameboy.py) also use distinct synthetic pictures to check held keys, mute, pause, resume and replay.

Adding `--wav-dir` compares sound after each jump against the continuous recording at the position determined by the LCD hashes. The check discards four refreshes for the mixer to settle and one at the end. It keeps the rest of the prefix, including the opening music after a silent leader. To avoid measuring the capture filter's own fractional delay, the recorder uses the native sample position at the expected screen boundary to restore the phase of the continuous recording's resampler. A one-sample tolerance accommodates rounding. For each alignment the score is twice the dot product divided by the combined squared energy, after subtracting each mean. The threshold is 0.95. A change in volume can lower this score even if the waveforms remain proportional.

All 1,380 jumps across six builds and four SameBoy models matched both video and audio. There were 65 jumps per model in each full movie and 20 in the preview. None were ambiguous or skipped. The lowest waveform score was 0.999815, with no offset greater than one sample at 65,536 Hz. This checks resumption after the jump. It does not measure the time it takes to seek or the sound of the transition itself.

### Pause, resume and mute

`--check-controls` replays the complete film. With sound capture enabled, it alternates Start and A at up to 20 moving excerpts spaced throughout the film. Each test window spans 96 refreshes. The second Start press comes 16–32 refreshes after the first. The second A press comes after 24. A pause must hold a single picture for a unique multiple of four refreshes. Muting must leave the video timeline unchanged.

The test measures the standard deviation of native signed 16-bit stereo samples starting 12 refreshes after the first press, allowing the high-pass filter to settle. After accounting for the observed hold, it compares the audio from refresh 48 through 94 against uninterrupted playback. This checks whether sound returns at the correct point.

Across the 24 runs, 240 pauses added 6,312 refreshes to 275,088 normal playback refreshes. All 240 mute intervals preserved the pictures. The maximum standard deviation in the quiet windows was zero. All 480 audio comparisons passed, with a minimum similarity of 1.000000 rounded to six decimals and at most one sample of offset.

### Boot images and model revisions

The 36 comparisons above used the cores' built-in boot support. A separate run repeated the default movie with the open-source boot images from the Windows SDL release of SameBoy 1.0.5. The [libretro core](https://github.com/LIJI32/SameBoy/blob/v1.0.5/libretro/libretro.c#L750-L761) accepts distinct CGB revisions. The `cgb` option selects CGB-E. The E revision falls back to the shared `cgb_boot.bin` when the directory has no E-specific image.

```sh
python tools/verify_sameboy.py bin/badapple.gb --core sameboy_libretro.dll --system-dir bin/SameBoy --model dmg pocket cgb0 cgba cgbb cgbc cgbd cgb agb gbp --wav-dir bin/sound --check-seeks
```

All ten runs matched all 130,860 refreshes and all 650 audio and video jumps. With the recorder phase correction, the lowest waveform score was 1.000000 rounded to six decimals, within one sample of the expected time. An earlier run had a minimum score of 0.992326. The continuous recordings matched byte for byte between runs.

The complete WAV files were identical within each of three groups, DMG and Pocket, CGB-A through CGB-E, and GBA and Game Boy Player. CGB-0 produced a different recording. Its 40–8,750 Hz fit / residual was 26.84 dB with a 5–8 kHz residual of −36.25 dB relative to the passband. The lag measurements spanned one sample (0.0153 ms) over the song.

## Sound

[Pan Docs](https://github.com/gbdev/pandocs/blob/master/src/Audio_details.md) describes differences in wave RAM access during playback. The precise instant a byte reaches the wave channel matters. An earlier build with a four-bit wave stream produced a large high-frequency artifact in BGB 1.5.7 color mode. In a diagnostic pattern the low nibble of a new byte could affect the current fetch a wave-buffer cycle early. The onset differed from the [SameBoy wave model](https://github.com/LIJI32/SameBoy/blob/v1.0.5/Core/apu.c). A startup probe now selects the dual-pulse path on that BGB configuration. The DMG and CGB wave paths still have finite quantization noise.

The following full-song measurements used BGB's 44.1 kHz WAV output and the SameBoy libretro output filtered to 65,536 Hz. The [measurement tool](../tools/measure_audio.py) aligns the recording to the source, estimates a frequency-dependent linear response and separates correlated power from the residual. This allows for different gains, polarity and filtering. A larger fitted-signal to residual ratio is better. A lower residual relative to total 40–8,750 Hz power is better. These are digital measurements, sensitive to the emulator's mixer and filters.

| Recording | 40–8,750 Hz fit / residual | 5–8 kHz residual / passband |
| --- | ---: | ---: |
| BGB CGB, earlier wave build | 2.90 dB | −14.02 dB |
| BGB CGB, automatic fallback | 23.36 dB | −29.91 dB |
| SameBoy DMG or Pocket | 25.02 dB | −34.29 dB |
| SameBoy CGB | 26.90 dB | −36.25 dB |
| SameBoy AGB | 26.64 dB | −37.66 dB |
| SameBoy DMG or Pocket, wide | 24.67 dB | −34.46 dB |
| SameBoy CGB, wide | 26.99 dB | −36.25 dB |
| SameBoy AGB, wide | 26.00 dB | −37.53 dB |

The 4,096-sample Hann window covers 92.9 ms at 44.1 kHz and 62.5 ms at 65,536 Hz. That changes the frequency resolution, especially at the low end of the passband. For a second comparison, each full recording was resampled to 48 kHz using SciPy's `resample_poly` before alignment to the 48 kHz reference. All windows then spanned 85.3 ms with a 2,048-sample hop. The old and new BGB results were 2.88 and 23.20 dB for the fitted signal over the residual. The corresponding high-frequency residuals were −14.00 and −29.89 dB. The improvement persists at the shared analysis rate.

For the same default cartridge, the 48 kHz comparison measured 25.90 dB on SameBoy DMG, 28.26 dB on CGB and 28.04 dB on AGB. These figures describe the same captures as the table, analyzed at a different rate. Use one method consistently when comparing builds.

The default CGB track oversamples a band-limited source. In the 9.2–15 kHz band, the wide track increased fitted signal relative to residual from −37.51 to +6.49 dB on SameBoy CGB. Relative treble gain rose from −50.68 to −4.98 dB. Residual in the same band increased from −31.74 to −29.92 dB relative to the passband. The wide track also costs some base-track precision, so it stays optional.

For the new builds, the original recording rates showed no relative drift in 217 one-second windows. After conversion to 48 kHz the measured lag spanned at most one sample (0.0208 ms). This does not measure absolute display-to-speaker delay, an original console's clock tolerance, or its amplifier and headphone noise. Forcing a monochrome model in BGB can still sound poor. For a DMG comparison, use SameBoy's DMG model.

## Live footage

The full cartridge uses the base audio track. Adding an enhanced track to a 212-second movie would spend roughly another 1.95 MB on audio. The preview keeps every four-shade tile and includes the enhanced track. Compare the same time interval when assessing compression. See [quality measurements](quality.md) for the paired procedure and a control showing why flicker may escape mean VMAF scores.

The full movie uses 128 shared patterns and up to 128 private ones per side. The encoder changed 3,161,806 of the 101,779,200 four-shade pixels, about 3.11%. The resulting RMSE on a 0–255 scale is 14.99. All 5,301 pictures retain their planned duration. The closest match to a four-shade reference and the closest match to the source brightness can favor different choices.
