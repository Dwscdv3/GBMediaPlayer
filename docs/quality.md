# Measuring four-shade video

[Build instructions](../README.md) · [Player format](format.md) · [Validation](validation.md)

Start by checking the LCD refresh sequence. A one-frame offset can overwhelm the small differences between good encoders. Then compare the displayed image with two references and look for flicker. A high VMAF score alone gives little assurance that a dither pattern stays still.

## Reproduce a measurement

Keep the ROM, its build manifest and symbol file together. Use the same decoder and quantizer revision for the build and the measurement. Install `requirements-dev.txt` for PyBoy.

```sh
python tools/measure_video.py images/badapple.mp4 bin/badapple.gb --csv bin/quality/badapple.csv -o bin/quality/badapple.json
python tools/measure_video.py images/badapple.mp4 bin/badapple-glow.gb --csv bin/quality/badapple-glow.csv -o bin/quality/badapple-glow.json
```

To include VMAF, use a build of FFmpeg with `libvmaf` and the standard and NEG v0.6.1 models. Use `--ffmpeg PATH` or `BADBOY_FFMPEG` if several versions are installed. Testing a second display size can take much longer. The [standalone Netflix CLI](https://github.com/Netflix/vmaf/releases/tag/v3.2.1) is optional and used only by `--probe-v1`.

```sh
python tools/measure_video.py images/badapple.mp4 bin/badapple.gb --vmaf 1 --vmaf 9 --probe-frame 6425 --probe-v1 vmaf -o bin/quality/badapple.json
python tools/measure_video.py images/rick.mp4 bin/rick.gb --vmaf 1 --probe-frame 960 -o bin/quality/rick.json
```

To compare different lengths, score the **same source interval**. For example, the first 63 seconds of a 25 fps video contain pictures 0 through 1574. The following commands still verify the entire cartridges. The filter history and compression choices are those of the original builds.

```sh
python tools/measure_video.py images/rick.mp4 bin/rick.gb --frames 0 1575 --vmaf 1 -o bin/quality/rick-first63.json
python tools/measure_video.py images/rick.mp4 bin/rick-preview.gb --frames 0 1575 --vmaf 1 -o bin/quality/rick-preview-first63.json
```

`--frames FIRST END` excludes END. Check that `scored_range.luma_sha256`, frame rate, geometry and starting timestamp match. A quantizer using lookahead may produce a different last picture on a trimmed clip. The second hash in `scored_range` checks the four-shade targets independently. Worst-frame indices and the optional flicker probe use the full timeline.

The [measurement script](../tools/measure_video.py) reconstructs the input crop, timestamps, geometry and quantization settings from the manifest. It checks the resized luma digest and runs the [PyBoy verifier](../tools/verify.py) before scoring. The verifier checks every refresh, including held pictures. The metrics use one copy of each sampled picture. Only the active picture counts. Borders added by the player, emulator shaders and panel response are excluded. Picture numbers start at zero.

## Find difficult pictures

Open [the frame inspector](../tools/inspect_frames.html) locally in a browser. Drop one or two CSV files onto it. All processing runs offline. Choose a metric, locate an extreme, zoom in and use the arrow keys to inspect nearby pictures. The plot retains the minimum and maximum within each horizontal pixel so that a single-frame outlier stays visible. The two-report view uses common frame numbers and checks the nominal sample time of every pair. Check that the source and crop match before interpreting a difference.

The CSV keeps full-film frame numbers and timestamps even for a selected range. `source_s` includes the requested start time and uses the encoder's sampling grid. `playback_s` begins at the first displayed picture, excluding boot. The signed `start_error_ms` is positive for a late picture. `refreshes` counts how long that picture was displayed.

- `source_*` compares native pixels with the scaled luma. `blur_*` applies the same one-pixel smoothing to both sides. `target_*` compares the stored result with the intended four-shade image. The inspector displays exact PSNR matches as ∞.
- `temporal_stable_flips` counts changed pixels on a stable background relative to the preceding picture. `temporal_stable_aba` counts one-frame reversals centered on the current picture. Empty cells mean a neighbor was outside the selected range. Rates use the number of stable pixels or stable triples as the denominator.
- Each `--vmaf SCALE` adds the standard and NEG scores at that scale. These values come directly from the same libvmaf run that produced the summary.

In the tested PV the nearest-shade build had its lowest smoothed SSIM at picture 3,151, about 1 minute 45 seconds in. The score there rose from 0.29435 to 0.91232 with `--gradients`. The lowest native VMAF for the default build occurred at picture 4,568. Reviewing both locations prevents a single metric from deciding which frames deserve inspection.

## Read the scores

The `cadence` section describes the whole verified timeline, even with `--frames`. It reports the number of pictures held for each duration and the absolute errors in their start times. For pictures held a different number of refreshes than the rounded nominal interval, it also measures luma changes from both neighbors. This describes where the irregular holds occur. A scene cut can produce a large change, and a low value alone cannot establish how smooth a display will look.

| JSON field | Question |
| --- | --- |
| `against_source` | How well do the four displayed shades approximate the resized 8-bit luma? |
| `against_source_blur_1px` | Do the dots average to the intended local brightness? Both sides receive the same spatial Gaussian with σ = 1 pixel. |
| `against_four_shades` | How much additional error did tile compression and playback introduce after quantization? |
| `temporal` | Do pixels flip on a nearly still background? Do large source changes survive? |
| `tone_changes_blur_1px` | How closely does the local brightness follow the source from one picture to the next? |
| `cadence` | How many refreshes did each picture get and how far did the starts move from the requested timestamps? |
| `sample_hold` | How much of the displayed pixel time differs from ideal playback, counting the duration of each error? |
| `vmaf` | How do the models respond at each specified viewing resolution? |
| `flicker_probe` | Can these settings distinguish two different orderings of the same pictures? |

[The metrics](../tools/badboy/quality.py) map the palette to 0, 85, 170 and 255. PSNR uses a peak of 255 and a single MSE pooled across all pixels. Exact equality is reported as the string `"inf"`. [SSIM](https://ece.uwaterloo.ca/~z70wang/research/ssim/) uses 11 × 11 Gaussian windows, σ = 1.5, population covariance, K₁ = 0.01 and K₂ = 0.03. Only complete windows count where possible. Look at the fifth percentile and the worst picture as well as the mean.

The temporal counters use explicit luma thresholds. A stable pair differs by at most 3 in the reference. A stable triple has a range of at most 3. `stable_aba_pct` counts a displayed change immediately followed by a return to the previous shade. Changes of at least 48 in the source are checked for unchanged and reversed output. An unchanged pixel can still be a reasonable approximation when its neighbors carry the brightness change. Percentages with no qualifying samples are null.

The additional tone measurement first applies a spatial Gaussian with σ = 1 to each picture. It takes signed differences between adjacent pictures and reports the RMS error of those differences in 8-bit luma units. It uses the same thresholds on the **filtered** reference for its stable and moving subsets. Lower values mean that local brightness changes follow the reference more closely. Both spatial smoothing and threshold choices are engineering approximations. No physical display or human viewing study was used to tune them.

## An example where the scores disagree

The 6,573 pictures of the [test PV](https://www.nicovideo.jp/watch/sm8628149) were displayed at 160 × 120. Both builds matched their own four-shade targets pixel for pixel. These figures compare the LCD output with the resized source.

| Conversion | PSNR (dB) | SSIM | Smoothed PSNR (dB) | Smoothed SSIM | VMAF / NEG at 1× | Stable A–B–A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest shade | 32.38 | 0.9644 | 37.14 | 0.9715 | 97.11 / 94.84 | 0.000281% |
| `--gradients` | 30.78 | 0.9631 | 41.75 | 0.9903 | 97.95 / 95.99 | 0.000178% |

Near picture 3151, about 105 seconds in, the nearest-shade image loses much of a soft halo. The second conversion spends individual pixels on a fixed pattern to reproduce intermediate tones. This hurts pixel PSNR while improving local brightness. Its stable pair flip rate also rises from 0.0107% to 0.0195%. Inspect these scenes at the intended display size before choosing a version.

## Charge errors for the time they are visible

Comparing corresponding frames gives both Bad Apple!! schedules an infinite PSNR against their four-shade targets. To count timing error as well, `sample_hold` places the sampled reference at exactly 30 fps and the emulator output at the measured LCD refresh boundaries. It splits the timeline at every transition in either stream. Each squared error receives the duration of that interval as its weight. PSNR uses the resulting pooled MSE. The calculation models instantaneous updates and constant brightness between updates. It does not model LCD response, eye tracking or perceived judder.

| Schedule | Mean absolute start error | PSNR including timing vs four shades | Pixel time at a different shade |
| --- | ---: | ---: | ---: |
| Nearest | 4.194 ms | 25.338 dB | 0.63454% |
| Motion | 4.265 ms | 25.280 dB | 0.64387% |

For example, a pixel shown in the wrong shade for 2 ms contributes twice as much to `different_pixel_time_pct` as it would for 1 ms. The denominator is the number of active pixels times the playback duration. Two consecutive pictures can share nearly all their pixels. The frame indices differ for 12.58% of the default playback time, yet only 0.635% of the pixel time differs. Every picture is displayed.

The reference clock starts at the first displayed picture. A range uses the actual LCD intervals of the selected pictures and can overlap the preceding or following reference picture. The last reference picture extends to the LCD stop if rounding makes playback slightly longer. Use the manifest for the separate end-time error. On variable-rate inputs the reference is the sampled timeline chosen by the encoder.

## Comparing the same 63 seconds

The [live-action builds](validation.md) have different durations. Both measurements below use the same 1,575 source pictures at 25 fps. Their 8-bit luma SHA-256 is `c1269ae7d6dfd51e416c7f6d5d04e12ddc7bbac4e3a424f07e812f0040de4c11`. Each score compares the displayed output to that source.

| Output | PSNR (dB) | SSIM | Smoothed PSNR (dB) | Smoothed SSIM | VMAF / NEG at 1× | Stable A–B–A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full cartridge, first 63 s | 18.04 | 0.3131 | 32.11 | 0.8934 | 69.29 / 62.34 | 0.022310% |
| Raster cartridge, 63 s | 18.06 | 0.3197 | 33.40 | 0.9144 | 78.53 / 69.97 | 0.001977% |

Relative to its **four-shade target**, the full cartridge changes 1,030,445 of the 30,240,000 pixels in this interval. The raster cartridge preserves all of its target pixels. The photographic filter looks ahead by one picture. The two four-shade targets are identical up to picture 1573. They differ by 127 pixels in picture 1574 because the shorter clip ends there. This small difference is included in the comparison above.

The full 212.04 s cartridge scores 17.90 dB and 0.2969 SSIM on individual dots, or 32.23 dB and 0.8932 SSIM after smoothing. Repairing isolated flashes reduced the stable A–B–A rate from 0.049214% to 0.018629% at a cost of 57,381 bytes. The proportion of unchanged pixels during large source changes stayed at 17.30%. Reducing flicker by freezing the picture would cause that score to rise.

## A flicker control

Take one 8-bit reference picture, repeat it 50 times at 25 fps and generate two fixed Bayer phases A and B. One sequence contains 25 copies of A followed by 25 of B. The other alternates A and B throughout. Both contain the same pictures in equal numbers. Only the order changes.

| Source picture | Stable flips, one change | Stable flips, alternating | PSNR, both | VMAF / NEG at 1×, both | VMAF v1 at 3H / 5H, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bad Apple!! 6425 | 0.0473% | 2.3177% | 30.720 | 92.645 / 90.900 | 32.894 / 37.293 |
| Live footage 960 | 1.2552% | 61.5052% | 16.779 | 75.351 / 69.314 | 0 / 0 |

The nonzero scores on the first row matter. The second row alone would leave open the possibility that both v1 scores simply hit the floor. With either picture the alternating pattern produces 49 times as many flips, while the mean scores above remain unchanged at the precision shown. This is a counterexample to using those scores to detect this kind of flicker. Other distortions, sequences and models may behave differently.

- The full-movie tests use FFmpeg and libvmaf 2.3.1 with the [v0.6.1 models](https://github.com/Netflix/vmaf/blob/master/resource/doc/models_v0.md). Luma is mapped to limited range 16–235, with neutral chroma. The two inputs are paired in one raw stream. At 9× both are enlarged by nearest neighbor to 1440 × 1080. The nearest-shade movie scores 77.29 / 66.83 there, compared with 97.11 / 94.84 at 1×. Compare scores only with a fixed model and geometry.
- The short v1 control uses the [SDR 3H and 5H models](https://github.com/Netflix/vmaf/blob/master/resource/doc/models_v1.md) from v1.0.16 via the 3.2.1 CLI. The input is 1440 × 1080, 10-bit 4:2:0 with luma 64–940 and neutral chroma. H is the displayed picture height. [CAMBI](https://github.com/Netflix/vmaf/blob/master/libvmaf/src/feature/cambi.c) requires encoder dimensions of at least 180 × 150, so the control uses the scaled defaults. The CLI emitted singular covariance warnings on these static monochrome examples. The JSON retains those warnings.
- Neither setup reproduces an original Game Boy LCD. Use these scores alongside timing checks, local brightness, flicker counts and visual comparisons. The [Netflix FAQ](https://github.com/Netflix/vmaf/blob/master/resource/doc/faq.md) discusses the dependence of quality estimates on viewing conditions.
