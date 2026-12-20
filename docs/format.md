# How GBMediaPlayer fits a movie into a Game Boy cartridge

[Build instructions](../README.md) · [Quality measurements](quality.md) · [Validation](validation.md)

The computer decides which tiles to upload, which bytes to send and when to send them. The Game Boy reads one command per scanline. Timing, sound and video share the same clock.

## From the source to the screen

[media.py](../tools/badboy/media.py) reads presentation timestamps through PyAV, crops in encoded coordinates, handles rotation and fits the display aspect ratio. Integer reductions of 8-bit luma use area sums with a single final rounding. For the 480 × 360 test video this averages each 3 × 3 source rectangle. Other sizes and formats use FFmpeg's scaler through PyAV.

The nearest-shade quantizer maps 8-bit luma to 0, 85, 170 or 255. A Game Boy tile contains eight rows, each stored as a low and a high bitplane byte. The hardware shade index runs from 0 for white to 3 for black.

Two optional quantizers address different kinds of footage.

- [Gradient screening](../tools/badboy/gradients.py) estimates how much tone is lost in broad, nearly flat regions. It uses a fixed 4 × 4 pattern there and reduces its strength near sharp contours. Temporal filtering is limited to neighboring samples with similar source luma. A final pass rejects isolated flashes and protects black and white.
- [Photographic conversion](../tools/badboy/photo.py) filters small brightness fluctuations and lifts local contrast. It subtracts a blurred copy of the contrast correction to keep broad tones steady. A second, wider detail band helps preserve low-contrast features. Near sharp contours it reduces dot strength. Close to a native shade it allows a few more dots to carry small brightness changes. It adjusts the four positions of a 2 × 2 pattern in turn. Each pass measures where the current dots leave a patch too light or too dark. It corrects the next position using that residual, so nearby dots do not all compensate for the same error. Hysteresis reduces toggling around a shade boundary.

The four-shade result is the reference for `--strict`. Cropping, display resolution, target frame rate and quantization can each affect the result before this check.

## Time budget

A standard Game Boy refresh is 154 lines of 456 dots at 4,194,304 Hz, or about 59.72750057 Hz. One line allows 114 machine cycles at normal CPU speed and 228 at CGB double speed. See the [Pan Docs rendering timing](https://github.com/gbdev/pandocs/blob/master/src/Rendering.md).

[The scheduler](../tools/badboy/codec.py) rounds each absolute picture timestamp to the nearest LCD refresh using rational arithmetic. The end uses the actual clip duration and is at least one refresh after the start of the last picture. A 30 fps source cannot hold every picture for two refreshes indefinitely. The 219.1-second reference uses 13,086 refreshes in total.

With `--cadence motion`, [a second scheduling pass](../tools/badboy/cadence.py) can move an internal boundary by one refresh if the resulting timestamp is still within 0.6 refreshes of the ideal time. For each picture the pass considers rounding its start up or down. Dynamic programming minimizes squared timestamp error plus squared duration error weighted by how much the image changes on either side. Activity combines mean absolute luma change with 0.15 times its RMS to give sparse moving edges some influence.

The allowed durations remain the floor and ceiling of the nominal interval. A shorter hold must leave enough time to decode the next image, including its tile map and reserved lines. The first and last starts and the final endpoint stay fixed. Each manifest entry in `cadence_ranges` records a first picture number, an exclusive end and a signed one-refresh shift relative to nearest rounding. The verifiers reconstruct these timestamps and reject invalid ranges.

The player preloads the first picture over two refreshes. Each subsequent picture must be decoded during the display of its predecessor. The scheduler reserves a presentation command and a possible ROM bank switch before selecting encodings. `--reserve-lines` leaves additional slots without video work. These lines still stream audio. The shortest possible decode must fit before any space-saving expansion is considered.

[main.asm](../main.asm) disables interrupts in the streaming loop. SP reads the ROM packet stream. HL tracks the next VRAM address. Each command returns to the line driver at the same cycle, even during VBlank. The driver and dispatch take 35 machine cycles on DMG, the handler has 75, and the final jump takes four. CGB spends the additional cycles in the audio path. Disabling sprites, the window and fine horizontal scrolling keeps the VRAM write window predictable.

## Tile mode

The Game Boy has 384 physical background tiles and two addressing modes that can each see 256 at a time. GBMediaPlayer uses both background maps. If C tiles are shared, each private region holds P = (384 − C) / 2. Both regions can therefore exceed 128 tiles.

| With 96 shared tiles | Physical tiles | Visible from |
| --- | --- | --- |
| Private A | 0–143 | Unsigned map A |
| Global dictionary | 144–239 | Both maps |
| Private B | 240–383 | Signed map B |

The black and white patterns always occupy the first two shared entries. The planner ranks other candidates by the number of pictures that need them. It covers the most urgent frames first. If that misses a deadline, it tries intermediate even dictionary sizes and preferentially selects patterns shared by several still-overloaded pictures.

The back buffer often retains useful tiles from two pictures ago. The encoder keeps those tiles in place. For the missing tiles it first fixes the set of destinations, then lets each changed map cell vote for reusing its previous tile number. Placing a new pattern at the old address can preserve the map byte even if the picture changed completely.

The encoder tracks both maps. Identical rows can be skipped. Short edits can retain one, two or four cells at a time. Runs of sequential private tile IDs can include black or white cells encoded in two flag bits. Each half row has 1,024 possible masks of unchanged cells. Dynamic programming finds the lowest payload cost at each useful line budget. The scheduler compares those savings with the savings from slower tile decoders. The first visit to each side writes the complete visible map so replay is deterministic.

### Lossless byte savings

A raw 8 × 8 tile can be written in one scanline. With spare time, [the encoder](../tools/badboy/codec.py) can replace it with two to four commands. It prioritizes the bytes saved per extra line. [The pattern tables](../tools/badboy/patterns.py) contain exact matches.

Dictionary training counts a tile once per picture and discounts reuse from two pictures ago. A row pair whose individual rows are missing is especially valuable. The encoder refines the short tables after discounting the references that longer matches already cover.

| Pattern | Encoding |
| --- | --- |
| Constant two- or four-row all-black or all-white run | Opcode only |
| One of 256 individual rows | One byte per row |
| One of 256 row pairs | One byte per pair |
| One of 896 four-row patterns | One byte and a group selected by the opcode |
| One row repeated eight times | Two literal bytes |
| Other data | Literal pairs, halves or a whole tile |

The four-row dictionary occupies the final 7 KiB of ROM bank 0. Three groups use 256 entries on eight byte planes each. The final 128 entries use four pages with two planes per page. The SM83 can select the next plane by incrementing a register. Several dispatch slots have distinct meanings for tile addresses below $9800 and map addresses at or above $9800. Both sides of the test have identical cycle counts.

### Optional lossy compression

[Similarity merging](../tools/badboy/similarity.py) can replace nearby patterns with a representative tile. When a hardware limit requires stronger reduction, Ward clustering includes repeated map cells in its error calculation. Centroids are rounded to the four available shades, then cells are reassigned against both the centroids and the shared dictionary.

The photographic fit path also considers [shorter row-pair encodings](../tools/badboy/subtiles.py), the previous contents of each VRAM side and the local tone of 2 × 2 blocks. The [upload planner](../tools/badboy/temporal.py) scores each pattern by how much error it would remove across **all** map cells, discounting the cost in bytes. Old and new patterns compete for the same VRAM slots. A resident pattern costs no upload. After each choice the planner updates the remaining scores. One upload can serve several parts of a picture.

An individual pixel is judged mostly by how closely it follows the original dot pattern. For the mean brightness of each 2 × 2 square, the unquantized luma receives the larger weight. This lets the encoder move a dot without darkening a whole patch.

A second pass keeps exact cells and revisits the approximations. For each position it considers up to six choices per picture from the tiles available in that picture. An overlapping 4 × 4 window lets the brightness measurement include the dots next to each 2 × 2 block. Viterbi backtracking finds the least costly sequence, accounting for both image error and changes in that error. Alternating between two different approximations of a still patch is expensive. A moving contour that tracks the source incurs little temporal cost. This pass cannot increase the number of private tiles in a picture.

After backtracking, the photographic encoder looks for a dot that changed for a single picture. A repair requires three identical target shades, a source brightness range of at most six levels, and two displayed neighbors matching the target. Only the incorrect dots are replaced. A private tile used by one cell can be replaced in the same slot. Splitting a shared pattern requires a spare slot, so cells with the most flashes get priority. Every repaired pattern is included in the measured byte count.

[The size search](../tools/badboy/fit.py) samples twelve 20-picture spans throughout long movies. It checks an independent-frame encode first because the temporal encoder can save bytes even at its largest upload target. For dense footage it samples several upload limits and estimates where the resulting payload will fit. A complete schedule including bank padding determines whether the selected version actually fits. Each trial starts from the same source.

## Raster mode

[The raster scheduler](../tools/badboy/raster.py) uses fixed maps and all 300 cells of a 160 × 120 picture. The top and bottom two tile rows each have separate storage per buffer, while eleven middle rows share 220 tiles. The player changes the tile addressing mode mid-frame. Updates follow the LCD beam after the old row has been fetched and before the next use. See [the raster handlers](../player/raster.inc).

This requires at least two refreshes per picture. It is useful for short, detailed clips where every tile needs a different pattern. An explicit frame rate above half the LCD refresh rate cannot be met in this mode.

## Seeking

`--seek-seconds N` creates up to 64 chapter entries. The manifest lists their zero-based frame numbers, MBC5 bank numbers and CPU addresses. Each four-byte index record in fixed ROM points to a display command on the ordinary playback timeline. The [seek routine](../player/seek.inc) compares the current nine-bit bank and stream pointer with the records, silences the APU and waits for a new VBlank before changing the palette.

- Tile mode begins at the presentation just before the target. The encoder starts both caches and maps afresh and sends an explicit sequence counter when needed. This also handles jumps between pictures with the same buffer parity. The player samples the direction pad on an idle line once per refresh at most.
- Raster mode begins two refreshes before the target. Old transfers can still be finishing, so trailing writes go into the shared middle region. The target replaces the whole visible region and the following picture rebuilds the other private rows. The first flip of a picture polls directions even when every transfer slot is occupied. Longer holds also poll during idle lines so a short press can be detected between pictures.

During a jump, the palette stays black until the requested picture is ready. The same pre-roll repopulates the audio queue. A normal pass through the chapter has no extra refreshes or audio restart. A held direction triggers one jump. Left from the first chapter or Right from the last goes to the beginning.

## Stream and audio

The MBC5 ROM contains a fixed 16 KiB player bank followed by up to 511 switchable banks. A bank command advances the full 9-bit bank number. Commands do not straddle a bank boundary. Unused bytes at the end of a bank are padded.

| Track | Header bytes for one scanline |
| --- | --- |
| Silent | Opcode and unused gain bits |
| Standard | Two packed PCM samples, then 5-bit opcode and 3-bit gain |
| Enhanced | Standard header, then two packed intermediate samples |
| Wide | Standard header, then two four-bit table indices in reverse order |

The optional video payload follows the header. The audio stream covers idle lines and bank commands too. The source audio is converted to mono and placed by timestamp. [The base encoder](../tools/badboy/audio.py) band-limits and resamples it to two samples per scanline, about 18,396 Hz. The driver updates the wave channel at known fetch points, taking the 16-byte wave buffer delay into account. Output gain is selected per line.

On compatible CGBs, [the enhanced driver](../player/fast-wave.inc) interleaves two additional samples to reach about 36,792 Hz. The default encoder interpolates them from the band-limited base track. This improves waveform reconstruction while keeping the DMG track playable. Source frequencies above the base passband are still filtered out.

The optional [wide encoder](../tools/badboy/wide.py) also samples the 48 kHz source at the higher rate, with a 16.2 kHz low-pass filter. Two CGB samples straddle each DMG sample. The four-bit DMG code and four extension bits form an eight-bit index into [two 256-byte tables](../player/wide.inc) in the fixed bank. One table gives the CGB wave pair. The other gives a level to mix with the base code on the second pulse DAC. The same index can therefore describe different outputs on three machines. The DMG keeps reading only the base track.

The encoder learns 16 choices for each base code. It starts with weighted k-means and evaluates replacements on the DAC's integer grid, accounting for how well the other 15 entries cover each sample. A first fit uses the peak level per line. A second fit uses the gain and code choices made during a trial encode of short continuous spans.

For each of eight possible gains it keeps three candidates per sample and searches for a low-error sequence, including the phase of gain changes. Adjacent CGB errors of opposite signs tend to cancel at low frequencies. On the lower-rate paths, the search instead discourages rapid changes in error. Index 0x88 always decodes to the power-on silence level. See [the audio comparison](validation.md) for the trade-offs.

At startup the player tests active wave RAM. Color hardware also exposes the current DAC latch through PCM34. When the probe fails, [the dual-pulse driver](../player/dual-pulse.inc) can reproduce the base sample timing at double CPU speed. The emergency single-speed pulse fallback averages a pair into one sample. Holding B forces the fallback. [Pan Docs](https://github.com/gbdev/pandocs/blob/master/src/Audio_details.md) describes hardware differences in wave RAM access.

Pause and replay keep the LCD running. Resume waits in complete groups of refreshes to preserve wave-buffer phase. Muting also fixes the master volume on the two-pulse path. On the AGB digital mixer, changing the volume while both channels are disconnected can still produce a signal. A cold Super Game Boy startup waits 96 extra refreshes to let the host's intro clear. The original SGB clocks differ from a handheld clock, so matching its refresh schedule alone cannot guarantee the same playback duration.
