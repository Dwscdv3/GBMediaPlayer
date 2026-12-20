; GBMediaPlayer streaming player. No interrupts, calls or pushes in the raster loop:
; SP reads the encoded movie, HL points into the back buffer. One command
; takes one scanline (114 M-cycles or 228 at double speed), even in VBlank.
INCLUDE "hardware.inc"
INCLUDE "movie.inc"

DEF CAPACITY EQU (384 - COMMON_COUNT) / 2
DEF BLACK_ID EQU CAPACITY
DEF WHITE_ID EQU CAPACITY + 1
DEF OTHER_TILES EQU _SCRN0 - CAPACITY * 16
DEF SCREEN_A EQU LCDCF_ON | LCDCF_BGON | LCDCF_BG8000 | LCDCF_BG9800
IF RASTER
DEF SCREEN_B EQU LCDCF_ON | LCDCF_BGON | LCDCF_BG8000 | LCDCF_BG9C00
ELSE
DEF SCREEN_B EQU LCDCF_ON | LCDCF_BGON | LCDCF_BG8800 | LCDCF_BG9C00
ENDC
DEF DUAL_ROUTE EQU AUDTERM_1_LEFT | AUDTERM_1_RIGHT | AUDTERM_2_LEFT | AUDTERM_2_RIGHT
DEF WAVE_ROUTE EQU AUDTERM_3_LEFT | AUDTERM_3_RIGHT
DEF GRAY0 EQU $7fff
DEF GRAY1 EQU $56b5
DEF GRAY2 EQU $294a
DEF GRAY3 EQU $0000
ASSERT COMMON_COUNT >= 2 && COMMON_COUNT <= 128 && COMMON_COUNT % 2 == 0
ASSERT !HIGH_RATE || HAS_SOUND

SECTION "Player state", HRAM
hLine: ds 32
hBank: db
hRoute: db
hKeys: db
hMuted: db
hModel: db
hMapIndex: db
hBlank: db
IF DEF(CHAPTERS)
hBankHigh: db
hDirections: db
ENDC

SECTION "Header", ROM0[$100]
    nop
    jp Boot
    ds $150 - @, 0

SECTION "Startup", ROM0[$150]
Boot:
    ; CGB dual-mode startup leaves A = $11. Keep the DMG display levels
    ; on color hardware as well.
    di
    ldh [hModel], a
    cp $11
    jr z, Start
    ld a, c
    cp $14
    jr nz, Start
    ; The SGB/SGB2 boot ROM leaves C = $14 and returns while the SNES
    ; intro still covers the screen. Allow 96 refreshes on cold boot
    ; only. Count cycles so a flashcart with LCD off cannot hang here.
    ld b, 96
.intro:
    ld de, 2507
.delay:
    dec de
    ld a, d
    or e
    jr nz, .delay
    dec b
    jr nz, .intro
Start:
    xor a
    ldh [rIE], a
    ldh [rNR52], a
    ldh [rSTAT], a
    ldh a, [rLCDC]
    bit 7, a
    jr z, .off
.wait:
    ldh a, [rLY]
    cp 144
    jr c, .wait
.off:
    xor a
    ldh [rLCDC], a
    ldh [rSCX], a
    ldh [hMuted], a
    ldh [hMapIndex], a
    ldh [hBlank], a
IF DEF(CHAPTERS)
    ldh [hBankHigh], a
    ldh [hDirections], a
ENDC
    ld [rROMB1], a
    inc a
    ld [rROMB0], a
    ldh [hBank], a
    ld a, P1F_GET_BTN
    ldh [rP1], a
    ld a, -BORDER & $ff
    ldh [rSCY], a
    ld a, %11100100
    ldh [rBGP], a
    ldh a, [hModel]
    cp $11
    jr nz, .dmg
    ld a, 1
    ldh [rVBK], a
    ld hl, _SCRN0
    xor a
.attributes:
    ld [hli], a
    bit 5, h
    jr z, .attributes
    ldh [rVBK], a
    ld a, $80
    ldh [rBCPS], a
    ld hl, Gray
    REPT 8
        ld a, [hli]
        ldh [rBCPD], a
    ENDR
.dmg:

IF RASTER
    ; The fixed maps address 300 different tiles. Start with a black
    ; picture while the first writes follow the beam down the display.
    ld hl, _VRAM
.blank:
    ld a, $ff
    ld [hli], a
    ld a, h
    cp HIGH(_SCRN0)
    jr nz, .blank
    ld hl, RasterMaps
    ld de, _SCRN0
    ld bc, 2048
ELSE
    ; Both tile maps, including the off-screen wraparound above row zero.
    ld hl, _SCRN0
    ld a, BLACK_ID
.fill:
    ld [hli], a
    bit 5, h
    jr z, .fill
    ld hl, Common
    ld de, _VRAM + CAPACITY * 16
    ld bc, COMMON_COUNT * 16
ENDC
.copy:
    ld a, [hli]
    ld [de], a
    inc de
    dec bc
    ld a, b
    or c
    jr nz, .copy

    ldh a, [rP1]
    cpl
    ldh [hKeys], a
IF HAS_SOUND
    ; AGB and some emulators reject writes to active wave RAM. Probe the
    ; two actual fetch slots used by the player. Holding B forces pulse PCM.
    bit PADB_B, a
    jp nz, .pulse
.probe:
    ld a, AUDENA_ON
    ldh [rNR52], a
    ld a, $23
    ldh [_AUD3WAVERAM], a
    xor a
    ldh [_AUD3WAVERAM + 1], a
    ld a, $20
    ldh [rNR32], a
    ld a, $80
    ldh [rNR30], a
    ld a, 256 - 113
    ldh [rNR33], a
    ld a, $87
    ldh [rNR34], a
    ld a, 256 - 114
    ldh [rNR33], a
    REPT 58 - 5 - 5
        nop
    ENDR
    ld a, $35
    ldh [_AUD3WAVERAM], a
    ; Some APU implementations update the *playing* low nibble instead
    ; of the next lap. That advances every other sample by 32 samples.
    ; CGB lets us test the DAC latch itself. Expect the old low nibble.
    REPT 16
        nop
    ENDR
    ldh a, [rPCM34]
    and 15
    ld c, a
    REPT 114 - 16 - 6 - 5
        nop
    ENDR
    ld a, $ca
    ldh [_AUD3WAVERAM], a
    xor a
    ldh [rNR30], a
    ldh a, [_AUD3WAVERAM]
    cp $35
    jr nz, .pulse
    ldh a, [_AUD3WAVERAM + 1]
    cp $ca
    jr nz, .pulse
    ldh a, [hModel]
    cp $11
    jr nz, .wave
    ld a, c
    cp 3
    jr nz, .pulse
IF HIGH_RATE
    jp SelectFastWave
ENDC
.wave:
    ld hl, WaveLine
    ld a, WAVE_ROUTE
    jr .driver
.pulse:
    ldh a, [hModel]
    cp $11
    jp z, SelectDualPulse
    ld hl, PulseLine
    ld a, AUDTERM_2_LEFT | AUDTERM_2_RIGHT
ELSE
    ld hl, SilentLine
    xor a
ENDC
.driver:
    ldh [hRoute], a
    xor a
    ldh [rNR52], a
    ld de, hLine
    ld b, 32
.install:
    ld a, [hli]
    ld [de], a
    inc de
    dec b
    jr nz, .install
IF DEF(CHAPTERS)
    ld sp, $4000
ENDC

.resetAudio:
IF HAS_SOUND
    xor a
    ldh [hPosition], a
    ld a, $88
    ld hl, Queue
    REPT 16 * (1 + HIGH_RATE)
        ld [hli], a
    ENDR
    FOR initial, 16
        ldh [_AUD3WAVERAM + initial], a
    ENDR
    ; Preserve the user's mute setting across a seek or replay, including
    ; the very first samples before the first regular presentation.
    ldh a, [hMuted]
    cpl
    ld c, a
    ldh a, [hRoute]
    and c
    ld c, a
ENDC
IF !DEF(CHAPTERS)
    ld sp, $4000
ENDC
IF RASTER && DEF(CHAPTERS)
    ; A jump can land within the last 114 lines of an old raster
    ; transfer. Send any trailing writes into the shared middle tiles.
    ; The target fully replaces them before they can become visible.
    ld hl, _VRAM + 81 * 16
ELSE
    ld hl, _VRAM
ENDC
    ld a, SCREEN_B
    ldh [rLCDC], a
IF HAS_SOUND
    ldh a, [hRoute]
    cp DUAL_ROUTE
    jp z, StartDualPulse
IF HIGH_RATE
    ldh a, [hModel]
    cp $11
    jp z, StartFastWave
ENDC
ENDC

    ; HALT with IME clear wakes at VBlank without touching the ROM stack.
    ld a, IEF_VBLANK
    ldh [rIE], a
    xor a
    ldh [rIF], a
    halt
    nop

    ; Start playback at LY 145, about 20 M-cycles into the scanline.
    ; CH3's first sample fetch has an extra 6 dots of latency. Prime with
    ; period 113, then 114. The low nibble is fetched at +58 M, then +114 M.
IF HAS_SOUND
    xor a
    ldh [rNR52], a
    ld a, AUDENA_ON
    ldh [rNR52], a
    ld a, $77
    ldh [rNR50], a
    ld a, AUDLEN_DUTY_75
    ldh [rNR21], a
    ld a, $8f
    ldh [rNR22], a
    ld a, $c0
    ldh [rNR23], a
    ld a, $87
    ldh [rNR24], a
    ld a, $80
    ldh [rNR30], a
    ld a, $20
    ldh [rNR32], a
    ld a, 256 - 113
    ldh [rNR33], a
    REPT 134 - 50 - 5 - 43
        nop
    ENDR
    ld a, $87
    ldh [rNR34], a
    ld a, 256 - 114
    ldh [rNR33], a
    ld a, c
    nop
    nop
    ldh [rNR51], a
    REPT 58 - 15 - 5 - 6 - 4
        nop
    ENDR
ELSE
    REPT 134 - 1 - 4
        nop
    ENDR
ENDC
    jp hLine

; The normal-speed HRAM routines take 20 M before dispatch. The command byte is
; [operation:5 | gain:3]. The following payload is consumed by its handler.
MACRO dispatch
    ld d, h
    ld e, l
    ld a, b
    and $f8
    ld l, a
    ld h, HIGH(Commands)
    jp hl                       ; +9 M
ENDM

MACRO normal_dispatch
IF HIGH_RATE
    ; The first two bytes are the base track on every model.
    inc sp
    REPT 2
        nop
    ENDR
ELSE
    REPT 4
        nop
    ENDR
ENDC
    dispatch
ENDM

WaveLine:
    pop bc
    ld e, b
    ld d, HIGH(Gains)
    ld a, [de]
    ldh [rNR50], a
    ld a, c
    ldh [_AUD3WAVERAM], a       ; +15 M, on the fetch itself
    nop
    normal_dispatch
    ds 32 - (@ - WaveLine), 0

PulseLine:
    pop bc
    ld e, c
    ld d, HIGH(Means)
    ld a, [de]
    ldh [rNR22], a
    ld a, $80
    ldh [rNR24], a
    normal_dispatch
    ds 32 - (@ - PulseLine), 0

SilentLine:
    dec sp
    pop bc
    REPT 11
        nop
    ENDR
    normal_dispatch
    ds 32 - (@ - SilentLine), 0

; One entry per 8 bytes. Restore the VRAM pointer before the jump.
MACRO command
    ld h, d
    ld l, e
    jp \1                       ; +6 M, 35 so far (149 at double speed)
    ds 3, 0
ENDM

SECTION "Dispatch", ROM0, ALIGN[8]
Commands:
    command Idle
    command RawTile
IF RASTER
    command Idle
    command Idle
ELSE
    command Rows
    command RawHalf
ENDC
    command Address
    command ShowA
    command ShowB
    command NextBank
    command Finished
IF RASTER
    command RasterFlip
    command RasterMiddle
    command SameTile
    command StripeTile
    command BandTile
ELSE
    command Literal
    command Black
    command White
    command Sequence
    command EndSequence
    command Continue
    command EndContinue
    command EndLiteral
    command EndBlack
    command EndWhite
    command Ten
    command EndTen
    command BlackRow
    command WhiteRow
    command BlackHalf
    command WhiteHalf
    command Reference
    command Pairs
    command SameTile
    command Pair
    command TwoRows
    command Skip
    command StripeTile
ENDC
    ASSERT @ - Commands <= 256

; 75 M available to each handler, followed by a 4 M jump.
MACRO finish
    ; The next line reloads B. A counted delay leaves room for the
    ; optional seek table without changing a single VRAM write time.
    IF DEF(CHAPTERS) && 75 - (\1) >= 9
        ld b, (75 - (\1) - 1) / 4
.pad\@:
        dec b
        jr nz, .pad\@
        REPT (75 - (\1) - 1) % 4
            nop
        ENDR
    ELSE
        REPT 75 - (\1)
            nop
        ENDR
    ENDC
    jp hLine
ENDM

IF DEF(CHAPTERS)
    INCLUDE "player/seek.inc"
ENDC
SECTION "Stream", ROM0
Idle:
IF DEF(CHAPTERS)
    ; Only sample once per refresh. Polling a contact on every idle
    ; scanline can turn the bounce on release into a second jump.
    ; A slow raster movie can hold a picture for many refreshes.
    ; Use the same poll on these idle lines. During a packed raster
    ; upload this line carries video and RasterFlip handles input.
    ldh a, [rLY]
    cp 144
    jr nz, .other
    read_directions
    finish 48
.other:
    finish 8
ELSE
    finish 0
ENDC

Address:
    pop hl
    finish 3

NextBank:
    ldh a, [hBank]
    inc a
    ldh [hBank], a
    ld [rROMB0], a
    jr nz, .low
    ld a, 1
    ld [rROMB1], a
IF DEF(CHAPTERS)
    ldh [hBankHigh], a
ENDC
    jr .done
.low:
IF DEF(CHAPTERS)
    REPT 3
        nop
    ENDR
ENDC
    REPT 8
        nop
    ENDR
.done:
    ld sp, $4000
IF DEF(CHAPTERS)
    finish 28
ELSE
    finish 25
ENDC

ShowA:
    ld a, SCREEN_A
IF RASTER
    REPT 3
        nop
    ENDR
ELSE
    ld hl, OTHER_TILES
ENDC
    jp Present
ShowB:
    ld a, SCREEN_B
IF RASTER
    REPT 3
        nop
    ENDR
ELSE
    ld hl, _VRAM
ENDC
    jp Present
Present:
    ldh [rLCDC], a
IF !RASTER || DEF(CHAPTERS)
    ldh a, [hBlank]
    and a
    jp nz, RestorePalette
ENDC
    ; Refresh the selected row for implementations that latch P1 on write.
    ld a, P1F_GET_BTN
    ldh [rP1], a
    ldh a, [rP1]
    cpl
    ld b, a
    ldh a, [hKeys]
    cpl
    and b
    ld c, a
    ld a, b
    ldh [hKeys], a
    bit PADB_SELECT, c
    jp nz, Replay
    bit PADB_START, c
    jp nz, Pause
    bit PADB_A, c
    jr z, .sameVolume
    ldh a, [hMuted]
    cpl
    ldh [hMuted], a
    jr .volume
.sameVolume:
    REPT 9
        nop
    ENDR
.volume:
    ldh a, [hMuted]
    cpl
    ld c, a
    ldh a, [hRoute]
    and c
    ldh [rNR51], a
IF !RASTER || DEF(CHAPTERS)
    finish 75
ELSE
    finish 68
ENDC

; Replay begins in VBlank. Leave the LCD on to avoid a white flash, and
; keep the installed driver and CPU speed. The first two frames overwrite
; their active maps, so neither old buffer has to be cleared on restart.
Replay:
IF DEF(CHAPTERS)
    xor a
    ld [rROMB1], a
    ldh [hBankHigh], a
    inc a
    ldh [hBank], a
    ld [rROMB0], a
    ld sp, $4000
IF RASTER
    ld a, 3
ENDC
ReplayAt:
    ldh [hBlank], a
ENDC
    ld a, $ff
    ldh [rBGP], a
    ld a, $80
    ldh [rBCPS], a
    xor a
    REPT 8
        ldh [rBCPD], a
    ENDR
    ldh [rNR52], a
    ldh [hMapIndex], a
IF !DEF(CHAPTERS)
    ld [rROMB1], a
    inc a
    ldh [hBlank], a
    ld [rROMB0], a
    ldh [hBank], a
ENDC
    ldh a, [rP1]
    cpl
    ldh [hKeys], a
    jp Start.resetAudio

RestorePalette:
    ; Both presentation paths reach this handler after 20 M-cycles.
IF DEF(CHAPTERS)
    dec a
    jp nz, .preroll
ELSE
    xor a
ENDC
    ldh [hBlank], a
    ld a, %11100100
    ldh [rBGP], a
    ld a, $80
    ldh [rBCPS], a
    FOR shade, 3
        ld a, LOW(GRAY{d:shade})
        ldh [rBCPD], a
        ld a, HIGH(GRAY{d:shade})
        ldh [rBCPD], a
    ENDR
    xor a
    ldh [rBCPD], a
    ldh [rBCPD], a
IF DEF(CHAPTERS)
    finish 74
.preroll:
    ldh [hBlank], a
    finish 28
ELSE
    finish 71
ENDC

; 113 M per iteration plus 1 M for the entire span. Raster mode has to
; continue switching tile addressing while paused, including at 2x speed.
MACRO pause_span
        ld b, \1
.wait\@:
        ld a, $80
        ldh [rNR24], a
        ldh [rNR14], a
    IF RASTER
    IF HIGH_RATE
        ldh a, [hModel]
        cp $11
    ELSE
        ldh a, [hRoute]
        cp DUAL_ROUTE
    ENDC
        jr nz, .normal\@
        ld c, 28
.extra\@:
        dec c
        jr nz, .extra\@
        nop
        nop
.normal\@:
        ld c, 23
    ELSE
        ld c, 25
    ENDC
.hold\@:
        dec c
        jr nz, .hold\@
        dec b
        jr nz, .wait\@
ENDM

; Muted, wait a multiple of 8 LCD frames (8 * 154 mod 16 = 0) so that
; the wave index, VRAM timing and stream position all resume together.
Pause:
    xor a
    ldh [rNR51], a
    ; Latch a Start edge even when the button is released before the
    ; next phase boundary. Retain HL and SP for the rest of the picture.
    ld d, 0
    REPT 4
        nop
    ENDR
.pauseGroup:
    FOR phase, 8
    IF RASTER
        pause_span 84
        REPT 68
            nop
        ENDR
        ldh a, [rLCDC]
        xor LCDCF_BG8000
        ldh [rLCDC], a
        pause_span 70
        ldh a, [rLCDC]
        xor LCDCF_BG8000
        ldh [rLCDC], a
    ELSE
        pause_span 154
    ENDC
        ld a, P1F_GET_BTN
        ldh [rP1], a
        ldh a, [rP1]
        cpl
        ld b, a
        ldh a, [hKeys]
        cpl
        and b
        or d
        ld d, a
        ld a, b
        ldh [hKeys], a
    IF RASTER
        REPT 47 - 11 * (phase == 0)
            nop
        ENDR
    ELSE
        ; 132 M, minus 11 in the first iteration for the group branches.
        ld c, 32 - 2 * (phase == 0)
.delay{d:phase}:
        dec c
        jr nz, .delay{d:phase}
        REPT 3 * (phase != 0)
            nop
        ENDR
    ENDC
    ENDR
    bit PADB_SELECT, d
    jp nz, Replay
    bit PADB_START, d
    jp z, .pauseGroup
    jp Present.volume

Finished:
    xor a
    ldh [rNR52], a
.wait:
IF RASTER
    ldh a, [rLCDC]
    or LCDCF_BG8000
    ldh [rLCDC], a
.split:
    ldh a, [rLY]
    cp 76
    jr nz, .split
    ldh a, [rLCDC]
    and $ef
    ldh [rLCDC], a
ENDC
    xor a
    ldh [rIF], a
    halt
    nop
    ld a, P1F_GET_BTN
    ldh [rP1], a
    ldh a, [rP1]
    cpl
    and PADF_START | PADF_SELECT
    jr z, .wait
    jp Replay

; The visible area has no objects, window or fine X scroll. The shortest
; gap between pixel transfers is 71 M. Stage two pairs before writing to
; keep all 16 writes inside HBlank + the next OAM search.
MACRO store_pair
    ld a, \1
    ld [hli], a
    ld a, \2
    ld [hli], a
ENDM

RawTile:
    REPT 3
        nop
    ENDR
    pop bc
    pop de
    store_pair c, b
    store_pair e, d
    REPT 6
        pop bc
        store_pair c, b
    ENDR
    finish 75

; Tiles and maps occupy disjoint address ranges. This lets a dispatch slot
; serve both kinds of data while keeping all three audio gain bits.
MACRO map_alias
    ld a, h
    cp HIGH(_SCRN0)
    jp nc, \1                   ; 4 M taken, 3 M otherwise
    nop                         ; 7 M on either path
ENDM

MACRO tile_alias
    ld a, h
    cp HIGH(_SCRN0)
    jp c, \1
    nop                         ; 7 M on either path
ENDM

SameTile:
IF !RASTER
    map_alias KeepFour
ENDC
    ld de, 16
    add hl, de
    finish 5 + 7 * (1 - RASTER)

StripeTile:
    ; One row repeated eight times, including solid-color tiles.
    REPT 16
        nop
    ENDR
    pop bc
    REPT 8
        store_pair c, b
    ENDR
    finish 16 + 3 + 8 * 6

IF RASTER
    INCLUDE "player/raster.inc"
ELSE
; Each short map operation stops at or before the right edge. Skip the
; off-screen tail automatically, including the carry into H on rows 7/15.
KeepOne:
    inc hl
    REPT 12
        nop
    ENDR
    jp MapEdge
KeepTwo:
    inc hl
    inc hl
    REPT 10
        nop
    ENDR
    jp MapEdge
KeepFour:
    ld de, 4
    add hl, de
    REPT 9
        nop
    ENDR
    jp MapEdge
WriteOne:
    REPT 6
        nop
    ENDR
    dec sp
    pop bc
    ld a, b
    ld [hli], a
    jp MapEdge
WriteTwo:
    REPT 5
        nop
    ENDR
    pop bc
    store_pair c, b
    jp MapEdge
MapEdge:
    ; 25 M so far, including map_alias and the jump.
    ld a, l
    and 31
    cp 20
    jr nz, .inside
    ld de, 12
    add hl, de
    jr .done
.inside:
    REPT 7
        nop
    ENDR
.done:
    finish 25 + 15

Skip:
    ; One unsigned byte advances over retained map cells or tile slots.
    dec sp
    pop de
    ld e, d
    ld d, 0
    add hl, de
    finish 10

; The opcode selects one of three groups of 256 patterns. One byte
; selects an entry. Consecutive pages hold consecutive bytes of a pattern.
MACRO half_group
    dec sp
    pop de
    ld c, d
    ld b, HIGH(HalfTable) + 8 * \1
    jp CopyHalf
ENDM
HalfGroup0: half_group 0
HalfGroup1: half_group 1
HalfGroup2: half_group 2
CopyHalf:
    ; 7 M in tile_alias, 12 M in half_group.
    REPT 7
        ld a, [bc]
        ld [hli], a
        inc b
    ENDR
    ld a, [bc]
    ld [hli], a
    finish 19 + 7 * 5 + 4

Reference:
    ; The last 128 entries use both halves of four pages.
    REPT 16
        nop
    ENDR
    dec sp
    pop de
    ld c, d
    ld b, HIGH(HalfTable) + 24
    FOR part, 4
        ld a, [bc]
        ld [hli], a
        set 7, c
        ld a, [bc]
        ld [hli], a
        IF part < 3
            res 7, c
            inc b
        ENDC
    ENDR
    finish 16 + 8 + 3 * 13 + 10

BlackPair:
    ld a, $ff
    jp SolidPair
WhitePair:
    ld a, $00
    jp SolidPair
SolidPair:
    REPT 7
        nop
    ENDR
    REPT 4
        ld [hli], a
    ENDR
    finish 7 + 2 + 4 + 7 + 4 * 2

; One index selects four bytes on four aligned pages in the pair table.
MACRO copy_pair
    ld c, \1
    ld b, HIGH(PairTable)
    REPT 3
        ld a, [bc]
        ld [hli], a
        inc b
    ENDR
    ld a, [bc]
    ld [hli], a
ENDM

Pairs:
    REPT 16
        nop
    ENDR
    pop de
    copy_pair e
    copy_pair d
    finish 16 + 3 + 2 * 22

Pair:
    map_alias WriteOne
    REPT 16 - 7
        nop
    ENDR
    dec sp
    pop de
    copy_pair d
    finish 16 + 5 + 22

; The two byte planes of the 256-entry row table live one page apart.
MACRO copy_rows
    IF \1 == 1
        map_alias WriteTwo
    ENDC
    REPT 16 - 7 * (\1 == 1)
        nop
    ENDR
    ld b, HIGH(RowTable)
    REPT \1
        pop de
        ld c, e
        ld a, [bc]
        ld [hli], a
        inc b
        ld a, [bc]
        ld [hli], a
        dec b
        ld c, d
        ld a, [bc]
        ld [hli], a
        inc b
        ld a, [bc]
        ld [hli], a
        dec b
    ENDR
    finish 16 + 2 + \1 * 25
ENDM
Rows:       copy_rows 2
TwoRows:    copy_rows 1

; Map writes use literals in pairs, or runs of the two common solid tiles.
; The final command on a row skips the 12 unused BG entries.
MACRO map_run
    IF \1 == -1
        REPT (\2) / 2
            pop bc
            store_pair c, b
        ENDR
        REDEF cost = cost + 9 * ((\2) / 2)
    ELSE
        ld a, \1
        REPT \2
            ld [hli], a
        ENDR
        REDEF cost = cost + 2 + 2 * (\2)
    ENDC
ENDM

MACRO map_op
    IF _NARG == 4
        tile_alias \4
    ELIF \2 == 8 && \1 != -1
        IF \1 == $ff
            map_alias KeepOne
        ELSE
            map_alias KeepTwo
        ENDC
    ENDC
    REPT 20 - 7 * (_NARG == 4 || (\2 == 8 && \1 != -1))
        nop
    ENDR
    DEF cost = 20
    map_run \1, \2
    IF \3
        ld de, 12
        add hl, de
        REDEF cost = cost + 5
    ENDC
    finish cost
    PURGE cost
ENDM

RawHalf:    map_op -1, 8, 0
Literal:    map_op -1, 4, 0
Black:      map_op BLACK_ID, 4, 0, HalfGroup0
White:      map_op WHITE_ID, 4, 0, HalfGroup1
EndLiteral: map_op -1, 4, 1, HalfGroup2
EndBlack:   map_op BLACK_ID, 4, 1, BlackPair
EndWhite:   map_op WHITE_ID, 4, 1, WhitePair
Ten:        map_op -1, 10, 0
EndTen:     map_op -1, 10, 1
BlackRow:   map_op BLACK_ID, 20, 1
WhiteRow:   map_op WHITE_ID, 20, 1
BlackHalf:  map_op $ff, 8, 0
WhiteHalf:  map_op $00, 8, 0

; Two flag bits per map cell, least significant first. A contour usually
; consumes successive private tile numbers, interrupted by black or white.
; A continuation needs only the flag byte. Keep both paths at 13 M/cell.
MACRO map_sequence
\1:
    pop bc
    REPT 3
        nop
    ENDR
    jp .emit\@
\2:
    dec sp
    pop bc
    ld c, b
    ldh a, [hMapIndex]
    ld b, a
\1.emit\@:
    FOR cell, 4
        rr c
        jr c, .solid{d:cell}
        ld a, b
        inc b
        rr c
        jr .write{d:cell}
.solid{d:cell}:
        rr c
        ld a, BLACK_ID
        adc 0
.write{d:cell}:
        ld [hli], a
    ENDR
    ld a, b
    ldh [hMapIndex], a
    IF \3
        ld de, 12
        add hl, de
    ENDC
    finish 10 + 13 * 4 + 4 + 5 * \3
ENDM

    map_sequence Sequence, Continue, 0
    map_sequence EndSequence, EndContinue, 1

SECTION "Pattern dictionary", ROM0[$2000]
PairTable:
    INCBIN "pairs.bin"
    ASSERT @ == $2400
HalfTable:
    INCBIN "halves.bin"
    ASSERT @ == $4000
ENDC

SECTION "Tables", ROM0, ALIGN[8]
Gains:
    FOR i, 256
        db (i & 7) * $11
    ENDR
Means:
    FOR i, 256
        db (((i >> 4) + (i & 15) + 1) / 2) * 16 + 15
    ENDR
RowTable:
    INCBIN "rows.bin"
    ASSERT @ - RowTable == 512
Common:
    INCBIN "common.bin"
    ASSERT @ - Common == COMMON_COUNT * 16
Gray:
    dw GRAY0, GRAY1, GRAY2, GRAY3

IF HAS_SOUND
IF DEF(WIDE)
    INCLUDE "player/wide.inc"
ENDC
    INCLUDE "player/dual-pulse.inc"
IF HIGH_RATE
    INCLUDE "player/fast-wave.inc"
ENDC
ENDC
