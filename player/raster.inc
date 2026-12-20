; Fixed-layout path for high-detail video. The two maps have different
; top/bottom tiles and share eleven central rows. Software schedules
; central writes after the old row has left the screen, before its next use.

RasterFlip:
    ; First of at least two refreshes. Poll controls on subsequent
    ; refreshes, once the shared region holds a complete picture.
    ldh a, [rLCDC]
    xor LCDCF_BG9C00
    or LCDCF_BG8000
    ldh [rLCDC], a
    nop
    nop
    ldh a, [hBlank]
    and a
    jp nz, RestorePalette
IF DEF(CHAPTERS)
    ; Packed raster windows have no spare line. The first flip of each
    ; picture still has time to read the direction pad.
    read_directions
    finish 60
ELSE
    finish 19
ENDC

RasterMiddle:
    ; End of LY 75. Switch to signed tile indices for the lower 7 rows.
    REPT 20
        nop
    ENDR
    ldh a, [rLCDC]
    and $ef
    ldh [rLCDC], a
    finish 28

BandTile:
    ; Two alternating rows, common with ordered dithering.
    REPT 16
        nop
    ENDR
    pop bc
    pop de
    REPT 4
        store_pair c, b
        store_pair e, d
    ENDR
    finish 16 + 6 + 8 * 6

RasterMaps:
    INCBIN "maps.bin"
    ASSERT @ - RasterMaps == 2048
