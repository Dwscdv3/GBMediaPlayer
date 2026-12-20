; A seek is a cold start for both VRAM buffers. Keep the palette black
; through the pre-roll and restore it on the target frame.

; Idle time is already paid for by the stream. Poll the other joypad row
; here, keeping the 75 M presentation handler free for A, Start and Select.
MACRO read_directions
    ld a, P1F_GET_DPAD
    ldh [rP1], a
    REPT 4
        ldh a, [rP1]
    ENDR
    cpl
    and (PADF_LEFT | PADF_RIGHT) >> 4
    ld b, a                     ; 21 M
    ldh a, [hDirections]
    cpl
    and b
    ld c, a
    ld a, b
    ldh [hDirections], a        ; 31 M
    ld a, P1F_GET_BTN
    ldh [rP1], a
    ld a, c
    and a
    jp nz, Seek
ENDM

SECTION "Seek", ROM0
Seek:
    xor a
    ldh [rNR51], a
    ld hl, sp + 0
    ld d, h
    ld e, l
    ldh a, [hBankHigh]
    ld b, a
    ldh a, [hBank]
    ld c, a

    ; BC:DE is the current bank and stream pointer. Four-byte records are
    ; big-endian and sorted, so compare byte by byte to find the next mark.
    ld hl, Chapters
.loop:
    FOR octet, 4
        IF octet == 0
            ld a, b
        ELIF octet == 1
            ld a, c
        ELIF octet == 2
            ld a, d
        ELSE
            ld a, e
        ENDC
        cp [hl]
        jr c, .found
        IF octet != 3
            jr nz, .next
            inc hl
        ENDC
    ENDR
.next:
    ld a, l
    or 3
    ld l, a
    inc hl
    jr .loop
.found:
    ld a, l
    and $fc
    ld l, a
    ldh a, [hDirections]
    bit PADB_LEFT - 4, a
    jr z, .go
    ld de, -8                   ; back past the start of this chapter
    add hl, de
.go:
    ; A long table scan can cross a VBlank. Wait here so the palette
    ; writes always land at the beginning of a fresh one.
    xor a
    ldh [rIF], a
    halt
    nop
    ld a, [hli]
    cp $ff
    jp z, Replay
    ld [rROMB1], a
    ldh [hBankHigh], a
    ld a, [hli]
    ld [rROMB0], a
    ldh [hBank], a
    ld a, [hli]
    ld l, [hl]
    ld h, a
    ld sp, hl
IF RASTER
    ld a, 3                     ; two hidden refreshes before the first flip
ELSE
    ld a, 2
ENDC
    jp ReplayAt

SECTION "Seek offsets", ROM0, ALIGN[2]
    ; Go back to the start when stepping left from either of the first
    ; two chapters, or right from the last chapter.
    ds 8, $ff
Chapters:
    INCBIN "chapters.bin"
    db $ff
