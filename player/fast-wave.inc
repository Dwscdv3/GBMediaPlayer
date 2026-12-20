; Double-speed CGB. The extra byte supplies midpoint samples or a pair
; of codebook indices. Wave RAM consumes a byte every 114 M-cycles.
; The queue bridges the difference between the DMG and CGB read pointers.

SECTION "High-rate wave", ROM0
SelectFastWave:
    ld a, WAVE_ROUTE
    jp SetSpeed

StartFastWave:
    ld a, $88
    ldh [hNext], a
IF DEF(WIDE)
    ldh [hExtraLast], a
ENDC
    ld a, AUDENA_ON
    ldh [rNR52], a
    xor a
    ldh [rNR50], a
    ld a, $80
    ldh [rNR30], a
    ld a, $20
    ldh [rNR32], a
    ld a, 256 - 57
    ldh [rNR33], a
    ld a, IEF_VBLANK
    ldh [rIE], a
    xor a
    ldh [rIF], a
    halt
    nop
    ; Align the gain change with the DAC fetch. Six cycles later, CGB
    ; wave RAM still addresses that byte, safely after both nibbles.
    ld b, 43
.wait:
    dec b
    jr nz, .wait
    ld a, $87
    ldh [rNR34], a              ; M 179, first fetch 60 M later
    ld a, c
    nop
    ldh [rNR51], a
    REPT 40
        nop
    ENDR
    jp hLine

FastLine:
    pop bc
    ld e, b
    ld d, HIGH(Gains)
    ld a, [de]
    ldh [rNR50], a              ; M 11
    ldh a, [hNext]
    ldh [_AUD3WAVERAM], a       ; M 17
    jp Interleave
    ds 32 - (@ - FastLine), 0

Interleave:
    ; Relative to this line the input bytes describe samples 62-65.
    ; Eight lines earlier those indices were 30-33. The first write
    ; (31,32) was staged last line.
    ldh a, [hPosition]
    ld e, a
    ld d, HIGH(Queue)
    ld a, c
    ld [de], a
    inc e
IF DEF(WIDE)
    REPT 5
        nop
    ENDR
ELSE
    ld a, [de]
    ldh [hExtraLast], a
ENDC
    dec sp
    pop bc
    ld a, b
    ld [de], a
    ld b, c
    inc e
    ld a, e
    and 15
    ld e, a
    ldh [hPosition], a          ; M 53

IF DEF(WIDE)
    interleave_wide
ELSE
    ld a, [de]                   ; 34,36
    ld c, a
    inc e
    ld a, [de]                   ; 35,37
    and $f0
    ld e, a
    ld a, c
    and 15
    or e
    ldh [hNext], a              ; 35,36
    ld a, c
    swap a
    and 15
    ld e, a
    ldh a, [hExtraLast]
    swap a
    and $f0
    or e                        ; 33,34 at M 83
    REPT 45
        nop
    ENDR
ENDC
    ldh [_AUD3WAVERAM], a       ; M 131
    REPT 3
        nop
    ENDR
    dispatch
