; One code per DMG sample. On CGB this selects a pair of CH3 samples.
; On AGB it selects a second pulse level to play alongside the DMG one.
; The streamed bytes are b0:b1 and r1:r0. The lookup indices are b0:r0
; and b1:r1. Keeping b0:b1 intact lets the DMG skip the extension byte.
ASSERT HIGH_RATE
SECTION "Wide audio", ROM0, ALIGN[8]
WideWave:  INCBIN "wide.bin", 0, 256
WidePulse: INCBIN "wide.bin", 256, 256

; Enter at M 53. B holds the video command. The first two wave samples
; come from the preceding pair and the current pair, across a byte boundary.
MACRO interleave_wide
    ld a, [de]
    ld c, a
    inc e
    ld a, [de]
    ld d, a                     ; M 60
    xor c
    and $0f
    xor c
    ld e, a                     ; M 65, b0:r0
    ld a, d
    xor c
    xor e
    swap a                      ; M 70, b1:r1
    ld d, HIGH(WideWave)
    ld c, a
    ld a, [de]                  ; M 75, samples 34:35
    ld e, c
    ld c, a
    ld a, [de]                  ; M 79, samples 36:37
    ld e, a
    xor c
    and $f0
    xor c
    swap a
    ldh [hNext], a              ; M 89, samples 35:36
    ldh a, [hExtraLast]
    xor c
    and $0f
    xor c
    swap a                      ; M 98, samples 33:34
    ld c, a
    ld a, e
    ldh [hExtraLast], a
    ld a, c                     ; M 104
    REPT 24
        nop
    ENDR
ENDM

; Enter at M 25. Queue holds 32 individual codes. Read the previous
; odd code and the following even code in the same phase as DMG CH3.
MACRO mix_wide
    pop bc
    dec sp
    ld a, c
    pop bc                      ; M 34, C = command, B = extension
    ld e, a
    xor b
    and $0f
    xor e
    ld d, a                     ; M 40, b0:r0
    xor e
    xor b
    swap a
    ld b, a                     ; M 45, b1:r1
    ldh a, [hPosition]
    ld e, a
    ld a, d
    ld d, HIGH(Queue)
    ld [de], a
    inc e
    ld a, [de]
    ldh [hLastPair], a          ; M 60
    ld a, b
    ld [de], a
    inc e
    ld a, e
    and 31
    ld e, a
    ldh [hPosition], a          ; M 71
    ld a, [de]
    ld e, a
    or $0f
    ldh [hNext], a
    ld d, HIGH(WidePulse)
    ld a, [de]
    ldh [hExtraNext], a         ; M 86
    ldh a, [hLastPair]
    ld e, a
    ld a, [de]
    ld b, a
    dual_dispatch c             ; M 111
    nop
    ldh a, [hLastPair]
    or $0f                     ; M 117
ENDM
