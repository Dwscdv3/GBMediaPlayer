; The GBA rejects writes to active CH3 RAM. On CGB-capable hardware the
; extra 114 M per line let us reproduce both samples with two pulse DACs.
; A 16-line queue reproduces the delay of the real wave RAM, so the gain in
; each command still belongs to the pair being played. No extra ROM stream.

SECTION "Pulse state", HRAM
hPosition: db
hLastPair: db
hNext: db
IF HIGH_RATE
hExtraLast: db
hExtraNext: db
ENDC

SECTION "Pulse queue", WRAM0, ALIGN[8]
Queue: ds 16 * (1 + HIGH_RATE)

SECTION "Dual pulse", ROM0
SelectDualPulse:
    ld a, DUAL_ROUTE
SetSpeed:
    ldh [hRoute], a
    xor a
    ldh [rNR52], a
    ldh a, [rKEY1]
    bit 7, a
    jr nz, .ready
    ; The LCD and interrupts are already off. Deselect both joypad rows.
    ld a, P1F_GET_NONE
    ldh [rP1], a
    ld a, 1
    ldh [rKEY1], a
    stop
    nop
    ld a, P1F_GET_BTN
    ldh [rP1], a
.ready:
    ldh a, [hRoute]
IF HIGH_RATE
    cp WAVE_ROUTE
    jr nz, .dual
    ld hl, FastLine
    jp Start.driver
.dual:
ENDC
    ld hl, DualLine
    jp Start.driver

StartDualPulse:
    ld a, AUDENA_ON
    ldh [rNR52], a
    xor a
    ldh [rNR50], a
    ld a, AUDLEN_DUTY_75
    ldh [rNR11], a
    ldh [rNR21], a
    ld a, $8f
    ldh [rNR12], a
    ldh [hNext], a
IF HIGH_RATE
    ldh [hExtraNext], a
ENDC
    ldh [rNR22], a
    ld a, $dc
    ldh [rNR13], a
    ldh [rNR23], a
    ld a, IEF_VBLANK
    ldh [rIE], a
    xor a
    ldh [rIF], a
    halt
    nop
    ; Step both counters into a high part of the duty cycle before the
    ; retriggers lock them there. This also covers a late first step.
    REPT 28
        nop
    ENDR
    ld a, $87
    ldh [rNR14], a
    ldh [rNR24], a
    ld a, c
    nop
    ldh [rNR51], a
    ld b, 45
.wait:
    dec b
    jr nz, .wait                ; 181 M including ld b
    jp hLine                    ; 1 + 28 + 8 + 5 + 181 + 4 = 227 M

; First APU writes at M 6 and M 120, and mean retrigger instants at
; M 19.5 and 133.5. Both intervals are 114 M. Some emulators flush the
; previous pair at the first register write, well before the retriggers.
DualLine:
    ldh a, [hNext]
    ldh [rNR12], a
IF HIGH_RATE
    ldh a, [hExtraNext]
ELSE
    REPT 3
        nop
    ENDR
ENDC
    ldh [rNR22], a
    nop
    ld a, $80
    ldh [rNR14], a              ; M 18
    ldh [rNR24], a              ; M 21
    jp MixPair
    ds 32 - (@ - DualLine), 0

; Disconnecting both pulse channels with NR51 leaves a digital bias
; on AGB. Changing NR50 can then be audible even with no channel routed.
; Keep decoding while muted, holding the master gain steady. Always 18 M.
MACRO dual_dispatch
    ld d, h
    ld e, l
    ld l, \1
    ld h, HIGH(Gains)
    ldh a, [hMuted]
    cpl
    and [hl]
    ld c, a
    ld a, l
    and $f8
    ld l, a
    ld h, HIGH(Commands)
ENDM

MixPair:
IF DEF(WIDE)
    mix_wide
ELSE
    pop bc
    ldh a, [hPosition]
    ld e, a
    ld d, HIGH(Queue)
    ld a, [de]
    ldh [hLastPair], a
    ld a, c
    ld [de], a
IF HIGH_RATE
    ; Average adjacent high-rate samples on the two pulse DACs.
    set 4, e
    ld a, [de]
    ldh [hExtraLast], a
    dec sp
    pop bc
    ld a, b
    ld [de], a
    ld b, c
ENDC
    inc e
    ld a, e
    and 15
    ld e, a
    ldh [hPosition], a          ; M 50 / 66

    ld a, [de]
    or $0f
    ldh [hNext], a
IF HIGH_RATE
    set 4, e
    ld a, [de]
    or $0f
    ldh [hExtraNext], a         ; M 82
ENDC
    dual_dispatch b             ; M 75 / 100
IF HIGH_RATE
    ldh a, [hExtraLast]
    swap a
    or $0f
    ld b, a
ENDC
    REPT 35 - 33 * HIGH_RATE
        nop
    ENDR
    ldh a, [hLastPair]
    swap a
    or $0f
ENDC
    ldh [rNR12], a              ; M 120
IF HIGH_RATE
    ld a, b
ELSE
    nop
ENDC
    ldh [rNR22], a              ; M 124
    ld a, $80
    ldh [rNR14], a              ; M 129
    ld a, c
    ldh [rNR50], a              ; M 133, between the two DAC updates
    ld a, $80
    ldh [rNR24], a              ; M 138
    REPT 4
        nop
    ENDR
    jp hl                       ; M 143
