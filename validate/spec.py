#!/usr/bin/env python3
"""
spec.py -- an INDEPENDENT mathematical specification of what the accelerator is
supposed to compute, derived by reading the RTL, not by copying the repo's
existing golden model.

Nothing here imports the repo's golden helpers. The point of this file is to be
a second opinion, so that "RTL == golden" cannot be true merely because both
share a convention error.

===============================================================================
WHAT THE HARDWARE COMPUTES (derived from the RTL source)
===============================================================================

Operands
    a  : activation, uint8 (0..255), stored in the feature-map banks.
    w  : weight, int8 (-128..127), streamed as 36 bytes per pass.
    b  : bias, int32, added once per output channel after the full reduction.
    s  : cfg_shift, 0..31, the only requantisation knob.

Reduction
    acc[oc,oy,ox] = sum over ic, ky, kx of  a[ic, oy+ky-pad, ox+kx-pad] * w[oc,ic,ky,kx]
                  + b[oc]
    Out-of-range input taps contribute 0 (the feeder's `ok` mask in
    conv_layer_syn.v gates fm_en, and fm_bank_mem_syn returns 0 when ren=0).
    No kernel flip: the inner loop indexes w[ky][kx] against in[oy+ky][ox+kx],
    i.e. CROSS-CORRELATION, the same convention as torch.nn.Conv2d.

Requantisation  (conv_layer_syn.v, `d1_v32`)
    y = clamp( floor( (acc + 2^(s-1)) / 2^s ), 0, 255 )      s >= 1
    y = clamp( acc, 0, 255 )                                 s == 0
    The +2^(s-1) before an arithmetic right shift = round-half-up on ties,
    and floor (not truncation) for negatives, because `>>>` on a two's
    complement value is floor division.

Fully-connected
    acc = sum over i of  a[i] * w[j,i]  +  b[j]
    non-final layer: y = clamp(floor((ReLU(acc) + 2^(s-1)) / 2^s), 0, 255)
    final layer    : y = acc (raw int32 logit)
    ReLU-then-shift == shift-then-clamp because the shift is monotonic and
    positive, which check_arithmetic.py verifies exhaustively rather than
    assuming.

===============================================================================
THE PE ARRAY MAPPING (derived from block_sum + conv_layer_syn + ddr_image)
===============================================================================

Per pass, the 6x6 PE array holds FOUR 3x3 kernels, one per quadrant:

    block 0 = TL (oc g*4+0)   reads PE rows 0-2, cols 0-2
    block 1 = TR (oc g*4+1)   reads PE rows 0-2, cols 3-5
    block 2 = BL (oc g*4+2)   reads PE rows 3-5, cols 0-2
    block 3 = BR (oc g*4+3)   reads PE rows 3-5, cols 3-5

One "window event" produces a 6-step sequence s = 0..5.  At step s the four
blocks emit at horizontal offsets

    left blocks  (TL, BL -> pos = left_pos )  s = 0,3,4,5 -> pos = 0,3,2,1
    right blocks (TR, BR -> pos = right_pos)  s = 0,1,2,3 -> pos = 3,2,1,0

(block_sum.v: left_ok/left_pos/right_ok/right_pos) and at output rows

    top blocks    (TL, TR) -> oy = yt
    bottom blocks (BL, BR) -> oy = yt + 3

with yt sweeping OH-1 down to -3, i.e. E = OH+3 events per strip.
Horizontal strips step x0 by 4 while x0+4 < OW.

array_ref() below implements exactly that, so it can be compared against a
definitional convolution (conv_ref) with no shared code path.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- geometry ---


def ws_for(w: int) -> int:
    """Row stride used by the RTL: the smallest value >= w with ws % 6 == 1."""
    ws = int(w)
    while ws % 6 != 1:
        ws += 1
    return ws


def out_dims(h, w, k, pad):
    return h + 2 * pad - k + 1, w + 2 * pad - k + 1


# ------------------------------------------------------------- arithmetic ---


def requant_ref(acc, shift: int):
    """Exact reference for the RTL requantiser, written with floor division
    instead of a shift so it does not lean on Verilog's >>> semantics."""
    acc = np.asarray(acc, dtype=np.int64)
    if shift == 0:
        y = acc
    else:
        half = np.int64(1) << np.int64(shift - 1)
        y = (acc + half) // (np.int64(1) << np.int64(shift))   # numpy // = floor
    return np.clip(y, 0, 255)


def requant_rtl(acc, shift: int):
    """The same thing, spelled the way the RTL does it, to cross-check the two
    formulations against each other."""
    acc = np.asarray(acc, dtype=np.int64)
    h = 0 if shift == 0 else (1 << (shift - 1))
    return np.clip((acc + h) >> shift, 0, 255)


def conv_ref(fm, W, bias, pad, shift, k=None):
    """Definitional 8-bit convolution: explicit loops over every output element
    and every tap. Deliberately slow and obvious. Returns (oc, oh, ow) uint8
    plus the pre-requant int64 accumulators."""
    IC, H, Wd = fm.shape
    OC = W.shape[0]
    K = W.shape[2] if k is None else k
    OH, OW = out_dims(H, Wd, K, pad)
    acc = np.zeros((OC, OH, OW), np.int64)
    for oc in range(OC):
        for oy in range(OH):
            for ox in range(OW):
                t = int(bias[oc])
                for ic in range(IC):
                    for ky in range(K):
                        iy = oy + ky - pad
                        if iy < 0 or iy >= H:
                            continue
                        for kx in range(K):
                            ix = ox + kx - pad
                            if ix < 0 or ix >= Wd:
                                continue
                            t += int(W[oc, ic, ky, kx]) * int(fm[ic, iy, ix])
                acc[oc, oy, ox] = t
    return requant_ref(acc, shift), acc


# ------------------------------------------------------- weight pass image ---


def pass_image_ref(W):
    """Build the 36-byte-per-pass weight image from the PE array wiring,
    independently of the repo's ddr_image().

    Pass order (conv_layer_syn FSM): g, then ic, then ty, then tx.
    Byte index k inside a pass = k*6 + c (conv_layer_syn drives weightsIn[c]
    from byte widx*6+c).

    The array loads one 6-value weight row per cycle into the TOP of a
    shift-down cascade, so the FIRST byte row loaded ends up at the BOTTOM:
        array row  r = 5 - k
    Then
        quadrant    : bot = (r >= 3), side = (c >= 3)
        active oc   : g*4 + 2*bot + side        (block 0=TL 1=TR 2=BL 3=BR)
        sub-kernel  : ky = 3*ty + r%3, kx = 3*tx + c%3
        value       : W[oc, ic, ky, kx], or 0 if ky >= K or kx >= K
    block_sum reads block 0/1 from array rows 0-2 and blocks 2/3 from rows
    3-5, columns 0-2 / 3-5, which is exactly the same grouping.
    """
    OC, IC, K, _ = W.shape
    NTD = (K + 2) // 3
    img = []
    for g in range(OC // 4):
        for ic in range(IC):
            for ty in range(NTD):
                for tx in range(NTD):
                    for k in range(6):
                        r = 5 - k
                        bot = 1 if r >= 3 else 0
                        for c in range(6):
                            side = 1 if c >= 3 else 0
                            oc = g * 4 + 2 * bot + side
                            ky, kx = 3 * ty + r % 3, 3 * tx + c % 3
                            val = int(W[oc, ic, ky, kx]) if (ky < K and kx < K) else 0
                            img.append(val & 0xFF)
    return img


# ------------------------------------------------- dataflow model (the DUT) ---

_LEFT = {0: 0, 3: 3, 4: 2, 5: 1}          # block_sum: left_ok / left_pos
_RIGHT = {0: 3, 1: 2, 2: 1, 3: 0}         # block_sum: right_ok / right_pos


def block_pos(board, s):
    """(valid, horizontal offset) for block `board` at step s, straight from
    block_sum's v1/p1 equations (left blocks use left_ok/left_pos, right
    blocks use right_ok/right_pos)."""
    if board % 2 == 0:
        return s in _LEFT, _LEFT.get(s, 0)
    return s in _RIGHT, _RIGHT.get(s, 0)


def array_ref(fm, W, bias, pad, shift):
    """Model of the 6x6-array dataflow, phase-free.

    block_sum emits, for every window event, all four horizontal offsets from
    *both* the left blocks (s = 0,3,4,5 -> pos = 0,3,2,1) and the right blocks
    (s = 0,1,2,3 -> pos = 3,2,1,0).  Each of those is the complete set
    {0,1,2,3}, so per event every block emits 4 positions; the s phase only
    decides which cycle each position appears in, not whether it appears. That
    is why this model does not need any cycle-level detail.

    Each block reduces its own quadrant, 3 taps x 3 taps, over every input
    channel and every 3x3 sub-kernel:  ky = 3*ty + rr, kx = 3*tx + cc.
    """
    IC, H, Wd = fm.shape
    OC = W.shape[0]
    K = W.shape[2]
    OH, OW = out_dims(H, Wd, K, pad)
    NTD = (K + 2) // 3

    order = [(ic, 3 * ty + rr, 3 * tx + cc)
             for ic in range(IC)
             for ty in range(NTD) for tx in range(NTD)
             for rr in range(3) for cc in range(3)
             if 3 * ty + rr < K and 3 * tx + cc < K]
    # per block: same tap list (each block's quadrant holds the same 3x3)
    out = np.zeros((OC, OH, OW), np.int64)
    written = np.zeros((OC, OH, OW), np.int32)

    fm_p = np.zeros((IC, H + 2 * pad, Wd + 2 * pad), np.int64)
    fm_p[:, pad:pad + H, pad:pad + Wd] = fm

    x0 = 0
    while True:
        for e in range(OH + 3):
            yt = (OH - 1) - e
            for b in range(4):
                oy = yt if b < 2 else yt + 3
                for pos in range(4):
                    ox = x0 + pos
                    if not (0 <= oy < OH and 0 <= ox < OW):
                        continue
                    for g in range(OC // 4):
                        oc = g * 4 + b
                        t = 0
                        for (ic, ky, kx) in order:
                            t += int(W[oc, ic, ky, kx]) * int(fm_p[ic, oy + ky, ox + kx])
                        out[oc, oy, ox] += t
                        written[oc, oy, ox] += 1
        if x0 + 4 < OW:
            x0 += 4
        else:
            break
    out = out + np.asarray(bias, np.int64)[:, None, None]
    return requant_ref(out, shift), out, written


def coverage(oh, ow):
    """Enumerate every (block, oy, ox) the dataflow emits, from the block_sum
    dispatch equations, and record the events that produced it.

    Phase-free: per window event each block emits all four offsets 0..3
    (left blocks at s = 0,3,4,5 -> 0,3,2,1; right blocks at s = 0,1,2,3 ->
    3,2,1,0 -- both complete), so the s phase cannot change what is covered.
    """
    hit = {}
    x0 = 0
    while True:
        for e in range(oh + 3):
            yt = (oh - 1) - e
            for b in range(4):
                oy = yt if b < 2 else yt + 3
                for pos in range(4):
                    if 0 <= oy < oh and 0 <= x0 + pos < ow:
                        hit.setdefault((b, oy, x0 + pos), []).append((e, x0))
        if x0 + 4 < ow:
            x0 += 4
        else:
            break
    return hit
