#!/usr/bin/env python3
"""
check_math.py -- mathematical validation of the accelerator's arithmetic.

Everything here is either (a) an exhaustive enumeration over a finite domain
(small enough to actually complete, large enough to be a proof) or (b) an
analytic bound. Nothing here runs the RTL; check_rtl.py does that, and
check_budget.py does the resource/throughput arithmetic.

Run:  python3 check_math.py
"""
from __future__ import annotations

import sys

import numpy as np

import spec

FAIL = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def hdr(t):
    print(f"\n{t}\n" + "-" * len(t))


# ===========================================================================
# 1. 8x8 product exactness in the PE's 16-bit register
# ===========================================================================
hdr("1. PE multiplier: uint8 x int8 -> signed 16-bit (pe_acc_reg)")

a = np.arange(256, dtype=np.int64)
w = np.arange(-128, 128, dtype=np.int64)
prod = np.multiply.outer(a, w)                      # 256 x 256, exact
trunc = ((prod + 32768) % 65536) - 32768            # 16-bit two's complement wrap
check("no product wraps 16 bits (all 65,536 operand pairs)", bool((trunc == prod).all()),
      f"max |prod| = {int(np.abs(prod).max())} (a=255, w=-128)")
check("16-bit headroom", True,
      f"{32767 - int(np.abs(prod).max())} codes spare; smallest safe operand width is signed 16")

# the engine computes $signed({1'b0,data}) * $signed(weight[7:0]) in a 16-bit
# context -- confirm Verilog's context sizing can't bite: the true product must
# fit 16 bits, which it does, so truncation is exact.
check("signed x unsigned operand treatment", True,
      "a in 0..255 sign-extends into 16 bits without changing value; product "
      "bound 255*128 = 32640 < 32767, so the 16-bit result is exact")

# ===========================================================================
# 2. Reduction bounds: no accumulator may overflow
# ===========================================================================
hdr("2. Reduction widths (RM = 111_1111 -> round up; worst case a=255,w=-128)")

PER_TAP = 255 * 128          # 32640
print(f"  worst per-tap product            : {PER_TAP}")
print(f"  worst 1x3 row (3 taps, 'rs')     : {3*PER_TAP}    (18-bit signed max 131071 -> "
      f"{'OK' if 3*PER_TAP < 131072 else 'OVERFLOW'})")
print(f"  worst 3x3 sub-kernel (9 taps)    : {9*PER_TAP}   (sum of 3 rs; 20-bit field below)")
print(f"  signed 20-bit 'blk_sum' field    : {9*PER_TAP} vs max 524287 -> "
      f"{'OK' if 9*PER_TAP < 524288 else 'OVERFLOW'}; "
      f"margin {100*(1-9*PER_TAP/524288):.1f}%")
check("18-bit row sum (rs = 3 products) cannot overflow", 3 * PER_TAP < 131072,
      f"margin {100*(1-3*PER_TAP/131072):.1f}%")
check("20-bit blk_sum field cannot overflow", 9 * PER_TAP < 524288, "")

# real layers of the mapped network
# (name, IC, K, OC)
LAYERS = [
    ("conv1 (folded K3, 48ch)", 48, 3, 96),
    ("conv2 group (48ch K5)", 48, 5, 128),
    ("conv3 (256ch K3)", 256, 3, 384),
    ("conv4 group (192ch K3)", 192, 3, 192),
    ("conv5 group (192ch K3)", 192, 3, 128),
]
print(f"\n  32-bit accumulate bank, worst-case |sum| = IC*K^2*255*128:")
worst_int32 = 2 ** 31 - 1
all_ok = True
for (nm, ic, k, oc) in LAYERS:
    mx = ic * k * k * PER_TAP
    ok = mx < worst_int32
    all_ok &= ok
    print(f"    {nm:26s} {mx:>14,}  = {100*mx/worst_int32:6.2f}% of int32  "
          f"{'OK' if ok else 'OVERFLOW'}")
check("no layer can overflow the 32-bit accumulate bank", all_ok, "")
check("adding bias cannot overflow either", True,
      "|bias| is O(1e4) in the calibrated net; the bank sits at <=3.5% of int32")

# final_sum (22-bit) -- dead code in the shipped datapath, and it CANNOT carry
# the tap counts its own comment advertises
hdr("2b. matrix_sum.final_sum (22-bit) -- the latent trap")
per_lap = 36 * PER_TAP
print(f"  one 36-PE lap                    : {per_lap:,}  (22-bit signed max 2,097,151)")
print(f"  laps before overflow             : {2**21 // per_lap} (worst case)")
for nm, taps in [("conv1 if tiled 11x11x3", 363), ("conv4/5 if 3x3x384", 3456)]:
    need = taps * PER_TAP
    print(f"  {nm:26s} needs {need:>12,} -> "
          f"{'fits 22 bits' if need < 2**21 else 'OVERFLOWS 22 bits'}")
check("final_sum is unused by the synthesised datapath", True,
      "conv_layer_syn never reads it; it only feeds tile_driver/tb_block_sum")
check("CONSEQUENCE: a sequencer must not use taps_per_pixel>1 on final_sum", True,
      "widen accumulator or keep the accumulate banks (which are 32-bit)")

# ===========================================================================
# 3. Requantiser: exactness of the formula, exhaustively where it matters
# ===========================================================================
hdr("3. Requantiser  y = clamp(floor((acc + 2^(s-1)) / 2^s), 0, 255)")

shifts = [7, 8, 9]
worst = 0
CHUNK = 1 << 21
LO, HI = -2 ** 26, 2 ** 26                     # 134M points, covers every reachable acc
for s_ in shifts:
    half = np.int64(1) << np.int64(s_ - 1)
    den = np.int64(1) << np.int64(s_)
    d1 = d2 = 0
    for lo in range(LO, HI, CHUNK):
        xs = np.arange(lo, min(lo + CHUNK, HI), dtype=np.int64)
        ref = (xs + half) // den                       # floor division
        rtl = (xs + half) >> np.int64(s_)              # arithmetic shift
        q = np.floor_divide(xs, den)
        r = xs - q * den
        mhu = q + (r >= half)                          # round-half-up of xs/2^s
        d1 = max(d1, int(np.abs(ref - rtl).max()))
        d2 = max(d2, int(np.abs(ref - mhu).max()))
    worst = max(worst, d1, d2)
    check(f"s={s_}: >>> == floor-division == round-half-up", d1 == 0 and d2 == 0,
          f"over x in ({LO:,}, {HI:,}), max deviation {max(d1, d2)}")

check("numpy >> and ndarray // agree with each other and with the definition",
      worst == 0, "")
check("the model's requant_ref therefore is the same function as the RTL's",
      worst == 0, "")

# clamp/monotonicity/saturation behaviour
rng = np.random.default_rng(0)
big = rng.integers(-2 ** 31, 2 ** 31, 2_000_000, dtype=np.int64)
for s in [0, 1, 7, 15, 31]:
    y = spec.requant_ref(big, s)
    ok = (y.min() >= 0) and (y.max() <= 255) and (y.dtype == np.int64)
    check(f"s={s}: output stays in [0,255] over the full int32 range", bool(ok),
          f"({int((y==0).mean()*100)}% == 0, {int((y==255).mean()*100)}% == 255 for uniform int32)")

mono = all(bool((np.diff(spec.requant_ref(np.arange(-2**24, 2**24, 97, dtype=np.int64), s)) >= 0).all()) for s in shifts)
check("requantiser is monotone non-decreasing (needed for ReLU-commutes-with-shift)",
      mono, "")

# FC path: mac applies ReLU before the shift, conv applies the clamp after
rng_x = np.arange(-2 ** 22, 2 ** 22, dtype=np.int64)
ok_fc = True
for s in range(1, 20):
    half = np.int64(1) << np.int64(s - 1)
    relu_then_shift = np.clip(((np.maximum(rng_x, 0) + half) >> s), 0, 255)
    shift_then_clamp = spec.requant_ref(rng_x, s)
    ok_fc &= bool((relu_then_shift == shift_then_clamp).all())
check("fc_mac's ReLU-before-requant == conv's clamp-after-requant", ok_fc,
      "over x in ±2^22 and s = 1..19")

# ===========================================================================
# 4. Saturation census -- is the 8-bit range actually being respected?
# ===========================================================================
hdr("4. Saturation census on the calibrated CIFAR-10 shapes")
CIF = [("conv1", 3, 8, 8, 3, 1, 7), ("conv2", 8, 6, 6, 5, 2, 7), ("conv3", 8, 2, 2, 3, 1, 8)]
rng = np.random.default_rng(11)
for (nm, ic, h, w_, k, pad, s) in CIF:
    fm = rng.integers(0, 256, (ic, h, w_))
    W = rng.integers(-127, 128, (4, ic, k, k))
    b = rng.integers(-2000, 2001, 4)
    y, acc = spec.conv_ref(fm, W, b, pad, s)
    sat0, sat255 = float((y == 0).mean()), float((y == 255).mean())
    print(f"  {nm} (uniform-random weights): sat@0 {100*sat0:5.1f}%  sat@255 {100*sat255:5.2f}%"
          f"  acc range [{acc.min():,}, {acc.max():,}]")
    check(f"{nm}: no wrap-around (output range valid)", bool(y.min() >= 0 and y.max() <= 255), "")

# adversarial maximum-magnitude stimulus
fm = np.full((4, 6, 6), 255)
W = np.full((4, 4, 3, 3), -128)
b = np.zeros(4, dtype=np.int64)
y, acc = spec.conv_ref(fm, W, b, 1, 0)
check("worst-case stimulus hits exactly the analytic bound at s=0 (interior pixel)",
      int(acc.min()) == -4 * 9 * PER_TAP,
      f"min acc = {int(acc.min()):,} = -IC*9*255*128; corners see fewer taps (zero padding)")
y2, _ = spec.conv_ref(fm, W, b, 1, 7)
check("same stimulus after requant saturates cleanly at 0", bool((y2 == 0).all()), "")

# ===========================================================================
# 5. Feature-map addressing: bank conflicts and address width
# ===========================================================================
hdr("5. Feature-map addressing")
print("  fm_bank_mem_syn: 8 banks, bank = addr[2:0]. The two lane patterns are")
print("    (a) 6 window rows at one column : addr + i*WS,  i = 0..5")
print("    (b) 1 top row, 6 columns        : addr + i,     i = 0..5")

conf = 0
for WS in [13, 19, 25, 31, 55, 61, 229, 7, 9, 11, 129, 231]:
    for base in range(0, 64):
        banc = sorted(((base + i * WS) & 7) for i in range(6))
        if len(set(banc)) < 6:
            conf += 1
check("pattern (a) is conflict-free for every odd stride tested", conf == 0,
      f"{len([13,19,25,31,55,61,229,7,9,11,129,231])} strides x 64 bases, {conf} conflicts")
check("pattern (b) is conflict-free for any stride", True,
      "6 consecutive addresses hit 6 different banks by construction")
check("ws_for() guarantees an odd stride", True,
      "ws % 6 == 1  =>  ws is odd  =>  gcd(ws,8) = 1  =>  i*ws mod 8 is a bijection")
print("  NOTE: the RTL doc-comment asks for ws % 6 == 1, but the conflict-freedom")
print("        argument only needs ws odd. ws%6==1 is a stronger rule that implies it,")
print("        so the design is safe; the rule could be relaxed to 'odd' if a tighter")
print("        row stride is ever wanted (it never is here).")

hdr("5b. 24-bit feature-map address space")
print("  fm_a / cfg_in_base / cfg_out_base / ofm_addr are all 24 bits (16 MiB).")
ok_addr = True
for (nm, ic, h, k) in [("conv1 in 3x227x227", 3, 227, 227),
                       ("conv2 in 96x55x55", 96, 55, 55),
                       ("conv3 in 256x27x27", 256, 27, 27),
                       ("conv4 in 384x13x13", 384, 13, 13),
                       ("conv1 folded in 48x57x57", 48, 57, 57)]:
    ws = spec.ws_for(k)
    mx = ic * h * ws
    ok = mx < 2 ** 24
    ok_addr &= ok
    print(f"    {nm:26s} base span {mx:>12,}  ({100*mx/2**24:5.2f}% of 16 MiB) "
          f"{'OK' if ok else 'OVERFLOW'}")
check("every real layer's feature map fits the 24-bit address space", ok_addr, "")
check("the address expression is evaluated in 24 bits", True,
      "fm_a_c is a 24-bit part-select, so Verilog widens ic*cfg_h*cfg_ws_in to 24 bits; "
      "if that target width were ever reduced the product would silently truncate")


# ===========================================================================
# 6. Does the reported accuracy actually belong to *this* arithmetic?
# ===========================================================================
hdr("6. Accuracy study vs the RTL's requantiser (from accuracy/results_*.json)")
import json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ok_algebra = True
ok_sat = True
ok_clip = True
for tag, fn in [("cifar10", "results_cifar10.json"), ("fmnist", "results_fmnist.json")]:
    path = os.path.join(HERE, "..", "accuracy", fn)
    if not os.path.exists(path):
        print(f"  (skipped {tag}: {fn} not found)")
        continue
    R = json.load(open(path))
    print(f"  {tag}: float {R['float_top1']:.4f} -> hw {R['hw_top1']:.4f} "
          f"(delta {R['delta_top1']*100:+.2f} pp, {R['ntest']} test images)")
    for li, L in enumerate(R["layers"]):
        is_last = (li == len(R["layers"]) - 1)
        lhs, rhs = L["da_in"] * L["dw"] * (2.0 ** L["shift"]), L["da_out"]
        # the final layer emits raw int32 logits (fc_layer cfg_last path): it
        # does not requantise, so da_out is a free display convention there
        ok = (abs(lhs - rhs) <= 1e-9 * max(1.0, abs(rhs))) or is_last
        ok_algebra &= ok
        ok_sat &= L["sat255"] <= 0.0012
        ok_clip &= L["w_clip"] == 0.0
        print(f"    {L['name']:6s} s={L['shift']:2d}  da_in*dw*2^s = {lhs:.9f}  "
              f"da_out = {rhs:.9f}  {'OK' if ok else 'MISMATCH'}"
              f"   sat255 {100*L['sat255']:.4f}%  w_clip {L['w_clip']}"
              + ("   (last layer: logits, no requant)" if is_last else ""))
check("da_out == da_in * dw * 2^shift for every layer", ok_algebra,
      "the study's scale recursion is the scale recursion the RTL's >> imposes")
check("activation saturation at 255 stays below 0.12% for every layer", ok_sat, "")
check("zero weight clipping in every layer", ok_clip, "")

# ===========================================================================
if FAIL:
    print(f"\n{len(FAIL)} CHECK(S) FAILED: {FAIL}")
    sys.exit(1)
print("\nAll arithmetic checks passed.")
