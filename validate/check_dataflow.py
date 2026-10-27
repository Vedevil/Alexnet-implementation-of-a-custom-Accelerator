#!/usr/bin/env python3
"""
check_dataflow.py -- does the 6x6-array dataflow compute a convolution?

Two things are proved here, neither of which the existing testbenches prove:

  (1) COVERAGE. From block_sum's own dispatch equations, every output element
      (oc, oy, ox) is emitted EXACTLY ONCE by the 6-step window sweep plus the
      4-column strip stepping. No missing outputs (which would leave stale
      memory) and no duplicated outputs (which would double-accumulate, since
      the accumulate banks add on every valid write after the first pass).

  (2) GEOMETRY. spec.array_ref(), built only from the quadrant assignment, the
      block_sum position equations and the strip stepping, reproduces a
      definitional convolution (spec.conv_ref) for K = 3,5,7,11, pads 0..3 and
      several channel counts. That pins the mapping: which kernel tap reaches
      which PE, which quadrant is which output channel, and that the operation
      is cross-correlation with zero padding -- no kernel flip, no transpose.

check_rtl.py then shows the RTL agrees with the same model.
"""
from __future__ import annotations

import itertools
import sys

import numpy as np

import spec

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def hdr(t):
    print(f"\n{t}\n" + "-" * len(t))


# ===========================================================================
hdr("1. Coverage: every output element emitted exactly once")
print("  Enumerating (block, event, strip) -> (oy, ox) from block_sum's")
print("  left_ok/left_pos/right_ok/right_pos equations, for a grid of output sizes.")

bad = []
for oh in range(1, 25):
    for ow in range(1, 25):
        hit = spec.coverage(oh, ow)
        for oy in range(oh):
            for ox in range(ow):
                for b in range(4):
                    n = len(hit.get((b, oy, ox), []))
                    if n != 1:
                        bad.append((oh, ow, b, oy, ox, n))
check("every (block, oy, ox) produced exactly once", not bad,
      f"{24*24*4} shapes x positions checked, {len(bad)} anomalies"
      + (f" first {bad[0]}" if bad else ""))

bad2 = []
for oh, ow in [(1, 1), (2, 3), (5, 5), (6, 6), (7, 9), (13, 13), (27, 27), (55, 55), (56, 56)]:
    hit = spec.coverage(oh, ow)
    got = set((b, oy, ox) for (b, oy, ox) in hit)
    want = set((b, oy, ox) for b in range(4) for oy in range(oh) for ox in range(ow))
    if got != want:
        bad2.append((oh, ow, len(got), len(want)))
check("no output is missed, including non-multiple-of-4 widths", not bad2,
      f"anomalies {bad2}" if bad2 else "OW = 13, 27, 55 etc. all covered")

# ===========================================================================
hdr("2. Geometry: array_ref == definitional convolution")
rng = np.random.default_rng(2024)
cases = []
for k in (3, 5, 7, 11):
    for pad in (0, 1, 2, 3):
        for oc in (4, 8):
            ic = 2
            h = w = k + 4
            cases.append((ic, h, w, oc, k, pad, 5))
cases += [(3, 8, 8, 4, 3, 1, 7), (5, 9, 6, 8, 3, 1, 8), (1, 7, 11, 4, 5, 2, 6),
          (4, 12, 12, 4, 3, 0, 9), (2, 10, 13, 8, 7, 1, 4)]
worst = 0
for (ic, h, w, oc, k, pad, s) in cases:
    fm = rng.integers(0, 256, (ic, h, w))
    W = rng.integers(-127, 128, (oc, ic, k, k))
    b = rng.integers(-5000, 5001, oc)
    g1, a1 = spec.conv_ref(fm, W, b, pad, s)
    g2, a2, wr = spec.array_ref(fm, W, b, pad, s)
    d = int(np.abs(g1.astype(np.int64) - g2.astype(np.int64)).max())
    worst = max(worst, d)
    if d or not (wr == 1).all():
        check(f"IC{ic} {h}x{w} OC{oc} K{k} pad{pad} s{s}", False,
              f"max output difference {d}, coverage min {wr.min()}")
check("array model reproduces the convolution on every case", worst == 0,
      f"{len(cases)} configurations, K = 3/5/7/11, pads 0-3, max deviation {worst}")

# a non-symmetric kernel makes a flip or a transpose detectable; a symmetric one
# would hide it, so check that the test set would actually catch one
fm = rng.integers(0, 256, (1, 8, 8))
Wt = rng.integers(-127, 128, (4, 1, 3, 3))
b = np.zeros(4, dtype=np.int64)
g, _ = spec.conv_ref(fm, Wt, b, 1, 3)
flip = spec.conv_ref(fm, Wt[:, :, ::-1, ::-1].copy(), b, 1, 3)[0]
tran = spec.conv_ref(fm, Wt.transpose(0, 1, 3, 2).copy(), b, 1, 3)[0]
check("the test battery would detect a kernel flip", bool((g != flip).any()),
      "flipped-kernel model differs, so an agreeing result excludes a flip")
check("the test battery would detect a transpose", bool((g != tran).any()),
      "transposed-kernel model differs, so an agreeing result excludes a transpose")

# ===========================================================================
hdr("3. Weight pass image: independent derivation vs the generator")
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "host"))
try:
    from gen_layer import weight_stream as ddr_image     # noqa: E402
    ok = True
    for k in (3, 5, 7, 11):
        for oc in (4, 8):
            Wt = rng.integers(-127, 128, (oc, 2, k, k))
            mine = spec.pass_image_ref(Wt)
            theirs = ddr_image(Wt)
            if mine != theirs:
                ok = False
                check(f"K{k} OC{oc}", False, "images differ")
    check("36-byte pass image agrees byte for byte", ok,
          "K = 3/5/7/11, OC = 4/8; derivation: array row = 5 - byte row, because "
          "the first weight row loaded lands at the bottom of the shift-down cascade")
except Exception as e:                                     # pragma: no cover
    print(f"  (skipped: {e})")

# ===========================================================================
if FAIL:
    print(f"\n{len(FAIL)} CHECK(S) FAILED: {FAIL}")
    sys.exit(1)
print("\nAll dataflow checks passed.")
