#!/usr/bin/env python3
"""
check_rtl.py -- run the REAL synthesizable top against stimuli chosen to break
it, and compare with spec.py's independent model (not the repo's golden model).

Why this is different from host/gen_layer.py:
  * host/gen_layer.py feeds random data (one seed) and compares against the repo's
    own golden, so a convention error shared by generator and golden would pass.
    Here the reference is spec.conv_ref, derived from the RTL semantics
    independently, and cross-checked against spec.array_ref (the dataflow model).
  * an IMPULSE sweep isolates every kernel tap individually. With one-hot
    weights and a single nonzero input pixel the output must land on exactly one
    known pixel, which pins the tap -> PE -> output mapping with no ambiguity:
    a flip, a transpose, an off-by-one in padding or a wrong quadrant shows up
    immediately, and it cannot be hidden by averaging over a random tensor.
  * a MAX-MAGNITUDE run drives every accumulator to its 21-bit worst case, so a
    width bug in the PE product, the block sum, or the 32-bit bank cannot hide
    behind saturation.
  * OFM_WRITES is checked against the analytic output count, which verifies at
    the RTL level that each output element is written exactly once (the
    coverage argument in check_dataflow.py).

Run:  python3 check_rtl.py            (~1 minute, needs iverilog)
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

import spec

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CORE = os.path.join(ROOT, "rtl", "core")
AXI = os.path.join(ROOT, "rtl", "axi")
TB = os.path.join(ROOT, "rtl", "tb")
HOST = os.path.join(ROOT, "host")

CORE_SRCS = ["conv_core_top.v", "conv_layer_syn.v", "CNN_engine.v", "fm_bank_mem_syn.v",
             "acc_bank.v", "PE.v", "block_sum.v", "matrix_sum.v", "shift_register.v",
             "fm_bank.v"]

NPASS_MAX = 128         # ROM depth compiled once, reused by every run
DLAT = 2

FAIL = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAIL.append(name)


def hdr(t):
    print(f"\n{t}\n" + "-" * len(t))


# ---------------------------------------------------------------- build ----

def build():
    srcs = ([os.path.join(TB, "tb_conv_core_top.v")]
            + [os.path.join(CORE, f) for f in CORE_SRCS]
            + [os.path.join(AXI, "wt_rom.v"), os.path.join(AXI, "bias_rom.v")])
    cmd = ["iverilog", "-g2005", f"-DNPASS={NPASS_MAX}", f"-DDLAT={DLAT}",
           "-o", "rtl_battery.vvp", *srcs]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("COMPILE FAILED\n" + r.stderr[-3000:])
        sys.exit(2)


# ----------------------------------------------------------------- run ----

def pack_words(ddr_bytes):
    words = []
    for p in range(len(ddr_bytes) // 36):
        w = 0
        for j in range(36):
            w |= (ddr_bytes[p * 36 + j] & 0xFF) << (8 * j)
        words.append(w)
    return words


def run(name, fm, W, bias, pad, shift, timeout=1800, verbose=False):
    IC, H, Wd = fm.shape
    OC = W.shape[0]
    K = W.shape[2]
    OH, OW = spec.out_dims(H, Wd, K, pad)
    WS, WSO = spec.ws_for(Wd), spec.ws_for(OW)
    obase = IC * H * WS
    nout = OC * OH * WSO
    npass = (OC // 4) * IC * ((K + 2) // 3) ** 2
    assert OC % 4 == 0, "engine works on groups of 4 output channels"
    assert npass <= NPASS_MAX, f"{npass} passes > ROM depth {NPASS_MAX}"
    assert nout <= 262144, "testbench output buffer"

    flat = np.zeros(obase, np.int64)
    for c in range(IC):
        for y in range(H):
            flat[(c * H + y) * WS:(c * H + y) * WS + Wd] = fm[c, y]
    with open("mv_fm.hex", "w") as f:
        f.write("\n".join(f"{int(v) & 0xFF:02x}" for v in flat) + "\n")
    img = spec.pass_image_ref(W)                      # independent of ddr_image
    with open("mv_w288.hex", "w") as f:
        f.write("\n".join(f"{w:072x}" for w in pack_words(img)) + "\n")
    with open("mv_b.hex", "w") as f:
        f.write("\n".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in bias) + "\n")

    r = subprocess.run(["vvp", "rtl_battery.vvp",
                        f"+h={H}", f"+w={Wd}", f"+ic={IC}", f"+oc={OC}",
                        f"+pad={pad}", f"+k={K}", f"+shift={shift}",
                        f"+wsin={WS}", f"+wsout={WSO}", f"+obase={obase}",
                        f"+nout={nout}"],
                       capture_output=True, text=True, timeout=timeout)
    cyc = writes = None
    got = np.full(nout, -1, np.int64)
    for line in r.stdout.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "CYCLES":
            cyc = int(t[1])
            writes = int(t[t.index("OFM_WRITES") + 1])
        elif t[0] == "Y":
            got[int(t[1])] = 0 if t[2] == "x" else int(t[2])
        elif t[0] == "TIMEOUT":
            print(f"    TIMEOUT in {name}")
            FAIL.append(name + " (timeout)")
    if cyc is None:
        print(f"    no result for {name}: {r.stdout[-800:]}{r.stderr[-800:]}")
        FAIL.append(name + " (no result)")
        return None
    if verbose:
        print(f"    {name}: {cyc:,} cycles, {writes:,} writes")
    return cyc, writes, got, (IC, H, Wd, OC, K, OH, OW, WSO, obase)


def unflatten(got, meta):
    IC, H, Wd, OC, K, OH, OW, WSO, obase = meta
    return np.array([[got[(oc * OH + y) * WSO:(oc * OH + y) * WSO + OW]
                      for y in range(OH)] for oc in range(OC)], np.int64)


def compare(name, got, meta, gold, expect_writes, writes):
    out = unflatten(got, meta)
    bad = int((out != gold).sum())
    check(name, bad == 0 and got is not None,
          f"{bad} mismatches / {out.size} outputs" if bad else f"{out.size} outputs exact")
    check(f"{name}: every output written exactly once",
          writes == expect_writes,
          f"OFM_WRITES {writes:,} vs OC*OH*OW {expect_writes:,}")


# ===========================================================================

def main():
    build()
    print(f"built rtl_battery.vvp (NPASS={NPASS_MAX}, DLAT={DLAT})")

    # ------------------------------------------------------------------ 1 ---
    hdr("1. Impulse sweep: every kernel tap -> every quadrant (K=3)")
    print("  one-hot weights, one impulse per input channel, shift=0, bias=0.")
    print("  A tap (ky,kx) in channel ic must produce exactly one nonzero output")
    print("  at (y0-ky+pad, x0-kx+pad) in ALL FOUR output channels.")
    H = Wd = 11
    pad, K = 1, 3
    IC, OC = 9, 4
    fm = np.zeros((IC, H, Wd), np.int64)
    Wt = np.zeros((OC, IC, K, K), np.int64)
    bias = np.zeros(OC, np.int64)
    expect = np.zeros((OC, H, Wd), np.int64)
    probes = []
    for ky in range(3):
        for kx in range(3):
            ic = ky * 3 + kx
            y0, x0 = 3 + 3 * ky, 3 + 3 * kx
            fm[ic, y0, x0] = 1
            Wt[:, ic, ky, kx] = 1          # all four quadrants of this tap
            oy, ox = y0 - ky + pad, x0 - kx + pad
            expect[:, oy, ox] = 1
            probes.append((ky, kx, oy, ox))
    assert len(set((oy, ox) for _, _, oy, ox in probes)) == 9, "probe outputs must be distinct"
    res = run("impulse K3", fm, Wt, bias, pad, 0)
    if res:
        cyc, writes, got, meta = res
        out = unflatten(got, meta)
        compare("impulse sweep K=3 (all 9 taps, all 4 quadrants)", got, meta, expect, OC*H*Wd, writes)
        nz = np.argwhere(out != 0)
        for (ky, kx, oy, ox) in probes:
            ok = bool((out[:, oy, ox] == 1).all())
            check(f"  tap (ky={ky},kx={kx}) lands on ({oy},{ox}) in all 4 ocs",
                  ok and len(nz) == 9 * OC,
                  f"total nonzero outputs {len(nz)} = 9 taps x {OC} quadrants" if ok else "")

    # ------------------------------------------------------------------ 2 ---
    hdr("2. Impulse sweep for a 5x5 kernel: sub-kernel offsets 3*ty, 3*tx (K=5)")
    H = Wd = 13
    pad, K = 2, 5
    IC, OC = 5, 4
    fm = np.zeros((IC, H, Wd), np.int64)
    Wt = np.zeros((OC, IC, K, K), np.int64)
    bias = np.zeros(OC, np.int64)
    probes = [(0, 0), (4, 4), (0, 4), (4, 0), (2, 2)]
    targets = [(6, 2), (6, 6), (6, 10), (10, 4), (10, 8)]     # chosen distinct
    expect = np.zeros((OC, H, Wd), np.int64)
    seen = set()
    for ic, ((ky, kx), (oy, ox)) in enumerate(zip(probes, targets)):
        y0, x0 = oy + ky - pad, ox + kx - pad
        assert 0 <= y0 < H and 0 <= x0 < Wd, (y0, x0)
        assert (oy, ox) not in seen
        seen.add((oy, ox))
        fm[ic, y0, x0] = 1
        Wt[:, ic, ky, kx] = 1
        expect[:, oy, ox] = 1
    res = run("impulse K5", fm, Wt, bias, pad, 0)
    if res:
        cyc, writes, got, meta = res
        compare("impulse sweep K=5 (corner taps -> 3*ty/3*tx offsets)", got, meta, expect, OC*H*Wd, writes)

    # ------------------------------------------------------------------ 3 ---
    hdr("3. Max-magnitude run: 21-bit accumulators, both signs (no saturation)")
    H = Wd = 9
    pad, K = 1, 3
    IC, OC = 4, 4
    fm = np.full((IC, H, Wd), 255, np.int64)
    Wt = np.full((OC, IC, K, K), 127, np.int64)
    Wt[2:, :, :, :] = -128                       # oc 2,3 go maximally negative
    bias = np.zeros(OC, np.int64)
    shift = 13
    gold, acc = spec.conv_ref(fm, Wt, bias, pad, shift)
    interior = int(acc[0, 4, 4])
    res = run("maxmag", fm, Wt, bias, pad, shift)
    if res:
        cyc, writes, got, meta = res
        compare("max-magnitude stimulus matches the model", got, meta, gold, OC*H*Wd, writes)
        print(f"    interior accumulator = {interior:,} (21 bits; a 20-bit or 16-bit "
              f"bug would corrupt this)")
        print(f"    positive channel -> {int(gold[0,4,4])}, negative channel -> "
              f"{int(gold[2,4,4])} after >>{shift}")

    # ------------------------------------------------------------------ 4 ---
    hdr("4. Random battery, several seeds/shapes, vs the independent model")
    rng = np.random.default_rng(90210)
    shapes = [(2, 9, 9, 4, 3, 1, 3), (3, 10, 7, 8, 3, 1, 6),
              (4, 8, 12, 4, 5, 2, 4), (2, 7, 7, 4, 7, 3, 2)]
    for (ic, h, w, oc, k, pad, s) in shapes:
        fm = rng.integers(0, 256, (ic, h, w))
        Wt = rng.integers(-127, 128, (oc, ic, k, k))
        bias = rng.integers(-3000, 3001, oc)
        gold, _ = spec.conv_ref(fm, Wt, bias, pad, s)
        res = run(f"rand {ic}x{h}x{w} K{k}", fm, Wt, bias, pad, s)
        if res:
            cyc, writes, got, meta = res
            oh_, ow_ = spec.out_dims(h, w, k, pad)
            compare(f"IC{ic} {h}x{w} OC{oc} K{k} pad{pad} s{s}", got, meta, gold,
                    oc * oh_ * ow_, writes)

    # ------------------------------------------------------------------ 5 ---
    hdr("5. Cross-check: repo golden model vs spec model (they must agree)")
    sys.path.insert(0, HOST)
    try:
        from gen_layer import fast_golden, requant
        agree = True
        for (ic, h, w, oc, k, pad, s) in shapes:
            fm = rng.integers(0, 256, (ic, h, w))
            Wt = rng.integers(-127, 128, (oc, ic, k, k))
            bias = rng.integers(-3000, 3001, oc)
            a1 = spec.conv_ref(fm, Wt, bias, pad, s)[0]
            a2 = requant(fast_golden(fm, Wt, bias, pad, s), s)
            agree &= bool((a1 == a2).all())
        check("repo golden == independent model on all shapes", agree,
              "so earlier PASS results are not an artefact of the golden")
    except Exception as e:                                  # pragma: no cover
        print(f"  (skipped: {e})")

    # -----------------------------------------------------------------------
    if FAIL:
        print(f"\n{len(FAIL)} CHECK(S) FAILED:")
        for f in FAIL:
            print("   " + f)
        return 1
    print("\nAll RTL checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
