#!/usr/bin/env python3
"""
run_layer_pynq.py -- run one convolution layer on the ZCU104 from Python, and
check it against the same numpy golden model the simulation uses.

  # on the board (PYNQ image), after loading the overlay:
  python3 run_layer_pynq.py --overlay conv_core_axi.bit --ip conv_core_axi_0

  # generate the golden locally without hardware, to see what it will compare:
  python3 run_layer_pynq.py --sim-only

If the board disagrees with the golden, the failure is unambiguous: the same
golden passes in Icarus and (after synthesis) should pass here.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gen_layer import ws_for, weight_stream as ddr_image, fast_golden, requant  # noqa: E402

REG = dict(CONTROL=0x00, CYCLES=0x04, CFG_H=0x08, CFG_W=0x0C, CFG_IC=0x10,
           CFG_OC=0x14, CFG_K=0x18, CFG_PAD=0x1C, CFG_SHIFT=0x20,
           CFG_WS_IN=0x24, CFG_WS_OUT=0x28, CFG_IN_BASE=0x2C, CFG_OUT_BASE=0x30,
           IN_PTR=0x34, IN_DATA=0x38, ID=0x3C,
           WT_PTR=0x40, WT_DATA=0x44, BIAS_PTR=0x48, BIAS_DATA=0x4C)
OUT_BASE = 0x01000000
ID_EXPECTED = 0x414C4E54


def make_layer(H, W, IC, OC, K, pad, shift, seed=2026):
    rng = np.random.default_rng(seed)
    fm = rng.integers(0, 256, (IC, H, W), dtype=np.int64)
    Wt = rng.integers(-127, 128, (OC, IC, K, K))
    bias = rng.integers(-5000, 5001, OC)
    OH, OW = H + 2 * pad - K + 1, W + 2 * pad - K + 1
    WS, WSO = ws_for(W), ws_for(OW)
    obase = IC * H * WS
    nout = OC * OH * WSO
    flat = np.zeros(obase + nout + 16, np.int64)
    for c in range(IC):
        for y in range(H):
            flat[(c * H + y) * WS:(c * H + y) * WS + W] = fm[c, y]
    # weight words exactly as the block design expects: ddr_image() lays the passes
    # out pass-major (36 B each); the hardware stores 9 x 32-bit words per pass
    db = ddr_image(Wt)
    db += [0] * ((-len(db)) % 4)
    w32 = [(db[i] & 0xFF) | ((db[i + 1] & 0xFF) << 8) |
           ((db[i + 2] & 0xFF) << 16) | ((db[i + 3] & 0xFF) << 24)
           for i in range(0, len(db), 4)]

    acc = fast_golden(fm, Wt, bias, pad, shift)
    gold = requant(acc.astype(np.int64), shift)
    exp = np.zeros(nout, np.int64)
    for oc in range(OC):
        for y in range(OH):
            exp[(oc * OH + y) * WSO:(oc * OH + y) * WSO + OW] = gold[oc, y]
    return dict(fm=fm, flat=flat, obase=obase, nout=nout, ws=WS, wso=WSO,
                exp=exp, OH=OH, OW=OW, w32=w32, bias=list(map(int, bias)),
                npass=len(w32) // 9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", default="", help=".bit or .xsa to load via PYNQ")
    ap.add_argument("--ip", default="conv_core_axi_0", help="IP instance name in the overlay")
    ap.add_argument("--h", type=int, default=13)
    ap.add_argument("--w", type=int, default=13)
    ap.add_argument("--ic", type=int, default=4)
    ap.add_argument("--oc", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--pad", type=int, default=-1)
    ap.add_argument("--shift", type=int, default=2)
    ap.add_argument("--sim-only", action="store_true")
    args = ap.parse_args()

    pad = args.k // 2 if args.pad < 0 else args.pad
    L = make_layer(args.h, args.w, args.ic, args.oc, args.k, pad, args.shift)
    print(f"layer {args.ic}x{args.h}x{args.w} (pad {pad}) K{args.k} -> "
          f"{args.oc}x{L['OH']}x{L['OW']}  ws_in={L['ws']} ws_out={L['wso']} "
          f"obase={L['obase']} nout={L['nout']}")
    print(f"golden: max {L['exp'].max()}, mean {L['exp'].mean():.1f}")

    if args.sim_only:
        print("--sim-only: golden generated, no hardware touched")
        return 0

    from pynq import Overlay                      # imported only when running on the board
    ol = Overlay(args.overlay)
    core = getattr(ol, args.ip)

    ident = core.read(REG["ID"])
    if ident != ID_EXPECTED:
        print(f"BAD ID 0x{ident:08X} (expected 0x{ID_EXPECTED:08X}) -- wrong IP or overlay")
        return 1
    print("ID OK")

    for name, val in [("CFG_H", args.h), ("CFG_W", args.w), ("CFG_IC", args.ic),
                      ("CFG_OC", args.oc), ("CFG_K", args.k), ("CFG_PAD", pad),
                      ("CFG_SHIFT", args.shift), ("CFG_WS_IN", L["ws"]),
                      ("CFG_WS_OUT", L["wso"]), ("CFG_IN_BASE", 0),
                      ("CFG_OUT_BASE", L["obase"])]:
        core.write(REG[name], int(val))

    # ---- weights (runtime, no resynthesis needed) ----
    core.write(REG["WT_PTR"], 0)
    for wd in L["w32"]:
        core.write(REG["WT_DATA"], int(wd) & 0xFFFFFFFF)
    print(f"loaded {len(L['w32'])} weight words ({L['npass']} passes)")

    # ---- bias ----
    core.write(REG["BIAS_PTR"], 0)
    for bv in L["bias"]:
        core.write(REG["BIAS_DATA"], int(bv) & 0xFFFFFFFF)
    print(f"loaded {len(L['bias'])} bias words")

    core.write(REG["IN_PTR"], 0)
    for i in range(args.ic * args.h * L["ws"]):
        core.write(REG["IN_DATA"], int(L["flat"][i]) & 0xFF)
    print(f"streamed {args.ic * args.h * L['ws']} input bytes")

    core.write(REG["CONTROL"], 1)
    spins = 0
    while not ((core.read(REG["CONTROL"]) >> 1) & 1):
        spins += 1
        if spins > 10_000_000:
            print("TIMEOUT waiting for done")
            return 1
    cycles = core.read(REG["CYCLES"])
    print(f"cycles: {cycles:,}")

    got = np.array([core.read(OUT_BASE + L["obase"] + i) & 0xFF for i in range(L["nout"])])
    bad = int((got != L["exp"]).sum())
    print(f"mismatches {bad}/{L['nout']}  (out max {got.max()}, mean {got.mean():.1f})")
    if bad:
        i = int(np.argmax(got != L["exp"]))
        print(f"  first at {i}: got {got[i]} expected {L['exp'][i]}")
        print("  FAIL")
        return 1
    print("  PASS -- the board matches the golden model bit-for-bit")

    if cycles:
        # the layer's MAC count is OC*OH*OW*IC*K*K; report achieved throughput
        macs = args.oc * L["OH"] * L["OW"] * args.ic * args.k * args.k
        print(f"  {macs:,} MACs in {cycles:,} cycles = "
              f"{macs / max(cycles, 1):.2f} MAC/cycle, "
              f"{2 * macs / (cycles / 150e6) / 1e9:.2f} GOP/s if run at 150 MHz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
