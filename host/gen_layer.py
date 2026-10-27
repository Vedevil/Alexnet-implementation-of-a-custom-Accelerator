#!/usr/bin/env python3
"""
gen_layer.py -- generate one convolution layer, run it through the synthesizable
top (conv_core_top + wt_rom + bias_rom) in Icarus Verilog, and compare every
output byte against an independent numpy model.

Three verification modes, all bit-exact:

    python3 host/gen_layer.py                     # bare top + ROM weight path
    python3 host/gen_layer.py --axi               # through the AXI4-Lite slave
    python3 host/gen_layer.py --ddr               # weights fetched over AXI4

Sizing: any H, W, IC, K with OC a multiple of 4 (the engine computes four
output channels per pass). Examples:

    python3 host/gen_layer.py --h 13 --w 13 --ic 4  --oc 8  --k 3
    python3 host/gen_layer.py --h 27 --w 27 --ic 8  --oc 16 --k 5
    python3 host/gen_layer.py --h 55 --w 55 --ic 48 --oc 8  --k 3   # AlexNet conv1 shape

Requirements: iverilog, vvp, numpy.

Model
-----
    acc[oc,y,x] = bias[oc] + sum_{ic,ky,kx} fm[ic, y+ky-pad, x+kx-pad] * W[oc,ic,ky,kx]
    out[oc,y,x] = clamp( (acc + 2^(shift-1)) >> shift , 0, 255 )

Cross-correlation (no kernel flip), zero padding, uint8 activations, int8 weights,
int32 bias and int32 accumulation, one power-of-two requantisation per layer.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
CORE = os.path.join(ROOT, "rtl", "core")
AXI = os.path.join(ROOT, "rtl", "axi")
TB = os.path.join(ROOT, "rtl", "tb")

CORE_SRCS = ["conv_core_top.v", "conv_layer_syn.v", "CNN_engine.v", "fm_bank_mem_syn.v",
             "acc_bank.v", "PE.v", "block_sum.v", "matrix_sum.v", "shift_register.v",
             "fm_bank.v"]
CONV_SRCS = {"conv_core_top.v", "conv_layer_syn.v", "CNN_engine.v", "fm_bank_mem_syn.v"}

# --------------------------------------------------------------------------- #
# Reference model
# --------------------------------------------------------------------------- #

def ws_for(w: int) -> int:
    """Row stride: the smallest stride >= w that is congruent to 1 modulo 6.

    This is the stride the feature-map banks require for conflict-free access.
    """
    ws = w
    while ws % 6 != 1:
        ws += 1
    return ws


def fast_golden(fm: np.ndarray, W: np.ndarray, bias: np.ndarray, pad: int) -> np.ndarray:
    """int32 accumulation, cross-correlation, zero padding. Shape (OC, OH, OW)."""
    IC, H, Wd = fm.shape
    OC, _, K, _ = W.shape
    OH, OW = H + 2 * pad - K + 1, Wd + 2 * pad - K + 1
    P = np.pad(fm.astype(np.int64), ((0, 0), (pad, pad), (pad, pad)))
    acc = np.zeros((OC, OH, OW), np.int64) + bias[:, None, None]
    for ky in range(K):
        for kx in range(K):
            acc += np.tensordot(W[:, :, ky, kx].astype(np.int64),
                                P[:, ky:ky + OH, kx:kx + OW], axes=([1], [0]))
    return acc


def requant(acc: np.ndarray, shift: int) -> np.ndarray:
    """Round-half-up by 2^shift, then saturate to uint8."""
    rnd = (1 << (shift - 1)) if shift else 0
    return np.clip((acc + rnd) >> shift, 0, 255)


def weight_stream(W: np.ndarray) -> list[int]:
    """Flatten (OC, IC, K, K) int8 into the byte order the DMAs emit.

    One pass is 36 bytes = four 3x3 kernels: output-channel group g, input
    channel ic, sub-kernel tile (ty, tx). Inside a pass the 36 slots are
    ordered row r = 5-k (the array rotates so that row 5 of the window is
    consumed first) and column c = 0..5, with the four quadrants interleaved
    column-wise. Taps outside the kernel are zero.
    """
    OC, IC, K, _ = W.shape
    NTD = (K + 2) // 3
    out: list[int] = []
    for g in range(OC // 4):
        for ic in range(IC):
            for ty in range(NTD):
                for tx in range(NTD):
                    for k in range(6):
                        r = 5 - k
                        ky3 = r % 3
                        bot = r >= 3
                        for c in range(6):
                            kx3 = c % 3
                            off = (2 if bot else 0) if c < 3 else (3 if bot else 1)
                            ky, kx = 3 * ty + ky3, 3 * tx + kx3
                            oc = g * 4 + off
                            out.append(int(W[oc, ic, ky, kx]) & 0xFF
                                       if (ky < K and kx < K) else 0)
    return out


def pad_image(fm: np.ndarray, ws: int, obase: int, nout: int) -> np.ndarray:
    """Flatten (IC, H, W) to the padded row-major image the loader expects."""
    IC, H, W = fm.shape
    flat = np.zeros(obase + nout + 16, np.int64)
    for c in range(IC):
        for y in range(H):
            flat[(c * H + y) * ws:(c * H + y) * ws + W] = fm[c, y]
    return flat


# --------------------------------------------------------------------------- #
# Build and run
# --------------------------------------------------------------------------- #

def pack_words(ddr_bytes: list[int]) -> list[int]:
    """36 bytes per pass -> one 288-bit word (byte j occupies bits [8j +: 8])."""
    assert len(ddr_bytes) % 36 == 0, len(ddr_bytes)
    words = []
    for p in range(len(ddr_bytes) // 36):
        w = 0
        for j in range(36):
            w |= (ddr_bytes[p * 36 + j] & 0xFF) << (8 * j)
        words.append(w)
    return words


def write_layer_files(outdir: str, fm, W, bias, pad, shift, ws, wso,
                      obase, nout, npass) -> None:
    os.makedirs(outdir, exist_ok=True)

    flat = pad_image(fm, ws, obase, nout)
    with open(os.path.join(outdir, "mv_fm.hex"), "w") as f:
        f.write("\n".join(f"{int(v) & 0xFF:02x}" for v in flat) + "\n")

    ddr_bytes = weight_stream(W)
    words = pack_words(ddr_bytes)
    assert len(words) == npass, f"pass count {len(words)} != expected {npass}"
    with open(os.path.join(outdir, "mv_w288.hex"), "w") as f:
        f.write("\n".join(f"{w:072x}" for w in words) + "\n")

    padded = ddr_bytes + [0] * ((-len(ddr_bytes)) % 4)
    w32 = [(padded[i] & 0xFF) | ((padded[i + 1] & 0xFF) << 8)
           | ((padded[i + 2] & 0xFF) << 16) | ((padded[i + 3] & 0xFF) << 24)
           for i in range(0, len(padded), 4)]
    with open(os.path.join(outdir, "mv_w32.hex"), "w") as f:
        f.write("\n".join(f"{w:08x}" for w in w32) + "\n")

    with open(os.path.join(outdir, "mv_b.hex"), "w") as f:
        f.write("\n".join(f"{int(v) & 0xFFFFFFFF:08x}" for v in bias) + "\n")


def build(top: str, mode: str, npass: int, dlat: int, axilat: int,
          ddrwords: int, outdir: str) -> list[str]:
    srcs = [os.path.join(TB, top)] + [os.path.join(CORE, s) for s in CORE_SRCS]
    if mode == "ddr":
        srcs += [os.path.join(AXI, s) for s in
                 ("wt_axi.v", "axi4_ram_slave.v", "bias_rom.v", "wt_rom.v")]
    elif mode == "axi":
        srcs += [os.path.join(AXI, s) for s in
                 ("conv_core_axi.v", "wt_ram.v", "bias_ram.v")]
    else:
        srcs += [os.path.join(AXI, s) for s in ("wt_rom.v", "bias_rom.v")]
    obj = os.path.join(outdir, "core.vvp")
    return ["iverilog", "-g2005", f"-DNPASS={npass}", f"-DDLAT={dlat}",
            f"-DAXILAT={axilat}", f"-DDDRWORDS={ddrwords}", "-o", obj, *srcs]


def parse(stdout: str, nout: int):
    cycles = writes = None
    got = np.full(nout, -1, np.int64)
    for line in stdout.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "CYCLES":
            cycles = int(t[1])
            if "OFM_WRITES" in t:
                writes = int(t[t.index("OFM_WRITES") + 1])
        elif t[0] == "Y" and len(t) >= 3:
            addr = int(t[1])
            if 0 <= addr < nout:
                got[addr] = 0 if t[2] == "x" else int(t[2])
        elif t[0] == "TIMEOUT":
            raise RuntimeError("simulation timed out")
    return cycles, writes, got


def main() -> int:
    ap = argparse.ArgumentParser(description="conv layer bit-exactness check")
    ap.add_argument("--h", type=int, default=13)
    ap.add_argument("--w", type=int, default=13)
    ap.add_argument("--ic", type=int, default=4)
    ap.add_argument("--oc", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--pad", type=int, default=-1, help="-1 means k//2")
    ap.add_argument("--shift", type=int, default=2)
    ap.add_argument("--dlat", type=int, default=2, help="weight memory latency")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--big", action="store_true", help="27x27, IC=8, OC=16, K=5")
    ap.add_argument("--axi", action="store_true", help="through the AXI4-Lite slave")
    ap.add_argument("--ddr", action="store_true", help="weights fetched over AXI4")
    ap.add_argument("--axilat", type=int, default=8, help="AXI4 read latency of the DDR model")
    ap.add_argument("--outdir", default="build", help="where the .hex files and .vvp go")
    ap.add_argument("--keep", action="store_true", help="keep intermediate files")
    args = ap.parse_args()

    if args.big:
        args.h = args.w = 27
        args.ic, args.oc, args.k = 8, 16, 5
    if args.oc % 4:
        print(f"OC must be a multiple of 4, got {args.oc}", file=sys.stderr)
        return 2
    pad = args.k // 2 if args.pad < 0 else args.pad

    H, W, IC, OC, K = args.h, args.w, args.ic, args.oc, args.k
    OH, OW = H + 2 * pad - K + 1, W + 2 * pad - K + 1
    WS, WSO = ws_for(W), ws_for(OW)
    obase = IC * H * WS
    nout = OC * OH * WSO
    npass = (OC // 4) * IC * ((K + 2) // 3) ** 2

    rng = np.random.default_rng(args.seed)
    fm = rng.integers(0, 256, (IC, H, W))
    Wt = rng.integers(-127, 128, (OC, IC, K, K))
    bias = rng.integers(-5000, 5001, OC)

    gold = requant(fast_golden(fm, Wt, bias, pad), args.shift)

    print(f"layer   {IC} x {H} x {W}  (pad {pad})  K{K}  ->  {OC} x {OH} x {OW}"
          f"   shift {args.shift}")
    print(f"layout  ws_in {WS}  ws_out {WSO}  obase {obase}  nout {nout}  passes {npass}")

    outdir = os.path.join(ROOT, args.outdir) if not os.path.isabs(args.outdir) else args.outdir
    write_layer_files(outdir, fm, Wt, bias, pad, args.shift, WS, WSO, obase, nout, npass)

    mode = "ddr" if args.ddr else ("axi" if args.axi else "top")
    top = {"ddr": "tb_wt_axi.v", "axi": "tb_conv_core_axi.v"}.get(mode, "tb_conv_core_top.v")
    ddrwords = max(4096, len(weight_stream(Wt)) // 4 + 64)
    cmd = build(top, mode, npass, args.dlat, args.axilat, ddrwords, outdir)

    r = subprocess.run(cmd, capture_output=True, text=True, cwd=outdir)
    if r.returncode != 0:
        print("COMPILE FAILED\n" + r.stderr[-4000:], file=sys.stderr)
        return 1

    r = subprocess.run(
        ["vvp", "core.vvp",
         f"+h={H}", f"+w={W}", f"+ic={IC}", f"+oc={OC}", f"+pad={pad}", f"+k={K}",
         f"+shift={args.shift}", f"+wsin={WS}", f"+wsout={WSO}",
         f"+obase={obase}", f"+nout={nout}", f"+passes={npass}"],
        capture_output=True, text=True, cwd=outdir, timeout=7200)

    try:
        cycles, writes, got = parse(r.stdout, nout)
    except RuntimeError as e:
        print(f"FAIL: {e}\n" + r.stdout[-2000:], file=sys.stderr)
        return 1
    if cycles is None:
        print("FAIL: no result from the simulation\n"
              + r.stdout[-3000:] + r.stderr[-2000:], file=sys.stderr)
        return 1

    exp = np.zeros(nout, np.int64)
    for oc in range(OC):
        for y in range(OH):
            exp[(oc * OH + y) * WSO:(oc * OH + y) * WSO + OW] = gold[oc, y]

    bad = int((got != exp).sum())
    print(f"cycles  {cycles:,}" + (f"   ofm_writes {writes:,}" if writes else ""))
    print(f"output  {int(got.max())} max, {got[got >= 0].mean():.1f} mean, "
          f"{int((exp == 255).sum())} saturated")
    print(f"check   {nout - bad}/{nout} bytes match")
    if bad:
        first = int(np.argmax(got != exp))
        print(f"        first mismatch at {first}: got {got[first]}, expected {exp[first]}")
        print("FAIL")
        return 1

    label = {"ddr": "conv_core_top + wt_axi + AXI4 DDR model",
             "axi": "conv_core_axi (AXI4-Lite register map, byte-stream load, "
                    "start/done, output readback)",
             "top": "conv_core_top + wt_rom + bias_rom"}[mode]
    print(f"PASS    {label} is bit-exact")
    if not args.keep:
        for name in ("mv_fm.hex", "mv_w288.hex", "mv_w32.hex", "mv_b.hex", "core.vvp"):
            p = os.path.join(outdir, name)
            if os.path.exists(p):
                os.remove(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
