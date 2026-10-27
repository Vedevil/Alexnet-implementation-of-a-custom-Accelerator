"""
sweep.py -- how much does the calibration choice matter?

The hardware gives exactly one knob per layer: an integer cfg_shift (plus an
int32 bias).  The natural question is whether the obvious choice is a good one.
This sweeps the activation percentile used to pick the shift and reports
accuracy / saturation / clipping for each, so the cfg_shift table can be chosen
on evidence rather than by eye.

  python3 sweep.py --dataset cifar10 --ntest 2000
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torchvision
import torchvision.transforms as T

import hwquant as H
from run_study import CHUNK, load, to_uint8_input

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "fmnist"])
    ap.add_argument("--weights", default="")
    ap.add_argument("--calib", type=int, default=1000)
    ap.add_argument("--ntest", type=int, default=2000)
    ap.add_argument("--pcts", default="95,99,99.9,99.99,100")
    args = ap.parse_args()

    torch.set_num_threads(2)
    weights = args.weights or os.path.join(HERE, f"weights_{args.dataset}.pt")
    model, meta, tr, te, ck = load(args.dataset, weights)
    ntest, ncal = min(args.ntest, len(te)), min(args.calib, len(tr))

    xs = torch.stack([te[i][0] for i in range(ntest)])
    ys = np.array([te[i][1] for i in range(ntest)])
    x_u8 = to_uint8_input(xs, meta)
    with torch.no_grad():
        fl = model(xs).numpy()
    f1, f5 = H.topk_acc(fl, ys, 1), H.topk_acc(fl, ys, 5)
    print(f"float32  top-1 {f1:.4f}  top-5 {f5:.4f}   ({ntest} test images)\n")
    del xs

    calib_x = torch.stack([tr[i][0] for i in range(ncal)])
    print(f"{'pct':>8s}{'top-1':>9s}{'top-5':>9s}{'d top-1':>9s}{'sat255 max':>12s}"
          f"{'sat0 mean':>11s}   shifts")
    rows = []
    for p in [float(v) for v in args.pcts.split(",")]:
        pct = min(p, 100.0)
        layers, _ = H.calibrate(model, calib_x, calib_n=ncal, pct=pct, verbose=False)
        lg = np.zeros((ntest, meta["ncls"]))
        sat_cnt = np.zeros(len(layers))
        tot_cnt = np.zeros(len(layers))
        for s in range(0, ntest, CHUNK):
            lg[s:s + CHUNK], tr_ = H.hw_forward_with_trace(layers, x_u8[s:s + CHUNK])
            for i in range(len(layers)):
                t = np.asarray(tr_[i])
                sat_cnt[i] += float((t == 255).sum())
                tot_cnt[i] += float(t.size)
        t1, t5 = H.topk_acc(lg, ys, 1), H.topk_acc(lg, ys, 5)
        sat2 = sat_cnt / np.maximum(tot_cnt, 1)
        shifts = ",".join(str(L.shift) for L in layers)
        print(f"{pct:8.2f}{t1:9.4f}{t5:9.4f}{t1-f1:+9.4f}{sat2.max():12.4%}"
              f"{sat2.mean():11.3%}   [{shifts}]")
        rows.append(dict(pct=pct, top1=t1, top5=t5, delta=t1 - f1,
                         sat255_max=float(sat2.max()), sat255_mean=float(sat2.mean()),
                         shifts=[L.shift for L in layers]))
    out = os.path.join(HERE, f"sweep_{args.dataset}.json")
    with open(out, "w") as fh:
        json.dump(dict(float_top1=f1, float_top5=f5, ntest=ntest, ncalib=ncal, rows=rows),
                  fh, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
