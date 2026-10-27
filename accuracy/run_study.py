"""
run_study.py -- the accuracy study: float32 reference vs the accelerator's exact
                integer arithmetic (int8 weights, uint8 activations, int32 bias,
                power-of-two per-layer requantisation).

  python3 run_study.py --dataset cifar10

Memory-lean: activations are streamed in chunks, only scalar statistics are kept,
so this runs on a 2 GB machine.

Reports, all measured (nothing hard-coded):
  * top-1 / top-5 of the float model
  * top-1 / top-5 of the hardware-exact integer model
  * the delta, and how many images changed prediction
  * per-layer SNR of the requantised activations vs the float ones
  * per-layer saturation (fraction pinned at 0 / at 255)
  * per-layer weight clipping and bias overflow
  * the exact cfg_shift / scales a bitstream would need
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

import hwquant as H

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CHUNK = 125          # small enough to keep peak RSS under ~500 MB


def load(dataset, weights):
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = H.SmallAlexNet(ncls=meta["ncls"], in_size=meta["size"])
    if meta["nch"] == 1:
        import torch.nn as nn
        model.features[0] = nn.Conv2d(1, 32, 3, padding=1, bias=False)
    model.load_state_dict(ck["sd"])
    model.eval()
    ds_cls = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.FashionMNIST
    # must match train.py exactly: raw uint8 domain (0..255), no normalisation
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda t: t * 255.0)])
    tr = ds_cls(DATA, train=True, download=True, transform=tf)
    te = ds_cls(DATA, train=False, download=True, transform=tf)
    return model, meta, tr, te, ck


def to_uint8_input(x_norm, meta):
    """Undo the normalisation so the network sees original 8-bit pixels, which is
    what the hardware gets (uint8 activation with step da = 1)."""
    mean = torch.tensor(meta["mean"]).view(1, -1, 1, 1)
    std = torch.tensor(meta["std"]).view(1, -1, 1, 1)
    x = x_norm * std + mean
    if float(x.max()) <= 1.5:          # data still in 0..1 -> scale to the uint8 domain
        x = x * 255.0
    return x.clamp(0, 255).round().to(torch.uint8).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "fmnist"])
    ap.add_argument("--weights", default="")
    ap.add_argument("--calib", type=int, default=1500)
    ap.add_argument("--ntest", type=int, default=10000)
    ap.add_argument("--pct", type=float, default=99.9)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(0)
    weights = args.weights or os.path.join(HERE, f"weights_{args.dataset}.pt")
    model, meta, tr, te, ck = load(args.dataset, weights)
    print(f"loaded {weights}  (trained to epoch {ck.get('epoch')}, "
          f"top-1 at save {ck.get('acc'):.4f})", flush=True)

    ntest = min(args.ntest, len(te))
    ncal = min(args.calib, len(tr))

    # ---------------- float reference (chunked) ---------------------------- #
    fl_logits = np.zeros((ntest, meta["ncls"]), np.float32)
    ys = np.zeros(ntest, np.int64)
    with torch.no_grad():
        for s in range(0, ntest, CHUNK):
            xb = torch.stack([te[i][0] for i in range(s, min(s + CHUNK, ntest))])
            ys[s:s + len(xb)] = [te[i][1] for i in range(s, min(s + CHUNK, ntest))]
            fl_logits[s:s + len(xb)] = model(xb).numpy()
    fl_top1, fl_top5 = H.topk_acc(fl_logits, ys, 1), H.topk_acc(fl_logits, ys, 5)
    print(f"\nfloat32        top-1 {fl_top1:.4f}   top-5 {fl_top5:.4f}", flush=True)

    # ---------------- calibration ------------------------------------------ #
    calib_x = torch.stack([tr[i][0] for i in range(ncal)])
    print(f"\ncalibrating on {ncal} images, activation percentile {args.pct}:", flush=True)
    layers, _ = H.calibrate(model, calib_x, calib_n=ncal, pct=args.pct)
    del calib_x

    # ---------------- hardware-exact model (chunked) ------------------------ #
    mods = [m for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    hw_logits = np.zeros((ntest, meta["ncls"]), np.float64)
    sig = np.zeros(len(mods))
    err = np.zeros(len(mods))
    sat0 = np.zeros(len(mods))
    sat255 = np.zeros(len(mods))
    cnt = np.zeros(len(mods))
    float_cap: list = []
    hooks = [m.register_forward_hook((lambda i: lambda _m, _in, out: float_cap.append((i, out)))(i))
             for i, m in enumerate(mods)]

    with torch.no_grad():
        for s in range(0, ntest, CHUNK):
            idx = list(range(s, min(s + CHUNK, ntest)))
            xb = torch.stack([te[i][0] for i in idx])
            float_cap.clear()
            model(xb)
            fmap = dict(float_cap)
            hw_logits[s:s + len(idx)], trace = H.hw_forward_with_trace(
                layers, to_uint8_input(xb, meta))
            for i, L in enumerate(layers):
                t = np.asarray(trace[i])
                if L.relu:
                    sat0[i] += float((t == 0).sum()); sat255[i] += float((t == 255).sum())
                cnt[i] += t.size
                deq = t.astype(np.float64) * (L.da_out if L.relu else 1.0)
                fa = fmap[i].numpy().astype(np.float64)
                if not L.relu:
                    # last layer emits raw int32 logits: no activation scale exists,
                    # so fit the best scalar before measuring SNR (otherwise the
                    # comparison is meaningless)
                    d0 = t.astype(np.float64).ravel()
                    f0 = fa.ravel()
                    sc = float((f0 * d0).sum() / max((d0 * d0).sum(), 1e-30))
                    deq = t.astype(np.float64) * sc
                if fa.ndim == 4:                       # conv output -> same ReLU + pool the hw does
                    fa = np.maximum(fa, 0.0)
                    fa = F.max_pool2d(torch.from_numpy(fa), 2).numpy()
                m = min(deq.size, fa.size)
                d, f = deq.ravel()[:m], fa.ravel()[:m]
                sig[i] += float((f * f).sum()); err[i] += float(((f - d) ** 2).sum())
            del trace, fmap, float_cap[:]
    for h in hooks:
        h.remove()

    hw_top1, hw_top5 = H.topk_acc(hw_logits, ys, 1), H.topk_acc(hw_logits, ys, 5)
    changed = int((fl_logits.argmax(1) != hw_logits.argmax(1)).sum())
    print(f"int8 hardware  top-1 {hw_top1:.4f}   top-5 {hw_top5:.4f}")
    print(f"delta          top-1 {hw_top1-fl_top1:+.4f}   top-5 {hw_top5-fl_top5:+.4f}   "
          f"({changed}/{ntest} = {100*changed/ntest:.1f}% of images changed prediction)")

    # ---------------- per layer -------------------------------------------- #
    print(f"\n{'layer':7s}{'shift':>6s}{'w_clip':>8s}{'sat0':>8s}{'sat255':>8s}{'SNR dB':>8s}"
          f"{'  da_out':>12s}  note")
    per_layer = []
    for i, L in enumerate(layers):
        snr = 10 * np.log10(sig[i] / err[i]) if err[i] > 0 else float("inf")
        s0 = sat0[i] / cnt[i] if cnt[i] else float("nan")
        s2 = sat255[i] / cnt[i] if cnt[i] else float("nan")
        note = "BIAS OVERFLOW" if L.stats.get("bias_ovf", 0) > 0 else ""
        print(f"{L.name:7s}{L.shift:6d}{L.stats['wclip']:8.2%}{s0:8.3%}{s2:8.3%}{snr:8.2f}"
              f"{L.da_out:12.3e}  {note}")
        per_layer.append(dict(name=L.name, shift=L.shift, da_in=L.da_in, dw=L.dw,
                              da_out=L.da_out, wmax=L.stats["wmax"], w_clip=L.stats["wclip"],
                              sat0=s0, sat255=s2, snr_db=snr, act_max=L.stats["act_max"],
                              bias_ovf=L.stats.get("bias_ovf", 0)))

    res = dict(dataset=args.dataset, tag=args.tag, ntest=ntest, ncalib=ncal, calib_pct=args.pct,
               float_top1=fl_top1, float_top5=fl_top5, hw_top1=hw_top1, hw_top5=hw_top5,
               delta_top1=hw_top1 - fl_top1, delta_top5=hw_top5 - fl_top5,
               changed=changed, changed_frac=changed / ntest,
               nparam=int(sum(p.numel() for p in model.parameters())), layers=per_layer)
    name = f"results_{args.dataset}{('_' + args.tag) if args.tag else ''}.json"
    out = os.path.join(HERE, name)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nwrote {out}")
    return res


if __name__ == "__main__":
    main()
