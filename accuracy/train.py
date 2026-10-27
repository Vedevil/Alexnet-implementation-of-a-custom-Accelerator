"""
train.py -- train the float reference model the quantised model is compared against.

  python3 train.py --epochs 20 --subset 20000        # quick, ~10-15 min on 2 CPU cores
  python3 train.py --epochs 40                        # full 50k
  python3 train.py --dataset fmnist                   # Fashion-MNIST fallback

The float model is the "gold" model: quantisation accuracy is measured as the
delta from ITS accuracy, not from some paper's number.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

from hwquant import SmallAlexNet

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def get_loaders(dataset: str, subset: int, bs: int = 128, workers: int = 2):
    if dataset == "cifar10":
        ds_cls, nch, size, ncls = torchvision.datasets.CIFAR10, 3, 32, 10
        # IMPORTANT: train in the hardware's numeric domain -- raw uint8 pixel
        # range 0..255, no per-channel normalisation. Otherwise the float model
        # and the integer model compute different functions and the accuracy
        # delta would measure preprocessing, not quantisation.
        mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        tf_tr = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(),
                           T.Lambda(lambda t: t * 255.0)])
        tf_te = T.Compose([T.ToTensor(), T.Lambda(lambda t: t * 255.0)])
    elif dataset == "fmnist":
        ds_cls, nch, size, ncls = torchvision.datasets.FashionMNIST, 1, 28, 10
        mean, std = (0.0,), (1.0,)          # see the note above
        tf_tr = T.Compose([T.RandomCrop(28, padding=2), T.ToTensor(),
                           T.Lambda(lambda t: t * 255.0)])
        tf_te = T.Compose([T.ToTensor(), T.Lambda(lambda t: t * 255.0)])
    else:
        raise SystemExit(f"unknown dataset {dataset}")

    tr = ds_cls(DATA, train=True, download=True, transform=tf_tr)
    te = ds_cls(DATA, train=False, download=True, transform=tf_te)
    if subset and subset < len(tr):
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(tr), generator=g)[:subset].tolist()
        tr = torch.utils.data.Subset(tr, idx)
    tl = torch.utils.data.DataLoader(tr, batch_size=bs, shuffle=True, num_workers=workers,
                                     drop_last=True, persistent_workers=workers > 0)
    vl = torch.utils.data.DataLoader(te, batch_size=256, shuffle=False, num_workers=workers)
    return tl, vl, dict(nch=nch, size=size, ncls=ncls, mean=mean, std=std,
                        ntrain=len(tr), ntest=len(te))


@torch.no_grad()
def evaluate(model, loader, nch, size):
    model.eval()
    correct = tot = 0
    for x, y in loader:
        correct += (model(x).argmax(1) == y).sum().item()
        tot += y.numel()
    return correct / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "fmnist"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--subset", type=int, default=20000, help="0 = all training images")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(0)
    tl, vl, meta = get_loaders(args.dataset, args.subset, args.bs)
    print(f"{args.dataset}: train={meta['ntrain']} test={meta['ntest']} "
          f"nch={meta['nch']} size={meta['size']}", flush=True)

    out = args.out or os.path.join(HERE, f"weights_{args.dataset}.pt")
    model = SmallAlexNet(ncls=meta["ncls"], in_size=meta["size"])
    # 1-channel input for Fashion-MNIST: keep the same architecture, just a 1-channel stem
    if meta["nch"] == 1:
        model.features[0] = nn.Conv2d(1, 32, 3, padding=1, bias=False)

    nparam = sum(p.numel() for p in model.parameters())
    print(f"parameters: {nparam:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * len(tl), pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = 0.0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        run = n = 0
        for x, y in tl:
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * y.numel()
            n += y.numel()
        acc = evaluate(model, vl, meta["nch"], meta["size"])
        best = max(best, acc)
        print(f"epoch {ep+1:2d}/{args.epochs}  loss {run/n:.4f}  test top-1 {acc:.4f}  "
              f"best {best:.4f}  [{time.time()-t0:.0f}s]", flush=True)
        torch.save({"sd": model.state_dict(), "acc": acc, "meta": meta, "epoch": ep + 1}, out)

    print(f"saved {out}  (best test top-1 {best:.4f})")
    with open(os.path.join(HERE, f"train_{args.dataset}.json"), "w") as fh:
        json.dump(dict(best=best, epochs=args.epochs, nparam=nparam, **{
            k: v for k, v in meta.items() if isinstance(v, (int, float, str))}), fh, indent=1)


if __name__ == "__main__":
    main()
