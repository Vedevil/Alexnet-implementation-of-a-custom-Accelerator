"""
hwquant.py -- bit-exact software model of the AlexNet accelerator's arithmetic,
               plus the calibration that produces the hardware's per-layer
               cfg_shift / int8 weights / int32 bias.

Why this file matters: an accuracy number is only meaningful if the software
model computes *exactly* what the RTL computes. The RTL's datapath is:

  PE            pe_acc = $signed({1'b0, data}) * $signed(weight[7:0])
                  -> activation is UNSIGNED uint8, weight is SIGNED int8
  block_sum     9-tap sums, 20-bit signed  (max |sum| = 9*255*127 = 291,465 < 2^19)
  accumulate    across input channels / 3x3 sub-kernels, 32-bit
  requantise    y = (acc + bias + (1 <<< (shift-1))) >>> shift
  output        ReLU + saturate:  y < 0 -> 0,  y > 255 -> 255   (uint8)
  pool          max over uint8  -> exact, no extra error
  last FC       raw int32 logits, no shift

Critically the hardware has NO multiplier in the requantisation path -- only a
power-of-two right shift (cfg_shift) plus an additive bias. So every layer's
scale is constrained to

      scale[l] = da_in * dw / da_out = 2^-shift[l]

with `shift` a non-negative integer. That is the constraint this model enforces,
and it is where quantisation accuracy is actually lost or won.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
#  float network (AlexNet-style: conv/pool stack + 3 FC, K=3 and K=5 as in RTL)
# --------------------------------------------------------------------------- #
class SmallAlexNet(nn.Module):
    """CIFAR-10 sized AlexNet-alike. Layer kinds mirror what conv_layer.v supports:
       KxK stride-1 convs (K = 3 and 5), max-pool, and FC as a 1x1 conv/MAC chain."""

    def __init__(self, ncls=10, width=(32, 64, 128), fcs=(256, 256), in_size=32):
        super().__init__()
        self.in_size = in_size
        flat_dim = width[2] * (in_size // 8) ** 2      # three 2x2 pools
        c1, c2, c3 = width
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1, bias=False), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 5, padding=2, bias=False), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1, bias=False), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, fcs[0]), nn.ReLU(inplace=True),
            nn.Linear(fcs[0], fcs[1]), nn.ReLU(inplace=True),
            nn.Linear(fcs[1], ncls),
        )

    def forward(self, x):
        x = self.features(x)
        return self.fc(torch.flatten(x, 1))


# --------------------------------------------------------------------------- #
#  one quantised layer description
# --------------------------------------------------------------------------- #
@dataclass
class QLayer:
    name: str
    kind: str                    # 'conv' | 'fc'
    w_q: np.ndarray              # int8, same layout as the torch weight
    b_q: np.ndarray              # int32
    shift: int                   # cfg_shift
    da_in: float                 # activation step of the INPUT of this layer
    dw: float                    # weight step
    da_out: float                # activation step of the OUTPUT (= da_in*dw*2^shift)
    relu: bool = True
    stats: dict = field(default_factory=dict)

    fit: bool = True             # False = the layer's range cannot fit uint8 at this shift

    def describe(self):
        return (f"{self.name:6s} shift={self.shift:2d}  dw={self.dw:.3e}  "
                f"da_in={self.da_in:.3e}  da_out={self.da_out:.3e}  "
                f"wmax={self.stats.get('wmax', float('nan')):.4f}  "
                f"clip={self.stats.get('wclip', 0):.2%}")


# --------------------------------------------------------------------------- #
#  bit-exact primitives
# --------------------------------------------------------------------------- #
def _requant(acc: np.ndarray, b_q: np.ndarray, shift: int, relu: bool) -> np.ndarray:
    """y = (acc + bias + round) >>> shift, then ReLU + saturate to uint8.

    Matches conv_layer_syn.v:
        d1_v32 = d1_acc + bias_data + ((cfg_shift==0) ? 0 : (1 <<< (cfg_shift-1)))
        d1_s   = d1_v32 >>> cfg_shift
        ofm    = d1_s < 0 ? 0 : d1_s > 255 ? 255 : d1_s[7:0]
    """
    b = b_q.astype(np.int64)
    if acc.ndim > 2:                      # (N,O,H,W) -- bias lands on the channel axis
        b = b.reshape((1, -1) + (1,) * (acc.ndim - 2))
    v = acc.astype(np.int64) + b
    if shift > 0:
        v = v + (1 << (shift - 1))          # rounding half up
        v = v >> shift                      # arithmetic shift (floor)
    if not relu:
        return v.astype(np.int32)           # raw int32 logits
    return np.clip(v, 0, 255).astype(np.uint8)


def _conv_hw(a: np.ndarray, w_q: np.ndarray, b_q: np.ndarray, shift: int,
             stride: int = 1, pad: int = 0, relu: bool = True) -> np.ndarray:
    """a: uint8 (N,C,H,W); w_q: int8 (O,C,kh,kw). Integer conv, exact in float64."""
    a64 = torch.from_numpy(a.astype(np.float64))
    w64 = torch.from_numpy(w_q.astype(np.float64))
    acc = F.conv2d(a64, w64, None, stride=stride, padding=pad).numpy()   # exact
    return _requant(np.rint(acc), b_q, shift, relu)                      # acc is integral


def _fc_hw(a: np.ndarray, w_q: np.ndarray, b_q: np.ndarray, shift: int,
           relu: bool = True) -> np.ndarray:
    acc = torch.from_numpy(a.astype(np.float64)) @ torch.from_numpy(w_q.astype(np.float64)).T
    return _requant(np.rint(acc.numpy()), b_q, shift, relu)


def _pool_hw(a: np.ndarray, k: int = 2) -> np.ndarray:
    """max_pool on uint8 -- identical to the float op, so no extra error."""
    n, c, h, w = a.shape
    h2, w2 = h // k * k, w // k * k          # crop the odd row/column, as max_pool2d does
    a = a[:, :, :h2, :w2]
    out = a.reshape(n, c, h2 // k, k, w2 // k, k)
    return out.max(axis=(3, 5)).astype(np.uint8)


# --------------------------------------------------------------------------- #
#  calibration: float model -> hardware (int8 weights, int32 bias, cfg_shift)
# --------------------------------------------------------------------------- #
def _pick_shift(da_in: float, dw: float, act_max: float, max_shift: int = 30) -> int:
    """Choose the integer shift so that da_out = da_in*dw*2^shift lands the
    calibrated activation range on [0,255].  This is the ONLY free parameter the
    hardware gives us, so the choice is what the study is about."""
    if act_max <= 0:
        return 0
    # ideal output step is act_max/255; the hardware can only deliver
    #   da_out = da_in*dw*2^shift   ->   2^shift = (act_max/255) / (da_in*dw)
    # Round UP: too small a shift clips the top of the range (catastrophic),
    # too large a shift only wastes codes. With only power-of-two steps there is
    # no way to have both, so guarantee range and spend resolution on it.
    want = act_max / 255.0
    s = math.log2(max(want / max(da_in * dw, 1e-30), 1e-30))
    return int(np.clip(math.ceil(s - 1e-9), 0, max_shift))


def calibrate(model: SmallAlexNet, calib_x: torch.Tensor, calib_n: int = 2000,
              pct: float = 99.9, verbose: bool = True) -> tuple[list[QLayer], float]:
    """Collect float activations on a calibration set, then fit int8 weights,
    int32 bias and a per-layer power-of-two shift.  Returns (layers, input step)."""
    model.eval()
    acts: list[np.ndarray] = []
    catches: list[torch.Tensor] = []

    def hook(_m, _i, o):
        catches.append(o.detach())

    handles = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            handles.append(m.register_forward_hook(hook))

    with torch.no_grad():
        for i in range(0, min(calib_n, len(calib_x)), 250):
            catches.clear()
            model(calib_x[i:i + 250])
            if not acts:
                acts = [[] for _ in catches]
            for j, c in enumerate(catches):
                acts[j].append(c.cpu())
    for h in handles:
        h.remove()
    flat_acts = [torch.cat(a).numpy() for a in acts]

    layers: list[QLayer] = []
    da_in = 1.0                      # CIFAR pixels are uint8: one LSB = 1.0
    idx = 0
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    fcs = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(flat_acts) == len(convs) + len(fcs)
    names = ["conv1", "conv2", "conv3", "fc1", "fc2", "fc3"]
    assert len(names) == len(convs) + len(fcs), "network shape changed: update names"

    for bi, block in enumerate([("conv", m) for m in convs] + [("fc", m) for m in fcs]):
        kind, m = block
        act = flat_acts[idx]
        w = m.weight.detach().cpu().numpy().astype(np.float64)
        b = (m.bias.detach().cpu().numpy().astype(np.float64)
             if m.bias is not None else np.zeros(w.shape[0]))
        last = (bi == len(convs) + len(fcs) - 1)
        relu = not last

        wmax = float(np.abs(w).max())
        dw = wmax / 127.0 if wmax > 0 else 1.0
        w_q = np.clip(np.rint(w / dw), -127, 127).astype(np.int8)
        wclip = float(np.mean(np.abs(np.rint(w / dw)) > 127))

        act_max = float(np.percentile(act, pct)) if relu else float(np.abs(act).max())
        shift = _pick_shift(da_in, dw, act_max)
        da_out = da_in * dw * (2.0 ** shift) if relu else 1.0

        scale = da_in * dw
        b_raw = np.rint(b / scale) if scale > 0 else np.zeros_like(b)
        ovf = float(np.mean(np.abs(b_raw) > 2**31 - 1))       # int32 bias in the RTL
        if ovf > 0:
            print(f"  WARNING {names[bi]}: {ovf:.1%} of bias values overflow int32 "
                  f"(scale={scale:.3e}) -- this layer cannot be configured as-is")
        b_q = np.clip(b_raw, -2**31 + 1, 2**31 - 1).astype(np.int32)

        shift_fit = relu and (act_max / 255.0) >= (da_in * dw * (2.0 ** shift))
        layers.append(QLayer(name=names[bi], kind=kind, w_q=w_q, b_q=b_q, shift=shift, fit=shift_fit,
                             da_in=da_in, dw=dw, da_out=da_out, relu=relu,
                             stats=dict(wmax=wmax, wclip=wclip, act_max=act_max,
                                        act_pct=pct, bias_ovf=ovf, fit=shift_fit)))
        if verbose:
            print("  " + layers[-1].describe())
        da_in = da_out
        idx += 1
    return layers, 1.0


# --------------------------------------------------------------------------- #
#  bit-exact forward pass
# --------------------------------------------------------------------------- #
def hw_forward(layers: list[QLayer], x_u8: np.ndarray) -> np.ndarray:
    """x_u8: uint8 (N,3,32,32) or (N,1,28,28). Returns int32 logits (last layer raw)."""
    a = x_u8
    conv_i = 0
    for L in layers:
        if L.kind == "conv":
            k = L.w_q.shape[2]
            a = _conv_hw(a, L.w_q, L.b_q, L.shift, stride=1, pad=k // 2, relu=L.relu)
            conv_i += 1
            if conv_i in (1, 2, 3):                 # max-pool after each conv, as in the float net
                a = _pool_hw(a, 2)
        else:
            flat = a.reshape(a.shape[0], -1).astype(np.uint8)
            a = _fc_hw(flat, L.w_q, L.b_q, L.shift, relu=L.relu)
    return a


def hw_forward_with_trace(layers, x_u8):
    """Same as hw_forward but returns (logits, [activation tensors after each layer])."""
    a = x_u8
    trace = []
    conv_i = 0
    for L in layers:
        if L.kind == "conv":
            k = L.w_q.shape[2]
            a = _conv_hw(a, L.w_q, L.b_q, L.shift, stride=1, pad=k // 2, relu=L.relu)
            conv_i += 1
            if conv_i in (1, 2, 3):
                a = _pool_hw(a, 2)
        else:
            flat = a.reshape(a.shape[0], -1).astype(np.uint8)
            a = _fc_hw(flat, L.w_q, L.b_q, L.shift, relu=L.relu)
        trace.append(a)
    return a, trace


# --------------------------------------------------------------------------- #
#  metric helpers
# --------------------------------------------------------------------------- #
def topk_acc(logits: np.ndarray, y: np.ndarray, k: int = 1) -> float:
    if k == 1:
        return float((logits.argmax(1) == y).mean())
    idx = np.argsort(-logits, axis=1)[:, :k]
    return float((idx == y[:, None]).any(1).mean())


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    ref = ref.astype(np.float64).ravel()
    err = ref - test.astype(np.float64).ravel()
    p_sig = float((ref ** 2).sum())
    p_err = float((err ** 2).sum())
    if p_err <= 0:
        return float("inf")
    return 10.0 * math.log10(p_sig / p_err)
