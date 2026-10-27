# Accuracy study — what the accelerator's arithmetic actually costs

The RTL is verified *correct* — every layer is bit-exact against a NumPy model (see
[`../docs/VALIDATION.md`](../docs/VALIDATION.md)). That proves the hardware computes what the
model says; it says nothing about whether the **8-bit arithmetic** preserves classification
accuracy. This folder answers that.

Nothing here needs the FPGA. It is a software study that mirrors the RTL's arithmetic exactly,
so the numbers transfer.

## 1. What "accuracy" means here, and what it does not

| | status |
|---|---|
| **Implementation correctness** — does the RTL compute the reference model? | proven: 0 mismatches on every layer under Icarus Verilog |
| **Quantisation accuracy** — how much accuracy does int8 + power-of-two requantisation cost? | the subject of this study |
| **Absolute ImageNet accuracy of the design** | not measurable here: no board run, and the regression stimuli use random weights |
| **Accuracy of the RTL running real weights** | same blocker; the closest available proof is *software int8 == RTL arithmetic*, which is what this study establishes |

So the claim this supports is: *"the datapath loses X % top-1 relative to float32, measured with a
bit-exact model of the RTL's arithmetic."* That is the honest, defensible claim.

## 2. The arithmetic being modelled

Straight from the RTL, not from a published model:

| RTL | behaviour | modelled in `hwquant.py` |
|---|---|---|
| `PE`: `$signed({1'b0,data}) * $signed(weight[7:0])` | activation **unsigned** uint8, weight **signed** int8 | `_conv_hw` / `_fc_hw` on integer tensors |
| `block_sum` 9-tap sums | 20-bit signed; bound 9·255·127 = **291,465** < 2¹⁹ | asserted in the self-test |
| accumulator | 32-bit | int64 in software, then exact |
| `d1_v32 = acc + bias + (1<<<shift-1)`, `>> shift` | **power-of-two** scale only, int32 bias | `_requant` |
| `ofm = s<0 ? 0 : s>255 ? 255 : s` | ReLU + saturate to uint8 | `_requant` |
| `max_pool` on uint8 | exact, no extra error | `_pool_hw` |
| last FC | raw int32 logits, no shift | `relu=False` |

The critical constraint is that there is **no multiplier in the requantisation path** — only an
integer shift. So every layer obeys

```
da_out = da_in * dw * 2^shift ,        shift ∈ ℤ≥0
```

which means each layer's scale can only move in factors of two. That, not the 8 bits, is what
usually costs accuracy — and it is exactly what this study measures.

## 3. Setup

* **Dataset:** CIFAR-10 (Fashion-MNIST included as a second, faster check).
* **Network:** AlexNet-style — 3 conv layers with **K = 3 and K = 5** (both supported by
  `conv_layer.v`), each followed by 2×2 max-pool, then **three FC layers** ending in 10 raw
  logits. ≈0.72 M parameters.
* **Float reference is trained in the hardware's numeric domain** — raw 0…255 pixel values, no
  per-channel normalisation. This matters: if the float model sees normalised inputs and the
  hardware sees raw bytes, the two compute *different functions* and the "accuracy loss" would
  really be a preprocessing mismatch. This was a real bug caught during development.
* **Calibration:** 1,000–1,500 training images, per-layer activation percentile, weights →
  int8 per tensor (`|w|/127`), bias → int32, shift chosen per layer.

## 4. Results

### CIFAR-10 (10,000 test images, 1,500 calibration images)

| | top-1 | top-5 |
|---|---|---|
| float32 reference | **78.46 %** | 98.30 % |
| hardware arithmetic (int8 weights, uint8 activations, int32 bias, 2^k requantisation) | **78.58 %** | 98.21 % |
| **delta** | **+0.12 pp** | −0.09 pp |

3.2 % of images (324/10,000) changed predicted class; the net effect is zero.
Binomial 95 % CI on 10,000 images is **±0.81 pp**, so the honest statement is
*no measurable accuracy loss* — not "+0.12 % is better".

### Fashion-MNIST (10,000 test images) — second, independent check

| | top-1 | top-5 |
|---|---|---|
| float32 | 89.50 % | 99.75 % |
| hardware arithmetic | 89.47 % | 99.73 % |
| **delta** | **−0.03 pp** | −0.02 pp |

### Per layer, CIFAR-10

| layer | cfg_shift | w clip | sat @0 | sat @255 | SNR (dB) | da_out |
|---|---|---|---|---|---|---|
| conv1 | 7 | 0.00% | 65.52% | 0.116% | 18.0 | 6.241e-01 |
| conv2 | 7 | 0.00% | 77.48% | 0.070% | 17.6 | 5.949e-01 |
| conv3 | 8 | 0.00% | 83.93% | 0.012% | 16.9 | 6.087e-01 |
| fc1 | 9 | 0.00% | 92.94% | 0.020% | 19.3 | 1.236e+00 |
| fc2 | 7 | 0.00% | 95.43% | 0.002% | 19.7 | 4.689e-01 |
| fc3 | 7 | 0.00% | 0.00% | 0.000% | 20.3 | 1.000e+00 |

`sat @0` is just post-ReLU zeros (healthy). `sat @255` is real clipping and stays below 0.12 %.
No layer clips a single weight (`|w|/127` scaling guarantees ±127), and no bias overflows int32 —
i.e. this configuration is directly loadable into the RTL's `bias` ROM and `cfg_shift` register.

### How much the one knob matters — calibration percentile sweep

The hardware gives exactly one degree of freedom per layer: an integer `cfg_shift`. Choosing it
by a percentile of the calibration activations:

**CIFAR-10**

| calib percentile | top-1 | top-5 | Δ top-1 | max sat@255 | shifts |
|---|---|---|---|---|---|
| 95.00 | 0.1003 | 0.5200 | -0.6813 | 11.465% | [5,7,5,11,0,17] |
| 99.00 | 0.7730 | 0.9797 | -0.0087 | 1.667% | [6,7,7,10,6,9] |
| 99.90 | 0.7847 | 0.9820 | +0.0030 | 0.118% | [7,7,8,9,7,7] |
| 99.99 | 0.7833 | 0.9827 | +0.0017 | 0.020% | [8,7,7,10,6,7] |
| 100.00 | 0.7820 | 0.9820 | +0.0003 | 0.000% | [8,8,8,9,6,6] |

**Fashion-MNIST**

| calib percentile | top-1 | top-5 | Δ top-1 | max sat@255 | shifts |
|---|---|---|---|---|---|
| 95.00 | 0.8820 | 0.9973 | -0.0207 | 8.661% | [6,6,7,11,7,10] |
| 99.00 | 0.8993 | 0.9960 | -0.0033 | 1.221% | [7,7,7,10,7,9] |
| 99.90 | 0.9027 | 0.9960 | +0.0000 | 0.108% | [7,8,7,9,7,9] |
| 99.99 | 0.8993 | 0.9960 | -0.0033 | 0.012% | [8,7,8,9,7,8] |
| 100.00 | 0.9013 | 0.9960 | -0.0013 | 0.000% | [8,8,8,8,7,8] |


## 5. What the numbers say

1. **8 bits is not the bottleneck — the power-of-two scale is, and only when it is chosen badly.**
   Calibrated at p99.9 the loss is unmeasurable on both datasets. That is the useful engineering
   result: int8 with a per-layer shift is adequate for this network.

2. **The failure mode is saturation, not rounding.** At p95 CIFAR-10 collapses from 78 % to 10 %.
   The mechanism is visible in the shift table: `fc2` lands on shift 0 (it cannot move by less than
   a factor of two) and the layer's range no longer fits 8 bits, so 11 % of activations pin at 255
   and the error cascades through `fc3`. Nothing about the weights changed — only the knob.

3. **Round the shift up, not to nearest.** The first version of this study rounded `log2` to the
   nearest integer and 42 % of conv1 activations clipped, costing 28 points of accuracy. Because
   `da_out = da_in·dw·2^shift` can only move in factors of two, undershooting the scale destroys
   range, while overshooting merely wastes ~1 bit of resolution. Guarantee the range.

4. **Depth amplifies but does not compound catastrophically.** SNR falls from 18.0 dB (conv1) to
   16.9 dB (conv3) — mild — and accuracy is unaffected because the errors stay small against the
   logit margins. The cliff appears only when a layer loses range entirely (see 2).

5. **The 20-bit block-sum concern is resolved.** Weights enter `PE` as `$signed(weight[7:0])`, i.e.
   signed int8, not unsigned. Worst case for a 3×3 block is 9·255·127 = **291,465**, comfortably
   inside the 524,287 the 20-bit `block_sum` field provides. No code change needed.

6. **What this does *not* prove.** Absolute ImageNet accuracy of the design, the effect of
   conv1's 11×11 stride-4 space-to-depth folding, or grouped convolutions — none are exercised
   here. The quantisation *penalty* transfers; the absolute accuracy does not.

7. **To go further**, in order of value: (a) per-layer bias/scale correction using a small
   held-out set — cheap, typically recovers a few tenths of a point when a layer clips;
   (b) quantisation-aware fine-tuning (1–2 epochs) — closes essentially all remaining gap;
   (c) per-channel weight scales, which the current DMA format cannot express.


## 6. Reproducing

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python3 train.py --dataset cifar10 --epochs 30 --subset 25000     # float reference (~16 min, 2 cores)
python3 run_study.py --dataset cifar10                            # float vs int8 + per-layer table
python3 sweep.py --dataset cifar10 --ntest 2000                   # calibration-percentile sweep
```

Outputs: `results_cifar10.json`, `sweep_cifar10.json`, `weights_cifar10.pt`.

| file | role |
|---|---|
| `hwquant.py` | bit-exact model of the RTL datapath + calibration (the important file) |
| `train.py` | float reference model |
| `run_study.py` | float vs hardware accuracy, per-layer SNR / saturation / clipping |
| `sweep.py` | how much the one knob (`cfg_shift`) matters |

## 7. Other numbers you can quote (from the hardware side of this project)

Measured elsewhere in this repo, no Vivado needed:

| metric | value | source |
|---|---|---|
| conv-layer throughput | 3.55 GOP/s @150 MHz, 4.7 @200 MHz | `alexnet_benchmark/projections_*.txt`, sim agrees within 3 % |
| PE utilisation | 33 % (41 % on conv1) | same |
| conv-layer latency | 365 ms @150 MHz, 274 @200 | 54.78 M measured cycles |
| arithmetic intensity (conv) | 539 OP/byte | `memory_budget.py` |
| on-chip footprint | 494 KiB peak = 124 BRAM36 (13.6 %) | `memory_budget.py` |
| DMA stall / bank conflicts / acc hazards | 0.001–0.003 % / 0 / 0 | `real_layers_syn2.log` |
| on-chip power | pending your Vivado `report_power` | — |
| **quantisation accuracy** | **−0.03 … +0.12 pp** | this study |

The FC layers are the memory problem, not the conv layers: 58.6 MB of DDR traffic per image
versus 2.47 MB for all five conv layers.

## 8. Caveats worth stating in the report

1. **Shapes are scaled for CIFAR-10** (32×32, 3 convs, 128 channels) — not AlexNet's 227×227 /
   5 convs / 256-384 channels. What transfers is the *arithmetic*: int8 weights, uint8
   activations, int32 bias, power-of-two per-layer requantisation. Absolute accuracy does not
   transfer; the quantisation *penalty* does.
2. **No per-channel weight scales** — the DMA stream is one scale per layer, so per-tensor is
   the faithful model.
3. **Pooling and quantisation are exact** in the model; only the conv/FC requantisation
   introduces error, which is where the hardware introduces it too.
4. The FC layers are modelled as 1×1 MAC chains, matching `fc_layer.v`/`fc_mac.v`.
