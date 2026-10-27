# Dataflow

How one pass over the 6×6 array computes 16 output pixels, how the passes tile a layer, and
why every output element is produced exactly once.

---

## 1. Four kernels per pass

The array is 6×6 = 36 PEs. Split it into four 3×3 quadrants:

```
        PE columns 0..2        PE columns 3..5
       ┌───────────────┐      ┌───────────────┐
 row 0 │  TL  (oc g·4) │      │  TR  (oc g·4+1)│
 row 2 │               │      │               │
       ├───────────────┤      ├───────────────┤
 row 3 │  BL  (oc g·4+2)│     │  BR  (oc g·4+3)│
 row 5 │               │      │               │
       └───────────────┘      └───────────────┘
```

Each quadrant holds one **3×3 kernel**, so one pass computes the four output channels
`4g … 4g+3` of a single input channel. This is why `cfg_oc` must be a multiple of 4.

A **pass is 36 bytes**: four 3×3 kernels, four bytes per row of the window, packed as
described in §6.

---

## 2. Rotation: four output columns per block

The input window is a **6-column ring**. A 6-column slice of the padded input is shifted in,
then rotated four times. Because the ring closes on itself, a 3-column block only sees an
unwrapped (non-wrapped) 3-column window for part of the rotation:

| block | valid rotation steps `s` | horizontal offset delivered |
|---|---|---|
| left (PE cols 0–2) | 0, 3, 4, 5 | 0, 3, 2, 1 |
| right (PE cols 3–5) | 0, 1, 2, 3 | 3, 2, 1, 0 |

Both blocks deliver **four distinct horizontal output positions per window event**, and the
four quadrants together deliver **16 output pixels per event**. `block_sum`'s `blk_valid`
and `blk_pos` outputs carry exactly this masking.

The offsets are not sequential in `s`, which is why `blk_pos` is carried downstream rather
than derived from the rotation index.

---

## 3. Row sweep: every output row

After the four rotations the window slides **up one row**. Top blocks emit output row *yt*
and bottom blocks row *yt* + 3. Sweeping

```
yt = OH − 1, OH − 2, …, −3        (OH + 3 window events)
```

covers:

* rows 0 … OH−1 from the top quadrants, and
* rows 3 … OH+2 from the bottom quadrants — of which 0 … OH−1 are the real ones.

The three extra events at the bottom are the ramp-down; the mask in `block_sum` discards the
out-of-range positions, which is why `OFM_WRITES` equals `OC · OH · OW` and not
`OC · (OH+3) · OW`.

---

## 4. Kernels larger than 3

Every K > 3 is decomposed into ⌈K/3⌉² 3×3 sub-kernels:

```
K = 5  →  4 sub-kernels, tiles at (3·ty, 3·tx) for ty, tx ∈ {0, 1}
K = 7  →  9 sub-kernels
K = 11 →  16 sub-kernels
```

Each sub-kernel is an ordinary 3×3 pass over the input shifted by `(3·ty, 3·tx)`, with taps
that fall outside the true K×K kernel weighted **zero**. A single 3×3 datapath therefore
serves every layer, at the cost of the unused fraction of each pass:

| layer | K | useful taps per 36-byte pass | utilisation |
|---|---|---|---|
| conv1 (folded) | 3 | 36 / 36 | 100 % |
| conv3, conv4, conv5 | 3 | 36 / 36 | 100 % |
| conv2 | 5 | 25 per sub-kernel × 4 = 25/36 per slot | 69 % |

This is the source of the gap between the array's peak rate and the 34.9 % PE utilisation:
the array does a full 36-MAC pass whether or not every tap is real.

---

## 5. Space-to-depth for conv1

AlexNet's first layer is 11×11 stride 4 with a 3-channel input, which does not fit a
stride-1 3×3 datapath. It is folded instead:

```
3 × 227 × 227   →   48 × 57 × 57      (space-to-depth, stride 4, 4×4 blocks)
```

Each of the 4×4 positions in a stride-4 block becomes its own channel, so `3 × 16 = 48`
channels and `227 / 4 ≈ 57` spatial extent. The layer then runs as an ordinary 3×3
convolution, 48 channels in, 96 out, 55×55 — which removes the only layer with a large
kernel and a stride, at the cost of the extra feature-map traffic for the unfolded input
(48 × 57 × 61 B = 167 KiB, well inside the 512 KiB memory).

---

## 6. The 36-byte pass order

One weight pass is four 3×3 kernels, 36 bytes, laid out so that the DMAs can emit it
mechanically. Within a pass the 36 slots are ordered:

* **byte row** `k = 0…5`, which maps to **array row** `r = 5 − k`. The inversion exists
  because the first weight row loaded lands at the *bottom* of the shift-down cascade, and
  the vertical data path is a down-shift.
* **byte column** `c = 0…5`, split into two interleaved groups of three:
  * `c = 0, 1, 2` → the left-half quadrants (TL, BL), sub-kernel column `kx3 = c`
  * `c = 3, 4, 5` → the right-half quadrants (TR, BR), sub-kernel column `kx3 = c − 3`
* The quadrant selection within a row is `off = (2 if bottom else 0)` for `c < 3` and
  `(3 if bottom else 1)` for `c ≥ 3`, giving `oc = 4g + off`.

The generator in `host/gen_layer.py::weight_stream` implements exactly this, and
`validate/check_dataflow.py` re-derives the pass image independently and compares byte for
byte for K = 3, 5, 7, 11 and OC = 4, 8.

```
pass index  = ((g · IC + ic) · NTD + ty) · NTD + tx        NTD = ⌈K/3⌉,  g = oc // 4
byte offset = 6·k + c                                       k = 5 − r,  c = 0…5
```

---

## 7. Why every output is emitted exactly once

Three independent statements, each checked separately:

1. **Analytic.** The window events are `(ic, yt)`. For fixed `(y, x)`, exactly one `yt`
   places it inside a valid block window: `yt = y` for `y ≤ OH−4` in a top quadrant, and
   `yt = y − 3` in a bottom quadrant, with the sweep range and the `blk_valid` mask covering
   the boundary cases. Enumerating 2,304 window shapes × 4 blocks, every
   `(oc, y, x)` arises exactly once — checked in `validate/check_dataflow.py`.
2. **Model-level.** `spec.array_ref` (the dataflow model) equals `spec.conv_ref` (a direct
   convolution) on **37 configurations** spanning K = 3/5/7/11, pad 0–3, several channel
   counts and shifts.
3. **RTL-level.** `OFM_WRITES == OC · OH · OW` on every run of every checker — an assertion
   about the hardware, not the model.

The distinction between 1 and 3 matters: statement 1 is about the intended schedule,
statement 3 is about what the RTL actually wrote.

---

## 8. Accumulation across input channels

A pass produces a partial sum for one input channel. Partial sums for the same
`(oc, y, x)` are accumulated in `acc_bank`, four banks of 32-bit × 3,025. When the last
input channel of a group has contributed, the group is **drained**:

```
for each (oc, y, x):
    a = acc_bank[oc mod 4][y · MAXOW + x]
    a = a + bias[oc]
    a = (a + 2^(shift−1)) >> shift          signed arithmetic shift, round half up
    a = min(max(a, 0), 255)                 ReLU then saturate
    write a to the output feature map
```

`cfg_shift` is the only per-layer numeric parameter. See [NUMERICS.md](NUMERICS.md) for why
the rounding and the ReLU-then-shift order are equivalent to the natural formulation for
`shift = 1…19`.

---

## 9. Weight double buffering

The source holds two passes. While pass *p* is consumed by the array, the controller
requests pass *p + 1*:

```
core:   w_req = 1, w_req_idx = p+1
source: … back_ready = 1, w_front = pass p+1
core:   w_swap = 1                       (buffer flips)
```

The protocol is identical for `wt_rom`, `wt_ram` and `wt_axi`, so the choice of weight
source is invisible to the core. Measured stall cost: DMA stalls are 0.001–0.003 % of cycles
across all five layers. Weight traffic is 2.47 MB per image, i.e. **554 OP/byte**.
