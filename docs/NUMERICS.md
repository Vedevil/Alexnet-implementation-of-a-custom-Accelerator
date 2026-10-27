# Numerics

Every bit width follows from a worst-case bound rather than from a guess. The
requantisation is a single power-of-two shift per layer, and the order of the ReLU and the
shift is shown to be immaterial over the range of shifts actually used.

---

## 1. Format

| quantity | format | notes |
|---|---|---|
| activation, in | `uint8` | 0 … 255 |
| weight | `int8` | −127 … 127 (symmetric) |
| bias | `int32` | |
| accumulation | `int32` | |
| activation, out | `uint8` | ReLU then saturate |

Output of layer *n* is the input of layer *n+1*, so the whole network is uint8 except the
accumulators.

---

## 2. Requantisation

One shift per layer, applied after the bias is added:

```
y = clamp( floor( (acc + 2^(s−1)) / 2^s ), 0, 255 )
```

`s` (`cfg_shift`, 5 bits) is the only per-layer numeric parameter.

In hardware this is a signed arithmetic right shift by `s`, which for negative values rounds
towards −∞. Adding `2^(s−1)` first makes the result **round half up** rather than truncate,
and the check `requant == round-half-up` passes with deviation 0 against the numpy model
`np.clip((acc + (1 << (s−1))) >> s, 0, 255)` over the full stimulus set.

---

## 3. Widths, from worst case

### PE product — 16 bits, exact

`a ∈ [0, 255]`, `w ∈ [−127, 127]`:

```
max |a·w| = 255 · 128 = 32,640      (and 255 · (−127) = −32,385)
```

A signed 16-bit product covers ±32,767, so the product is **exact** — no truncation
anywhere in the array. Verified exhaustively over all 65,536 `(a, w)` pairs in
`validate/check_math.py`.

### Row sum (`rs`) — 18 bits

Three products of at most 32,640 in magnitude sum per window row:

```
|rs| ≤ 3 · 32,640 = 97,920          < 2^18 = 262,144
```

Bounded by **97,920**; the 18-bit field leaves 2.67× headroom.

### Block sum — 20 bits

A block reduction adds three row sums, one per window row:

```
|blk_sum| ≤ 3 · 97,920 = 293,760    < 2^19 = 524,288
```

The 20-bit `blk_sum` field holds a maximum of **293,760**.

### Accumulator — 32 bits

The per-layer worst-case accumulator is

```
max |acc| = IC · K² · 255 · 128 + |bias|
```

The largest value across the mapped layers is **75.2 M**, which is **3.5 % of the int32
range (2.147 G)**. There is no realistic input that overflows it.

### Summary

| stage | width | worst case | headroom |
|---|---|---|---|
| PE product | 16 signed | 32,640 | 1.004× (exact) |
| row sum (`rs`) | 18 signed | 97,920 | 2.67× |
| block sum | 20 signed | 293,760 | 1.78× |
| accumulator | 32 signed | 75.2 M | 28.5× |

---

## 4. ReLU and shift commute

Hardware order: **shift, then ReLU, then saturate**. Natural order: **ReLU, then shift**.

For `acc ≥ 0` the two are identical. For `acc < 0`:

* hardware: `(acc + 2^(s−1)) >> s ≤ 0`, then ReLU clamps to 0;
* natural: ReLU gives 0, then `0 >> s = 0`.

Both give 0, **provided the shifted value cannot come out positive**. That requires
`acc + 2^(s−1) < 2^s`, i.e. `acc < 2^(s−1)`, which holds for all negative `acc`. So the two
orders agree for every `s ≥ 1` and every `acc < 0`.

`validate/check_math.py` verifies this numerically for `s = 1 … 19` on the full stimulus
range rather than relying on the argument alone.

---

## 5. Saturation

Saturation at 255 is the only lossy step. Measured on CIFAR-10 across 10,000 images, the
saturated fraction of outputs is **below 0.12 %** in every layer, and no weight is clipped
by the int8 range.

Shift selection is by calibration percentile, and it dominates the outcome:

| calibration | effect |
|---|---|
| p99.9 | network unaffected |
| p95 | top-1 collapses, because one layer is forced to `s = 0` |

Reported runs round shifts **up**. Per-layer shifts for the study network: 7, 7, 8 for the
convolution layers and 9, 7 for the fully-connected layers.

---

## 6. Where the widths are enforced

| bound | where | checked by |
|---|---|---|
| product exact | `PE.v` multiplier width | `check_math.py`, exhaustive over 65,536 pairs |
| 18-bit sub-kernel sum | `PE.v` / `block_sum.v` | `check_math.py` bounds |
| 20-bit block sum | `block_sum.v` `blk_sum[79:0]`, 4 × 20 | `check_math.py` bounds |
| 32-bit accumulation | `acc_bank.v` `signed [31:0]` | `check_math.py` worst-case across the layer list |
| round-half-up | `conv_layer_syn.v` drain pipeline | `check_math.py`, deviation 0 |

The `max-magnitude` stimulus in `validate/check_rtl.py` drives every accumulator to its
21-bit worst case through the real RTL, so a width bug cannot hide behind saturation in the
random tests.
