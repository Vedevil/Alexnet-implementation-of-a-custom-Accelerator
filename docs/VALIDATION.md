# Validation

The design is checked at four levels that fail independently: arithmetic bounds, the
dataflow schedule, the RTL itself, and the resource budget. Nothing here is a formal proof;
each item states what was actually run.

```bash
cd validate && ./run_all.sh     # ~1 minute, needs iverilog + numpy
```

Current result: **74 PASS, 0 FAIL, 5 NOTE**.

---

## 1. Why four separate checkers

The risk with a single golden model is that the generator and the model share a convention,
so a systematic error passes both. The checkers are therefore built to disagree:

| checker | reference used | what it can catch |
|---|---|---|
| `gen_layer.py` | numpy convolution in `host/gen_layer.py` | random data, one seed — catches gross errors |
| `check_math.py` | closed-form bounds and exhaustive pair enumeration | width and rounding bugs |
| `check_dataflow.py` | an independently derived schedule model | coverage and ordering bugs |
| `check_rtl.py` | `spec.conv_ref`, derived from the RTL's own semantics, plus impulse and max-magnitude stimuli | convention errors hidden by averaging over random tensors |
| `check_budget.py` | arithmetic identity across the layer list | inconsistent reported totals |

---

## 2. Arithmetic — `check_math.py`

| check | result |
|---|---|
| PE product exact over **all 65,536** `(a, w)` pairs | PASS, max 32,640 |
| row sum (`rs`) bounded by 3 × 32,640 | PASS, 97,920 < 2^18 |
| block sum bounded by 3 × 97,920 | PASS, 293,760 |
| 32-bit accumulator sufficient across the layer list | PASS, worst 75.2 M = 3.5 % of int32 |
| requantisation equals round-half-up | PASS, deviation 0 |
| ReLU-then-shift ≡ shift-then-clamp for s = 1…19 | PASS |
| accumulate banks conflict-free | PASS |
| weight-pass image byte order (row = 5 − k) | PASS |

The exhaustive product enumeration is what makes "the array is numerically exact up to the
shift" a checked statement rather than an assumption.

---

## 3. Dataflow — `check_dataflow.py`

| check | result |
|---|---|
| 2,304 window shapes × 4 blocks emit every output exactly once | PASS |
| dataflow model `array_ref` == direct convolution `conv_ref` on **37 configurations** | PASS |
| K = 3/5/7/11, pad 0–3, several channel counts and shifts | PASS |
| independently derived 36-byte pass image == generator output, byte for byte | PASS |
| the test battery would detect a kernel flip | PASS (flipped model differs) |
| the test battery would detect a transpose | PASS (transposed model differs) |

The last two are **meta-checks**: they verify that the test set is capable of failing, which
is the only way an "all agree" result means anything. A symmetric kernel would make a flip
undetectable; the stimulus uses a non-symmetric one.

---

## 4. RTL — `check_rtl.py`

Runs the real synthesizable top and compares against a model derived from the RTL
semantics.

### Impulse sweep

One-hot weights and a single nonzero input pixel. The output must land on exactly one known
pixel, which pins the tap → PE → output mapping with no ambiguity: a kernel flip, a
transpose, an off-by-one in padding or a wrong quadrant shows up immediately.

| stimulus | result |
|---|---|
| K = 3, all 9 taps, all 4 quadrants | **484/484** outputs exact |
| K = 3 tap positions | each of the 9 taps lands on the expected `(y, x)` in all 4 output channels; 36 nonzero outputs = 9 taps × 4 quadrants |
| K = 5, corner taps at `3·ty`, `3·tx` offsets | **676/676** outputs exact |

### Max-magnitude sweep

Drives every accumulator to its worst case, so a width bug cannot hide behind saturation in
the random tests: **324/324** outputs exact.

### Shape sweep

| configuration | result |
|---|---|
| IC 2, 9×9, OC 4, K3, pad 1, shift 3 | 324/324 |
| IC 3, 10×7, OC 8, K3, pad 1, shift 6 | 560/560 |
| IC 4, 8×12, OC 4, K5, pad 2, shift 4 | 384/384 |
| IC 2, 7×7, OC 4, K7, pad 3, shift 2 | 196/196 |

### Output coverage

`OFM_WRITES == OC · OH · OW` on **every** run above. This is an assertion about what the
hardware wrote, not about the intended schedule — the distinction matters, because a
schedule can be correct on paper and still double-write in RTL.

### Cross-check

The numpy golden model used by `gen_layer.py` agrees with the independent `spec` model on
every shape, so the PASS results above are not an artefact of the golden.

---

## 5. System-level — `host/gen_layer.py`

| mode | what it exercises | result |
|---|---|---|
| default | `conv_core_top` + `wt_rom` + `bias_rom`, real BRAM banks | bit-exact |
| `--axi` | `conv_core_axi`: register map, byte-stream load, start/done handshake, output readback | bit-exact |
| `--ddr`, `--axilat 4` | weights over AXI4 at 4-cycle read latency | **1,352/1,352** |
| `--ddr`, `--axilat 8` | 8-cycle read latency | **1,352/1,352** |
| `--ddr`, `--axilat 100` | 100-cycle read latency | **1,352/1,352** |
| `--ddr`, `--axilat 400` | 400-cycle read latency | **1,352/1,352** |
| `--big` | 27×27, IC 8, OC 16, K5, 128 passes | **13,392/13,392** |

Representative outputs:

```
4 x 13 x 13  K3  shift 2     5,449 cycles      1,352/1,352
8 x 27 x 27  K5  shift 2   211,627 cycles     13,392/13,392
```

The AXI4 sweep matters because a naive master can pass at low latency and fail once the
memory is slow. The `--ddr` mode charges latency **per burst**, not per beat, which is what
real DDR does.

---

## 6. Budget — `check_budget.py`

Verifies that the reported totals are mutually consistent:

| check | result |
|---|---|
| total MAC over the layer list | 685,822,464 = **1.372 GOP** |
| OP/byte | **554** — compute-bound, not bandwidth-bound |
| PE utilisation | 34.9 % of 36 lanes |
| cycle model reproduces the measured small-layer count | exact |
| cycle model within 10 % on the 128-pass case | PASS |
| BRAM accounting | 128 (feature map) + 16 (accumulate) = **144** |
| FC stage is MAC-throughput-bound | PASS — 391 ms of MAC vs 3.1 ms of DDR traffic |
| URAM needs a bank restructure, not an attribute | PASS |

### The five notes

These record revisions the measurement forced on the analytic model. They are kept visible
rather than silently corrected:

1. A documented OP total of 1.332 GOP is inconsistent with the layer table; the recomputed
   total is 1.372 GOP, so every derived rate was 2.9 % low.
2. The fully-connected stage is MAC-throughput-bound at one MAC/cycle, not memory-bound;
   replicating the MAC, not widening the bus, is the fix.
3. Vivado implements each accumulate bank as 4 RAMB36, not 3 — 144 total, not 140.
4. `NELEM` gives 1.15× headroom over the peak working set, not 4×.
5. The suggested "raise NELEM" fix for the BRAM count does not work: the peak is 447 KiB,
   above the 256 KiB step boundary, so any `NELEM` in (262,144, 524,288] still gives 128
   block RAMs. The BRAM cost is a step function of depth.

---

## 7. What is not validated

Stated plainly, because the difference between checked and unchecked matters:

* **No board run.** Nothing here has executed on silicon. Power is a vectorless estimate and
  the timing figures are from a routed netlist, not a measurement.
* **No ImageNet accuracy measurement.** The quantisation study is a software model on
  CIFAR-10 and Fashion-MNIST; see `accuracy/README.md`.
* **No pooling, fully-connected or layer-sequencing validation** — those stages are outside
  this block.
* **The AXI4 interconnect and PS are not included.** `conv_core_axi` is functionally
  verified against a memory model, not integrated into a block design and run.
* **Bound checks are exhaustive only where stated.** The PE product is exhaustive over
  65,536 pairs; the accumulator bound is worst-case over the layer list, not over all
  possible inputs.
