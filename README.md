# AlexNet convolution accelerator — 6×6 output-stationary PE array

A parameterised convolution engine for the convolution stages of AlexNet, targeting the
Zynq UltraScale+ **XCZU7EV-FFVC1156-2-E** (ZCU104). The array is 6×6 with 36 processing
elements, each an 8×8 signed multiply-accumulate. A single 3×3 datapath serves every
layer: kernels larger than 3 are decomposed into ⌈K/3⌉² 3×3 sub-kernels with zero-weighted
out-of-range taps, and the stride-4 11×11 first layer is folded away by space-to-depth.

The design closes timing at **150 MHz** with **5,300 LUTs**, **144 block RAMs** and
**25 DSP48E2** blocks, and runs the five convolution layers of AlexNet in
**364 ms (3.77 GOP/s)**.

![Block diagram](figures/architecture.svg)

---

## Design point

All numbers below are measured post-route on `xczu7ev-ffvc1156-2-e` with Vivado 2025.2,
out-of-context (`-mode out_of_context`), at a 6.667 ns clock constraint.

| | |
|---|---|
| Target | xczu7ev-ffvc1156-2-e, speed grade −2, ZCU104 |
| Array | 6 × 6 output-stationary, 36 PEs, 8 × 8 signed MAC each |
| Datapath | one 3×3 correlator for every layer (K > 3 decomposed) |
| Activations / weights | uint8 / int8, int32 bias and accumulation |
| Feature-map memory | 512 KiB, 8 banks × 8-bit, 6 read lanes, 2-cycle read |
| Control | AXI4-Lite slave; weights over AXI4 read master or on-chip ROM |
| **CLB LUTs** | **5,300** (2.30 %) |
| **CLB registers** | **2,404** (0.52 %) |
| **Block RAM (RAMB36)** | **144 / 312** (46.15 %) |
| **DSP48E2** | **25 / 1,728** (1.45 %) |
| **Timing** | **WNS +0.112 ns**, TNS 0.000, **0 of 11,120** setup endpoints failing |
| **Frequency** | **150 MHz closed** (netlist ceiling 152.5 MHz) |
| Power | 0.798 W total — 0.204 W dynamic, 0.594 W static (vectorless, Medium confidence) |
| Latency, 5 conv layers | 54,618,741 cycles → **364.1 ms** |
| Throughput | **1.884 GMAC/s = 3.77 GOP/s** |
| PE utilisation | 34.9 % |

---

## Architecture in one page

**Dataflow.** Per pass the array holds **four 3×3 kernels, one per quadrant**: the four
output channels `4g…4g+3` of a single input channel. A 6-column window of the padded input
is shifted in and rotated four times, which yields four horizontal output positions per
block; the window is then slid up one row. Top blocks emit output row *yt* and bottom
blocks row *yt*+3, so sweeping *yt* from OH−1 down to −3 covers every output row of all
four channels. Partial sums over input channels accumulate in four 32-bit banks and are
drained through bias, rounding, ReLU and saturation once per output-channel group.

**Weight delivery.** Weights arrive as 36-byte passes — four packed 3×3 kernels — double
buffered, so pass *p*+1 is requested while pass *p* is consumed. Weights are also writable
at run time over the control interface, so changing layer requires no resynthesis.

**Memory.** Eight 8-bit block-RAM banks, addressed by bit slice: `addr[2:0]` selects the
bank and `addr[23:3]` is the intra-bank offset, so the decode needs no dividers. Six read
lanes pass through a decode stage and a lane crossbar; read latency is two cycles. The
memory is conflict-free for any enabled-lane set when the row stride is odd and the window
columns are six rows apart, which holds for every stride congruent to 1 modulo 6 — the
feeder uses the smallest such stride ≥ the row width.

**Configuration boundary.** Every `cfg_*` input and `start` pass through one register stage
at the top. The feature-map address generator evaluates
`addr = cfg_in_base + (ic·cfg_h + y)·cfg_ws_in + x` combinationally from the configuration,
so driving it straight from the ports would launch that cone at a package pin and charge it
the full input-delay budget on top of its own logic delay. Registering the bus makes every
configuration path register-to-register. `start` is delayed by the same stage, so behaviour
is unchanged and layer latency grows by exactly one clock.

**Numerics.** One power-of-two requantisation per layer, applied after bias addition:

```
y = clamp( floor( (acc + 2^(s−1)) / 2^s ), 0, 255 )
```

with *s* the only per-layer parameter. Bit widths follow from worst-case bounds: the PE
product is exact over all 65,536 input pairs (max 32,640), an 18-bit partial sum is bounded
by 97,920, the 20-bit block sum by 293,760, and the largest per-layer worst-case 32-bit
accumulator is 75.2 M — 3.5 % of the int32 range.

Detailed documentation: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/DATAFLOW.md`](docs/DATAFLOW.md), [`docs/NUMERICS.md`](docs/NUMERICS.md),
[`docs/REGISTER_MAP.md`](docs/REGISTER_MAP.md).

---

## Layer mapping

| layer | output | input | kernel | MAC | cycles |
|---|---|---|---|---|---|
| conv1 | 96 × 55 × 55 | 48 ch × 57 × 57 (space-to-depth, 3 → 48) | 3 × 3 | 125,452,800 | 7,081,472 |
| conv2 | 256 × 27 × 27 | 48 ch × 27 × 27 | 5 × 5 | 223,948,800 | 19,341,135 |
| conv3 | 384 × 13 × 13 | 256 ch × 13 × 13 | 3 × 3 | 149,520,384 | 12,516,584 |
| conv4 | 384 × 13 × 13 | 192 ch × 13 × 13 | 3 × 3 | 112,140,288 | 9,407,727 |
| conv5 | 256 × 13 × 13 | 192 ch × 13 × 13 | 3 × 3 | 74,760,192 | 6,271,823 |
| **total** | | | | **685,822,464 (1.372 GOP)** | **54,618,741** |

conv1 is folded by space-to-depth, converting the 3 × 227 × 227 input into 48 × 57 × 57 so
that it runs as an ordinary 3×3 layer; this removes the only stride-4 11×11 kernel.
Packing efficiency differs by kernel size: a 36-byte pass carries four 3×3 kernels exactly
(100 %), whereas a 3×3 sub-kernel of a 5×5 layer carries 25 useful taps in 36 slots (69 %).

The fully-connected stages (FC6 9216→4096, FC7 4096→4096, FC8 4096→1000) total
58,621,952 MAC, i.e. 58.6 MB of int8 weights per image. They are **not** mapped onto the
array; see [Scope](#scope-and-limitations).

---

## Repository layout

```
rtl/core/       synthesizable datapath and memory (10 modules, the OOC block)
  conv_core_top.v      top: config register stage, conv_layer_syn, fm_bank_mem_syn
  conv_layer_syn.v     layer controller + drain pipeline
  CNN_engine.v         6x6 array, window shift/rotate, per-pass sequencing
  PE.v                 one 8x8 MAC with vertical shift and accumulator
  block_sum.v          four 3x3 adder trees + valid-window mask
  matrix_sum.v         reduction over input channels
  shift_register.v     6-deep window shift register
  acc_bank.v           32-bit partial-sum block RAM
  fm_bank_mem_syn.v    banked feature-map memory (8 banks, 6 lanes, crossbar)
  fm_bank.v            one 8-bit block RAM bank

rtl/axi/        system integration and weight delivery
  conv_core_axi.v      AXI4-Lite slave: register map, byte-stream load, output window
  wt_axi.v             AXI4 read master streaming weight passes from DDR
  wt_rom.v             on-chip weight ROM (small layers, simulation)
  bias_rom.v           int32 bias table
  bias_ram.v           same, with a host write port
  wt_ram.v             weights with a host write port
  axi4_ram_slave.v     AXI4 read-slave memory model (verification only)

rtl/tb/         testbenches for the three verification modes
constraints/    zcu104_ooc.xdc — create_clock -period 6.667, port-by-port I/O timing
scripts/        run_ooc.tcl (non-project) and run_ooc_project.tcl (project mode)
host/           gen_layer.py, run_layer_pynq.py, build_overlay.tcl
validate/       independent checkers for arithmetic, dataflow, RTL and the budget
accuracy/       quantisation study scripts and measured results
figures/        block diagram
docs/           architecture, dataflow, numerics, register map, implementation, validation
```

---

## Quick start — simulation

Requires `iverilog`, `vvp` and `numpy`. No FPGA is needed.

```bash
# 13x13, IC=4, OC=8, K=3 through the synthesizable top and the ROM weight path
python3 host/gen_layer.py

# through the AXI4-Lite slave: register map, byte-stream load, start/done, readback
python3 host/gen_layer.py --axi

# weights fetched over AXI4 from a DDR model at 8-cycle read latency
python3 host/gen_layer.py --ddr

# a larger, more realistic layer: 27x27, IC=8, OC=16, K=5 (128 weight passes)
python3 host/gen_layer.py --big
```

Each run generates a random layer, writes the image, weight and bias images the testbench
reads, compiles the RTL, runs one complete layer, and compares **every output byte** against
an independent numpy model. Output on success:

```
layer   4 x 13 x 13  (pad 1)  K3  ->  8 x 13 x 13   shift 2
layout  ws_in 13  ws_out 13  obase 676  nout 1352  passes 8
cycles  5,449   ofm_writes 1,352
output  255 max, 123.0 mean, 645 saturated
check   1352/1352 bytes match
PASS    conv_core_top + wt_rom + bias_rom is bit-exact
```

The `--big` configuration gives 211,627 cycles and **13,392/13,392 bytes exact**.

## Validation suite

```bash
cd validate && ./run_all.sh
```

Four independent checkers, roughly one minute in total:

| checker | what it establishes |
|---|---|
| `check_math.py` | PE product exact over all 65,536 input pairs; partial-sum, block-sum and accumulator width bounds; requantisation equals round-half-up; ReLU-then-shift is equivalent to shift-then-clamp for s = 1…19; memory banks conflict-free |
| `check_dataflow.py` | 2,304 window shapes × 4 blocks emit every output exactly once; 36-byte pass image matches an independent derivation for K = 3/5/7/11; the test battery would detect a kernel flip or a transpose |
| `check_rtl.py` | the synthesizable top against an independently derived model, with an **impulse sweep** isolating each of the 9 taps and a **max-magnitude** stimulus driving every accumulator to its worst case |
| `check_budget.py` | MAC total, OP/byte, PE utilisation and the RAMB36 accounting are mutually consistent |

Current result: **74 PASS, 0 FAIL, 5 NOTE**. The notes record revisions the measurement
forced on the analytic model — the accumulate banks take 4 RAMB36 each rather than 3
(144 total, not 140), and the peak feature-map working set gives NELEM 1.15× headroom
rather than 4×.

## Synthesis and implementation

```bash
vivado -mode batch -source scripts/run_ooc.tcl
```

Out-of-context, non-project mode, `-flatten_hierarchy rebuilt`. Outputs `util.rpt`,
`util_hier.rpt`, `util_synth.rpt`, `util_synth_hier.rpt`, `timing.rpt`,
`timing_reg2reg.rpt`, `power.rpt`, plus the post-synthesis and routed checkpoints.
`scripts/run_ooc_project.tcl` produces the same reports through `add_files` and
`launch_runs` if the non-project flow is unavailable on the host.

Out-of-context synthesis leaves every port unmapped to a package pin, so `Bonded IOB = 0`.
That is what makes a 29-port block with wide bus ports feasible as a standalone unit, and it
means the figures are for the block alone. The results are therefore for the block alone, not a
complete system — see below.

---

## Verification summary

| property | result |
|---|---|
| Arithmetic model vs RTL | bit-exact on 37 layer configurations |
| Impulse sweep, K = 3 | 484/484 outputs exact, every tap isolated |
| Impulse sweep, K = 5 | 676/676 outputs exact, corner taps at 3·ty/3·tx offsets |
| Max-magnitude stimulus | 324/324 outputs exact, all accumulators at worst case |
| Output coverage | `OFM_WRITES == OC·OH·OW` on every run — each output written exactly once |
| AXI4-Lite path | bit-exact end to end through the register map and byte-stream load |
| AXI4 weight path | bit-exact at DDR read latencies of 4, 100 and 400 cycles |
| Bank conflicts | 0 across all five layers |
| Accumulator hazards | 0 across all five layers |

## Quantisation and accuracy

The quantisation study uses a bit-exact software model of the arithmetic above — identical
rounding, saturation and per-layer shift — calibrated per layer.

| dataset | float32 top-1 | hardware-arithmetic top-1 | delta |
|---|---|---|---|
| CIFAR-10 | 78.46 % | **78.58 %** | +0.12 pp |
| Fashion-MNIST | 89.50 % | **89.47 %** | −0.03 pp |

The 95 % confidence interval on 10,000 images is ±0.81 pp, and 96.8 % of individual
predictions are unchanged. Per-layer SNR is 16.9–20.3 dB, saturation at 255 stays below
0.12 % in every layer, and no weight is clipped. Shifts are 7, 7, 8 for the convolution
layers and 9, 7 for the fully-connected layers. Calibration percentile dominates the
outcome: at p99.9 the network is unaffected, whereas at p95 top-1 collapses because one
layer is forced to a shift of 0. See [`accuracy/README.md`](accuracy/README.md).

The study uses a CIFAR-10-shaped AlexNet-style network (3 conv + 3 FC). The latency figures
above are on the real AlexNet layer shapes.

---

## Latency and throughput

| layer | cycles | ms @ 150 MHz | ms @ 200 MHz |
|---|---|---|---|
| conv1 | 7,081,472 | 47.21 | 35.41 |
| conv2 | 19,341,135 | 128.94 | 96.71 |
| conv3 | 12,516,584 | 83.44 | 62.58 |
| conv4 | 9,407,727 | 62.72 | 47.04 |
| conv5 | 6,271,823 | 41.81 | 31.36 |
| **total** | **54,618,741** | **364.12** | **273.09** |

| metric | @ 150 MHz | @ 200 MHz |
|---|---|---|
| convolution latency, five layers | 364.1 ms | 273.1 ms |
| throughput (1.372 GOP) | 3.77 GOP/s | 5.02 GOP/s |
| PE utilisation (36 PEs) | 34.9 % | 34.9 % |
| per-PE throughput | 0.105 GOP/s/PE | 0.139 GOP/s/PE |
| dynamic energy per operation | 54 pJ/OP | — |

150 MHz is the implemented, closed-timing operating point. 200 MHz is the same cycle counts
at a higher clock and is not achievable with this netlist — the slack corresponds to
152.5 MHz, and the binding path is a 22-level combinational cone in the feature-map address
multiply. Utilisation and per-OP energy are frequency-invariant; only latency and throughput
scale.

The cycle counts are stall-free: 0 bank conflicts and 0 accumulator hazards across all five
layers, and DMA stalls account for 0.001–0.003 % of cycles. Weight traffic is 2.47 MB per
image, i.e. **554 OP/byte**.

---

## Scope and limitations

* **Out-of-context block only.** No complete system is included: no AXI interconnect, no
  PS, no DDR controller, no board measurement. The interconnect and PS will add area; the
  area figures are for the accelerator block alone.
* **The fully-connected stages are not mapped.** They are analysed for traffic and timing
  only. Serial at one MAC per cycle, 58,621,952 MAC costs 391 ms at 150 MHz — the stage is
  MAC-throughput-bound, not bandwidth-bound.
* **No on-chip layer sequencer.** Layers are configured and run individually, with a host
  round-trip between consecutive layers. The latency above covers the five convolution
  layers and excludes pooling, the fully-connected stages and data movement.
* **Power is vectorless** at Medium confidence. No SAIF or VCD from a real workload has
  been applied; treat 0.204 W dynamic as an activity bound rather than a measured trace.
* **Accuracy is a software-model study** on CIFAR-10 and Fashion-MNIST, not a board
  measurement on ImageNet.
* The 152.5 MHz netlist ceiling is not a design point. Going beyond it requires pipelining
  the address generator internally, not another constraint change.

---

## Documentation

| file | contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | module by module: ports, widths, pipeline stages, interface timing |
| [`docs/DATAFLOW.md`](docs/DATAFLOW.md) | the four-quadrant rotation, the row sweep, the emitted-once argument, the stride rule, the 36-byte pass order |
| [`docs/NUMERICS.md`](docs/NUMERICS.md) | bit widths from worst-case bounds, requantisation equivalence, saturation study |
| [`docs/REGISTER_MAP.md`](docs/REGISTER_MAP.md) | AXI4-Lite register map and the host sequence for one layer |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | utilisation, hierarchy, timing report, power, methodology |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | every check, its method and its result |
| [`docs/REPRODUCING.md`](docs/REPRODUCING.md) | exact commands from a clean checkout to every table above |

## License

MIT — see [`LICENSE`](LICENSE).
