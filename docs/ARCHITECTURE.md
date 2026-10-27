# Architecture

Module-by-module description of the out-of-context block `conv_core_top`. For the
dataflow argument, see [DATAFLOW.md](DATAFLOW.md); for widths and bounds, see
[NUMERICS.md](NUMERICS.md).

![Block diagram](../figures/architecture.svg)

---

## 1. Hierarchy

```
conv_core_top                     config register stage + memory
├── conv_layer_syn #(MAXOH, MAXOW, LAT)   layer controller and drain pipeline
│   ├── CNN_engine                        the 6×6 array
│   │   ├── PE × 36                       8×8 MAC, vertical shift, accumulator
│   │   ├── block_sum × 4                 3×3 adder trees + valid-window mask
│   │   ├── matrix_sum                    reduction over input channels
│   │   └── shift_register                6-deep window shift register
│   └── acc_bank × 4 #(DEPTH, AW)         32-bit partial-sum block RAM
└── fm_bank_mem_syn #(NELEM)              banked feature-map memory
    └── fm_bank × 8 #(DEPTH, AW)          8-bit block RAM
```

Ten modules, no dependencies outside this set. Measured post-route cost per instance is in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

---

## 2. `conv_core_top`

The synthesizable top of the block. It owns the configuration register stage, instantiates
`conv_layer_syn` and `fm_bank_mem_syn`, and exposes the memory and streaming ports so the
block can be implemented out of context (`Bonded IOB = 0`).

### Ports

| group | ports |
|---|---|
| clock / reset | `clk`, `rst` |
| control | `start`, `done` |
| configuration | `cfg_h[7:0]`, `cfg_w[7:0]`, `cfg_ic[15:0]`, `cfg_oc[15:0]`, `cfg_k[7:0]`, `cfg_pad[7:0]`, `cfg_shift[4:0]`, `cfg_ws_in[7:0]`, `cfg_ws_out[7:0]`, `cfg_in_base[23:0]`, `cfg_out_base[23:0]` |
| weight stream | `w_req`, `w_req_idx[31:0]`, `w_back_ready`, `w_swap`, `w_front[287:0]` |
| bias | `bias_addr[15:0]`, `bias_data[31:0]` |
| image load | `ld_we`, `ld_wa[23:0]`, `ld_wd[7:0]` |
| output stream | `ofm_we_o`, `ofm_addr_o[23:0]`, `ofm_data_o[7:0]` |
| memory read-back | `fm_q_o[47:0]` |

### Configuration register stage

`clk`, `rst`. The whole `cfg_*` bus and `start` are registered once at the boundary:

```verilog
always @(posedge clk or posedge rst)
    if (rst)  { q_cfg_*, q_start } <= 0;
    else      { q_cfg_*, q_start } <= { cfg_*, start };
```

`conv_layer_syn` consumes `q_cfg_*` and `q_start`.

**Why.** The feature-map address generator inside `conv_layer_syn` evaluates

```
addr = cfg_in_base + (ic·cfg_h + y) · cfg_ws_in + x        y = OH − 1 − (yt + row)
```

combinationally from the configuration registers. If that expression were launched from the
`cfg_*` ports it would start at a package pin and be charged the full `set_input_delay`
budget (`1.333 ns` in `zcu104_ooc.xdc`) before any of its own 6.5 ns of logic. Registering
the bus moves the launch point into fabric, so every configuration path is
register-to-register and the constraint is the intended one.

**Cost and behaviour.** 133 flip-flops and 10 LUTs. Because `start` is delayed by the same
stage, and because the configuration is constant for the whole layer and is written before
`start`, the core sees the same values one cycle later together with `start`. Layer latency
grows by exactly one clock; outputs are unchanged (verified bit-exactly).

### Memory ports

`fm_bank_mem_syn` has one write port shared between the image loader and the core's output
writer:

```verilog
.we (ld_we | ofm_we)
.wa (ld_we ? ld_wa : ofm_addr)
.wd (ld_we ? ld_wd : ofm_data)
```

The loader therefore has priority; the two never write in the same cycle during normal
operation, because a layer is loaded before it starts and read back after it finishes.

---

## 3. `conv_layer_syn`

`#(MAXOH = 55, MAXOW = 55, LAT = 2)` — the layer controller. It translates one set of
`cfg_*` values plus `start` into a sequence of window events over the array, streams the
weight passes, and drains accumulated partial sums through bias, rounding, ReLU and
saturation.

### Responsibilities

| block | function |
|---|---|
| address generator | turns `(ic, y, x)` into a feature-map byte address; issues six lane addresses and enables per window event |
| pass scheduler | orders `(output-channel group, input channel, sub-kernel tile)` and requests weight passes ahead of use (double buffering) |
| window feeder | drives `dataValid`, `next_row_data` and the shift/rotate controls |
| drain pipeline | after the last input channel of a group, reads `acc_bank`, adds bias, applies the arithmetic shift with round-half-up, then ReLU and saturation to uint8 |
| output writer | emits `ofm_we` / `ofm_addr` / `ofm_data` |
| statistics | `stat_dma_stall`, `stat_pre` (cycles waiting on weights, cycles in the pre-roll) |

### Interface timing

* Feature-map read: `fm_en[5:0]` and `fm_a[143:0]` (six lanes × 24 bits) are asserted for
  one cycle; `fm_q[47:0]` (six lanes × 8 bits) is valid **two** cycles later.
* Weight request: `w_req` with `w_req_idx` goes out one pass ahead; the source raises
  `w_back_ready` when `w_front[287:0]` holds the pass. `w_swap` flips the buffer. The
  protocol is identical for `wt_rom`, `wt_ram` and `wt_axi`, so the core is unchanged
  whichever weight source is used.
* Bias: `bias_addr` is presented and `bias_data` is expected the next cycle — one
  synchronous read, matching `bias_rom` / `bias_ram`.
* `done` is asserted for one cycle after the last output byte is written.

---

## 4. `CNN_engine`

The 6×6 array and its per-pass sequencing. It receives one 288-bit weight pass and a
feature-map window stream, produces 36 signed products per cycle, reduces them to 16
partial sums per window event (four blocks × four horizontal positions), and reports the
event through `result_valid`.

### Ports

| group | ports |
|---|---|
| control | `clk`, `enable`, `reset`, `dataValid`, `weightValid`, `next_row_data`, `taps_per_pixel[15:0]` |
| data | `horDataIn[47:0]` (6 × 8 bits), `verDataIn[47:0]` |
| weights | `weightsIn[95:0]` (four packed 3×3 sub-kernels per cycle over three cycles) |
| reduced output | `final_sum[21:0]`, plus the four per-block sums and their valid/position flags |
| status | `dataDone`, `weightDone`, `rotateDone` |

`taps_per_pixel` is driven as the constant `1` by `conv_layer_syn`: one pass is already a
complete 3×3-over-one-input-channel reduction, so the reduction does not need to span
multiple passes in this RTL.

### Pipeline within one window event

```
cycle      action
  ev       dataValid: window column shifts in; horizontal data registered
  ev+1     PE multiply; products available at the PE output
  ev+2+s   rotation step s = 0..5: pe_acc carries the s-th rotation of the ring
```

`block_sum` samples `pe_acc` at `ev+2+s` and registers the four block sums one cycle later.
Because the six-column ring is a **circle**, a 3-column block only sees an unwrapped window
for part of the rotation — left block (PE columns 0–2) for `s = 0, 3, 4, 5` mapping to
horizontal offsets `0, 3, 2, 1`, right block (PE columns 3–5) for `s = 0, 1, 2, 3` mapping
to `3, 2, 1, 0`. Each block therefore delivers four distinct horizontal output positions per
event, and the four blocks together deliver 16 outputs per event. `blk_valid` and `blk_pos`
carry that masking and position information downstream.

---

## 5. `PE`

One processing element: an 8×8 signed multiplier, a 16-bit vertical data register, a
horizontal rotate path, and a 16-bit accumulator.

| port | direction | meaning |
|---|---|---|
| `dataver_in[15:0]` | in | 2-byte vertical data input (8 bits data + 8 bits from the row above) |
| `datahor_in[7:0]` | in | horizontal data input |
| `clk`, `clear` | in | accumulator control |
| `shift_right`, `shift_down` | in | rotate / slide controls |
| `topdata` | in | new top row entering the window |
| `dataDone` | in | end-of-window marker |
| `shift_down_out`, `dataver_out[15:0]`, `datahor_out[7:0]` | out | cascaded to the next PE |
| `pe_acc[15:0]` | out | signed 16-bit product-sum for this lane this cycle |

The vertical data path is a shift-down cascade: a new top row enters at `row_gen[0]` and
propagates one PE row per `shift_down` pulse, so the three rows of a 3×3 window are present
simultaneously across three PE rows.

**DSP mapping.** The 36 multipliers synthesise to LUTs (~84 LUTs each) rather than DSP48E2
blocks. All 25 DSPs in the design end up in the layer controller's address arithmetic. This
is a synthesis choice, and it is the reason the critical path is the address multiply rather
than the array.

---

## 6. `block_sum`

Four instances, one per quadrant. Each is a 3×3 adder tree over a 3×3 sub-block of the
array's `pe_acc` bus, plus the valid-window mask described above.

| port | meaning |
|---|---|
| `en`, `ev` | enable; event index |
| `pe_acc[36·16 − 1:0]` | 36 signed 16-bit products |
| `blk_sum[79:0]` | four 20-bit sums per block (four horizontal positions) |
| `blk_valid[3:0]` | which of the four positions carry a true (non-wrapped) window |
| `blk_pos[7:0]` | horizontal position index for each |

Outputs are registered, one cycle after the `pe_acc` sample.

---

## 7. `matrix_sum`

Accumulates the per-block sums for one window event and sequences the reduction across
input channels, producing `final_sum[21:0]`. `taps_per_pixel` selects how many accumulate
cycles constitute one output pixel; with the constant `1` used here, one event completes one
pixel, and the accumulation **across input channels** is handled by `acc_bank` in the layer
controller rather than here.

---

## 8. `shift_register`

A 6-deep shift register that forms the six-column input window presented to the array.
`enable`, `rst`, `d_in` / `d_out`.

---

## 9. `acc_bank`

`#(DEPTH = 3025, AW = 12)` — a simple-dual-port 32-bit block RAM: one write port, one
synchronous read port, one clock. Four instances hold partial sums between the per-input-
channel passes of a layer. `DEPTH = 3025 = 55 × 55` covers the largest output plane
(`MAXOH × MAXOW`).

Synthesises to **4 RAMB36 each**, 16 total.

---

## 10. `fm_bank_mem_syn`

`#(NELEM = 524288)` — the feature-map memory.

### Structure

* **8 banks**, each 8 bits wide.
* Address decode is pure bit slicing: `bank = a[2:0]`, `intra-bank offset = a[23:3]`.
  Eight banks rather than six exist precisely so that bank and offset are bit slices and
  the decode needs **no dividers**.
* **6 read lanes** per cycle, each `{bank, offset}`; a decode stage registers which lane
  targets which bank, and a crossbar routes the six read data bytes back to the six lanes.
* Read latency **2 cycles**: cycle 0 presents `ren[5:0]` / `ra[143:0]`; cycle 1 takes each
  bank's read address from the lane targeting it and the BRAM output registers; cycle 2 the
  crossbar output `rq[47:0]` is valid.
* One write port (`we`, `wa[23:0]`, `wd[7:0]`).

### Bank-conflict condition

Six lanes are conflict-free when they hit six different banks. For the convolution feeder
this holds when the **row stride is odd**: the six window columns are `WS` bytes apart
(`i·WS`, distinct modulo 8 for `i = 0…5`) and the top rows are six consecutive addresses.
The feeder therefore uses the smallest stride ≥ the row width that is **≡ 1 (mod 6)**, which
satisfies the odd condition and also keeps the six column offsets distinct. Measured: 0 bank
conflicts across all five layers.

`NELEM = 524288 B` (512 KiB) synthesises to **128 RAMB36** — 8 banks × 8 bits × two
depth chains, because a RAMB36 tops out at 32,768 × 1 and each bank is 65,536 deep.

---

## 11. AXI wrapper (`rtl/axi/`)

Not part of the out-of-context block, but included so the design can be driven from a
processing system.

| module | function |
|---|---|
| `conv_core_axi` | AXI4-Lite slave around `conv_core_top`: configuration registers, byte-stream image load, `START` / `DONE`, and a read window over the captured output. Instantiates `wt_ram` and `bias_ram` as host-writable weight and bias stores. Parameterised by `OUTDEPTH` (output capture buffer, default 262,144 B), `NPASS`, `DLAT`, and initialisation file names. |
| `wt_axi` | AXI4 read master that streams weight passes from DDR. Same `req` / `req_idx` / `back_ready` / `swap` / `front` interface as the ROM and RAM, so the core is unchanged. Parameterised by `BASE_ADDR`, `PASS_BYTES = 36`, `AXI_ID`. |
| `wt_rom` | On-chip weight ROM, `NPASS` passes, `LAT` request latency, `$readmemh` initialisation. |
| `wt_ram` | Same read interface with a host write port, so weights can be changed without resynthesis. |
| `bias_rom` / `bias_ram` | int32 bias table, one synchronous read; `bias_ram` adds a host write port. |
| `axi4_ram_slave` | AXI4 read-slave memory model. Charges **one round-trip latency per burst**, then streams beats back-to-back — charging latency per beat would make any pipelined master look starved. Verification only. |

Address map and the host sequence for one layer: [REGISTER_MAP.md](REGISTER_MAP.md).

---

## 12. Streaming summary

| resource | rate |
|---|---|
| feature-map reads | 6 bytes/cycle while a window event is active |
| weight input | 36 bytes per pass, one pass buffered ahead |
| output writes | up to 1 byte/cycle during a drain |
| bias reads | 1 int32 per output-channel group, 1-cycle latency |
| weight traffic per image | 2.47 MB (554 OP/byte) |
