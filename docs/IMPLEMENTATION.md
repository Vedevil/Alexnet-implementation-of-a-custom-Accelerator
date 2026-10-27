# Implementation results

Measured post-route. Tool: **Vivado 2025.2** (lin64). Device `xczu7ev-ffvc1156-2-E`, speed
file −2, temperature grade E, production characterisation. Design state **Routed**.
Top `conv_core_top`, synthesised **out of context**
(`-mode out_of_context -flatten_hierarchy rebuilt`).

Out-of-context synthesis leaves every port unmapped to a package pin. `Bonded IOB = 0` in the
report confirms it applied, and it means these figures describe the accelerator block, not a
complete system.

---

## 1. Utilisation

| resource | used | available | util |
|---|---|---|---|
| CLB LUTs | **5,300** | 230,400 | **2.30 %** |
| — LUT as Logic | 5,297 | 230,400 | 2.30 % |
| — LUT as Memory | 3 (SRL16E) | 101,760 | <0.01 % |
| CLB Registers | **2,404** | 460,800 | **0.52 %** |
| CARRY8 | 445 | 28,800 | 1.55 % |
| CLB | 1,083 | 28,800 | 3.76 % |
| Block RAM Tile (RAMB36) | **144** | 312 | **46.15 %** |
| RAMB18 | 0 | 624 | 0 % |
| URAM | 0 | 96 | 0 % |
| DSP48E2 | **25** | 1,728 | **1.45 %** |
| BUFGCE | 1 | 208 | 0.48 % |
| Bonded IOB | 0 | 360 | 0 % |
| Unique control sets | 29 | 57,600 | 0.05 % |

Block RAM is the binding resource at 46 %; everything else is under 4 %.

## 2. Where it goes

| instance | module | LUTs | FFs | RAMB36 | DSP |
|---|---|---|---|---|---|
| `conv_core_top` | (top) | 5,300 | 2,404 | 144 | 25 |
| — `(conv_core_top)` | config register stage | 0 | **133** | 0 | 0 |
| `core` | `conv_layer_syn` | 4,587 | 2,119 | 16 | **25** |
| — `accb[0..3].bank` | `acc_bank` | 222 each | 0 | **4 each = 16** | 0 |
| — `engine` | `CNN_engine` | 3,146 | 1,536 | 0 | 0 |
| — — `row_gen[0..35]` | `PE` | **84 each** | 32 each | 0 | **0** |
| — — `blk_instance` | `block_sum` | 311 | 313 | 0 | 0 |
| `mem` | `fm_bank_mem_syn` | 713 | 152 | **128** | 0 |
| — `bnk[0..7].u` | `fm_bank` | 72–168 each | 1 each | **16 each** | 0 |

### Two things the implementation decided that the estimate got wrong

**DSP48E2: 25, not 36+.** The 36 PE multipliers synthesise into **LUTs** (~84 LUTs each,
0 DSP). All 25 DSP48E2 blocks are in `conv_layer_syn` and implement the feature-map
**address arithmetic**. DSPs are the scarcer resource, so this is a defensible choice — but
it puts the address multiply on the critical path, which is exactly where timing is decided.

**RAMB36: 144, not 140.** The feature-map memory is 128 blocks (8 banks × 8 bits × two
depth chains, since a RAMB36 is at most 32,768 × 1 and each bank is 65,536 deep). The
accumulate banks are **4 blocks each**, not 3: a 32-bit × 3,025 bank needs four. 128 + 16 =
144. A yosys estimate of 140 used 3 per accumulate bank; the synthesised figure is 144.

## 3. Timing

Constraint: `create_clock -period 6.667` on `clk` (149.99 MHz), plus per-port input and
output delays in `constraints/zcu104_ooc.xdc`.

| metric | value |
|---|---|
| **WNS** | **+0.112 ns (MET)** |
| TNS | 0.000 ns |
| Failing setup endpoints | **0** of 11,120 |
| Intra-clock `clk` | WNS +0.112, 0 of 9,196 |
| Inter-clock paths | none (single clock) |
| **WHS** | **+0.045 ns (MET)** |
| Failing hold endpoints | **0** of 11,120 |
| WPWS | +2.791 ns |
| Failing pulse-width endpoints | 0 of 2,702 |
| `async_default` group | WNS +2.879, 0 failing |

**Achieved frequency: 6.667 − 0.112 = 6.555 ns → 152.5 MHz.**
The 150 MHz target is met with 0.112 ns of margin. The 152.5 MHz figure is the slack of this
netlist, not a design point.

### Worst path overall

```
Slack (MET): +0.112 ns
Source:      mem/bnk[5].u/mem_reg_bram_8/CLKBWRCLK      (RAMB36E2)
Destination: fm_q_o[3]                                  (output port)
```

This is an out-of-context artefact: `fm_q_o` leaves the block with no downstream capture
register, so `set_output_delay` charges the full external budget against the last BRAM read.
In a system this net lands in a FIFO or an AXI register slice. The register-to-register
report below is the honest number for the datapath.

### Worst register-to-register path

```
report_timing -delay_type max -max_paths 5 \
    -from [all_registers -clock clk] -to [all_registers -clock clk]

Slack (MET):  +0.138 ns
Source:       q_cfg_h_reg[0]                              (FDCE, config register stage)
Destination:  core/fm_a_c0__4/DSP_OUTPUT_INST/ALU_OUT[13]
Data path:    6.524 ns   (logic 4.332 ns = 66.4 %, route 2.192 ns = 33.6 %)
Logic levels: 22   (CARRY8=5, DSP_A_B_DATA=1, DSP_ALU=3, DSP_C_DATA=1, DSP_M_DATA=1,
                    DSP_MULTIPLIER=1, DSP_OUTPUT=2, DSP_PREADD_DATA=1,
                    LUT2=2, LUT4=1, LUT5=1, LUT6=3)
Clock skew:   +0.015 ns        Clock uncertainty: 0.035 ns
```

All five reported worst paths are the same cone: the configuration register into the address
multiply inside the DSP48E2 cascade (`fm_a_c2` ALU → `PCIN[47]` → `fm_a_c0` ALU). The
source is the flip-flop of the config register stage, which is the point of that stage.

The cone is 22 levels and 66 % logic because the address expression is genuinely a 6.5 ns
combinational function. Registering its inputs makes it a clean register-to-register path;
it does not shorten the cone. Any further frequency requires pipelining the address
generator internally.

## 4. Power

Vectorless — no SAIF or VCD has been applied. Confidence **Medium**.

| metric | value |
|---|---|
| Total on-chip | **0.798 W** |
| Dynamic | **0.204 W** |
| Device static | 0.594 W (74 %) |
| Junction temperature | 25.8 °C |
| Max ambient | 99.2 °C |
| Effective θJA | 1.0 C/W |

| component | power | used |
|---|---|---|
| Block RAM | 0.092 W | 144 |
| Signals | 0.050 W | 10,161 |
| CLB logic | 0.028 W | 10,332 |
| Clocks | 0.018 W | 3 |
| DSPs | 0.016 W | 25 |

Static dominates at this utilisation, so the dynamic figure is the meaningful one — and being
vectorless it is an activity bound rather than a measured trace.

Energy per operation at the operating point: **54 pJ/OP dynamic**, 212 pJ/OP including
static.

## 5. Latency and throughput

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

150 MHz is implemented and closed. 200 MHz is the same cycle counts at a higher clock and is
**not** reachable with this netlist. Utilisation and per-OP energy are frequency-invariant;
only latency and throughput scale.

**Where the 34.9 % goes.** A pass always performs 36 MACs, but a 3×3 sub-kernel of a 5×5
layer only carries 25 real taps (69 % useful), and the row sweep needs OH+3 window events to
cover OH output rows. Along with the six-cycle rotation overhead and the drain, that gives
34.9 % of the 36-lane peak.

## 6. Methodology notes

* **Order matters in a non-project flow.** `read_xdc` executes constraints immediately, and
  the xdc references `get_ports clk`, so it must come **after** `synth_design`. Reading it
  first raises `[Common 17-53] No open design`. `scripts/run_ooc.tcl` enforces the order
  `read_verilog → synth_design → read_xdc → opt_design → place_design → route_design`.
* **Batch mode only.** Running the same script through the GUI with a project open changes
  the meaning of `read_verilog` (it becomes "add file to project") and the flow then has no
  open design.
* **Out of context, never in context.** In-context synthesis maps every port to a pin and
  fails with `[Place 30-58]` on a port-count mismatch. A portless wrapper as top yields
  `[Place 30-494]`, an empty design.
* **Report endpoints.** The design-level count is 11,120 endpoints (9,196 intra-clock plus
  the I/O paths). All are met.

## 7. Reproducing

```bash
vivado -mode batch -source scripts/run_ooc.tcl
```

Writes `util.rpt`, `util_hier.rpt`, `util_synth.rpt`, `util_synth_hier.rpt`, `timing.rpt`,
`timing_reg2reg.rpt`, `power.rpt`, and the post-synthesis and routed checkpoints.
`scripts/run_ooc_project.tcl` produces the same reports through `add_files` and
`launch_runs` when the non-project flow is unavailable on the host.
