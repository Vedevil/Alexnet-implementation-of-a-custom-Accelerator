# Reproducing every number

Two independent tracks. The simulation track needs no FPGA and no vendor tools; the
implementation track needs Vivado 2025.2 and a licence that covers ZU+ devices.

```
requirements-sim.txt     python3, numpy
requirements-impl.txt    Vivado 2025.2 (xczu7ev is a CORE device)
```

---

## Track A — simulation and validation (no Vivado)

### Setup

```bash
sudo apt-get install -y iverilog        # provides iverilog and vvp
python3 -m pip install numpy
```

### One layer, three ways

```bash
# synthesizable top + on-chip ROM weight path
python3 host/gen_layer.py

# through the AXI4-Lite slave (register map, byte-stream load, start/done, readback)
python3 host/gen_layer.py --axi

# weights streamed over AXI4 from a DDR model
python3 host/gen_layer.py --ddr
```

Expected output for the default 13×13 layer:

```
layer   4 x 13 x 13  (pad 1)  K3  ->  8 x 13 x 13   shift 2
layout  ws_in 13  ws_out 13  obase 676  nout 1352  passes 8
cycles  5,449   ofm_writes 1,352
output  255 max, 123.0 mean, 645 saturated
check   1352/1352 bytes match
PASS    conv_core_top + wt_rom + bias_rom is bit-exact
```

### Memory-latency sweep

```bash
for L in 4 8 100 400; do python3 host/gen_layer.py --ddr --axilat $L; done
```

All four must report `1352/1352 bytes match`. Cycle counts rise with latency
(5,470 / 5,474 / 5,566 / 5,866) while the data stays identical.

### A larger layer

```bash
python3 host/gen_layer.py --big        # 27x27, IC 8, OC 16, K5 — ~6 minutes
```

Expected: `211,627 cycles`, `13,392/13,392 bytes match`.

### Full validation suite

```bash
cd validate && ./run_all.sh
```

Expected: **74 PASS, 0 FAIL, 5 NOTE**, about one minute. The notes are documented in
[VALIDATION.md](VALIDATION.md) §6.

### Notes

* `gen_layer.py` writes its `.hex` files and `.vvp` into `build/` (set `--outdir` to move
  it, `--keep` to retain the intermediates). Each run regenerates them, so two concurrent
  runs in the same directory will interfere.
* Both the testbenches and `validate/check_rtl.py` compile with `-DNPASS` and `-DDLAT`;
  `NPASS` must be at least the pass count of the layer under test, or the weight image is
  truncated. `gen_layer.py` computes it from the geometry and asserts the match.

---

## Track B — implementation

### Setup

* Vivado 2025.2, Linux. Ubuntu 22.04 is the vendor-supported platform; 24.04 works but is
  not formally supported for every tool.
* Device support: `xczu7ev` requires a **CORE** (or higher) licence. The free BASIC tier from
  2026.1 covers 7-series and ZU1–ZU7 only, so it is not sufficient.

### Run

```bash
vivado -mode batch -source scripts/run_ooc.tcl
```

The script locates the package root from its own path, reads the ten files in `rtl/core/`,
runs out-of-context synthesis, applies `constraints/zcu104_ooc.xdc` **after** synthesis,
then opt/place/route, and writes:

```
util.rpt  util_hier.rpt  util_synth.rpt  util_synth_hier.rpt
timing.rpt  timing_reg2reg.rpt  power.rpt
conv_core_top_synth.dcp  conv_core_top_routed.dcp
```

If the non-project flow is unavailable on the host (for example when the `xilinx::xsim` Tcl
app fails to load, which aborts `read_verilog`), use:

```bash
vivado -mode batch -source scripts/run_ooc_project.tcl
```

It produces the same reports through `add_files` and `launch_runs` and never calls
`read_verilog`.

### Expected results

| report | value |
|---|---|
| CLB LUTs | 5,300 |
| CLB Registers | 2,404 |
| RAMB36 | 144 |
| DSP48E2 | 25 |
| Bonded IOB | 0 |
| WNS | +0.112 ns, 0 failing |
| WHS | +0.045 ns, 0 failing |
| Achieved | 150 MHz closed (netlist ceiling 152.5 MHz) |
| Total power | 0.798 W (0.204 dynamic, 0.594 static) |

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for the full tables.

### Sanity checks if the numbers differ

| symptom | likely cause |
|---|---|
| `[Common 17-53] No open design` | `read_xdc` ran before `synth_design` |
| `[filemgmt 56-12] … already exists in the project, skipping` | the script was run from the GUI with a project open; use batch mode |
| `[Place 30-494]` empty design | `conv_core_top` is not the top |
| `[Place 30-58]` port mismatch | in-context synthesis instead of out-of-context |
| `Bonded IOB` not 0 | `-mode out_of_context` did not take effect |
| RAMB36 = 140 | an older accumulate-bank model; the synthesised figure is 144 |

### Regenerating accuracy results

```bash
cd accuracy
python3 train.py --dataset cifar10      # writes weights_cifar10.pt, train_cifar10.json
python3 train.py --dataset fmnist
python3 run_study.py                    # writes results_*.json
python3 sweep.py                        # calibration-percentile sweep
```

See `accuracy/README.md`. Training needs PyTorch; the resulting `.pt` files are committed so
the study can be rerun without retraining.

---

## Track C — on hardware (not performed)

`host/build_overlay.tcl` packages the AXI wrapper as an IP and can build a block design for
the ZCU104; `host/run_layer_pynq.py` drives it from PYNQ and compares the output against the
same numpy model. Neither has been run on a board, so no board result is reported anywhere in
this repository.
