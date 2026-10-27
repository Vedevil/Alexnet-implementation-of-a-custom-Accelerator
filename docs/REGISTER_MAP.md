# Register map

`conv_core_axi` presents the whole accelerator through one AXI4-Lite slave: layer
configuration, image load, weight and bias load, start/done, and output readback.

```
0x0000_0000 .. 0x0000_00FF   control and configuration registers (32-bit)
0x0100_0000 .. +OUTDEPTH-1   read window onto the captured output bytes
```

`OUTDEPTH` defaults to 262,144 bytes.

---

## Registers

| offset | name | access | bit0 | meaning |
|---|---|---|---|---|
| `0x00` | `CONTROL` | W | START | write 1 to start a layer; self-clearing |
| `0x00` | `CONTROL` | R | — | bit 0 busy, bit 1 done, bit 2 output writes seen |
| `0x04` | `CYCLES` | R | — | clocks elapsed since START (latency measurement) |
| `0x08` | `CFG_H` | W | — | input height |
| `0x0C` | `CFG_W` | W | — | input width |
| `0x10` | `CFG_IC` | W | — | input channels |
| `0x14` | `CFG_OC` | W | — | output channels — **must be a multiple of 4** |
| `0x18` | `CFG_K` | W | — | kernel size |
| `0x1C` | `CFG_PAD` | W | — | padding |
| `0x20` | `CFG_SHIFT` | W | — | requantisation shift |
| `0x24` | `CFG_WS_IN` | W | — | input row stride — **must satisfy `% 6 == 1`** |
| `0x28` | `CFG_WS_OUT` | W | — | output row stride — **must satisfy `% 6 == 1`** |
| `0x2C` | `CFG_IN_BASE` | W | — | input base address in the feature-map memory |
| `0x30` | `CFG_OUT_BASE` | W | — | output base address |
| `0x34` | `IN_PTR` | R/W | — | image load pointer |
| `0x38` | `IN_DATA` | W | — | push one byte at `IN_PTR`; `IN_PTR` increments |
| `0x3C` | `ID` | R | — | `0x414C4E54` — presence check |
| `0x40` | `WT_PTR` | R/W | — | word pointer into the weight store |
| `0x44` | `WT_DATA` | W | — | write one 32-bit weight word; `WT_PTR` increments |
| `0x48` | `BIAS_PTR` | R/W | — | index into the bias table |
| `0x4C` | `BIAS_DATA` | W | — | write one int32 bias; `BIAS_PTR` increments |

---

## Host sequence for one layer

```python
# 1. presence check
assert read(0x3C) == 0x414C4E54

# 2. configure
write(0x08, H);  write(0x0C, W)
write(0x10, IC); write(0x14, OC)          # OC % 4 == 0
write(0x18, K);  write(0x1C, pad)
write(0x20, shift)
write(0x24, WS_IN);  write(0x28, WS_OUT)  # both % 6 == 1
write(0x2C, IN_BASE); write(0x30, OUT_BASE)

# 3. weights: one 288-bit pass is 9 x 32-bit words, passes back to back
write(0x40, 0)
for word in weight_words:                 # NPASS * 9 words
    write(0x44, word)

# 4. bias: one int32 per output channel
write(0x48, 0)
for b in bias:
    write(0x4C, b & 0xFFFFFFFF)

# 5. input image: padded rows, row stride WS_IN, (IC * H) rows
write(0x34, IN_BASE)
for byte in padded_image:
    write(0x38, byte)

# 6. run
write(0x00, 1)                            # START
while not (read(0x00) >> 1) & 1:          # poll done
    pass
cycles = read(0x04)

# 7. read back: OC rows of OH, each of width OW, row stride WS_OUT
out = [read(0x01000000 + a) & 0xFF for a in address_list]
```

`host/run_layer_pynq.py` implements exactly this sequence for PYNQ and also computes the
expected result with the same numpy model, so a board run can be compared element by
element.

---

## Constraints the host must respect

| parameter | constraint | why |
|---|---|---|
| `OC` | multiple of 4 | a pass computes four output channels, one per array quadrant |
| `WS_IN`, `WS_OUT` | `≡ 1 (mod 6)` | makes the six window columns land on six different memory banks; the feeder uses the smallest such stride ≥ the row width |
| image layout | `IC · H` rows of stride `WS_IN`, row width `W` | the address generator advances by `WS_IN` per row |
| output layout | `OC · OH` rows of stride `WS_OUT`, row width `OW` | same, on the write side |
| weight image | `NPASS` passes of 9 words; pass order `((g·IC + ic)·NTD + ty)·NTD + tx` | see [DATAFLOW.md](DATAFLOW.md) §6 |
| output capture | `OC · OH · OW` bytes ≤ `OUTDEPTH` | the read window is a flat array |

`host/gen_layer.py` generates all three images in the required layout; `weight_stream`,
`pad_image` and `ws_for` in that file are the reference implementations.
