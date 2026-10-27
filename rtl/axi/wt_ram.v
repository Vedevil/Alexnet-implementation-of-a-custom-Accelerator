`timescale 1ns / 1ps
// =============================================================================
//  wt_ram -- weight store with a host WRITE port (replaces wt_rom for testing).
//
//  Same req/swap/front read interface as wt_rom, but the contents are written at
//  runtime over AXI-Lite instead of being baked in with $readmemh. That removes
//  the rebuild-and-resynthesise loop: change the layer in Python, not in Vivado.
//
//  Storage is NPASS x 288 bits held as NPASS*9 32-bit words, so the host writes
//  plain 32-bit words (WT_DATA) and the hardware needs no division:
//      word address = pass*9 + beat          pass*9 = (pass<<3) + pass
//
//  A pass is assembled with one word read per cycle (9 cycles), which is
//  negligible next to the ~680 cycles of compute per pass.
// =============================================================================
module wt_ram #(
    parameter NPASS = 512
) (
    input clk, input rst,
    // host write port
    input        we,
    input [15:0] wa,               // 32-bit word address, 0 .. NPASS*9-1
    input [31:0] wd,
    // accelerator read interface (identical to wt_rom / wt_dma)
    input req, input [31:0] req_idx, output reg back_ready,
    input swap, output [287:0] front
);
    localparam NW = NPASS * 9;

    reg [31:0] wmem [0:NW-1];
    reg [287:0] buf0, buf1;
    reg sel;
    assign front = sel ? buf1 : buf0;

    integer i;
    initial begin
        for (i = 0; i < NW; i = i + 1) wmem[i] = 32'd0;
        buf0 = 0; buf1 = 0;
    end

    // ---- write port ----
    always @(posedge clk) if (we) wmem[wa % NW] <= wd;

    // ---- read / assemble ----
    reg        busy;
    reg [31:0] base;
    reg [3:0]  k;
    reg [31:0] q;

    wire [31:0] base_n = (req_idx << 3) + req_idx;      // req_idx * 9
    wire [31:0] ra     = base + k;

    always @(posedge clk) q <= wmem[ra % NW];

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            busy <= 0; back_ready <= 0; sel <= 0; base <= 0; k <= 0;
        end else begin
            if (swap) begin sel <= ~sel; back_ready <= 0; end

            if (!busy && req) begin
                busy <= 1; back_ready <= 0;
                base <= base_n;
                k    <= 0;
            end else if (busy) begin
                // q holds wmem[base + k-1] this cycle (registered read)
                if (k != 0) begin
                    if (sel) buf0[(k-1)*32 +: 32] <= q;
                    else     buf1[(k-1)*32 +: 32] <= q;
                end
                if (k == 9) begin
                    busy <= 0; back_ready <= 1;
                end else begin
                    k <= k + 1;
                end
            end
        end
    end
endmodule
