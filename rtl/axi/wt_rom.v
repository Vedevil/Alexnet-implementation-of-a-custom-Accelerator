`timescale 1ns / 1ps
// =============================================================================
//  wt_rom -- SYNTHESIZABLE replacement for wt_dma.v
//
//  Same interface and timing as wt_dma (req / req_idx / back_ready / swap / front),
//  so conv_layer_syn is untouched, but the weights live in a single-port ROM
//  instead of a behavioural byte array:
//
//    wt_dma :  reg [7:0] ddr[NBYTES];  -> reads 36 bytes/cycle = 36 read ports
//                                         (will NOT map to BRAM; becomes registers)
//    wt_rom :  reg [287:0] wmem[NPASS] -> ONE read port, maps to BRAM cleanly
//
//  The 36 bytes of a pass are pre-packed offline into one 288-bit word
//  (byte j -> bits [8j +: 8], matching w_front[widx*48 + c*8 +: 8]).
//  Pack them with:  python3 gen_layer.py pack
//
//  For the CIFAR-scale demo NPASS is a few hundred, so this is 1-2 BRAMs.
//  For real AlexNet, replace this module with an AXI4 read master that streams
//  the same 288-bit word from PS DDR -- the rest of the design is unchanged.
// =============================================================================
module wt_rom #(
    parameter NPASS = 64,          // number of weight passes held in the ROM (depth)
    parameter LAT   = 2,           // request -> back_ready latency (cycles)
    parameter INIT  = "mv_w288.hex" // $readmemh file, one 288-bit word per pass
) (
    input clk, input rst,
    input req, input [31:0] req_idx, output reg back_ready,
    input swap, output [287:0] front
);
    localparam AW = (NPASS <= 1) ? 1 : $clog2(NPASS);
    (* rom_style = "block" *) reg [287:0] wmem [0:NPASS-1];
    reg [287:0] buf0, buf1;
    reg sel;                       // front = sel ? buf1 : buf0
    reg busy;
    reg [31:0] cnt, idx;

    integer i;
    initial begin
        for (i = 0; i < NPASS; i = i + 1) wmem[i] = 288'd0;
        if (INIT != "") $readmemh(INIT, wmem);
    end

    assign front = sel ? buf1 : buf0;

    // one synchronous read port
    reg [287:0] q;
    wire [AW-1:0] wi = idx[AW-1:0];
    always @(posedge clk) q <= wmem[(idx < NPASS) ? wi : {AW{1'b0}}];

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            sel <= 0; busy <= 0; back_ready <= 0; cnt <= 0; idx <= 0; buf0 <= 0; buf1 <= 0;
        end else begin
            if (swap) begin sel <= ~sel; back_ready <= 0; end
            if (req && !busy) begin
                busy <= 1; cnt <= 0; idx <= req_idx; back_ready <= 0;
            end else if (busy) begin
                if (cnt >= LAT - 1) begin
                    if (sel) buf0 <= q; else buf1 <= q;      // back buffer
                    back_ready <= 1; busy <= 0;
                end else cnt <= cnt + 1;
            end
        end
    end
endmodule
