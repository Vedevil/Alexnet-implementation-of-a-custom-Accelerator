`timescale 1ns / 1ps
// =============================================================================
//  bias_rom -- int32 bias table, 1-cycle synchronous read.
//
//  Matches what conv_layer_syn expects: bias_addr presented, bias_data valid the
//  next cycle (it is consumed in the registered drain pipeline, see the RTL's
//  "synchronous bias read (1 cycle)" note).
//    bias_addr = g*4 + dch   ->  one int32 per output channel
// =============================================================================
module bias_rom #(
    parameter NOBJ = 256,
    parameter INIT = "mv_b.hex"
) (
    input clk,
    input [15:0] addr,
    output signed [31:0] data
);
    localparam AW = $clog2(NOBJ);
    (* rom_style = "block" *) reg signed [31:0] bm [0:NOBJ-1];
    integer i;
    initial begin
        for (i = 0; i < NOBJ; i = i + 1) bm[i] = 32'sd0;
        if (INIT != "") $readmemh(INIT, bm);
    end
    reg signed [31:0] q;
    wire [AW-1:0] ai = addr[AW-1:0];
    always @(posedge clk) q <= bm[(addr < NOBJ) ? ai : {AW{1'b0}}];
    assign data = q;
endmodule
