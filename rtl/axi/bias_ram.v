`timescale 1ns / 1ps
// =============================================================================
//  bias_ram -- int32 bias table with a host write port (runtime-loadable),
//  1-cycle synchronous read for the accelerator. Same read timing as bias_rom.
// =============================================================================
module bias_ram #(
    parameter NOBJ = 1024
) (
    input clk,
    input        we,
    input [15:0] wa,
    input [31:0] wd,
    input [15:0] addr,
    output signed [31:0] data
);
    localparam AW = $clog2(NOBJ);
    reg signed [31:0] bm [0:NOBJ-1];
    integer i;
    initial for (i = 0; i < NOBJ; i = i + 1) bm[i] = 32'sd0;

    always @(posedge clk) if (we) bm[wa % NOBJ] <= wd;

    reg signed [31:0] q;
    wire [AW-1:0] ai = addr[AW-1:0];
    always @(posedge clk) q <= bm[(addr < NOBJ) ? ai : {AW{1'b0}}];
    assign data = q;
endmodule
