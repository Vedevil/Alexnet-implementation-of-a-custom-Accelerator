// acc_bank.v -- one accumulate bank: a simple-dual-port block RAM, one write port and one
// synchronous read port, holding 32-bit partial sums between the per-input-channel passes
// of a layer.

// acc_bank: one accumulate bank = simple-dual-port BRAM, 1 write + 1 synchronous read port, one clock.
module acc_bank #(parameter DEPTH = 3025, parameter AW = 12) (
    input clk,
    input [AW-1:0] ra, output reg signed [31:0] rd,
    input we, input [AW-1:0] wa, input signed [31:0] wd
);
    (* ram_style = "block" *) reg signed [31:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule
