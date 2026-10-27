// fm_bank.v -- one 8-bit block-RAM bank of the feature-map memory: independent write and
// read addresses, one-cycle synchronous read.

module fm_bank #(parameter DEPTH = 1024, parameter AW = 10) (
    input clk, input we, input [AW-1:0] wa, input [7:0] wd, input [AW-1:0] ra, output reg [7:0] rd
);
    (* ram_style = "block" *) reg [7:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule
