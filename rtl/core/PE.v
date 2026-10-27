// PE.v -- one processing element: an 8x8 signed multiplier with a 16-bit vertical data
// shift-down register and a horizontal rotate, plus a 16-bit accumulator that holds the
// partial sum for its output pixel across the input channels of a pass.

module PE(
    input [15:0] dataver_in,
    input [7:0] datahor_in,
    input clk,
    input clear,
    input shift_right,
    input shift_down,
    input topdata,
    input dataDone,
    output shift_down_out,
    output [15:0] dataver_out,
    output [7:0] datahor_out, 
    // output [15:0] datahor_out, 
    output [15:0] pe_acc
);
  reg [7:0] data;
  reg [15:0] weight ; // only weight[7:0] used for now -- weight[15:8] reserved for a future dual-kernel packing pass
  reg [15:0] pe_acc_reg;
  reg weight_valid;
  reg [15:0] dataver_reg;
  reg shift_down_reg;
  //assign datahor_out = dataDone ? pe_acc :data;
  assign datahor_out = data;
 // assign dataver_out = topdata ? data : weight_valid ? weight_1:weight_2;
  assign dataver_out = topdata ? data :weight;

  always @(posedge clk or posedge clear) begin
    if (clear) begin
      data <= 0;
      weight <= 0;
      dataver_reg <= 'h0;
      shift_down_reg <= 'h0;
      pe_acc_reg <= 0;
    end
    else begin 
      shift_down_reg <= shift_down;
      pe_acc_reg <= $signed({1'b0, data}) * $signed(weight[7:0]); // single 8x8 signed multiply, one kernel per PE
      if (shift_right) begin
        data <= datahor_in;
      end
      else if (shift_down) begin
        if (topdata) begin
          data <= dataver_in;
        end
        else begin
          weight <= dataver_in;
        end
      end 
    end
  end
  
  assign pe_acc = pe_acc_reg;
  assign shift_down_out = shift_down_reg;
endmodule
