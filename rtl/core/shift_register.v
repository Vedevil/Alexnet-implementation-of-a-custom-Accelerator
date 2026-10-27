// shift_register.v -- 6-deep shift register used to form the 6-column input window that is
// presented to the array.

module shift_register(
  input  clk,
  input  enable,
  input  rst,
  input  d_in,
  output d_out
);
  reg [5:0] shift;
 
  assign d_out = shift[5];
  
  always @(posedge clk or posedge rst) begin
    if (rst)
        begin
        shift <= 0;
        end
    else
        begin
        shift[0]   <= d_in;
        shift[5:1] <= {shift[4:1],shift[0] & enable};
        end
    end
   
endmodule
