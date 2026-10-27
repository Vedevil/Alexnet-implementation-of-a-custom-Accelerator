// matrix_sum.v -- reduces the 36 per-PE partial products of one window event to a single
// output pixel, and sequences the reduction across input channels.

module matrix_sum (
    input clk,
    input rst,
    input acc_en,                    // pulse: this cycle's 36 pe_acc values are valid, sum them in
    input [15:0] taps_per_pixel,      // number of accumulate cycles that make up one output
                                      // pixel's reduction. A single tap already sums all 36
                                      // PE lanes in one cycle, so taps_per_pixel = 1 completes
                                      // one pass: one 3x3 sub-kernel over one input channel.
                                      // conv_layer_syn drives it as the constant 1 and sequences
                                      // the passes itself.
    input [36*16 -1:0] pe_acc,       // 36 PEs, each a signed 16-bit product
    output reg signed [21:0] final_sum,
    output reg result_valid          // one-cycle pulse: final_sum holds one completed output pixel
);

wire [15:0] pe_acctemp [0:35];
genvar i;
generate
  for (i = 0; i < 36; i = i + 1) begin
       assign pe_acctemp[i] = pe_acc[i*16 +: 16];
    end
endgenerate

// Combinational sum of all 36 PE products for THIS cycle's lap.
// (Previously this was 9 non-blocking assigns to the same reg per quadrant inside one
//  clocked always block. Non-blocking assigns in a loop all read the pre-loop value of
//  their target, so only the LAST iteration's term ever actually landed -- the other 8
//  of 9 terms per quadrant were silently dropped every single cycle.)
integer k;
reg signed [21:0] lap_sum_comb;
always @(*) begin
    lap_sum_comb = 0;
    for (k = 0; k < 36; k = k + 1) begin
        lap_sum_comb = lap_sum_comb + $signed(pe_acctemp[k]);
    end
end

reg signed [21:0] running_total;
reg [15:0] tap_count;

always @(posedge clk) begin
    if (rst) begin
        running_total <= 0;
        tap_count     <= 0;
        final_sum     <= 0;
        result_valid  <= 0;
    end
    else begin
        result_valid <= 0; // default -- only pulses on the cycle a pixel completes
        if (acc_en) begin
            if (tap_count == taps_per_pixel - 1) begin
                // last tap for this output pixel: fold this lap in and emit
                final_sum     <= running_total + lap_sum_comb;
                running_total <= 0;
                tap_count     <= 0;
                result_valid  <= 1;
            end
            else begin
                running_total <= running_total + lap_sum_comb;
                tap_count     <= tap_count + 1;
            end
        end
    end
end

endmodule
