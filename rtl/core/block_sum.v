// block_sum.v -- the four 3x3 adder trees, one per quadrant of the array, plus the
// valid-window mask. For every window event the six rotation steps s = 0..5 appear on
// pe_acc at ev+2+s.


// block_sum: the four 3x3 adder trees plus the valid-window mask.
// For every window event (see CNN_engine) the six rotation steps s=0..5 appear on pe_acc at ev+2+s.
// The ring is a 6-column circle, so a 3-column block sees a true (non-wrapped) window only for some s:
//   left  block (PE cols 0-2): s = 0,3,4,5 -> horizontal offset 0,3,2,1
//   right block (PE cols 3-5): s = 0,1,2,3 -> horizontal offset 3,2,1,0
// Each of the 4 blocks therefore delivers 4 distinct windows per event (16 outputs / event).
// Outputs are registered (one cycle after the pe_acc sample).
module block_sum (
    input clk, input rst, input en,
    input ev,
    input [36*16-1:0] pe_acc,
    output reg [79:0] blk_sum,
    output reg [3:0]  blk_valid,
    output reg [7:0]  blk_pos
);
    // v4: two pipeline stages so the 9-input adder trees meet timing at 150+ MHz
    //   stage 1: three 3-product row sums per block (+ valid mask / position)    stage 2: add the three row sums
    // Outputs for window event ev (cycle B) are valid at B+4+s (v3: B+3+s).
    reg ev_d1, active;
    reg [2:0] sidx;
    always @(posedge clk or posedge rst) begin
        if (rst) begin ev_d1 <= 0; active <= 0; sidx <= 0; end
        else if (en) begin
            ev_d1 <= ev;
            if (ev_d1) begin active <= 1; sidx <= 0; end
            else if (active) begin
                if (sidx == 3'd5) active <= 0; else sidx <= sidx + 1;
            end
        end
    end
    wire left_ok  = active && (sidx == 0 || sidx >= 3);          // s = 0,3,4,5
    wire right_ok = active && (sidx <= 3);                       // s = 0,1,2,3
    wire [1:0] left_pos  = (sidx == 0) ? 2'd0 : (3'd6 - sidx);   // 0,-,-,3,2,1
    wire [1:0] right_pos = 2'd3 - sidx[1:0];                     // 3,2,1,0

    reg signed [17:0] rs [0:11];                                 // block b, row r -> rs[b*3+r]
    reg [3:0] v1; reg [7:0] p1;
    integer bb, rr;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            for (bb = 0; bb < 12; bb = bb + 1) rs[bb] <= 0;
            v1 <= 0; p1 <= 0;
        end else if (en) begin
            for (bb = 0; bb < 4; bb = bb + 1)
                for (rr = 0; rr < 3; rr = rr + 1)
                    rs[bb*3+rr] <= $signed(pe_acc[((((bb >= 2) ? 3 : 0) + rr)*6 + ((bb % 2) ? 3 : 0) + 0)*16 +: 16])
                                 + $signed(pe_acc[((((bb >= 2) ? 3 : 0) + rr)*6 + ((bb % 2) ? 3 : 0) + 1)*16 +: 16])
                                 + $signed(pe_acc[((((bb >= 2) ? 3 : 0) + rr)*6 + ((bb % 2) ? 3 : 0) + 2)*16 +: 16]);
            v1 <= {right_ok, left_ok, right_ok, left_ok};
            p1 <= {right_pos, left_pos, right_pos, left_pos};
        end
    end
    always @(posedge clk or posedge rst) begin
        if (rst) begin blk_sum <= 0; blk_valid <= 0; blk_pos <= 0; end
        else if (en) begin
            blk_sum[ 0 +: 20] <= rs[0]  + rs[1]  + rs[2];
            blk_sum[20 +: 20] <= rs[3]  + rs[4]  + rs[5];
            blk_sum[40 +: 20] <= rs[6]  + rs[7]  + rs[8];
            blk_sum[60 +: 20] <= rs[9]  + rs[10] + rs[11];
            blk_valid <= v1; blk_pos <= p1;
        end
    end
endmodule
