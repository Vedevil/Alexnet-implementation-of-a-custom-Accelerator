// fm_bank_mem_syn.v -- synthesizable banked feature-map memory. 8 simple-dual-port BRAM
// banks (bank = a[2:0], depth a[23:3]), 6 read lanes through a decode stage and a lane
// crossbar, one write port.
// fm_bank_mem_syn: SYNTHESIZABLE banked feature-map memory. 8 simple-dual-port BRAM banks (bank = a[2:0], depth a[23:3]),
// 6 read lanes through a decode stage + lane crossbar, 1 write port. Read latency is 2 cycles:
//   cycle 0 address presented (ren/ra)  ->  stage 1: bank / intra-address decode registered
//   cycle 1 each bank's read address taken from the lane that targets it, BRAM sync read  ->  stage 2: lane crossbar output
// Conflict-free as long as the 6 enabled lanes hit 6 different banks. For the conv feeder this holds when the row stride WS is
// ODD: window columns are 6 rows apart (addresses differ by i*WS, distinct mod 8 for i = 0..5) and top rows are 6 consecutive
// addresses. (8 banks instead of 6 so bank/depth are bit slices - no dividers, a much smaller decode.)
module fm_bank_mem_syn #(parameter NELEM = 524288) (
    input clk,
    input we, input [23:0] wa, input [7:0] wd,
    input [5:0] ren, input [6*24-1:0] ra, output [47:0] rq
);
    localparam NB  = 8;
    localparam BD  = (NELEM + NB - 1) / NB;
    localparam BAW = $clog2(BD);

    // ---- stage 1: decode (bit slices) ----
    reg [5:0] ren1; reg [2:0] bk1 [0:5]; reg [BAW-1:0] ia1 [0:5];
    integer i, b;
    always @(posedge clk) begin
        for (i = 0; i < 6; i = i + 1) begin
            ren1[i] <= ren[i];
            bk1[i]  <= ra[i*24 +: 3];
            ia1[i]  <= ra[i*24 + 3 +: BAW];
        end
    end
    // ---- bank read address = intra address of the lane that targets that bank ----
    reg [BAW-1:0] bra [0:NB-1];
    always @(*) begin
        for (b = 0; b < NB; b = b + 1) begin
            bra[b] = 0;
            for (i = 0; i < 6; i = i + 1) if (ren1[i] && bk1[i] == b) bra[b] = ia1[i];
        end
    end
    // ---- banks ----
    wire [7:0] bq [0:NB-1];
    wire [BAW-1:0] wia = wa[3 +: BAW];
    wire [2:0]     wbk = wa[2:0];
    genvar g;
    generate for (g = 0; g < NB; g = g + 1) begin : bnk
        fm_bank #(.DEPTH(BD), .AW(BAW)) u (.clk(clk), .we(we && (wbk == g)), .wa(wia), .wd(wd), .ra(bra[g]), .rd(bq[g]));
    end endgenerate
    // ---- stage 2: crossbar ----
    reg [5:0] ren2; reg [2:0] bk2 [0:5];
    always @(posedge clk) begin
        ren2 <= ren1;
        for (i = 0; i < 6; i = i + 1) bk2[i] <= bk1[i];
    end
    generate for (g = 0; g < 6; g = g + 1) begin : xb
        assign rq[g*8 +: 8] = ren2[g] ? bq[bk2[g]] : 8'h00;
    end endgenerate

    // synthesis translate_off
    function [7:0] peek; input [23:0] a;
        begin
            case (a[2:0])
                0: peek = bnk[0].u.mem[a>>3]; 1: peek = bnk[1].u.mem[a>>3]; 2: peek = bnk[2].u.mem[a>>3]; 3: peek = bnk[3].u.mem[a>>3];
                4: peek = bnk[4].u.mem[a>>3]; 5: peek = bnk[5].u.mem[a>>3]; 6: peek = bnk[6].u.mem[a>>3]; default: peek = bnk[7].u.mem[a>>3];
            endcase
        end
    endfunction
    integer p, q;
    always @(posedge clk) for (p = 0; p < 6; p = p + 1) for (q = 0; q < p; q = q + 1)
        if (ren1[p] && ren1[q] && bk1[p] == bk1[q]) $display("BANK CONFLICT lanes %0d,%0d bank %0d", p, q, bk1[p]);
    // synthesis translate_on
endmodule
