// conv_layer_syn.v -- one KxK (K = 3, 5, 7, 11, ...) stride-1 convolution layer with bias,
// ReLU and uint8 requantisation, built on CNN_engine. Contains the layer controller
// (feature-map address generation, weight-pass scheduling, bias/requant drain).
// conv_layer: one KxK (K=3,5,7,11..), stride-1 convolution layer (+bias, ReLU, uint8 requantize) on CNN_engine.
//
// Dataflow used: per pass the 6x6 PE array holds FOUR 3x3 kernels, one per quadrant:
//   TL=oc g*4+0  TR=oc g*4+1  BL=oc g*4+2  BR=oc g*4+3, all for the same input channel.
// A 6-column strip of the padded input is shifted in, rotated (4 horizontal output positions per block), then the
// window is slid UP one row per LOAD_TOP. Top blocks emit output row yt, bottom blocks row yt+3, so sweeping yt from
// OH-1 down to -3 (OH+3 events) gives every output row for all four channels.
// Partial sums over input channels accumulate in on-chip banks; after the last input channel the group is drained
// through bias + rounding shift + ReLU + saturate to 8 bit.
//
// KxK kernels are cut into NTD x NTD sub-kernels of 3x3 (NTD=ceil(K/3)); sub-kernel (ty,tx) is an ordinary 3x3 pass
// over the padded input shifted by (3ty,3tx); taps beyond K get weight 0. All sub-kernels of all input channels
// accumulate into the same banks.
//
// SYNTHESIZABLE version of conv_layer_mem (same dataflow, same results). Changes vs conv_layer_mem:
//   * accumulate banks = 4 separate simple-dual-port BRAMs (acc_bank) with a 2-stage pipelined read-modify-write
//   * no clear phase: the first pass of a group WRITES instead of adding
//   * registered feature-map address outputs (one extra read-latency cycle, folded into the prefetch distance)
//   * pipelined drain: 1-cycle synchronous accumulator and bias reads
//   * needs cnn_engine_fixed_v4.v (2-stage block_sum)
// MEMORY-AWARE version of conv_layer (same dataflow, same engine):
//   input fm  : 6 read lanes into fm_bank_mem, synchronous read of LAT cycles (LAT = 1..5). The feeder issues window
//               columns LAT cycles ahead of their use and prefetches the next top row during the rotation (it needs LAT <= 5),
//               so only the strip start pays LAT cycles. Addresses = in_base + (ic*H + y)*WS + x, WS % 6 == 1 (bank-conflict free).
//   weights   : streamed from DDR through wt_dma, pass-major, double buffered: pass p+1 is requested when pass p starts;
//               the controller stalls only if the DMA is not done when the next pass begins.
//   output fm : written to out_base + (oc*OH + oy)*WSO + ox (WSO = next layer's row stride).
module conv_layer_syn #(parameter MAXOH = 16, parameter MAXOW = 16, parameter LAT = 1) (
    input clk, input rst,
    input start, output reg done,
    input [7:0] cfg_h, input [7:0] cfg_w, input [15:0] cfg_ic, input [15:0] cfg_oc, input [7:0] cfg_k,
    input [7:0] cfg_pad, input [4:0] cfg_shift,
    input [7:0] cfg_ws_in, input [7:0] cfg_ws_out, input [23:0] cfg_in_base, input [23:0] cfg_out_base,

    output reg [5:0] fm_en, output reg [6*24-1:0] fm_a, input [47:0] fm_q,
    output reg w_req, output reg [31:0] w_req_idx, input w_back_ready, output reg w_swap, input [287:0] w_front,
    output [15:0] bias_addr, input signed [31:0] bias_data,
    output reg ofm_we, output reg [23:0] ofm_addr, output reg [7:0] ofm_data,
    output reg [31:0] stat_dma_stall, output reg [31:0] stat_pre
);
    localparam N = MAXOH * MAXOW;
    localparam LATE = LAT + 1;                    // memory read latency + registered address stage
    localparam AW = $clog2(MAXOH * MAXOW);
    // ---------------- derived geometry ----------------
    wire [8:0] OH = cfg_h + 2*cfg_pad - cfg_k + 1;
    wire [8:0] OW = cfg_w + 2*cfg_pad - cfg_k + 1;
    wire [3:0] NTD = (cfg_k + 2) / 3;               // sub-kernels per dimension
    wire [9:0] E  = OH + 3;                       // events per strip
    wire [15:0] NG = cfg_oc >> 2;                  // output-channel groups

    // ---------------- engine ----------------
    reg  drv_rst, weightValid, dataValid_r;
    reg  rd1;                                     // high in the LOAD_TOP cycle
    wire dataValid = dataValid_r | rd1;
    wire [0:47] horDataIn, verDataIn;
    reg  [47:0] top_reg;                           // prefetched top row for the next LOAD_TOP
    reg  [0:95] weightsIn;
    wire weightDone, dataDone, rotateDone, eng_wea, blk_ev;
    wire [9:0] eng_res_addr; wire signed [21:0] final_sum;
    wire [79:0] blk_sum; wire [3:0] blk_valid; wire [7:0] blk_pos;
    reg  signed [9:0] evidx;
    wire next_row = (evidx == $signed(E) - 1);

    CNN_engine engine (
        .clk(clk), .enable(1'b1), .reset(rst | drv_rst),
        .dataValid(dataValid), .weightValid(weightValid),
        .horDataIn(horDataIn), .verDataIn(verDataIn), .weightsIn(weightsIn),
        .next_row_data(next_row), .taps_per_pixel(16'd1),
        .final_sum(final_sum), .weightDone(weightDone), .dataDone(dataDone),
        .rotateDone(rotateDone), .res_addr(eng_res_addr), .wea(eng_wea),
        .blk_sum(blk_sum), .blk_valid(blk_valid), .blk_pos(blk_pos), .blk_ev(blk_ev));

    // ---------------- control state ----------------
    localparam S_IDLE=0, S_DRAINWAIT=1, S_PSTART=2, S_PSTART2=3, S_WRST1=4, S_WRST2=5, S_WV=6, S_WGAP=7, S_WFEED=8, S_WWAIT=9,
               S_WINSTART=10, S_WINPRE=11, S_WINFEED=12, S_EVWAIT=13, S_FLUSH=14, S_DRAIN=15, S_DONE=16;
    reg [4:0] state;
    reg [31:0] pidx;                               // index of the pass about to start (global, pass-major order)
    reg [2:0] ai; reg [3:0] pre;                   // window-column ISSUE index and prefetch counter
    reg [15:0] dy, dx;
    wire [3:0] NT = NTD * NTD;
    wire [31:0] total_passes = NG * cfg_ic * NT;
    reg [15:0] g, ic;
    reg [3:0] ty, tx;                              // sub-kernel (tile) being processed
    reg [9:0] x0;
    reg [2:0] widx, col_idx;
    reg [3:0] flush_cnt;
    reg [1:0] dch; reg [15:0] da;

    // ---------------- feature-map address generation (issue side) ----------------
    wire signed [10:0] yt0 = $signed({2'b0, OH}) - 1;
    wire signed [11:0] top_row_pad = yt0 - evidx - 1;   // padded-coordinate row that enters at the next LOAD_TOP
    wire win_issue = ((state == S_WINPRE) || (state == S_WINFEED)) && (ai < 6);
    wire tp_issue  = ev_d1 && !next_row;                // prefetch the next top row during the rotation
    wire [5:0] fm_en_c; wire [6*24-1:0] fm_a_c;
    always @(posedge clk) begin fm_en <= fm_en_c; fm_a <= fm_a_c; end    // address register (breaks the multiplier path)
    genvar i;
    generate for (i = 0; i < 6; i = i + 1) begin : fm_gen
        // window columns: lane i = row i, column x0+5-ai ; top row: lane i = column x0+i of the new row
        wire signed [12:0] roff = 3 * ty;
        wire signed [12:0] coff = 3 * tx;
        wire signed [12:0] yp = (tp_issue ? top_row_pad : (yt0 + i)) + roff;
        wire signed [12:0] xp = (tp_issue ? (x0 + i)    : (x0 + 5 - ai)) + coff;
        wire signed [12:0] y  = yp - cfg_pad;
        wire signed [12:0] x  = xp - cfg_pad;
        wire ok = (y >= 0) && (y < $signed({1'b0,cfg_h})) && (x >= 0) && (x < $signed({1'b0,cfg_w}));
        assign fm_en_c[i] = ok && (win_issue || tp_issue);
        assign fm_a_c[i*24 +: 24] = cfg_in_base + (ic * cfg_h + y) * cfg_ws_in + x;
    end endgenerate
    // lane-by-lane on purpose: the engine ports are ascending [0:47], fm_q/top_reg are descending [47:0]; a whole-vector
    // assign would reverse the lane order.
    generate for (i = 0; i < 6; i = i + 1) begin : lane_map
        assign horDataIn[i*8 +: 8] = fm_q[i*8 +: 8];    // window columns arrive LAT cycles after issue
        assign verDataIn[i*8 +: 8] = top_reg[i*8 +: 8];
    end endgenerate

    reg [7:0] tp_sr;                                    // tp_sr[j] is high j+1 cycles after tp_issue
    always @(posedge clk or posedge rst) begin
        if (rst) begin tp_sr <= 0; top_reg <= 0; end
        else begin
            tp_sr <= {tp_sr[6:0], tp_issue};
            if (tp_sr[LATE-1]) top_reg <= fm_q;
        end
    end

    integer wc;
    always @(*) for (wc = 0; wc < 6; wc = wc + 1) weightsIn[wc*16 +: 16] = {8'h00, w_front[widx*48 + wc*8 +: 8]};

    // ---------------- output tagging ----------------
    // block outputs of the window event whose strobe was at cycle B are valid at B+4+s -> tag captured at B+3 (ev_d3)
    reg ev_d1, ev_d2, ev_d3;
    reg signed [10:0] tag_yt; reg [9:0] tag_x0; reg tag_first;

    // ---------------- accumulate banks: decode (A) -> read (B) -> write, 4 independent BRAMs ----------------
    // A stage registers an update (valid, address, value); the bank read address is presented in the A cycle, the data
    // comes back in the B cycle where the sum is written. Same-address updates are >= 7 cycles apart (checked below).
    reg  [3:0] Av, Bv; reg Af, Bf;
    reg  [AW-1:0] Aa [0:3]; reg [AW-1:0] Ba [0:3];
    reg signed [31:0] Ad [0:3]; reg signed [31:0] Bd [0:3];
    wire drain_rd = (state == S_DRAIN);
    reg  [AW-1:0] drain_ra;
    wire signed [31:0] rdq [0:3];
    integer b;
    always @(posedge clk or posedge rst) begin
        if (rst) begin Av <= 0; Bv <= 0; Af <= 0; Bf <= 0; end
        else begin
            for (b = 0; b < 4; b = b + 1) begin : stageA
                integer ox, oy;
                ox = tag_x0 + blk_pos[2*b +: 2];
                oy = (b < 2) ? tag_yt : (tag_yt + 3);
                Av[b] <= blk_valid[b] && (ox < OW) && (oy >= 0) && (oy < OH);
                Aa[b] <= oy * OW + ox;
                Ad[b] <= $signed(blk_sum[20*b +: 20]);
            end
            Af <= tag_first;
            Bv <= Av; Bf <= Af;
            for (b = 0; b < 4; b = b + 1) begin Ba[b] <= Aa[b]; Bd[b] <= Ad[b]; end
        end
    end
    genvar gb;
    generate for (gb = 0; gb < 4; gb = gb + 1) begin : accb
        acc_bank #(.DEPTH(N), .AW(AW)) bank (
            .clk(clk), .ra(drain_rd ? drain_ra : Aa[gb]), .rd(rdq[gb]),
            .we(Bv[gb]), .wa(Ba[gb]), .wd(Bf ? Bd[gb] : (rdq[gb] + Bd[gb])));
    end endgenerate
    // simulation-only guard: an update to the same address within 2 cycles of the previous one would read stale data
    // synthesis translate_off
    reg [AW-1:0] pa1 [0:3]; reg [AW-1:0] pa2 [0:3]; reg [3:0] pv1, pv2; integer hz;
    reg [31:0] hazards; initial hazards = 0;
    always @(posedge clk) begin
        for (hz = 0; hz < 4; hz = hz + 1) begin
            if (Av[hz] && ((pv1[hz] && pa1[hz] == Aa[hz]) || (pv2[hz] && pa2[hz] == Aa[hz]))) begin hazards <= hazards + 1; $display("ACC HAZARD bank %0d", hz); end
            pa2[hz] <= pa1[hz]; pa1[hz] <= Aa[hz];
        end
        pv2 <= pv1; pv1 <= Av;
    end
    // synthesis translate_on

    assign bias_addr = g*4 + dch;

    // ---------------- drain pipeline: issue (S_DRAIN) -> D1 (sync data back) -> ofm write regs ----------------
    reg d1_v; reg [1:0] d1_ch; reg [23:0] d1_addr;
    wire signed [31:0] d1_acc = rdq[d1_ch];
    wire signed [31:0] d1_v32 = d1_acc + bias_data + ((cfg_shift == 0) ? 32'sd0 : (32'sd1 <<< (cfg_shift - 1)));
    wire signed [31:0] d1_s   = d1_v32 >>> cfg_shift;
    always @(posedge clk or posedge rst) begin
        if (rst) begin d1_v <= 0; d1_ch <= 0; d1_addr <= 0; ofm_we <= 0; ofm_addr <= 0; ofm_data <= 0; end
        else begin
            d1_v <= drain_rd; d1_ch <= dch; d1_addr <= cfg_out_base + ((g*4 + dch) * OH + dy) * cfg_ws_out + dx;
            ofm_we <= d1_v; ofm_addr <= d1_addr;
            ofm_data <= (d1_s < 0) ? 8'd0 : (d1_s > 255) ? 8'd255 : d1_s[7:0];
        end
    end
    always @(*) drain_ra = da[AW-1:0];

    // ---------------- main FSM ----------------
    wire [15:0] ohow = OH * OW;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE; done <= 0; drv_rst <= 0; w_req <= 0; w_swap <= 0; w_req_idx <= 0; pidx <= 0; ai <= 0; pre <= 0; dy <= 0; dx <= 0; stat_dma_stall <= 0; stat_pre <= 0; weightValid <= 0; dataValid_r <= 0; rd1 <= 0;
            g <= 0; ic <= 0; x0 <= 0; widx <= 0; col_idx <= 0; flush_cnt <= 0;
            evidx <= -1; ev_d1 <= 0; ev_d2 <= 0; ev_d3 <= 0; tag_yt <= 0; tag_x0 <= 0; tag_first <= 0;
            dch <= 0; da <= 0;
        end else begin
            weightValid <= 0; dataValid_r <= 0; w_req <= 0; w_swap <= 0;
            rd1 <= 0;
            ev_d1 <= blk_ev; ev_d2 <= ev_d1; ev_d3 <= ev_d2;
            if (blk_ev) evidx <= evidx + 1;
            if (ev_d3) begin tag_yt <= yt0 - evidx; tag_x0 <= x0; tag_first <= (ic == 0) && (ty == 0) && (tx == 0); end
            case (state)
                S_IDLE: begin done <= 0; if (start) begin g <= 0; ic <= 0; ty <= 0; tx <= 0; pidx <= 0; stat_dma_stall <= 0; stat_pre <= 0;
                                    w_req <= 1; w_req_idx <= 0; state <= S_PSTART; end end
                S_PSTART: begin                              // bring the prefetched pass into the front buffer
                    if (w_back_ready) begin w_swap <= 1; state <= S_PSTART2; end
                    else stat_dma_stall <= stat_dma_stall + 1;
                end
                S_PSTART2: begin                             // front now holds pass pidx; fetch pass pidx+1 into the freed buffer
                    if (pidx + 1 < total_passes) begin w_req <= 1; w_req_idx <= pidx + 1; end
                    state <= S_WRST1;
                end
                S_WRST1: begin drv_rst <= 1; state <= S_WRST2; end
                S_WRST2: begin drv_rst <= 0; state <= S_WV; end
                S_WV:    begin weightValid <= 1; widx <= 0; state <= S_WGAP; end
                S_WGAP:  state <= S_WFEED;                    // cycle T; word 0 goes out in T+1
                S_WFEED: begin if (widx == 5) state <= S_WWAIT; else widx <= widx + 1; end
                S_WWAIT: if (weightDone) begin x0 <= 0; evidx <= -1; state <= S_WINSTART; end
                S_WINSTART: begin ai <= 0; pre <= 0; state <= S_WINPRE; end
                S_WINPRE: begin                              // issue columns; first column's data is back LAT cycles later
                    stat_pre <= stat_pre + 1;
                    if (ai < 6) ai <= ai + 1;
                    pre <= pre + 1;
                    if (pre == LATE - 1) begin dataValid_r <= 1; col_idx <= 0; state <= S_WINFEED; end
                end
                S_WINFEED: begin
                    if (ai < 6) ai <= ai + 1;
                    if (col_idx == 5) state <= S_EVWAIT; else col_idx <= col_idx + 1;
                end
                S_EVWAIT: if (rotateDone) begin
                    if (next_row) begin                       // last event of the strip: engine goes back to LOAD_DATA_LEFT
                        if (x0 + 4 < OW) begin x0 <= x0 + 4; evidx <= -1; state <= S_WINSTART; end
                        else begin flush_cnt <= 0; state <= S_FLUSH; end
                    end else rd1 <= 1;                        // next cycle is LOAD_TOP: present new top row + dataValid
                end
                S_FLUSH: begin
                    if (flush_cnt == 8) begin
                        pidx <= pidx + 1;
                        if (tx + 1 < NTD) begin tx <= tx + 1; state <= S_PSTART; end
                        else if (ty + 1 < NTD) begin tx <= 0; ty <= ty + 1; state <= S_PSTART; end
                        else if (ic + 1 < cfg_ic) begin tx <= 0; ty <= 0; ic <= ic + 1; state <= S_PSTART; end
                        else begin dch <= 0; da <= 0; dy <= 0; dx <= 0; state <= S_DRAIN; end
                    end else flush_cnt <= flush_cnt + 1;
                end
                S_DRAIN: begin
                    if (dx == OW - 1) begin dx <= 0; dy <= dy + 1; end else dx <= dx + 1;
                    if (da == ohow - 1) begin
                        da <= 0; dx <= 0; dy <= 0;
                        if (dch == 3) begin flush_cnt <= 0; state <= S_DRAINWAIT; end
                        else dch <= dch + 1;
                    end else da <= da + 1;
                end
                S_DRAINWAIT: begin                            // let the drain pipeline write out the last elements
                    if (flush_cnt == 4) begin
                        if (g + 1 < NG) begin g <= g + 1; ic <= 0; ty <= 0; tx <= 0; state <= S_PSTART; end
                        else state <= S_DONE;
                    end else flush_cnt <= flush_cnt + 1;
                end
                S_DONE: begin done <= 1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
