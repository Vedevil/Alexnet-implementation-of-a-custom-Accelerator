// conv_core_top.v -- convolution core plus the synthesizable feature-map memory.
// Weights, bias and the DMA-facing ports are external, so the block can be
// implemented out of context.
//
// Configuration boundary
//   Every cfg_* input and start pass through one register stage at this boundary.
//   The feature-map address generator inside conv_layer_syn evaluates
//
//       addr = cfg_in_base + (ic*cfg_h + y) * cfg_ws_in + x ,  y = f(cfg_pad)
//
//   combinationally from the configuration, so if it were driven straight from the
//   ports that expression would launch at a package pin and be charged the full
//   input-delay budget on top of its own logic delay. Registering the bus makes
//   every configuration path a register-to-register path, which is the condition
//   the timing constraints are written for.
//
//   start is delayed by the same stage so the pair stays aligned and the behaviour
//   is unchanged: the configuration is constant for the whole layer and is written
//   before start, so the core sees the same values one cycle later, together with
//   start. Layer latency grows by exactly one clock.
//
module conv_core_top (
    input clk, input rst, input start, output done,
    input [7:0] cfg_h, input [7:0] cfg_w, input [15:0] cfg_ic, input [15:0] cfg_oc, input [7:0] cfg_k, input [7:0] cfg_pad, input [4:0] cfg_shift,
    input [7:0] cfg_ws_in, input [7:0] cfg_ws_out, input [23:0] cfg_in_base, input [23:0] cfg_out_base,
    output w_req, output [31:0] w_req_idx, input w_back_ready, output w_swap, input [287:0] w_front,
    output [15:0] bias_addr, input signed [31:0] bias_data,
    input ld_we, input [23:0] ld_wa, input [7:0] ld_wd,
    output ofm_we_o, output [23:0] ofm_addr_o, output [7:0] ofm_data_o, output [47:0] fm_q_o
);
    // ---------------- configuration pipeline ----------------
    // One stage on the whole config bus and on start, kept in lockstep.
    reg [7:0]  q_cfg_h, q_cfg_w, q_cfg_k, q_cfg_pad, q_cfg_ws_in, q_cfg_ws_out;
    reg [15:0] q_cfg_ic, q_cfg_oc;
    reg [4:0]  q_cfg_shift;
    reg [23:0] q_cfg_in_base, q_cfg_out_base;
    reg        q_start;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            q_cfg_h <= 0; q_cfg_w <= 0; q_cfg_k <= 0; q_cfg_pad <= 0;
            q_cfg_ws_in <= 0; q_cfg_ws_out <= 0; q_cfg_ic <= 0; q_cfg_oc <= 0;
            q_cfg_shift <= 0; q_cfg_in_base <= 0; q_cfg_out_base <= 0; q_start <= 0;
        end else begin
            q_cfg_h <= cfg_h; q_cfg_w <= cfg_w; q_cfg_k <= cfg_k; q_cfg_pad <= cfg_pad;
            q_cfg_ws_in <= cfg_ws_in; q_cfg_ws_out <= cfg_ws_out;
            q_cfg_ic <= cfg_ic; q_cfg_oc <= cfg_oc; q_cfg_shift <= cfg_shift;
            q_cfg_in_base <= cfg_in_base; q_cfg_out_base <= cfg_out_base;
            q_start <= start;
        end
    end

    wire [5:0] fm_en; wire [6*24-1:0] fm_a; wire [47:0] fm_q;
    wire ofm_we; wire [23:0] ofm_addr; wire [7:0] ofm_data; wire [31:0] s1, s2;

    conv_layer_syn #(.MAXOH(55), .MAXOW(55), .LAT(2)) core (
        .clk(clk), .rst(rst), .start(q_start), .done(done),
        .cfg_h(q_cfg_h), .cfg_w(q_cfg_w), .cfg_ic(q_cfg_ic), .cfg_oc(q_cfg_oc),
        .cfg_k(q_cfg_k), .cfg_pad(q_cfg_pad), .cfg_shift(q_cfg_shift),
        .cfg_ws_in(q_cfg_ws_in), .cfg_ws_out(q_cfg_ws_out),
        .cfg_in_base(q_cfg_in_base), .cfg_out_base(q_cfg_out_base),
        .fm_en(fm_en), .fm_a(fm_a), .fm_q(fm_q),
        .w_req(w_req), .w_req_idx(w_req_idx), .w_back_ready(w_back_ready),
        .w_swap(w_swap), .w_front(w_front),
        .bias_addr(bias_addr), .bias_data(bias_data),
        .ofm_we(ofm_we), .ofm_addr(ofm_addr), .ofm_data(ofm_data),
        .stat_dma_stall(s1), .stat_pre(s2));

    fm_bank_mem_syn #(.NELEM(524288)) mem (
        .clk(clk), .we(ld_we | ofm_we), .wa(ld_we ? ld_wa : ofm_addr),
        .wd(ld_we ? ld_wd : ofm_data), .ren(fm_en), .ra(fm_a), .rq(fm_q));

    assign ofm_we_o = ofm_we; assign ofm_addr_o = ofm_addr;
    assign ofm_data_o = ofm_data; assign fm_q_o = fm_q;
endmodule
