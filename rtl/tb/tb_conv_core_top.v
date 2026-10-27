`timescale 1ns / 1ps
// =============================================================================
//  tb_conv_core_top -- drives the synthesizable top (conv_core_top + wt_rom +
//  bias_rom) through one complete convolution layer and dumps the output.
//
//  It exercises the exact module that is synthesised, including fm_bank_mem_syn
//  (8 real BRAM banks, 2-cycle read) and the ROM-based weight path, rather than a
//  behavioural memory model.
//
//  Plusargs:
//     +h= +w= +ic= +oc= +pad= +k= +shift= +wsin= +wsout= +obase= +nout=
//  plus:
//     +npass=   number of weight passes in the ROM
//     +dlat=    weight ROM request latency
//
//  Files (all produced by gen_layer.py):
//     mv_fm.hex    input feature map, flattened as (ic, h) rows of width wsin
//     mv_w288.hex  one 288-bit word per pass (36 pre-packed bytes)
//     mv_b.hex     int32 bias per output channel
//
//  Output on stdout:
//     CYCLES <n> OFM_WRITES <n>
//     Y <addr> <value>        for addr in [obase, obase+nout)
// =============================================================================
module tb_conv_core_top;
    reg clk = 0, rst = 1, start = 0;
    wire done;

    reg [7:0]  cfg_h, cfg_w, cfg_k, cfg_pad, cfg_ws_in, cfg_ws_out;
    reg [15:0] cfg_ic, cfg_oc;
    reg [4:0]  cfg_shift;
    reg [23:0] cfg_in_base, cfg_out_base;

    wire        w_req, w_back_ready, w_swap;
    wire [31:0] w_req_idx;
    wire [287:0] w_front;
    wire [15:0] bias_addr;
    wire signed [31:0] bias_data;
    wire ofm_we;
    wire [23:0] ofm_addr;
    wire [7:0]  ofm_data;
    wire [47:0] fm_q_o;

    reg ld_we = 0;
    reg [23:0] ld_wa;
    reg [7:0]  ld_wd;

    conv_core_top dut (
        .clk(clk), .rst(rst), .start(start), .done(done),
        .cfg_h(cfg_h), .cfg_w(cfg_w), .cfg_ic(cfg_ic), .cfg_oc(cfg_oc),
        .cfg_k(cfg_k), .cfg_pad(cfg_pad), .cfg_shift(cfg_shift),
        .cfg_ws_in(cfg_ws_in), .cfg_ws_out(cfg_ws_out),
        .cfg_in_base(cfg_in_base), .cfg_out_base(cfg_out_base),
        .w_req(w_req), .w_req_idx(w_req_idx), .w_back_ready(w_back_ready),
        .w_swap(w_swap), .w_front(w_front),
        .bias_addr(bias_addr), .bias_data(bias_data),
        .ld_we(ld_we), .ld_wa(ld_wa), .ld_wd(ld_wd),
        .ofm_we_o(ofm_we), .ofm_addr_o(ofm_addr), .ofm_data_o(ofm_data),
        .fm_q_o(fm_q_o)
    );

    wt_rom #(.NPASS(`NPASS), .LAT(`DLAT), .INIT("mv_w288.hex")) weights (
        .clk(clk), .rst(rst), .req(w_req), .req_idx(w_req_idx),
        .back_ready(w_back_ready), .swap(w_swap), .front(w_front)
    );

    bias_rom #(.NOBJ(1024), .INIT("mv_b.hex")) biases (
        .clk(clk), .addr(bias_addr), .data(bias_data)
    );

    always #5 clk = ~clk;

    integer cycles = 0, cyc0 = 0, ofm_writes = 0;
    always @(posedge clk) cycles <= cycles + 1;
    always @(posedge clk) if (ofm_we) ofm_writes <= ofm_writes + 1;

    // capture the output writes by address (the accelerator streams them out)
    reg [7:0] omem [0:262143];
    always @(posedge clk) if (ofm_we) omem[ofm_addr] <= ofm_data;

    reg [7:0] flat [0:699999];
    integer v, a;

    initial begin
        if (!$value$plusargs("h=%d", v))     v = 13; cfg_h = v;
        if (!$value$plusargs("w=%d", v))     v = 13; cfg_w = v;
        if (!$value$plusargs("ic=%d", v))    v = 4;  cfg_ic = v;
        if (!$value$plusargs("oc=%d", v))    v = 8;  cfg_oc = v;
        if (!$value$plusargs("pad=%d", v))   v = 0;  cfg_pad = v;
        if (!$value$plusargs("k=%d", v))     v = 3;  cfg_k = v;
        if (!$value$plusargs("shift=%d", v)) v = 2;  cfg_shift = v;
        if (!$value$plusargs("wsin=%d", v))  v = 13; cfg_ws_in = v;
        if (!$value$plusargs("wsout=%d", v)) v = 13; cfg_ws_out = v;
        if (!$value$plusargs("obase=%d", v)) v = 0;  cfg_out_base = v;
        if (!$value$plusargs("nout=%d", a))  a = 0;
        cfg_in_base = 0;

        for (v = 0; v < 262144; v = v + 1) omem[v] = 8'h00;
        $readmemh("mv_fm.hex", flat);

        #22 rst = 0; #20;

        // load the input tensor through the memory write port, exactly as a host/DMA would
        for (v = 0; v < cfg_ic * cfg_h * cfg_ws_in; v = v + 1) begin
            @(posedge clk); #1 ld_we = 1; ld_wa = v; ld_wd = flat[v];
        end
        @(posedge clk); #1 ld_we = 0;

        cyc0 = cycles;
        @(posedge clk); #1 start = 1;
        @(posedge clk); #1 start = 0;

        wait (done);
        $display("CYCLES %0d OFM_WRITES %0d", cycles - cyc0, ofm_writes);

        repeat (4) @(posedge clk);
        for (v = 0; v < a; v = v + 1) $display("Y %0d %0d", v, omem[cfg_out_base + v]);
        $finish;
    end

    initial begin
        #200000000;
        $display("TIMEOUT at %0d cycles", cycles);
        $finish;
    end
endmodule
