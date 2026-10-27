`timescale 1ns / 1ps
// =============================================================================
//  tb_wt_axi -- the DDR weight path, end to end.
//
//  conv_core_top + wt_axi + axi4_ram_slave: the accelerator fetches its weight
//  passes over AXI4 from a memory model exactly as it would from PS DDR, then
//  the outputs are checked against numpy by host/gen_layer.py.
//
//  This is what allows real layer weights to be used (conv2 = 442 KB,
//  far beyond what wt_rom can hold).
// =============================================================================
module tb_wt_axi;
    reg clk = 0, rst = 1, start = 0;
    wire done;
    always #5 clk = ~clk;

    reg [7:0]  cfg_h, cfg_w, cfg_k, cfg_pad, cfg_ws_in, cfg_ws_out;
    reg [15:0] cfg_ic, cfg_oc;
    reg [4:0]  cfg_shift;
    reg [23:0] cfg_in_base, cfg_out_base;

    wire        w_req, w_back_ready, w_swap;
    wire [31:0] w_req_idx;
    wire [287:0] w_front;
    wire [15:0] bias_addr;
    wire signed [31:0] bias_data;
    wire        ofm_we;
    wire [23:0] ofm_addr;
    wire [7:0]  ofm_data;
    wire [47:0] fm_q_o;
    reg  ld_we = 0; reg [23:0] ld_wa; reg [7:0] ld_wd;

    // AXI4 between wt_axi (master) and the memory model (slave)
    wire [3:0]  arid;   wire [31:0] araddr; wire [7:0] arlen;
    wire [2:0]  arsize; wire [1:0]  arburst; wire arvalid, arready;
    wire [3:0]  rid;    wire [31:0] rdata;  wire [1:0] rresp;
    wire rlast, rvalid, rready;

    wire [31:0] stall_cycles, bursts_done;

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

    // weights live in "DDR"
    wt_axi #(.BASE_ADDR(32'h0)) weights (
        .clk(clk), .rst(rst),
        .req(w_req), .req_idx(w_req_idx), .back_ready(w_back_ready),
        .swap(w_swap), .front(w_front),
        .m_axi_arid(arid), .m_axi_araddr(araddr), .m_axi_arlen(arlen),
        .m_axi_arsize(arsize), .m_axi_arburst(arburst), .m_axi_arvalid(arvalid),
        .m_axi_arready(arready),
        .m_axi_rid(rid), .m_axi_rdata(rdata), .m_axi_rresp(rresp),
        .m_axi_rlast(rlast), .m_axi_rvalid(rvalid), .m_axi_rready(rready),
        .stall_cycles(stall_cycles), .bursts_done(bursts_done)
    );

    axi4_ram_slave #(.DEPTH(`DDRWORDS), .LAT(`AXILAT), .INIT("mv_w32.hex")) ddr (
        .aclk(clk), .aresetn(~rst),
        .s_axi_arid(arid), .s_axi_araddr(araddr), .s_axi_arlen(arlen),
        .s_axi_arsize(arsize), .s_axi_arburst(arburst),
        .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rid(rid), .s_axi_rdata(rdata), .s_axi_rresp(rresp),
        .s_axi_rlast(rlast), .s_axi_rvalid(rvalid), .s_axi_rready(rready)
    );

    bias_rom #(.NOBJ(1024), .INIT("mv_b.hex")) biases (
        .clk(clk), .addr(bias_addr), .data(bias_data)
    );

    integer cycles = 0, cyc0 = 0, ofm_writes = 0;
    always @(posedge clk) cycles <= cycles + 1;
    always @(posedge clk) if (ofm_we) ofm_writes <= ofm_writes + 1;

    reg [7:0] omem [0:262143];
    integer oi, v, a;
    initial for (oi = 0; oi < 262144; oi = oi + 1) omem[oi] = 8'h00;
    always @(posedge clk) if (ofm_we) omem[ofm_addr] <= ofm_data;

    reg [7:0] flat [0:699999];

    initial begin
        if (!$value$plusargs("h=%d", v))     v = 13; cfg_h = v;
        if (!$value$plusargs("w=%d", v))     v = 13; cfg_w = v;
        if (!$value$plusargs("ic=%d", v))    v = 4;  cfg_ic = v;
        if (!$value$plusargs("oc=%d", v))    v = 8;  cfg_oc = v;
        if (!$value$plusargs("pad=%d", v))   v = 1;  cfg_pad = v;
        if (!$value$plusargs("k=%d", v))     v = 3;  cfg_k = v;
        if (!$value$plusargs("shift=%d", v)) v = 2;  cfg_shift = v;
        if (!$value$plusargs("wsin=%d", v))  v = 13; cfg_ws_in = v;
        if (!$value$plusargs("wsout=%d", v)) v = 13; cfg_ws_out = v;
        if (!$value$plusargs("obase=%d", v)) v = 0;  cfg_out_base = v;
        if (!$value$plusargs("nout=%d", a))  a = 0;
        cfg_in_base = 0;

        $readmemh("mv_fm.hex", flat);

        #22 rst = 0; #20;
        for (v = 0; v < cfg_ic * cfg_h * cfg_ws_in; v = v + 1) begin
            @(posedge clk); #1 ld_we = 1; ld_wa = v; ld_wd = flat[v];
        end
        @(posedge clk); #1 ld_we = 0;

        cyc0 = cycles;
        @(posedge clk); #1 start = 1;
        @(posedge clk); #1 start = 0;

        wait (done);
        $display("CYCLES %0d OFM_WRITES %0d AXI_BURSTS %0d AXI_STALL %0d",
                 cycles - cyc0, ofm_writes, bursts_done, stall_cycles);

        repeat (4) @(posedge clk);
        for (v = 0; v < a; v = v + 1) $display("Y %0d %0d", v, omem[cfg_out_base + v]);
        $finish;
    end

    initial begin
        #400000000;
        $display("TIMEOUT at %0d cycles (bursts %0d, stall %0d)", cycles, bursts_done, stall_cycles);
        $finish;
    end
endmodule
