`timescale 1ns / 1ps
// =============================================================================
//  conv_core_axi -- AXI4-Lite wrapper around conv_core_top, for a PS-driven
//  (PYNQ / bare-metal) ZCU104 build.
//
//  Everything the accelerator needs is reachable over one AXI4-Lite slave:
//     * layer configuration -> register writes
//     * input feature map   -> byte-stream port (push a byte, pointer increments)
//     * start / done        -> CONTROL / STATUS
//     * output feature map  -> memory-mapped read window at 0x0100_0000
//
//  Address map (32-bit AXI addresses)
//     0x0000_0000 .. 0x0000_00FF   control / config registers (32-bit)
//     0x0100_0000 .. +OUTDEPTH-1   read window onto the captured output bytes
//
//  Register offsets
//     0x00  CONTROL    W bit0 = START (self-clearing)
//                      R bit0 = busy, bit1 = done, bit2 = output writes seen
//     0x04  CYCLES     R clocks since START (latency measurement)
//     0x08  CFG_H          input height
//     0x0C  CFG_W          input width
//     0x10  CFG_IC         input channels
//     0x14  CFG_OC         output channels (multiple of 4)
//     0x18  CFG_K          kernel size
//     0x1C  CFG_PAD        padding
//     0x20  CFG_SHIFT      requantisation shift
//     0x24  CFG_WS_IN      input row stride  (must be % 6 == 1)
//     0x28  CFG_WS_OUT     output row stride (must be % 6 == 1)
//     0x2C  CFG_IN_BASE    input base address
//     0x30  CFG_OUT_BASE   output base address
//     0x34  IN_PTR     R/W load pointer
//     0x38  IN_DATA    W   push one byte at IN_PTR, IN_PTR++
//     0x40  WT_PTR     R/W word pointer into the weight store
//     0x44  WT_DATA    W   write one 32-bit weight word, WT_PTR++   (9 words per pass)
//     0x48  BIAS_PTR   R/W
//     0x4C  BIAS_DATA  W   write one int32 bias, BIAS_PTR++
//     0x3C  ID         R   0x414C4E54 ("ALNT")
// =============================================================================
module conv_core_axi #(
    parameter OUTDEPTH = 262144,          // output capture buffer, bytes
    parameter NPASS    = 512,             // weight passes in the ROM
    parameter DLAT     = 2,               // weight ROM latency
    parameter WINIT    = "mv_w288.hex",
    parameter BINIT    = "mv_b.hex"
) (
    input  wire        s_axi_aclk,
    input  wire        s_axi_aresetn,

    input  wire [31:0] s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,

    input  wire [31:0] s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready
);
    localparam [31:0] ID = 32'h414C4E54;   // "ALNT"

    wire clk = s_axi_aclk;
    wire rst = ~s_axi_aresetn;             // conv_core_top wants active-high reset

    // ------------------------------------------------------------------ regs --
    reg        start_r, run_flag, start_req;
    reg [7:0]  cfg_h, cfg_w, cfg_k, cfg_pad, cfg_ws_in, cfg_ws_out;
    reg [15:0] cfg_ic, cfg_oc;
    reg [4:0]  cfg_shift;
    reg [23:0] cfg_in_base, cfg_out_base, in_ptr;
    reg        ld_we_r;
    reg [23:0] ld_wa_r;
    reg [7:0]  ld_wd_r;

    reg [31:0] cycles;
    reg        done_l;          // `done` is a ONE-CYCLE pulse in conv_layer_syn; a status
                                // register must latch it or any polled read misses it

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            start_r <= 0; run_flag <= 0; cycles <= 0;
            cfg_h <= 8'd0; cfg_w <= 8'd0; cfg_ic <= 16'd0; cfg_oc <= 16'd0;
            cfg_k <= 8'd3; cfg_pad <= 8'd0; cfg_shift <= 5'd0;
            cfg_ws_in <= 8'd1; cfg_ws_out <= 8'd1;
            cfg_in_base <= 24'd0; cfg_out_base <= 24'd0; in_ptr <= 24'd0;
            ld_wa_r <= 0; ld_wd_r <= 0;
            wt_ptr <= 0; b_ptr <= 0;
        end else begin
            start_r <= start_req;
            if (start_req) begin run_flag <= 1; cycles <= 0; done_l <= 1'b0; end
            else begin
                if (done) done_l <= 1'b1;
                if (run_flag && !done_l) cycles <= cycles + 1;   // freeze at completion
            end
        end
    end

    // ------------------------------------------------------------- core wires --
    wire        done;
    wire        w_req, w_back_ready, w_swap;
    wire [31:0] w_req_idx;
    wire [287:0] w_front;
    wire [15:0] bias_addr;
    wire signed [31:0] bias_data;
    wire        ofm_we;
    wire [23:0] ofm_addr;
    wire [7:0]  ofm_data;
    wire [47:0] fm_q_o;

    conv_core_top core (
        .clk(clk), .rst(rst), .start(start_r), .done(done),
        .cfg_h(cfg_h), .cfg_w(cfg_w), .cfg_ic(cfg_ic), .cfg_oc(cfg_oc),
        .cfg_k(cfg_k), .cfg_pad(cfg_pad), .cfg_shift(cfg_shift),
        .cfg_ws_in(cfg_ws_in), .cfg_ws_out(cfg_ws_out),
        .cfg_in_base(cfg_in_base), .cfg_out_base(cfg_out_base),
        .w_req(w_req), .w_req_idx(w_req_idx), .w_back_ready(w_back_ready),
        .w_swap(w_swap), .w_front(w_front),
        .bias_addr(bias_addr), .bias_data(bias_data),
        .ld_we(ld_we_r), .ld_wa(ld_wa_r), .ld_wd(ld_wd_r),
        .ofm_we_o(ofm_we), .ofm_addr_o(ofm_addr), .ofm_data_o(ofm_data),
        .fm_q_o(fm_q_o)
    );

    // runtime-loadable stores: the host writes weights/bias over AXI-Lite, so a
    // new layer needs no resynthesis (this is the point of the wt_ram change)
    reg        wt_we, b_we;
    reg [15:0] wt_wa, b_wa;
    reg [31:0] wt_wd, b_wd;
    reg [15:0] wt_ptr, b_ptr;

    wt_ram #(.NPASS(NPASS)) weights (
        .clk(clk), .rst(rst),
        .we(wt_we), .wa(wt_wa), .wd(wt_wd),
        .req(w_req), .req_idx(w_req_idx), .back_ready(w_back_ready),
        .swap(w_swap), .front(w_front)
    );

    bias_ram #(.NOBJ(1024)) biases (
        .clk(clk), .we(b_we), .wa(b_wa), .wd(b_wd),
        .addr(bias_addr), .data(bias_data)
    );

    // --------------------------------------------------- output capture buffer --
    (* ram_style = "block" *) reg [7:0] outmem [0:OUTDEPTH-1];
    reg ofm_seen;
    // deterministic readback: addresses the core never writes (the pad columns of
    // each row) must read 0, not X. Vivado turns this into the BRAM INIT contents.
    integer oi;
    initial for (oi = 0; oi < OUTDEPTH; oi = oi + 1) outmem[oi] = 8'h00;
    wire [17:0] oa = ofm_addr[17:0];      // OUTDEPTH = 2^18
    always @(posedge clk) if (ofm_we) outmem[oa] <= ofm_data;
    always @(posedge clk or posedge rst) begin
        if (rst)         ofm_seen <= 0;
        else if (ofm_we) ofm_seen <= 1;
    end

    // ------------------------------------------------------------ AXI-Lite FSM --
    reg        aw_got, w_got, bvalid_r, rvalid_r;
    reg [31:0] awaddr_l, wdata_l, rdata_r;
    reg [31:0] araddr_l;

    wire wr_hit = aw_got & w_got;
    wire wr_cfg = (awaddr_l[31:8] == 24'd0);
    wire wr_out = (awaddr_l[31:20] == 12'h010);

    // ---- write side ----
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            aw_got <= 0; w_got <= 0; bvalid_r <= 0;
            awaddr_l <= 0; wdata_l <= 0; start_req <= 0;
            ld_we_r <= 0;
        end else begin
            start_req <= 1'b0;
            ld_we_r  <= 1'b0;          // single driver: one-cycle write strobes
            wt_we    <= 1'b0;
            b_we     <= 1'b0;
            if (s_axi_awvalid && s_axi_awready) begin awaddr_l <= s_axi_awaddr; aw_got <= 1; end
            if (s_axi_wvalid  && s_axi_wready)  begin wdata_l  <= s_axi_wdata;  w_got  <= 1; end

            if (wr_hit && wr_cfg) begin
                case (awaddr_l[7:2])
                    6'h00: if (wdata_l[0]) start_req <= 1'b1;             // CONTROL
                    6'h02: cfg_h        <= wdata_l[7:0];
                    6'h03: cfg_w        <= wdata_l[7:0];
                    6'h04: cfg_ic       <= wdata_l[15:0];
                    6'h05: cfg_oc       <= wdata_l[15:0];
                    6'h06: cfg_k        <= wdata_l[7:0];
                    6'h07: cfg_pad      <= wdata_l[7:0];
                    6'h08: cfg_shift    <= wdata_l[4:0];
                    6'h09: cfg_ws_in    <= wdata_l[7:0];
                    6'h0A: cfg_ws_out   <= wdata_l[7:0];
                    6'h0B: cfg_in_base  <= wdata_l[23:0];
                    6'h0C: cfg_out_base <= wdata_l[23:0];
                    6'h0D: in_ptr       <= wdata_l[23:0];                 // IN_PTR
                    6'h10: wt_ptr <= wdata_l[15:0];                       // WT_PTR
                    6'h11: begin                                          // WT_DATA
                               wt_we  <= 1'b1;
                               wt_wa  <= wt_ptr;
                               wt_wd  <= wdata_l;
                               wt_ptr <= wt_ptr + 16'd1;
                           end
                    6'h12: b_ptr <= wdata_l[15:0];                        // BIAS_PTR
                    6'h13: begin                                          // BIAS_DATA
                               b_we  <= 1'b1;
                               b_wa  <= b_ptr;
                               b_wd  <= wdata_l;
                               b_ptr <= b_ptr + 16'd1;
                           end
                    6'h0E: begin                                          // IN_DATA
                               ld_we_r <= 1'b1;
                               ld_wa_r <= in_ptr;
                               ld_wd_r <= wdata_l[7:0];
                               in_ptr  <= in_ptr + 24'd1;
                           end
                    default: ;
                endcase
            end

            if (wr_hit) begin aw_got <= 0; w_got <= 0; bvalid_r <= 1; end
            else if (bvalid_r && s_axi_bready) bvalid_r <= 0;
        end
    end
    assign s_axi_awready = ~aw_got;
    assign s_axi_wready  = ~w_got;
    assign s_axi_bvalid  = bvalid_r;
    assign s_axi_bresp   = 2'b00;

    // ---- read side: handshake -> address register -> decode -> rvalid ----
    // The address is registered on the AR handshake edge, so the data can only be
    // decoded on the FOLLOWING cycle. (Decoding in the same always block with
    // nonblocking assignment would read araddr_l's pre-edge value -> wrong data.)
    reg rd_pending;
    always @(posedge clk or posedge rst) begin
        if (rst) begin
            rvalid_r <= 0; rd_pending <= 0; araddr_l <= 0; rdata_r <= 0;
        end else begin
            if (s_axi_arvalid && s_axi_arready) begin
                araddr_l   <= s_axi_araddr;
                rd_pending <= 1'b1;
            end
            if (rd_pending) begin
                rd_pending <= 1'b0;
                rvalid_r   <= 1'b1;
                if (araddr_l[31:20] == 12'h010)
                    rdata_r <= {24'd0, outmem[araddr_l[17:0]]};       // output window
                else case (araddr_l[7:2])
                    6'h00: rdata_r <= {29'd0, ofm_seen, done_l, run_flag & ~done_l};
                    6'h01: rdata_r <= cycles;
                    6'h02: rdata_r <= {24'd0, cfg_h};
                    6'h03: rdata_r <= {24'd0, cfg_w};
                    6'h04: rdata_r <= {16'd0, cfg_ic};
                    6'h05: rdata_r <= {16'd0, cfg_oc};
                    6'h06: rdata_r <= {24'd0, cfg_k};
                    6'h07: rdata_r <= {24'd0, cfg_pad};
                    6'h08: rdata_r <= {27'd0, cfg_shift};
                    6'h09: rdata_r <= {24'd0, cfg_ws_in};
                    6'h0A: rdata_r <= {24'd0, cfg_ws_out};
                    6'h0B: rdata_r <= {8'd0, cfg_in_base};
                    6'h0C: rdata_r <= {8'd0, cfg_out_base};
                    6'h0D: rdata_r <= {8'd0, in_ptr};
                    6'h10: rdata_r <= {16'd0, wt_ptr};
                    6'h12: rdata_r <= {16'd0, b_ptr};
                    6'h0F: rdata_r <= ID;
                    default: rdata_r <= 32'hDEAD_BEEF;
                endcase
            end else if (rvalid_r && s_axi_rready) begin
                rvalid_r <= 1'b0;
            end
        end
    end
    assign s_axi_arready = ~rvalid_r;
    assign s_axi_rvalid  = rvalid_r;
    assign s_axi_rdata   = rdata_r;
    assign s_axi_rresp   = 2'b00;

    wire _unused = ^fm_q_o;
endmodule
