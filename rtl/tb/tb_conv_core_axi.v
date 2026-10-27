`timescale 1ns / 1ps
// =============================================================================
//  tb_conv_core_axi -- AXI4-Lite master modelling the PS (PYNQ):
//  configure the layer over registers, stream the input image in byte by byte,
//  pulse START, poll STATUS until done, then read the output window back.
//
//  This verifies conv_core_axi end to end -- register map, byte-stream port,
//  start/done handshake, output capture and readback -- not just elaboration.
//
//  Files: mv_fm.hex (input), mv_w288.hex (weights), mv_b.hex (bias)
//  Plusargs: +h= +w= +ic= +oc= +pad= +k= +shift= +wsin= +wsout= +obase= +nout=
// =============================================================================
module tb_conv_core_axi;
    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;

    // AXI-Lite master signals
    reg  [31:0] awaddr = 0, wdata = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, arvalid = 0, bready = 1, rready = 1;
    wire        awready, wready, bvalid, arready, rvalid;
    wire [31:0] rdata;
    wire [1:0]  bresp, rresp;

    conv_core_axi #(.NPASS(`NPASS), .DLAT(`DLAT)) dut (
        .s_axi_aclk(clk), .s_axi_aresetn(rstn),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hF), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready)
    );

    localparam [31:0] OUT_BASE = 32'h0100_0000;

    // NOTE: ready is a registered output, so it must be sampled BEFORE the clock
    // edge that completes the transfer (otherwise we test the post-edge value and
    // spin forever). This is exactly the mistake a hand-written AXI master makes.
    task axi_write(input [31:0] a, input [31:0] d);
        begin
            @(posedge clk); #1;
            awaddr = a; wdata = d; awvalid = 1; wvalid = 1;
            while (!(awready && wready)) @(posedge clk);   // sample before the edge
            @(posedge clk); #1;                            // handshake completes here
            awvalid = 0; wvalid = 0;
            while (!bvalid) @(posedge clk);
            @(posedge clk); #1;                            // bready consumes the response
        end
    endtask

    task axi_read(input [31:0] a, output [31:0] d);
        begin
            @(posedge clk); #1;
            araddr = a; arvalid = 1;
            while (!arready) @(posedge clk);
            @(posedge clk); #1;
            arvalid = 0;
            while (!rvalid) @(posedge clk);
            d = rdata;                                     // valid in the rvalid cycle
            @(posedge clk); #1;
        end
    endtask

    reg [7:0]  flat [0:699999];
    reg [31:0] w32  [0:65535];
    reg [31:0] b32  [0:4095];
    integer h, w, ic, oc, pad, k, shift, wsin, wsout, obase, nout;
    integer v, t, cyc, guard, passes;
    reg [31:0] stat, id, ncyc;

    initial begin
        if (!$value$plusargs("h=%d", h))     h = 13;
        if (!$value$plusargs("w=%d", w))     w = 13;
        if (!$value$plusargs("ic=%d", ic))   ic = 4;
        if (!$value$plusargs("oc=%d", oc))   oc = 8;
        if (!$value$plusargs("pad=%d", pad)) pad = 1;
        if (!$value$plusargs("k=%d", k))     k = 3;
        if (!$value$plusargs("shift=%d", shift)) shift = 2;
        if (!$value$plusargs("wsin=%d", wsin))   wsin = 13;
        if (!$value$plusargs("wsout=%d", wsout)) wsout = 13;
        if (!$value$plusargs("obase=%d", obase)) obase = 0;
        if (!$value$plusargs("nout=%d", nout))   nout = 0;
        if (!$value$plusargs("passes=%d", passes)) passes = 8;

        $readmemh("mv_fm.hex",  flat);
        $readmemh("mv_w32.hex", w32);
        $readmemh("mv_b.hex",   b32);

        #22 rstn = 1;
        repeat (10) @(posedge clk);

        axi_read(32'h3C, id);
        if (id !== 32'h414C4E54) begin
            $display("BAD ID %08x -- AXI slave not responding as expected", id);
            $finish;
        end
        $display("ID OK (%08x)", id);

        // ---- configure ------------------------------------------------------
        axi_write(32'h08, h);       axi_write(32'h0C, w);
        axi_write(32'h10, ic);      axi_write(32'h14, oc);
        axi_write(32'h18, k);       axi_write(32'h1C, pad);
        axi_write(32'h20, shift);
        axi_write(32'h24, wsin);    axi_write(32'h28, wsout);
        axi_write(32'h2C, 0);       axi_write(32'h30, obase);

        $display("configured h=%0d w=%0d ic=%0d oc=%0d k=%0d pad=%0d shift=%0d",
                 h, w, ic, oc, k, pad, shift);
        // ---- load WEIGHTS over AXI-Lite (9 words per pass) ------------------
        axi_write(32'h40, 0);                                     // WT_PTR = 0
        for (v = 0; v < passes * 9; v = v + 1)
            axi_write(32'h44, w32[v]);                            // WT_DATA
        $display("loaded %0d weight words (%0d passes)", passes * 9, passes);

        // ---- load BIAS over AXI-Lite ---------------------------------------
        axi_write(32'h48, 0);                                     // BIAS_PTR = 0
        for (v = 0; v < oc; v = v + 1)
            axi_write(32'h4C, b32[v]);                            // BIAS_DATA
        $display("loaded %0d bias words", oc);

        // ---- stream the input ----------------------------------------------
        axi_write(32'h34, 0);                                     // IN_PTR = 0
        for (v = 0; v < ic * h * wsin; v = v + 1)
            axi_write(32'h38, flat[v]);                           // IN_DATA

        // ---- run ------------------------------------------------------------
        $display("input streamed, starting");
        axi_write(32'h00, 32'h1);                                 // START
        guard = 0;
        stat = 0;
        while (!stat[1]) begin
            axi_read(32'h00, stat);
            guard = guard + 1;
            if (guard > 4000000) begin $display("TIMEOUT waiting for done"); $finish; end
        end
        axi_read(32'h04, ncyc);
        $display("CYCLES %0d", ncyc);
        axi_read(32'h08, stat); $display("DBG CFG_H=%0d (expect %0d)", stat, h);
        axi_read(32'h00, stat); $display("DBG STATUS=%08x (bit1=done bit2=ofm_seen)", stat);
        axi_read(OUT_BASE + obase, stat); $display("DBG OUT[obase]=%0d", stat[7:0]);
        axi_read(OUT_BASE, stat);          $display("DBG OUT[0]=%0d", stat[7:0]);
        axi_read(OUT_BASE + 200000, stat); $display("DBG OUT[200000]=%0d (never written)", stat[7:0]);

        // ---- read the output back ------------------------------------------
        for (v = 0; v < nout; v = v + 1) begin
            axi_read(OUT_BASE + obase + v, stat);
            $display("Y %0d %0d", v, stat[7:0]);
        end
        $finish;
    end
endmodule
