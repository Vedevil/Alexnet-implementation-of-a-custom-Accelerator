`timescale 1ns / 1ps
// =============================================================================
//  wt_axi -- AXI4 read master that streams weight passes from PS DDR.
//
//  Same interface as wt_rom / wt_dma (req / req_idx / back_ready / swap / front),
//  so conv_core_top is unchanged. The difference is where the weights live:
//
//     wt_rom :  a few hundred passes held in BRAM      (13x13 demo layers)
//     wt_axi :  arbitrary depth in PS DDR              (real AlexNet: conv2 = 442 KB)
//
//  One "pass" is 36 bytes = 9 x 32-bit beats, stored PASS-MAJOR and pre-packed by
//  the host exactly as ddr_image() lays it out. A pass is fetched as one INCR burst
//  of 9 beats (axi_len = 8), assembled little-endian into a 288-bit word whose byte
//  j is bits [8j +: 8] -- identical to what wt_rom supplies.
//
//  Overlap: the request is issued as soon as `req` is seen, and the data is
//  captured into the BACK buffer. conv_layer_syn already double-buffers (it asks
//  for pass p+1 the cycle pass p is swapped in), so DDR latency is hidden as long
//  as one pass takes longer than the round trip -- true for every real layer.
//
//  `stall_cycles` counts cycles spent waiting for data; if it is not ~0 after a
//  run, the DDR path is not keeping up and the pipeline is starving.
// =============================================================================
module wt_axi #(
    parameter BASE_ADDR = 32'h1000_0000,   // byte address of pass 0 in DDR
    parameter PASS_BYTES = 36,             // 9 x 32-bit beats
    parameter AXI_ID = 4'd0
) (
    input clk, input rst,
    // request interface (same as wt_rom / wt_dma)
    input req, input [31:0] req_idx, output reg back_ready,
    input swap, output [287:0] front,
    // AXI4 read master
    output reg  [3:0]  m_axi_arid,
    output reg  [31:0] m_axi_araddr,
    output reg  [7:0]  m_axi_arlen,
    output reg  [2:0]  m_axi_arsize,
    output reg  [1:0]  m_axi_arburst,
    output reg         m_axi_arvalid,
    input  wire        m_axi_arready,
    input  wire [3:0]  m_axi_rid,
    input  wire [31:0] m_axi_rdata,
    input  wire [1:0]  m_axi_rresp,
    input  wire        m_axi_rlast,
    input  wire        m_axi_rvalid,
    output reg         m_axi_rready,
    // observability
    output reg  [31:0] stall_cycles,
    output reg  [31:0] bursts_done
);
    localparam BEATS = PASS_BYTES / 4;              // 9

    reg [287:0] buf0, buf1;
    reg sel;                                        // front = sel ? buf1 : buf0
    assign front = sel ? buf1 : buf0;

    reg busy, ar_done;
    reg [31:0] base;
    reg [7:0] beat;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            sel <= 0; busy <= 0; ar_done <= 0; back_ready <= 0;
            buf0 <= 0; buf1 <= 0; base <= 0; beat <= 0;
            m_axi_arid <= 0; m_axi_araddr <= 0; m_axi_arlen <= BEATS - 1;
            m_axi_arsize <= 3'b010; m_axi_arburst <= 2'b01;
            m_axi_arvalid <= 0; m_axi_rready <= 0;
            stall_cycles <= 0; bursts_done <= 0;
        end else begin
            if (swap) begin sel <= ~sel; back_ready <= 0; end

            // ---- issue the burst ----
            if (!busy && req) begin
                busy        <= 1;
                back_ready  <= 0;
                beat        <= 0;
                base        <= BASE_ADDR + req_idx * PASS_BYTES;
                m_axi_araddr<= BASE_ADDR + req_idx * PASS_BYTES;
                m_axi_arlen <= BEATS - 1;
                m_axi_arvalid <= 1;
                m_axi_rready  <= 1;
            end
            if (m_axi_arvalid && m_axi_arready) begin
                m_axi_arvalid <= 0;
                ar_done <= 1;
            end

            // ---- collect the beats ----
            if (m_axi_rvalid && m_axi_rready) begin
                if (beat == 0) begin
                    if (sel) buf0[31:0]  <= m_axi_rdata; else buf1[31:0]  <= m_axi_rdata;
                end else begin
                    if (sel) buf0[beat*32 +: 32] <= m_axi_rdata;
                    else     buf1[beat*32 +: 32] <= m_axi_rdata;
                end
                beat <= beat + 1;
                if (m_axi_rlast || beat == BEATS - 1) begin
                    busy <= 0; back_ready <= 1; m_axi_rready <= 0; ar_done <= 0;
                    bursts_done <= bursts_done + 1;
                end
            end

            // ---- starvation counter (only while a pass is in flight) ----
            if (busy && !back_ready) stall_cycles <= stall_cycles + 1;
        end
    end
endmodule
