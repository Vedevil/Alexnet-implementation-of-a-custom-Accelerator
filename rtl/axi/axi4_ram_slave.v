`timescale 1ns / 1ps
// =============================================================================
//  axi4_ram_slave -- minimal AXI4 READ slave backed by a memory array.
//  Verification model for wt_axi: emulates the PS DDR port (INCR bursts, RLAST).
//  Not intended for synthesis as written; it exists to prove the master's
//  handshake, burst arithmetic and byte assembly are correct.
//
//  Timing models real AXI DDR: ONE round-trip latency per burst, then the beats
//  stream back-to-back (one per cycle). Charging the latency to every beat would
//  make any pipelined master look starved and produce nonsense results.
// =============================================================================
module axi4_ram_slave #(
    parameter DEPTH = 131072,              // 32-bit words (= 512 KB)
    parameter LAT   = 8,                   // burst round-trip latency, cycles
    parameter INIT  = ""
) (
    input  wire        aclk,
    input  wire        aresetn,

    input  wire [3:0]  s_axi_arid,
    input  wire [31:0] s_axi_araddr,
    input  wire [7:0]  s_axi_arlen,
    input  wire [2:0]  s_axi_arsize,
    input  wire [1:0]  s_axi_arburst,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,

    output reg  [3:0]  s_axi_rid,
    output reg  [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output reg         s_axi_rlast,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready
);
    assign s_axi_rresp = 2'b00;

    reg [31:0] mem [0:DEPTH-1];
    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) mem[i] = 32'h0;
        if (INIT != "") $readmemh(INIT, mem);
    end

    reg        active, first;
    reg [31:0] addr;
    reg [7:0]  len, cnt;
    reg [15:0] lat;        // must exceed LAT (an 8-bit counter deadlocks for LAT >= 256)

    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_arready <= 1; active <= 0; first <= 0;
            s_axi_rvalid <= 0; s_axi_rlast <= 0;
            addr <= 0; len <= 0; cnt <= 0; lat <= 0;
            s_axi_rid <= 0; s_axi_rdata <= 0;
        end else begin
            // ---- accept a burst ----
            if (s_axi_arvalid && s_axi_arready && !active) begin
                addr          <= s_axi_araddr;
                len           <= s_axi_arlen;
                cnt           <= 0;
                active        <= 1;
                first         <= 1;
                lat           <= 0;
                s_axi_arready <= 0;
                s_axi_rid     <= s_axi_arid;
            end

            // ---- emit beats ----
            if (active) begin
                if (!s_axi_rvalid) begin
                    if (first) begin
                        if (lat < LAT) begin
                            lat <= lat + 1;                 // single round trip
                        end else begin
                            first        <= 0;
                            s_axi_rvalid <= 1;
                            s_axi_rdata  <= mem[(addr >> 2) + cnt];
                            s_axi_rlast  <= (cnt == len);
                        end
                    end else begin
                        s_axi_rvalid <= 1;                  // back-to-back
                        s_axi_rdata  <= mem[(addr >> 2) + cnt];
                        s_axi_rlast  <= (cnt == len);
                    end
                end else if (s_axi_rready) begin
                    s_axi_rvalid <= 0;
                    if (cnt == len) begin
                        active        <= 0;
                        s_axi_arready <= 1;
                        s_axi_rlast   <= 0;
                    end else begin
                        cnt <= cnt + 1;
                    end
                end
            end
        end
    end
endmodule
