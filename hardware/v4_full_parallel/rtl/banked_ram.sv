`timescale 1ns/1ps
module banked_ram #(
    parameter integer LANES = 8,
    parameter integer BITS = 16,
    parameter integer DEPTH = 2048,
    parameter integer ADDR_BITS = $clog2(DEPTH)
) (
    input wire clk,
    input wire [LANES-1:0] we,
    input wire [ADDR_BITS-1:0] waddr,
    input wire [LANES*BITS-1:0] wdata,
    input wire re,
    input wire [ADDR_BITS-1:0] raddr,
    output wire [LANES*BITS-1:0] rdata
);
    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : bank
        (* ram_style = "block" *) reg [BITS-1:0] memory [0:DEPTH-1];
        // Xilinx block RAM powers up as zero. Model that, so words that are never written
        // (the layer-0 padding in version 4) read as zero in simulation too.
        initial for (integer i = 0; i < DEPTH; i = i + 1) memory[i] = '0;
        reg [BITS-1:0] read_word;
        always @(posedge clk) begin
            if (we[lane])
                memory[waddr] <= wdata[lane*BITS +: BITS];
            if (re)
                read_word <= memory[raddr];
        end
        assign rdata[lane*BITS +: BITS] = read_word;
    end
endmodule

// Same as banked_ram, plus a second read port. Port A writes or, when no lane writes,
// reads at pair_raddr. Port B reads at raddr. Each bank maps to a true dual-port BRAM.
module banked_ram_dual #(
    parameter integer LANES = 8,
    parameter integer BITS = 16,
    parameter integer DEPTH = 2048,
    parameter integer ADDR_BITS = $clog2(DEPTH)
) (
    input wire clk,
    input wire [LANES-1:0] we,
    input wire [ADDR_BITS-1:0] waddr,
    input wire [LANES*BITS-1:0] wdata,
    input wire re,
    input wire [ADDR_BITS-1:0] raddr,
    output wire [LANES*BITS-1:0] rdata,
    input wire pair_re,
    input wire [ADDR_BITS-1:0] pair_raddr,
    output wire [LANES*BITS-1:0] pair_rdata
);
    wire writing = |we;
    wire [ADDR_BITS-1:0] port_a = writing ? waddr : pair_raddr;
    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : bank
        (* ram_style = "block" *) reg [BITS-1:0] memory [0:DEPTH-1];
        // Xilinx block RAM powers up as zero. Model that, so words that are never written
        // (the layer-0 padding in version 4) read as zero in simulation too.
        initial for (integer i = 0; i < DEPTH; i = i + 1) memory[i] = '0;
        reg [BITS-1:0] read_word, pair_word;
        always @(posedge clk) begin
            if (we[lane])
                memory[port_a] <= wdata[lane*BITS +: BITS];
            else if (pair_re && !writing)
                pair_word <= memory[port_a];
        end
        always @(posedge clk)
            if (re)
                read_word <= memory[raddr];
        assign rdata[lane*BITS +: BITS] = read_word;
        assign pair_rdata[lane*BITS +: BITS] = pair_word;
    end
endmodule
