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
