`timescale 1ns / 1ps

// First MLP building block: one signed multiply-accumulate per enabled clock.
// x and weight: signed 16-bit integers representing real_value * 2^8.
// bias and acc: signed 40-bit integers representing real_value * 2^16.
// Priority: synchronous reset > load bias > accumulate > hold.
module mac16 (
    input  wire               clk,
    input  wire               rst,
    input  wire               load_bias,
    input  wire               en,
    input  wire signed [15:0] x,
    input  wire signed [15:0] weight,
    input  wire signed [39:0] bias,
    output reg  signed [39:0] acc
);
    wire signed [31:0] product;
    wire signed [39:0] extended_product;

    assign product = x * weight;
    assign extended_product = {{8{product[31]}}, product};

    always @(posedge clk) begin
        if (rst)
            acc <= 40'sd0;
        else if (load_bias)
            acc <= bias;
        else if (en)
            acc <= acc + extended_product;
    end
endmodule

//this ideally takes one clock cycle.
