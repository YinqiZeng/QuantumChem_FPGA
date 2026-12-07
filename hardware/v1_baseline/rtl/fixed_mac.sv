`timescale 1ns/1ps
module fixed_mac #(
    parameter integer X_BITS = 16,
    parameter integer W_BITS = 16,
    parameter integer ACC_BITS = 48
) (
    input wire clk,
    input wire rst,
    input wire load,
    input wire enable,
    input wire signed [X_BITS-1:0] x,
    input wire signed [W_BITS-1:0] weight,
    input wire signed [ACC_BITS-1:0] bias,
    output reg signed [ACC_BITS-1:0] acc
);
    wire signed [X_BITS+W_BITS-1:0] product = x * weight;
    always @(posedge clk) begin
        if (rst)
            acc <= '0;
        else if (load)
            acc <= bias;
        else if (enable)
            acc <= acc + {{(ACC_BITS-X_BITS-W_BITS){product[X_BITS+W_BITS-1]}}, product};
    end
endmodule
