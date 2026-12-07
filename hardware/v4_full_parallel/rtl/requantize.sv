`timescale 1ns/1ps
module requantize #(
    parameter integer ACC_BITS = 48,
    parameter integer OUT_BITS = 16,
    parameter integer SHIFT = 12
) (
    input wire signed [ACC_BITS-1:0] value,
    input wire relu,
    output logic signed [OUT_BITS-1:0] result,
    output logic saturated
);
    localparam logic signed [ACC_BITS:0] HIGH = ({{ACC_BITS{1'b0}}, 1'b1} << (OUT_BITS-1)) - 1;
    localparam logic signed [ACC_BITS:0] LOW = -HIGH - 1;
    wire signed [ACC_BITS:0] wide = {value[ACC_BITS-1], value};
    wire signed [ACC_BITS:0] shifted;
    if (SHIFT == 0) begin : no_shift
        assign shifted = wide;
    end else begin : round_shift
        wire past_half;
        if (SHIFT == 1)
            assign past_half = 1'b0;
        else
            assign past_half = |value[SHIFT-2:0];
        wire round_up = value[SHIFT-1] && (!value[ACC_BITS-1] || past_half);
        assign shifted = (wide >>> SHIFT) + $signed({1'b0, round_up});
    end

    always_comb begin
        saturated = 1'b0;
        if (relu && value[ACC_BITS-1])
            result = '0;
        else if (shifted > HIGH) begin
            result = HIGH[OUT_BITS-1:0];
            saturated = 1'b1;
        end else if (shifted < LOW) begin
            result = LOW[OUT_BITS-1:0];
            saturated = 1'b1;
        end else
            result = shifted[OUT_BITS-1:0];
    end
endmodule
