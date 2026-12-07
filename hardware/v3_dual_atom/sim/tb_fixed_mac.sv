`timescale 1ns/1ps
module tb_fixed_mac;
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst = 1, load = 0, enable = 0;
    reg signed [15:0] x, weight;
    reg signed [47:0] bias, value;
    wire signed [47:0] acc;
    reg relu = 0;
    wire signed [15:0] result;
    wire saturated;
    fixed_mac mac (.*);
    requantize #(48, 16, 12) quantize (.*);

    task automatic round_check(input integer number, expected, input bit clip);
        value = 48'(number);
        #1;
        if (result !== 16'(expected) || saturated !== clip)
            $fatal(1, "Input %0d produced %0d, saturation %b", number, result, saturated);
    endtask

    initial begin
        @(negedge clk);
        rst = 0;
        load = 1;
        bias = -3;
        @(negedge clk);
        load = 0;
        enable = 1;
        x = -32768;
        weight = -32768;
        @(negedge clk);
        if (acc !== 48'sd1073741821) $fatal(1, "Wide signed MAC failed: %0d", acc);
        enable = 0;
        round_check(2047, 0, 0);
        round_check(2048, 1, 0);
        round_check(-2047, 0, 0);
        round_check(-2048, -1, 0);
        round_check(134215680, 32767, 1);
        round_check(-134219776, -32768, 1);
        relu = 1;
        round_check(-134219776, 0, 0);
        $display("PASS signed MAC, half ties, clamp, and ReLU");
        $finish;
    end
endmodule
