`timescale 1ns / 1ps

module tb_mac16;
    reg clk = 1'b0;
    reg rst = 1'b0;
    reg load_bias = 1'b0;
    reg en = 1'b0;
    reg signed [15:0] x = 16'sd0;
    reg signed [15:0] weight = 16'sd0;
    reg signed [39:0] bias = 40'sd0;
    wire signed [39:0] acc;
    integer checks = 0;

    mac16 dut (
        .clk(clk), .rst(rst), .load_bias(load_bias), .en(en),
        .x(x), .weight(weight), .bias(bias), .acc(acc)
    );

    // Simulation clock only; this does not specify the board clock.
    always #5 clk = ~clk;

    task step;
        input reset_value;
        input load_value;
        input enable_value;
        input signed [15:0] input_value;
        input signed [15:0] weight_value;
        input signed [39:0] bias_value;
        input signed [39:0] expected;
        begin
            // Drive away from the sampling edge to avoid a testbench race.
            @(negedge clk);
            rst = reset_value;
            load_bias = load_value;
            en = enable_value;
            x = input_value;
            weight = weight_value;
            bias = bias_value;
            @(posedge clk);
            #1;
            checks = checks + 1;
            if (acc !== expected) begin
                $display("FAIL check %0d: expected %0d, got %0d", checks, expected, acc);
                $fatal(1, "MAC mismatch");
            end
            $display("PASS check %0d: acc = %0d", checks, acc);
        end
    endtask

    initial begin
        // rst, load, en, x, weight, bias, expected accumulator
        step(1, 0, 0, 0, 0, 0, 0);
        step(0, 1, 0, 0, 0, 8192, 8192);       // bias = 0.125
        step(0, 0, 1, 384, 64, 0, 32768);      // + 1.5 * 0.25 => 0.5
        step(0, 0, 0, 100, 100, 0, 32768);     // disabled: hold
        step(0, 0, 1, -256, 128, 0, 0);        // + (-1.0) * 0.5 => 0
        step(0, 0, 1, 256, -128, 0, -32768);   // + 1.0 * (-0.5) => -0.5
        step(0, 0, 1, -256, -128, 0, 0);       // negative * negative
        step(0, 1, 1, 256, 256, -8192, -8192); // load wins over enable
        step(1, 1, 1, 256, 256, 8192, 0);      // reset wins over both
        step(0, 0, 1, -32768, -32768, 0, 40'sd1073741824);
        step(0, 0, 1, -32768, -32768, 0, 40'sd2147483648);
        step(0, 0, 1, -32768, -32768, 0, 40'sd3221225472); // beyond signed 32 bits
        step(0, 0, 1, -32768, 32767, 0, 40'sd2147516416);
        step(0, 0, 1, 0, 32767, 0, 40'sd2147516416);
        $display("ALL %0d MAC TESTS PASSED", checks);
        $finish;
    end

    initial begin
        #2000;
        $fatal(1, "Simulation timeout");
    end
endmodule
