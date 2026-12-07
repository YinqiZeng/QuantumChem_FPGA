`timescale 1ns / 1ps

module tb_dense_layer;
    localparam integer INPUTS = 48;
    localparam integer OUTPUTS = 32;

    logic clk = 1'b0;
    logic rst = 1'b1;
    logic start = 1'b0;
    logic x_we = 1'b0, weight_we = 1'b0, bias_we = 1'b0;
    logic [5:0] x_addr = '0;
    logic [10:0] weight_addr = '0;
    logic [4:0] bias_addr = '0;
    logic signed [15:0] x_data = '0, weight_data = '0;
    logic signed [39:0] bias_data = '0;
    logic out_ready = 1'b0;
    wire ready, out_valid, linear_ready, linear_valid;
    wire [4:0] out_index, linear_index;
    wire signed [15:0] out_data, linear_data;
    integer checks = 0;

    dense_layer dut (
        .clk(clk), .rst(rst), .start(start), .ready(ready),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .weight_we(weight_we), .weight_addr(weight_addr), .weight_data(weight_data),
        .bias_we(bias_we), .bias_addr(bias_addr), .bias_data(bias_data),
        .out_ready(out_ready), .out_valid(out_valid), .out_index(out_index), .out_data(out_data)
    );

    dense_layer #(.APPLY_RELU(1'b0)) linear (
        .clk(clk), .rst(rst), .start(start), .ready(linear_ready),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .weight_we(weight_we), .weight_addr(weight_addr), .weight_data(weight_data),
        .bias_we(bias_we), .bias_addr(bias_addr), .bias_data(bias_data),
        .out_ready(out_ready), .out_valid(linear_valid), .out_index(linear_index),
        .out_data(linear_data)
    );

    always #5 clk = ~clk;

    // First directed bond of the trainer's explicit-H methanol and benzene
    // graphs. The one-hot bond fields follow the atom and difference fields.
    integer methanol [0:INPUTS-1];
    integer benzene [0:INPUTS-1];
    integer methanol_expected [0:OUTPUTS-1];
    integer benzene_expected [0:OUTPUTS-1];

    function automatic integer fixture_weight(input integer o, input integer i);
        return o < 4 ? 0 : (11*o + 7*i) % 33 - 16;
    endfunction

    function automatic integer fixture_bias(input integer o);
        case (o)
            0: return 130 * 65536;  // Exercise positive saturation.
            1: return -130 * 65536; // Exercise negative saturation.
            2: return -1;          // Just below a 16-bit output LSB.
            3: return 1;
            default: return o*257 - 4500;
        endcase
    endfunction

    task automatic check_output(input integer index, input integer expected);
        integer relu_expected;
        begin
            relu_expected = expected < 0 ? 0 : expected;
            if (out_valid !== 1'b1 || linear_valid !== 1'b1 ||
                out_index !== 5'(index) || linear_index !== 5'(index) ||
                linear_data !== 16'(expected) || out_data !== 16'(relu_expected))
                $fatal(1, "Output %0d: expected linear=%0d ReLU=%0d, got linear=%0d ReLU=%0d",
                       index, expected, relu_expected, linear_data, out_data);
            checks += 1;
        end
    endtask

    task automatic run_vector(input bit use_benzene);
        integer expected;
        begin
            for (integer i = 0; i < INPUTS; i += 1) begin
                @(negedge clk);
                if (ready !== 1'b1 || linear_ready !== 1'b1)
                    $fatal(1, "Layer was busy while loading input %0d", i);
                x_we = 1'b1;
                x_addr = 6'(i);
                x_data = 16'((use_benzene ? benzene[i] : methanol[i]) * 256);
            end
            // Accept the last input write and the start request on the same edge.
            start = 1'b1;
            @(negedge clk);
            x_we = 1'b0;
            start = 1'b0;
            if (ready !== 1'b0 || linear_ready !== 1'b0)
                $fatal(1, "Layer did not accept start");

            repeat (INPUTS + 1) @(negedge clk);
            if (out_valid !== 1'b0 || linear_valid !== 1'b0)
                $fatal(1, "First result arrived before the last multiply-add");
            @(negedge clk);

            // Stall the first output. A weight write during inference is ignored.
            weight_we = 1'b1;
            weight_addr = 11'(4*INPUTS);
            weight_data = 16'sh7fff;
            for (integer cycle = 0; cycle < 3; cycle += 1) begin
                check_output(0, 32767);
                @(negedge clk);
            end
            weight_we = 1'b0;
            out_ready = 1'b1;
            for (integer o = 0; o < OUTPUTS; o += 1) begin
                if (o != 0)
                    repeat (INPUTS + 3) @(negedge clk);
                expected = use_benzene ? benzene_expected[o] : methanol_expected[o];
                check_output(o, expected);
            end

            @(negedge clk);
            out_ready = 1'b0;
            if (out_valid !== 1'b0 || linear_valid !== 1'b0 ||
                ready !== 1'b1 || linear_ready !== 1'b1)
                $fatal(1, "Layer did not return to idle after the final transfer");
        end
    endtask

    initial begin
        methanol = '{0:8, 2:2, 3:5, 6:4, 9:-2, 11:2, 19:1, 40:1, 46:1, default:0};
        benzene = '{0:6, 2:3, 3:5, 6:3, 7:1, 8:1, 30:1, 40:1, 47:1, default:0};

        // Reference: torch.nn.Linear(48, 32, dtype=torch.float64), with the
        // fixture weights divided by 256 and biases divided by 65536. Compute
        // floor(linear(x)*256), then clamp to [-32768, 32767].
        methanol_expected = '{32767, -32768, -1, 0, 82, -5, -191, 85, -2, -188, 88,
                              1, -185, 91, 4, -182, 94, 7, -179, 97, 10, -176, 100,
                              13, -173, 103, 16, -170, 106, 19, -167, 109};
        benzene_expected = '{32767, -32768, -1, 0, 83, -37, -91, 86, -34, -88, 89,
                             -31, -85, 92, -28, -82, 95, -25, -79, 98, -22, -76,
                             101, -19, -73, 104, -16, -70, 107, -13, -67, 110};

        @(negedge clk);
        rst = 1'b0;
        for (integer o = 0; o < OUTPUTS; o += 1) begin
            for (integer i = 0; i < INPUTS; i += 1) begin
                @(negedge clk);
                weight_we = 1'b1;
                weight_addr = 11'(o*INPUTS + i);
                weight_data = 16'(fixture_weight(o, i));
                bias_we = i == 0;
                bias_addr = 5'(o);
                bias_data = 40'(fixture_bias(o));
            end
        end
        @(negedge clk);
        weight_we = 1'b0;
        bias_we = 1'b0;
        run_vector(1'b0);
        run_vector(1'b1);

        $display("PASS: %0d result checks for each of the linear and ReLU outputs", checks);
        $finish;
    end

    initial begin
        #100000;
        $fatal(1, "Simulation timeout");
    end
endmodule
