`timescale 1ns / 1ps

// One dense layer over a single vector. W is stored in [output][input] order,
// matching a PyTorch Linear weight matrix. x and W use signed 16-bit values
// with 8 fractional bits. Bias and the MAC accumulator use 16 fractional bits.
module dense_layer #(
    parameter integer INPUTS = 48,
    parameter integer OUTPUTS = 32,
    parameter bit APPLY_RELU = 1'b1,
    localparam integer INPUT_ADDR_WIDTH = INPUTS > 1 ? $clog2(INPUTS) : 1,
    localparam integer OUTPUT_ADDR_WIDTH = OUTPUTS > 1 ? $clog2(OUTPUTS) : 1,
    localparam integer WEIGHT_ADDR_WIDTH = INPUTS * OUTPUTS > 1 ? $clog2(INPUTS * OUTPUTS) : 1
) (
    input  wire clk,
    input  wire rst,

    // Write operands and/or assert start at a rising edge while ready is high.
    // Write every used address before its first inference. Data stays loaded
    // across vectors. Valid write addresses run from zero to the array size - 1.
    output wire ready,
    input  wire start,
    input  wire x_we,
    input  wire [INPUT_ADDR_WIDTH-1:0] x_addr,
    input  wire signed [15:0] x_data,
    input  wire weight_we,
    input  wire [WEIGHT_ADDR_WIDTH-1:0] weight_addr,
    input  wire signed [15:0] weight_data,
    input  wire bias_we,
    input  wire [OUTPUT_ADDR_WIDTH-1:0] bias_addr,
    input  wire signed [39:0] bias_data,

    // One transfer per neuron in index order. Hold the result until out_ready.
    output wire out_valid,
    input  wire out_ready,
    output wire [OUTPUT_ADDR_WIDTH-1:0] out_index,
    output logic signed [15:0] out_data
);
    localparam [INPUT_ADDR_WIDTH-1:0] LAST_INPUT = INPUT_ADDR_WIDTH'(INPUTS - 1);
    localparam [OUTPUT_ADDR_WIDTH-1:0] LAST_OUTPUT = OUTPUT_ADDR_WIDTH'(OUTPUTS - 1);

    typedef enum logic [2:0] {IDLE, PREFETCH, LOAD_BIAS, ACCUMULATE, EMIT} state_t;
    state_t state;

    logic signed [15:0] x_mem [0:INPUTS-1];
    logic signed [15:0] weight_mem [0:INPUTS*OUTPUTS-1];
    logic signed [39:0] bias_mem [0:OUTPUTS-1];
    logic [INPUT_ADDR_WIDTH-1:0] x_read_addr;
    logic [WEIGHT_ADDR_WIDTH-1:0] weight_read_addr;
    logic [OUTPUT_ADDR_WIDTH-1:0] neuron;

    logic signed [15:0] mac_x, mac_weight;
    logic signed [39:0] mac_bias;
    logic last_operand;
    wire signed [39:0] acc;
    wire accumulate = state == ACCUMULATE;
    wire read_bias = state == PREFETCH;
    wire read_operands = read_bias || (accumulate && !last_operand);

    assign ready = state == IDLE && !rst;
    assign out_valid = state == EMIT && !rst;
    assign out_index = neuron;

    // Read the first pair with the bias. During accumulation, fetch the next
    // pair in parallel with the current multiply-add.
    always @(posedge clk) begin
        if (ready && x_we)
            x_mem[x_addr] <= x_data;
        else if (read_operands)
            mac_x <= x_mem[x_read_addr];

        if (ready && weight_we)
            weight_mem[weight_addr] <= weight_data;
        else if (read_operands)
            mac_weight <= weight_mem[weight_read_addr];

        if (ready && bias_we)
            bias_mem[bias_addr] <= bias_data;
        else if (read_bias)
            mac_bias <= bias_mem[neuron];
    end

    mac16 mac (
        .clk(clk), .rst(rst), .load_bias(state == LOAD_BIAS), .en(accumulate),
        .x(mac_x), .weight(mac_weight), .bias(mac_bias), .acc(acc)
    );

    // Return to 8 fractional bits by shifting, then apply ReLU (if enabled)
    // and clamp to signed 16-bit range. Size bias and products so acc fits.
    wire signed [39:0] shifted = acc >>> 8;
    always_comb begin
        if (APPLY_RELU && shifted < 40'sd0)
            out_data = 16'sd0;
        else if (shifted > 40'sd32767)
            out_data = 16'sh7fff;
        else if (shifted < -40'sd32768)
            out_data = 16'sh8000;
        else
            out_data = shifted[15:0];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            x_read_addr <= '0;
            weight_read_addr <= '0;
            neuron <= '0;
            last_operand <= 1'b0;
        end else begin
            if (read_operands) begin
                last_operand <= x_read_addr == LAST_INPUT;
                x_read_addr <= x_read_addr == LAST_INPUT ? '0 : x_read_addr + 1'b1;
                weight_read_addr <= weight_read_addr + 1'b1;
            end

            case (state)
                IDLE: if (start) begin
                    neuron <= '0;
                    weight_read_addr <= '0;
                    state <= PREFETCH;
                end
                PREFETCH: state <= LOAD_BIAS;
                LOAD_BIAS: state <= ACCUMULATE;
                ACCUMULATE: if (last_operand) state <= EMIT;
                EMIT: if (out_ready) begin
                    if (neuron == LAST_OUTPUT) begin
                        state <= IDLE;
                    end else begin
                        neuron <= neuron + 1'b1;
                        state <= PREFETCH;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
