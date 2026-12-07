`timescale 1ns/1ps
module scalar_head (
    input wire clk, rst, start,
    output wire read_operands,
    output wire [gcn_config::FEATURE_W-1:0] feature_addr,
    output wire [gcn_config::WEIGHT_W-1:0] weight_addr,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features,
    input wire [gcn_config::LANES*gcn_config::WEIGHT_BITS-1:0] weights,
    output wire read_bias,
    input wire signed [gcn_config::ACC_BITS-1:0] bias,
    output wire signed [gcn_config::ACT_BITS-1:0] prediction,
    output wire saturated, done
);
    import gcn_config::*;
    localparam integer STEPS = HEAD_HIDDEN / SCALAR_LANES;
    localparam integer SUBGROUPS = LANES / SCALAR_LANES;
    localparam integer SUBGROUP_BITS = SUBGROUPS > 1 ? $clog2(SUBGROUPS) : 1;
    typedef enum logic [2:0] {IDLE, INIT_MAC, ISSUE, DRAIN, REDUCE, ADD_BIAS, STORE} state_t;
    state_t state;
    logic [$clog2(STEPS+1)-1:0] step_index;
    logic [SUBGROUP_BITS-1:0] subgroup;
    logic read_valid;
    logic signed [ACC_BITS-1:0] reduced, sum;
    wire signed [ACC_BITS-1:0] partial [0:SCALAR_LANES-1];

    assign read_bias = state == INIT_MAC;
    assign read_operands = state == ISSUE;
    assign feature_addr = FEATURE_W'(step_index / SUBGROUPS);
    assign weight_addr = WEIGHT_W'(P5 + step_index / SUBGROUPS);
    assign done = state == STORE;

    for (genvar lane = 0; lane < SCALAR_LANES; lane = lane + 1) begin : compute
        fixed_mac #(ACT_BITS, WEIGHT_BITS, ACC_BITS) mac (
            .clk(clk), .rst(rst), .load(state == INIT_MAC), .enable(read_valid),
            .x(features[(subgroup*SCALAR_LANES+lane)*ACT_BITS +: ACT_BITS]),
            .weight(weights[(subgroup*SCALAR_LANES+lane)*WEIGHT_BITS +: WEIGHT_BITS]),
            .bias({ACC_BITS{1'b0}}), .acc(partial[lane])
        );
    end

    // A balanced tree keeps the wide reduction from becoming a serial adder chain.
    wire signed [ACC_BITS-1:0] tree [1:2*SCALAR_LANES-1];
    for (genvar index = 1; index < 2*SCALAR_LANES; index = index + 1) begin : reduce_tree
        if (index < SCALAR_LANES)
            assign tree[index] = tree[2*index] + tree[2*index+1];
        else
            assign tree[index] = partial[index-SCALAR_LANES];
    end
    assign sum = tree[1];
    requantize #(ACC_BITS, ACT_BITS, WEIGHT_FRAC) quantize (
        .value(reduced), .relu(1'b0), .result(prediction), .saturated(saturated)
    );

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            read_valid <= 1'b0;
        end else begin
            read_valid <= read_operands;
            if (read_operands) begin
                subgroup <= SUBGROUP_BITS'(step_index % SUBGROUPS);
                step_index <= step_index + 1'b1;
            end
            case (state)
                IDLE: if (start) state <= INIT_MAC;
                INIT_MAC: begin
                    step_index <= '0;
                    state <= ISSUE;
                end
                ISSUE: if (step_index == STEPS-1) state <= DRAIN;
                DRAIN: state <= REDUCE;
                REDUCE: begin
                    reduced <= sum;
                    state <= ADD_BIAS;
                end
                ADD_BIAS: begin
                    reduced <= reduced + bias;
                    state <= STORE;
                end
                STORE: state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
