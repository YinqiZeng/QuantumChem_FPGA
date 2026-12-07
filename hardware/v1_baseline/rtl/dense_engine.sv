`timescale 1ns/1ps
module dense_engine (
    input wire clk, rst, start,
    input wire [gcn_config::NODE_W-1:0] nodes,
    input wire [7:0] inputs,
    input wire [6:0] groups,
    input wire [gcn_config::WEIGHT_W-1:0] weight_base,
    input wire [gcn_config::BIAS_W-1:0] bias_base,
    input wire apply_bias_relu,
    output wire read_features,
    output wire [gcn_config::FEATURE_W-1:0] feature_addr,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features,
    output wire read_weights,
    output wire [gcn_config::WEIGHT_W-1:0] weight_addr,
    input wire [gcn_config::LANES*gcn_config::WEIGHT_BITS-1:0] weights,
    output wire read_biases,
    output wire [gcn_config::BIAS_W-1:0] bias_addr,
    input wire [gcn_config::LANES*gcn_config::ACC_BITS-1:0] biases,
    output wire write_features,
    output wire [gcn_config::FEATURE_W-1:0] out_addr,
    output reg [gcn_config::LANES*gcn_config::ACT_BITS-1:0] out_features,
    output reg [gcn_config::LANES-1:0] saturated,
    output wire done
);
    import gcn_config::*;
    typedef enum logic [2:0] {IDLE, BIAS_READ, INIT_MAC, ISSUE, DRAIN, QUANTIZE, STORE} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [7:0] input_index;
    logic [WEIGHT_W-1:0] next_weight, group_base;
    logic read_valid, operand_valid;
    logic [LANE_W-1:0] feature_lane;
    logic [ACT_BITS-1:0] operand;
    logic [LANES*WEIGHT_BITS-1:0] operand_weights;

    assign read_features = state == ISSUE;
    assign read_weights = read_features;
    assign feature_addr = FEATURE_W'(node * GROUPS + (input_index >> LANE_W));
    assign weight_addr = next_weight;
    assign read_biases = state == BIAS_READ && apply_bias_relu;
    assign bias_addr = bias_base + BIAS_W'(group_index);
    assign write_features = state == STORE;
    assign out_addr = FEATURE_W'(node * GROUPS + group_index);
    assign done = write_features && node == nodes-1'b1 && group_index == groups-1'b1;

    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
        wire signed [ACC_BITS-1:0] acc;
        wire [ACT_BITS-1:0] quantized;
        wire clipped;
        fixed_mac #(ACT_BITS, WEIGHT_BITS, ACC_BITS) mac (
            .clk(clk), .rst(rst), .load(state == INIT_MAC), .enable(operand_valid),
            .x(operand), .weight(operand_weights[lane*WEIGHT_BITS +: WEIGHT_BITS]),
            .bias(apply_bias_relu ? biases[lane*ACC_BITS +: ACC_BITS] : {ACC_BITS{1'b0}}),
            .acc(acc)
        );
        requantize #(ACC_BITS, ACT_BITS, WEIGHT_FRAC) quantize (
            .value(acc), .relu(apply_bias_relu), .result(quantized), .saturated(clipped)
        );
        always @(posedge clk) begin
            if (state == QUANTIZE) begin
                out_features[lane*ACT_BITS +: ACT_BITS] <= quantized;
                saturated[lane] <= clipped;
            end
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            read_valid <= 1'b0;
            operand_valid <= 1'b0;
        end else begin
            read_valid <= read_features;
            operand_valid <= read_valid;
            if (read_valid) begin
                operand <= features[feature_lane*ACT_BITS +: ACT_BITS];
                operand_weights <= weights;
            end
            if (read_features) begin
                feature_lane <= input_index[LANE_W-1:0];
                input_index <= input_index + 1'b1;
                next_weight <= next_weight + 1'b1;
            end
            case (state)
                IDLE: if (start) begin
                    node <= '0;
                    group_index <= '0;
                    group_base <= weight_base;
                    state <= BIAS_READ;
                end
                BIAS_READ: begin
                    next_weight <= group_base;
                    input_index <= '0;
                    state <= INIT_MAC;
                end
                INIT_MAC: state <= ISSUE;
                ISSUE: if (input_index == inputs-1'b1) state <= DRAIN;
                DRAIN: if (!read_valid) state <= QUANTIZE;
                QUANTIZE: state <= STORE;
                STORE: begin
                    if (done)
                        state <= IDLE;
                    else begin
                        if (group_index == groups-1'b1) begin
                            node <= node + 1'b1;
                            group_index <= '0;
                            group_base <= weight_base;
                        end else begin
                            group_index <= group_index + 1'b1;
                            group_base <= next_weight;
                        end
                        state <= BIAS_READ;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
