`timescale 1ns/1ps
// Dense projection Y = X W (+ bias, ReLU for the MLP head).
//
// Output-stationary: each of the LANES lanes owns one output channel of the current
// (node, output group) and keeps its accumulator until the dot product is complete.
//
// Parallel mode (inputs and weight_base are multiples of LANES): every issue cycle reads
// one feature word (LANES input channels of one node) and one weight row (LANES inputs by
// LANES outputs), so the engine performs LANES*LANES multiplies per clock.
// Serial mode (layer 0, nine inputs): every issue cycle uses one input channel. The single
// activation is placed in the weight-row slot that holds its weights; the other slots are zero.
//
// Pipeline after an ISSUE cycle t: t+1 RAM data, t+2 operand registers, t+3 product
// registers, t+4 accumulate. Integer sums are exact, so the result matches the serial order.
module dense_engine (
    input wire clk, rst, start,
    input wire parallel,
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
    input wire [gcn_config::TILE*gcn_config::WEIGHT_BITS-1:0] weight_row,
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
    localparam integer PRODUCT_BITS = ACT_BITS + WEIGHT_BITS;
    localparam integer HALF = LANES / 2;
    localparam integer HALF_BITS = PRODUCT_BITS + $clog2(HALF) + 1;
    typedef enum logic [2:0] {IDLE, ISSUE, DRAIN, QUANTIZE, STORE} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [7:0] input_index;
    logic [WEIGHT_W-1:0] next_weight;
    logic read_valid, operand_valid, product_valid, sum_valid, bias_valid;
    logic [LANE_W-1:0] feature_lane, weight_slot;
    logic [LANES*ACT_BITS-1:0] operands;
    logic [TILE*WEIGHT_BITS-1:0] operand_weights;
    wire [8:0] step = parallel ? 9'(LANES) : 9'd1;
    wire last_issue = {1'b0, input_index} + step == {1'b0, inputs};

    assign read_features = state == ISSUE;
    assign read_weights = read_features;
    assign feature_addr = FEATURE_W'(node * GROUPS + (input_index >> LANE_W));
    assign weight_addr = next_weight;
    // The bias read overlaps the first issue. The accumulator loads it before any product arrives.
    assign read_biases = read_features && input_index == 0 && apply_bias_relu;
    assign bias_addr = bias_base + BIAS_W'(group_index);
    assign write_features = state == STORE;
    assign out_addr = FEATURE_W'(node * GROUPS + group_index);
    assign done = write_features && node == nodes-1'b1 && group_index == groups-1'b1;

    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
        logic signed [PRODUCT_BITS-1:0] products [0:LANES-1];
        logic signed [HALF_BITS-1:0] low_sum, high_sum, low_next, high_next;
        logic signed [ACC_BITS-1:0] acc;
        wire [ACT_BITS-1:0] quantized;
        wire clipped;

        always_comb begin
            low_next = '0;
            high_next = '0;
            for (integer k = 0; k < HALF; k = k + 1) begin
                low_next = low_next + products[k];
                high_next = high_next + products[k+HALF];
            end
        end

        always @(posedge clk) begin
            for (integer k = 0; k < LANES; k = k + 1)
                products[k] <= $signed(operands[k*ACT_BITS +: ACT_BITS]) *
                               $signed(operand_weights[(k*LANES+lane)*WEIGHT_BITS +: WEIGHT_BITS]);
            low_sum <= low_next;
            high_sum <= high_next;
            if (bias_valid)
                acc <= apply_bias_relu ? $signed(biases[lane*ACC_BITS +: ACC_BITS]) : '0;
            else if (sum_valid)
                acc <= acc + ACC_BITS'(low_sum) + ACC_BITS'(high_sum);
        end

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
            product_valid <= 1'b0;
            sum_valid <= 1'b0;
            bias_valid <= 1'b0;
        end else begin
            read_valid <= read_features;
            operand_valid <= read_valid;
            product_valid <= operand_valid;
            sum_valid <= product_valid;
            bias_valid <= read_features && input_index == 0;
            if (read_features) begin
                feature_lane <= input_index[LANE_W-1:0];
                weight_slot <= next_weight[LANE_W-1:0];
                input_index <= input_index + step[7:0];
                next_weight <= next_weight + WEIGHT_W'(step);
            end
            if (read_valid) begin
                operand_weights <= weight_row;
                for (integer k = 0; k < LANES; k = k + 1)
                    operands[k*ACT_BITS +: ACT_BITS] <= parallel ? features[k*ACT_BITS +: ACT_BITS] :
                        k == weight_slot ? features[feature_lane*ACT_BITS +: ACT_BITS] : '0;
            end
            case (state)
                IDLE: if (start) begin
                    node <= '0;
                    group_index <= '0;
                    input_index <= '0;
                    next_weight <= weight_base;
                    state <= ISSUE;
                end
                ISSUE: if (last_issue) state <= DRAIN;
                // The final sum reaches the accumulator in the cycle after product_valid.
                DRAIN: if (!read_valid && !operand_valid && !product_valid) state <= QUANTIZE;
                QUANTIZE: state <= STORE;
                STORE: begin
                    if (done)
                        state <= IDLE;
                    else begin
                        input_index <= '0;
                        if (group_index == groups-1'b1) begin
                            node <= node + 1'b1;
                            group_index <= '0;
                            next_weight <= weight_base;
                        end else
                            group_index <= group_index + 1'b1;
                        state <= ISSUE;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
