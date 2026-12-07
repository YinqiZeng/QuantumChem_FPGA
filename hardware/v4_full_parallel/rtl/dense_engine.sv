`timescale 1ns/1ps
// Dense projection Y = X W (+ bias, ReLU for the MLP head), version 3 (input mask added in v4).
//
// Architecture: a 2 x LANES x LANES MAC array.
//  * Atom pairing: every weight row read (LANES inputs x LANES outputs) is used by two atoms,
//    n and n+1, whose feature words come from the two read ports of the feature RAM.
//    The weight stream is halved and 2*LANES*LANES multiplies run each clock.
//  * Bubble-free issue: the issue loop never stops between output groups or atom pairs.
//    Each issue carries first/last tags. The first slice of a group loads the bias into the
//    accumulator, and the last slice triggers requantization and two queued write-backs
//    (atom n, then atom n+1) while the next group is already accumulating.
//
// Parallel mode (inputs and weight_base multiples of LANES) issues LANES inputs per clock.
// Inputs at or above valid_inputs are zeroed: version 4 pads layer 0 from 9 to 16 inputs so it
// runs in parallel mode, and the padding lanes of the feature word hold stale data.
// Serial mode (layer 0, nine inputs) issues one input per clock in the matching row slot.
// Each output group must take at least two issue cycles so the two write-backs never overlap.
//
// Pipeline after an issue at cycle t: t+1 RAM data, t+2 operands, t+3 products,
// t+4 accumulate, t+5 requantize to output registers (last slice), t+6/t+7 write atom n / n+1.
module dense_engine (
    input wire clk, rst, start,
    input wire parallel,
    input wire [gcn_config::NODE_W-1:0] nodes,
    input wire [7:0] inputs, valid_inputs,
    input wire [6:0] groups,
    input wire [gcn_config::WEIGHT_W-1:0] weight_base,
    input wire [gcn_config::BIAS_W-1:0] bias_base,
    input wire apply_bias_relu,
    output wire read_features,
    output wire [gcn_config::FEATURE_W-1:0] feature_addr, feature_addr_pair,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features, features_pair,
    output wire read_weights,
    output wire [gcn_config::WEIGHT_W-1:0] weight_addr,
    input wire [gcn_config::TILE*gcn_config::WEIGHT_BITS-1:0] weight_row,
    output wire read_biases,
    output wire [gcn_config::BIAS_W-1:0] bias_addr,
    input wire [gcn_config::LANES*gcn_config::ACC_BITS-1:0] biases,
    output wire write_features,
    output wire [gcn_config::FEATURE_W-1:0] out_addr,
    output wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] out_features,
    output wire [gcn_config::LANES-1:0] saturated,
    output wire done
);
    import gcn_config::*;
    localparam integer ATOMS = 2;
    localparam integer PRODUCT_BITS = ACT_BITS + WEIGHT_BITS;
    localparam integer HALF = LANES / 2;
    localparam integer HALF_BITS = PRODUCT_BITS + $clog2(HALF) + 1;
    localparam integer STAGES = 5;
    typedef enum logic [1:0] {IDLE, ISSUE, DRAIN} state_t;
    state_t state;

    // Issue counters.
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [7:0] input_index;
    logic [WEIGHT_W-1:0] next_weight;
    wire [8:0] step = parallel ? 9'(LANES) : 9'd1;
    wire issue = state == ISSUE;
    wire issue_first = input_index == 0;
    wire issue_last = {1'b0, input_index} + step == {1'b0, inputs};
    wire last_group = group_index == groups-1'b1;
    wire [NODE_W:0] next_node = {1'b0, node} + 2'd2;
    wire pair_valid = {1'b0, node} + 1'b1 < {1'b0, nodes};
    wire last_pair = next_node >= {1'b0, nodes};

    // Tags that travel with each issue. Index s is the stage the issue occupies at t+s.
    logic valid [1:STAGES];
    logic first [1:4];
    logic last [1:STAGES];
    logic final_slice [1:STAGES];
    logic second [1:STAGES];
    logic [6:0] tag_group [1:STAGES];
    logic [NODE_W-1:0] tag_node [1:STAGES];
    logic [LANE_W-1:0] feature_lane, weight_slot;
    logic [7:0] slice_base;
    logic [LANES*ACC_BITS-1:0] bias2, bias3, bias4;

    logic [ATOMS*LANES*ACT_BITS-1:0] operands;
    logic [TILE*WEIGHT_BITS-1:0] operand_weights;

    // Write-back queue: two output words per finished group.
    logic [LANES*ACT_BITS-1:0] word [0:ATOMS-1];
    logic [LANES-1:0] word_sat [0:ATOMS-1];
    logic [FEATURE_W-1:0] word_addr [0:ATOMS-1];
    logic pending [0:ATOMS-1];
    logic word_final [0:ATOMS-1];
    wire take = pending[0] ? 1'b0 : 1'b1;

    assign read_features = issue;
    assign read_weights = issue;
    assign feature_addr = FEATURE_W'(node * GROUPS + (input_index >> LANE_W));
    assign feature_addr_pair = FEATURE_W'((node + 1'b1) * GROUPS + (input_index >> LANE_W));
    assign weight_addr = next_weight;
    assign read_biases = issue && issue_first && apply_bias_relu;
    assign bias_addr = bias_base + BIAS_W'(group_index);
    assign write_features = pending[0] || pending[1];
    assign out_features = word[take];
    assign saturated = word_sat[take];
    assign out_addr = word_addr[take];
    assign done = write_features && word_final[take] && (take == 1'b1 || !pending[1]);

    for (genvar atom = 0; atom < ATOMS; atom = atom + 1) begin : array
        for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
            logic signed [PRODUCT_BITS-1:0] products [0:LANES-1];
            logic signed [HALF_BITS-1:0] low_sum, high_sum, low_next, high_next;
            logic signed [ACC_BITS-1:0] acc, start_value;
            wire [ACT_BITS-1:0] quantized;
            wire clipped;

            always_comb begin
                low_next = '0;
                high_next = '0;
                for (integer k = 0; k < HALF; k = k + 1) begin
                    low_next = low_next + products[k];
                    high_next = high_next + products[k+HALF];
                end
                start_value = apply_bias_relu ? $signed(bias4[lane*ACC_BITS +: ACC_BITS]) : '0;
            end

            always @(posedge clk) begin
                for (integer k = 0; k < LANES; k = k + 1)
                    products[k] <= $signed(operands[(atom*LANES+k)*ACT_BITS +: ACT_BITS]) *
                                   $signed(operand_weights[(k*LANES+lane)*WEIGHT_BITS +: WEIGHT_BITS]);
                low_sum <= low_next;
                high_sum <= high_next;
                if (valid[4])
                    acc <= (first[4] ? start_value : acc) + ACC_BITS'(low_sum) + ACC_BITS'(high_sum);
            end

            requantize #(ACC_BITS, ACT_BITS, WEIGHT_FRAC) quantize (
                .value(acc), .relu(apply_bias_relu), .result(quantized), .saturated(clipped)
            );
            always @(posedge clk) begin
                if (valid[5] && last[5]) begin
                    word[atom][lane*ACT_BITS +: ACT_BITS] <= quantized;
                    word_sat[atom][lane] <= clipped;
                end
            end
        end
    end

    always @(posedge clk) begin
        // Tag pipeline. The bias RAM output is shifted so a following group's read cannot
        // overwrite a bias that has not reached the accumulator yet.
        bias2 <= biases;
        bias3 <= bias2;
        bias4 <= bias3;
        first[1] <= issue_first;
        last[1] <= issue_last;
        final_slice[1] <= issue_last && last_group && last_pair;
        second[1] <= pair_valid;
        tag_group[1] <= group_index;
        tag_node[1] <= node;
        for (integer s = 2; s <= 4; s = s + 1) first[s] <= first[s-1];
        for (integer s = 2; s <= STAGES; s = s + 1) begin
            last[s] <= last[s-1];
            final_slice[s] <= final_slice[s-1];
            second[s] <= second[s-1];
            tag_group[s] <= tag_group[s-1];
            tag_node[s] <= tag_node[s-1];
        end
        if (issue) begin
            feature_lane <= input_index[LANE_W-1:0];
            slice_base <= input_index;
            weight_slot <= next_weight[LANE_W-1:0];
        end
        if (valid[1]) begin
            operand_weights <= weight_row;
            for (integer k = 0; k < LANES; k = k + 1) begin
                if (parallel ? {1'b0, slice_base} + 9'(k) >= {1'b0, valid_inputs} :
                               slice_base >= valid_inputs || k != weight_slot) begin
                    operands[k*ACT_BITS +: ACT_BITS] <= '0;
                    operands[(LANES+k)*ACT_BITS +: ACT_BITS] <= '0;
                end else begin
                    operands[k*ACT_BITS +: ACT_BITS] <= parallel ? features[k*ACT_BITS +: ACT_BITS] :
                        features[feature_lane*ACT_BITS +: ACT_BITS];
                    operands[(LANES+k)*ACT_BITS +: ACT_BITS] <= parallel ? features_pair[k*ACT_BITS +: ACT_BITS] :
                        features_pair[feature_lane*ACT_BITS +: ACT_BITS];
                end
            end
        end
        if (valid[5] && last[5]) begin
            word_addr[0] <= FEATURE_W'(tag_node[5] * GROUPS + tag_group[5]);
            word_addr[1] <= FEATURE_W'((tag_node[5] + 1'b1) * GROUPS + tag_group[5]);
            word_final[0] <= final_slice[5] && !second[5];
            word_final[1] <= final_slice[5];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            for (integer s = 1; s <= STAGES; s = s + 1) valid[s] <= 1'b0;
            pending[0] <= 1'b0;
            pending[1] <= 1'b0;
        end else begin
            valid[1] <= issue;
            for (integer s = 2; s <= STAGES; s = s + 1) valid[s] <= valid[s-1];
            // Write atom n first, then atom n+1 if it exists.
            if (valid[5] && last[5]) begin
                pending[0] <= 1'b1;
                pending[1] <= second[5];
            end else if (pending[0])
                pending[0] <= 1'b0;
            else if (pending[1])
                pending[1] <= 1'b0;
            case (state)
                IDLE: if (start) begin
                    node <= '0;
                    group_index <= '0;
                    input_index <= '0;
                    next_weight <= weight_base;
                    state <= ISSUE;
                end
                ISSUE: begin
                    if (issue_last) begin
                        input_index <= '0;
                        if (last_group) begin
                            group_index <= '0;
                            next_weight <= weight_base;
                            node <= NODE_W'(next_node);
                            if (last_pair) state <= DRAIN;
                        end else begin
                            group_index <= group_index + 1'b1;
                            next_weight <= next_weight + WEIGHT_W'(step);
                        end
                    end else begin
                        input_index <= input_index + step[7:0];
                        next_weight <= next_weight + WEIGHT_W'(step);
                    end
                end
                DRAIN: if (done) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
