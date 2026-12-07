`timescale 1ns/1ps
// Neighbor aggregation h'_i[c] = bias[c] + sum_{j in N(i) + i} coeff_ij * h_j[c] for LANES
// channels at a time. The issue loop is node -> channel group -> incoming edge (CSR order).
//
// Every issued edge carries first/last tags for its (node, group), so consecutive groups stream
// through the MACs without draining: the first edge loads bias + product into the accumulator,
// and the last edge's result is requantized and written one stage later. Adding the bias first
// is bit-exact because the accumulator holds exact integers.
//
// Stage 0 (ISSUE): edge table read and bias read for a first edge.
// Stage 1: edge source/coefficient valid, feature read issued, bias captured.
// Stage 2: features valid, product registered.
// Stage 3: accumulate.
// Stage 4: requantize the accumulator of a last edge into an output register.
// Stage 5: write it. The register keeps the DSP accumulator output off the RAM write path.
module gcn_aggregate (
    input wire clk, rst, start, relu,
    input wire [gcn_config::NODE_W-1:0] nodes,
    input wire [gcn_config::BIAS_W-1:0] bias_base,
    output wire row_re,
    output wire [gcn_config::NODE_W-2:0] row_addr,
    input wire [gcn_config::EDGE_W-1:0] row_start, row_end,
    output wire edge_re,
    output wire [gcn_config::EDGE_W-2:0] edge_addr,
    input wire [gcn_config::NODE_W-2:0] edge_source,
    input wire signed [gcn_config::COEFF_BITS-1:0] edge_coeff,
    output wire read_features,
    output wire [gcn_config::FEATURE_W-1:0] feature_addr,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features,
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
    typedef enum logic [2:0] {IDLE, ROW, ROW_WAIT, ISSUE, DRAIN} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [EDGE_W-1:0] next_edge;

    // Per-stage tags. Index 1..5 is the pipeline stage the tagged edge occupies.
    logic valid [1:5];
    logic first [1:3];
    logic last [1:3];
    logic final_edge [1:5];
    logic [6:0] group [1:5];
    logic [NODE_W-1:0] owner [1:5];
    logic signed [COEFF_BITS-1:0] coeff;
    logic [LANES*ACC_BITS-1:0] bias2, bias3;

    wire issue_first = next_edge == row_start;
    wire issue_last = next_edge == row_end - 1'b1;
    wire issue_final = issue_last && group_index == GROUPS-1 && node == nodes-1'b1;

    assign row_re = state == ROW;
    assign row_addr = node[NODE_W-2:0];
    assign edge_re = state == ISSUE;
    assign edge_addr = next_edge[EDGE_W-2:0];
    assign read_biases = edge_re && issue_first;
    assign bias_addr = bias_base + BIAS_W'(group_index);
    assign read_features = valid[1];
    assign feature_addr = FEATURE_W'(edge_source * GROUPS + group[1]);
    assign write_features = valid[5];
    assign out_addr = FEATURE_W'(owner[5] * GROUPS + group[5]);
    assign done = valid[5] && final_edge[5];

    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
        logic signed [ACT_BITS+COEFF_BITS-1:0] product;
        logic signed [ACC_BITS-1:0] acc;
        always @(posedge clk) begin
            product <= $signed(features[lane*ACT_BITS +: ACT_BITS]) * coeff;
            if (valid[3])
                acc <= (first[3] ? $signed(bias3[lane*ACC_BITS +: ACC_BITS]) : acc) + ACC_BITS'(product);
        end
        wire [ACT_BITS-1:0] quantized;
        wire clipped;
        requantize #(ACC_BITS, ACT_BITS, COEFF_FRAC) quantize (
            .value(acc), .relu(relu), .result(quantized), .saturated(clipped)
        );
        always @(posedge clk) begin
            if (valid[4]) begin
                out_features[lane*ACT_BITS +: ACT_BITS] <= quantized;
                saturated[lane] <= clipped;
            end
        end
    end

    always @(posedge clk) begin
        // The bias RAM output holds the value read for the most recent first edge.
        // Shift it alongside the edge so a following group's read cannot overwrite it.
        bias2 <= biases;
        bias3 <= bias2;
        if (valid[1]) coeff <= edge_coeff;
        first[1] <= issue_first;
        last[1] <= issue_last;
        final_edge[1] <= issue_final;
        group[1] <= group_index;
        owner[1] <= node;
        for (integer s = 2; s <= 3; s = s + 1) begin
            first[s] <= first[s-1];
            last[s] <= last[s-1];
        end
        for (integer s = 2; s <= 5; s = s + 1) begin
            final_edge[s] <= final_edge[s-1];
            group[s] <= group[s-1];
            owner[s] <= owner[s-1];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            for (integer s = 1; s <= 5; s = s + 1) valid[s] <= 1'b0;
        end else begin
            valid[1] <= edge_re;
            valid[2] <= valid[1];
            valid[3] <= valid[2];
            valid[4] <= valid[3] && last[3];
            valid[5] <= valid[4];
            case (state)
                IDLE: if (start) begin
                    node <= '0;
                    group_index <= '0;
                    state <= ROW;
                end
                ROW: state <= ROW_WAIT;
                ROW_WAIT: begin
                    next_edge <= row_start;
                    state <= ISSUE;
                end
                ISSUE: if (issue_last) begin
                    if (group_index != GROUPS-1) begin
                        group_index <= group_index + 1'b1;
                        next_edge <= row_start;
                    end else begin
                        group_index <= '0;
                        if (node == nodes-1'b1)
                            state <= DRAIN;
                        else begin
                            node <= node + 1'b1;
                            state <= ROW;
                        end
                    end
                end else
                    next_edge <= next_edge + 1'b1;
                DRAIN: if (done) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
