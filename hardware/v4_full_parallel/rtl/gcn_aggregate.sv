`timescale 1ns/1ps
// Neighbor aggregation h'_i[c] = bias[c] + sum_{j in N(i) + i} coeff_ij * h_j[c], version 4.
//
// Each edge now covers two channel groups (2*LANES channels). The source atom's words for
// groups g and g+1 are read in the same clock from the two ports of feature RAM B, which the
// aggregation only reads. The coefficient is shared, so one edge-table read feeds 2*LANES MACs
// and the edge stream is halved. The bias RAM is read on both of its ports in the same way.
//
// The issue loop is node -> group pair -> incoming edge (CSR order), with no stop between group
// pairs or nodes. The next node's CSR row is prefetched while the current node issues.
// A finished group pair produces two output words. A two-entry queue writes them on
// consecutive cycles, so finishes must be at least two cycles apart: a last edge right after
// another last edge waits one cycle. This only happens for rows with a single edge (an
// isolated atom, whose row holds its self-loop only).
//
// Stage 0 (issue): edge table read, bias reads for a first edge, next-row prefetch.
// Stage 1: edge source/coefficient valid, both feature reads issued, biases captured.
// Stage 2: features valid, products registered.
// Stage 3: accumulate.
// Stage 4: requantize the two accumulators of a last edge into the queue.
// Stage 5/6: write group g, then group g+1.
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
    output wire [gcn_config::FEATURE_W-1:0] feature_addr, feature_addr_pair,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features, features_pair,
    output wire read_biases,
    output wire [gcn_config::BIAS_W-1:0] bias_addr, bias_addr_pair,
    input wire [gcn_config::LANES*gcn_config::ACC_BITS-1:0] biases, biases_pair,
    output wire write_features,
    output wire [gcn_config::FEATURE_W-1:0] out_addr,
    output wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] out_features,
    output wire [gcn_config::LANES-1:0] saturated,
    output wire done
);
    import gcn_config::*;
    localparam integer HALVES = 2;
    typedef enum logic [2:0] {IDLE, ROW, ROW_WAIT, ISSUE, DRAIN} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [EDGE_W-1:0] next_edge, cur_start, cur_end;
    logic last_issued;

    // Per-stage tags. Index 1..4 is the pipeline stage the tagged edge occupies.
    logic valid [1:4];
    logic first [1:3];
    logic last [1:4];
    logic final_edge [1:4];
    logic [6:0] group [1:4];
    logic [NODE_W-1:0] owner [1:4];
    logic signed [COEFF_BITS-1:0] coeff;
    logic [LANES*ACC_BITS-1:0] bias2 [0:HALVES-1];
    logic [LANES*ACC_BITS-1:0] bias3 [0:HALVES-1];

    // Write-back queue.
    logic [LANES*ACT_BITS-1:0] word [0:HALVES-1];
    logic [LANES-1:0] word_sat [0:HALVES-1];
    logic [FEATURE_W-1:0] word_addr;
    logic word_final;
    logic pending [0:HALVES-1];
    wire take = pending[0] ? 1'b0 : 1'b1;

    wire issue_first = next_edge == cur_start;
    wire issue_last = next_edge == cur_end - 1'b1;
    wire issue = state == ISSUE && !(last_issued && issue_last);
    wire last_pair = group_index == GROUPS-2;
    wire last_node = node == nodes-1'b1;
    wire issue_final = issue_last && last_pair && last_node;

    // Row prefetch: the first issue of a node reads the next node's CSR row. The row table's
    // output register then holds it until the node changes (at least GROUPS/2 cycles later).
    assign row_re = state == ROW || (issue && issue_first && group_index == 0 && !last_node);
    assign row_addr = state == ROW ? node[NODE_W-2:0] : node[NODE_W-2:0] + 1'b1;
    assign edge_re = issue;
    assign edge_addr = next_edge[EDGE_W-2:0];
    assign read_biases = issue && issue_first;
    assign bias_addr = bias_base + BIAS_W'(group_index);
    assign bias_addr_pair = bias_base + BIAS_W'(group_index) + 1'b1;
    assign read_features = valid[1];
    assign feature_addr = FEATURE_W'(edge_source * GROUPS + group[1]);
    assign feature_addr_pair = FEATURE_W'(edge_source * GROUPS + group[1] + 1'b1);
    assign write_features = pending[0] || pending[1];
    assign out_features = word[take];
    assign saturated = word_sat[take];
    assign out_addr = take ? word_addr + 1'b1 : word_addr;
    assign done = pending[1] && !pending[0] && word_final;

    for (genvar half = 0; half < HALVES; half = half + 1) begin : pair
        for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
            logic signed [ACT_BITS+COEFF_BITS-1:0] product;
            logic signed [ACC_BITS-1:0] acc;
            wire [LANES*ACT_BITS-1:0] source = half == 0 ? features : features_pair;
            always @(posedge clk) begin
                product <= $signed(source[lane*ACT_BITS +: ACT_BITS]) * coeff;
                if (valid[3])
                    acc <= (first[3] ? $signed(bias3[half][lane*ACC_BITS +: ACC_BITS]) : acc) +
                           ACC_BITS'(product);
            end
            wire [ACT_BITS-1:0] quantized;
            wire clipped;
            requantize #(ACC_BITS, ACT_BITS, COEFF_FRAC) quantize (
                .value(acc), .relu(relu), .result(quantized), .saturated(clipped)
            );
            always @(posedge clk) begin
                if (valid[4] && last[4]) begin
                    word[half][lane*ACT_BITS +: ACT_BITS] <= quantized;
                    word_sat[half][lane] <= clipped;
                end
            end
        end
    end

    always @(posedge clk) begin
        // The bias RAM output holds the value read for the most recent first edge.
        // Shift it alongside the edge so a following group pair's read cannot overwrite it.
        bias2[0] <= biases;
        bias2[1] <= biases_pair;
        bias3[0] <= bias2[0];
        bias3[1] <= bias2[1];
        if (valid[1]) coeff <= edge_coeff;
        first[1] <= issue_first;
        last[1] <= issue_last;
        final_edge[1] <= issue_final;
        group[1] <= group_index;
        owner[1] <= node;
        for (integer s = 2; s <= 3; s = s + 1) first[s] <= first[s-1];
        for (integer s = 2; s <= 4; s = s + 1) begin
            last[s] <= last[s-1];
            final_edge[s] <= final_edge[s-1];
            group[s] <= group[s-1];
            owner[s] <= owner[s-1];
        end
        if (valid[4] && last[4]) begin
            word_addr <= FEATURE_W'(owner[4] * GROUPS + group[4]);
            word_final <= final_edge[4];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            last_issued <= 1'b0;
            for (integer s = 1; s <= 4; s = s + 1) valid[s] <= 1'b0;
            pending[0] <= 1'b0;
            pending[1] <= 1'b0;
        end else begin
            valid[1] <= issue;
            for (integer s = 2; s <= 4; s = s + 1) valid[s] <= valid[s-1];
            if (valid[4] && last[4]) begin
                pending[0] <= 1'b1;
                pending[1] <= 1'b1;
            end else if (pending[0])
                pending[0] <= 1'b0;
            else if (pending[1])
                pending[1] <= 1'b0;
            last_issued <= issue && issue_last;
            case (state)
                IDLE: if (start) begin
                    node <= '0;
                    group_index <= '0;
                    state <= ROW;
                end
                ROW: state <= ROW_WAIT;
                ROW_WAIT: begin
                    cur_start <= row_start;
                    cur_end <= row_end;
                    next_edge <= row_start;
                    state <= ISSUE;
                end
                ISSUE: if (issue) begin
                    if (issue_last) begin
                        if (!last_pair) begin
                            group_index <= group_index + 2'd2;
                            next_edge <= cur_start;
                        end else begin
                            group_index <= '0;
                            if (last_node)
                                state <= DRAIN;
                            else begin
                                // The prefetched row of node+1 is on the row table output.
                                node <= node + 1'b1;
                                cur_start <= row_start;
                                cur_end <= row_end;
                                next_edge <= row_start;
                            end
                        end
                    end else
                        next_edge <= next_edge + 1'b1;
                end
                DRAIN: if (done) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
