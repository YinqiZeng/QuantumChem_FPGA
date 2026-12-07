`timescale 1ns/1ps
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
    output wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] out_features,
    output wire [gcn_config::LANES-1:0] saturated,
    output wire done
);
    import gcn_config::*;
    typedef enum logic [2:0] {IDLE, ROW, INIT_MAC, ISSUE, DRAIN, ADD_BIAS, STORE} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [EDGE_W-1:0] next_edge;
    logic edge_valid, feature_valid;
    logic signed [COEFF_BITS-1:0] coeff;

    assign row_re = state == ROW;
    assign row_addr = node[NODE_W-2:0];
    assign edge_re = state == ISSUE;
    assign edge_addr = next_edge[EDGE_W-2:0];
    assign read_features = edge_valid;
    assign feature_addr = FEATURE_W'(edge_source * GROUPS + group_index);
    assign read_biases = state == ROW;
    assign bias_addr = bias_base + BIAS_W'(group_index);
    assign write_features = state == STORE;
    assign out_addr = FEATURE_W'(node * GROUPS + group_index);
    assign done = write_features && node == nodes-1'b1 && group_index == GROUPS-1;

    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
        wire signed [ACC_BITS-1:0] acc;
        wire signed [ACC_BITS-1:0] bias = biases[lane*ACC_BITS +: ACC_BITS];
        reg signed [ACC_BITS-1:0] biased;
        fixed_mac #(ACT_BITS, COEFF_BITS, ACC_BITS) mac (
            .clk(clk), .rst(rst), .load(state == INIT_MAC), .enable(feature_valid),
            .x(features[lane*ACT_BITS +: ACT_BITS]), .weight(coeff), .bias({ACC_BITS{1'b0}}), .acc(acc)
        );
        requantize #(ACC_BITS, ACT_BITS, COEFF_FRAC) quantize (
            .value(biased), .relu(relu), .result(out_features[lane*ACT_BITS +: ACT_BITS]),
            .saturated(saturated[lane])
        );
        always @(posedge clk)
            if (state == ADD_BIAS) biased <= acc + bias;
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            edge_valid <= 1'b0;
            feature_valid <= 1'b0;
        end else begin
            edge_valid <= edge_re;
            feature_valid <= edge_valid;
            if (edge_valid)
                coeff <= edge_coeff;
            case (state)
                IDLE: if (start) begin
                    node <= '0;
                    group_index <= '0;
                    state <= ROW;
                end
                ROW: state <= INIT_MAC;
                INIT_MAC: begin
                    next_edge <= row_start;
                    state <= ISSUE;
                end
                ISSUE: begin
                    next_edge <= next_edge + 1'b1;
                    if (next_edge == row_end-1'b1) state <= DRAIN;
                end
                DRAIN: if (!edge_valid) state <= ADD_BIAS;
                ADD_BIAS: state <= STORE;
                STORE: if (done) state <= IDLE;
                else begin
                    if (group_index == GROUPS-1) begin
                        node <= node + 1'b1;
                        group_index <= '0;
                    end else group_index <= group_index + 1'b1;
                    state <= ROW;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
