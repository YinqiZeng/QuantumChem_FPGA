`timescale 1ns/1ps
module mean_pool (
    input wire clk, rst, start,
    input wire [gcn_config::NODE_W-1:0] nodes,
    output wire read_features,
    output wire [gcn_config::FEATURE_W-1:0] feature_addr,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features,
    output wire write_features,
    output wire [gcn_config::FEATURE_W-1:0] out_addr,
    output wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] out_features,
    output wire done
);
    import gcn_config::*;
    localparam integer SUM_BITS = ACT_BITS + NODE_W;
    typedef enum logic [2:0] {IDLE, CLEAR, ISSUE, DRAIN, MAGNITUDE, DIVIDE, STORE} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;
    logic [$clog2(SUM_BITS)-1:0] bit_index;
    logic read_valid;

    assign read_features = state == ISSUE;
    assign feature_addr = FEATURE_W'(node * GROUPS + group_index);
    assign write_features = state == STORE;
    assign out_addr = FEATURE_W'(group_index);
    assign done = write_features && group_index == GROUPS-1;

    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
        logic [SUM_BITS-1:0] sum, quotient;
        logic [NODE_W-1:0] remainder;
        wire [NODE_W:0] next_remainder = {remainder, sum[bit_index]};
        wire subtract = next_remainder >= {1'b0, nodes};
        wire round_up = {remainder, 1'b0} >= {1'b0, nodes};
        logic negative;
        wire [ACT_BITS-1:0] rounded = quotient[ACT_BITS-1:0] + ACT_BITS'(round_up);
        assign out_features[lane*ACT_BITS +: ACT_BITS] = negative ? -rounded : rounded;

        always @(posedge clk) begin
            if (state == CLEAR) begin
                sum <= '0;
                negative <= 1'b0;
                remainder <= '0;
            end else if (read_valid)
                sum <= sum + SUM_BITS'($signed(features[lane*ACT_BITS +: ACT_BITS]));
            else if (state == MAGNITUDE) begin
                negative <= sum[SUM_BITS-1];
                if (sum[SUM_BITS-1]) sum <= -sum;
            end else if (state == DIVIDE) begin
                quotient[bit_index] <= subtract;
                remainder <= NODE_W'(subtract ? next_remainder - nodes : next_remainder);
            end
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            read_valid <= 1'b0;
        end else begin
            read_valid <= read_features;
            case (state)
                IDLE: if (start) begin
                    group_index <= '0;
                    state <= CLEAR;
                end
                CLEAR: begin
                    node <= '0;
                    bit_index <= $clog2(SUM_BITS)'(SUM_BITS-1);
                    state <= ISSUE;
                end
                ISSUE: if (node == nodes-1'b1) state <= DRAIN;
                else node <= node + 1'b1;
                DRAIN: state <= ARENA ? MAGNITUDE : DIVIDE;
                MAGNITUDE: state <= DIVIDE;
                DIVIDE: if (bit_index == 0) state <= STORE;
                else bit_index <= bit_index - 1'b1;
                STORE: if (done) state <= IDLE;
                else begin
                    group_index <= group_index + 1'b1;
                    state <= CLEAR;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
