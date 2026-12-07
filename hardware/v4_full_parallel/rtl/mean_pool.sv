`timescale 1ns/1ps
// Mean pool over atoms, version 4: a streaming pipeline with a reciprocal multiply.
//
// The issue loop reads group-major (group -> atom) and never stops between groups. The sum of a
// group is handed to a fixed-latency divide pipeline while the next group accumulates.
//
// Rounded mean, half away from zero: for x = |sum| and n atoms,
//     round(x / n) = floor((2x + n) / (2n)) = ((2x + n) * m) >> K,   m = ceil(2^K / (2n)).
// With K = Y_BITS + log2(2 * MAX_NODES), the product equals the exact floor for every
// y = 2x + n < 2^Y_BITS (Granlund-Montgomery: m*d - 2^K < d <= 2^(K - Y_BITS)).
// m depends only on the atom count, so it is computed once per inference by a serial divider
// started with `prepare` (at the start of graph normalization, long before pooling).
//
// Pipeline after an issue at t: t+1 data and accumulate, t+2 magnitude, t+3 y = 2x + n,
// t+4 and t+5 multiply (two registers for the DSP cascade), t+6 sign and output register,
// write during t+7.
module mean_pool (
    input wire clk, rst, start, prepare,
    input wire [gcn_config::NODE_W-1:0] nodes,
    output wire read_features,
    output wire [gcn_config::FEATURE_W-1:0] feature_addr,
    input wire [gcn_config::LANES*gcn_config::ACT_BITS-1:0] features,
    output wire write_features,
    output wire [gcn_config::FEATURE_W-1:0] out_addr,
    output reg [gcn_config::LANES*gcn_config::ACT_BITS-1:0] out_features,
    output wire done
);
    import gcn_config::*;
    localparam integer SUM_BITS = ACT_BITS + NODE_W;
    localparam integer Y_BITS = SUM_BITS + 2;
    localparam integer D_BITS = $clog2(2 * MAX_NODES) + 1;
    localparam integer K = Y_BITS + D_BITS - 1;
    localparam integer M_BITS = K;
    localparam integer STAGES = 7;
    typedef enum logic [1:0] {IDLE, WAIT, ISSUE, DRAIN} state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [6:0] group_index;

    // Reciprocal m = ceil(2^K / (2 * nodes)) by restoring division, one quotient bit per cycle.
    logic [M_BITS:0] quotient;
    logic [D_BITS:0] remainder;
    logic [$clog2(K+1)-1:0] recip_bit;
    logic recip_busy;
    logic [M_BITS-1:0] recip;
    wire [D_BITS-1:0] divisor = {nodes, 1'b0};
    wire [D_BITS+1:0] shifted = {remainder, recip_bit == K};
    wire recip_subtract = shifted >= divisor;
    always @(posedge clk) begin
        if (rst)
            recip_busy <= 1'b0;
        else if (prepare) begin
            recip_busy <= 1'b1;
            recip_bit <= ($clog2(K+1))'(K);
            remainder <= '0;
        end else if (recip_busy) begin
            quotient[recip_bit] <= recip_subtract;
            remainder <= (D_BITS+1)'(recip_subtract ? shifted - divisor : shifted);
            if (recip_bit == 0) recip_busy <= 1'b0;
            else recip_bit <= recip_bit - 1'b1;
        end
        // The last quotient bit and remainder land together, then the ceiling is formed.
        if (!recip_busy)
            recip <= M_BITS'(quotient + (remainder != 0));
    end

    // Tags per pipeline stage: index s is the stage an issue occupies at t+s.
    logic valid [1:STAGES];
    logic first1, last1;
    logic total_valid [2:STAGES];
    logic [6:0] tag_group [1:STAGES];

    wire issue = state == ISSUE;
    wire issue_last_node = node == nodes-1'b1;
    wire issue_final = issue_last_node && group_index == GROUPS-1;
    assign read_features = issue;
    assign feature_addr = FEATURE_W'(node * GROUPS + group_index);
    assign write_features = total_valid[STAGES];
    assign out_addr = FEATURE_W'(tag_group[STAGES]);
    assign done = write_features && tag_group[STAGES] == GROUPS-1;

    for (genvar lane = 0; lane < LANES; lane = lane + 1) begin : compute
        logic signed [SUM_BITS-1:0] sum, total;
        logic [SUM_BITS-1:0] magnitude;
        logic [Y_BITS-1:0] y;
        logic [Y_BITS+M_BITS-1:0] product, product_reg;
        logic negative [3:6];
        wire signed [SUM_BITS-1:0] next_sum =
            (first1 ? '0 : sum) + SUM_BITS'($signed(features[lane*ACT_BITS +: ACT_BITS]));
        wire [ACT_BITS-1:0] rounded = ACT_BITS'(product_reg >> K);
        always @(posedge clk) begin
            if (valid[1]) begin
                sum <= next_sum;
                if (last1) total <= next_sum;
            end
            // Arena features can be negative: divide the magnitude and restore the sign.
            magnitude <= ARENA && total[SUM_BITS-1] ? SUM_BITS'(-total) : total;
            negative[3] <= ARENA && total[SUM_BITS-1];
            for (integer s = 4; s <= 6; s = s + 1) negative[s] <= negative[s-1];
            y <= {magnitude, 1'b0} + Y_BITS'(nodes);
            product <= y * recip;
            product_reg <= product;
            if (total_valid[6])
                out_features[lane*ACT_BITS +: ACT_BITS] <= negative[6] ? -rounded : rounded;
        end
    end

    always @(posedge clk) begin
        first1 <= node == 0;
        last1 <= issue_last_node;
        tag_group[1] <= group_index;
        for (integer s = 2; s <= STAGES; s = s + 1) tag_group[s] <= tag_group[s-1];
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            for (integer s = 1; s <= STAGES; s = s + 1) valid[s] <= 1'b0;
            for (integer s = 2; s <= STAGES; s = s + 1) total_valid[s] <= 1'b0;
        end else begin
            valid[1] <= issue;
            for (integer s = 2; s <= STAGES; s = s + 1) valid[s] <= valid[s-1];
            total_valid[2] <= valid[1] && last1;
            for (integer s = 3; s <= STAGES; s = s + 1) total_valid[s] <= total_valid[s-1];
            case (state)
                IDLE: if (start) state <= WAIT;
                WAIT: if (!recip_busy && !prepare) begin
                    node <= '0;
                    group_index <= '0;
                    state <= ISSUE;
                end
                ISSUE: if (issue_final) state <= DRAIN;
                else if (issue_last_node) begin
                    node <= '0;
                    group_index <= group_index + 1'b1;
                end else node <= node + 1'b1;
                DRAIN: if (done) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
