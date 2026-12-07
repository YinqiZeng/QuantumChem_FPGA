`timescale 1ns/1ps
module gcn_core #(
    parameter INV_FILE = "inverse_sqrt.mem"
) (
    input wire clk, rst, start,
    input wire [gcn_config::NODE_W-1:0] nodes,
    input wire [gcn_config::EDGE_W-1:0] bonds,
    input wire feature_we, weight_we, bias_we, bond_src_we, bond_dst_we,
    input wire [gcn_config::FEATURE_W-1:0] feature_waddr,
    input wire [gcn_config::WEIGHT_W-1:0] weight_waddr,
    input wire [gcn_config::BIAS_W-1:0] bias_waddr,
    input wire [gcn_config::LANE_W-1:0] feature_lane, weight_lane, bias_lane,
    input wire [gcn_config::ACT_BITS-1:0] feature_wdata,
    input wire [gcn_config::WEIGHT_BITS-1:0] weight_wdata,
    input wire [gcn_config::ACC_BITS-1:0] bias_wdata,
    input wire [gcn_config::EDGE_W-2:0] bond_waddr,
    input wire [gcn_config::NODE_W-2:0] bond_wdata,
    output wire ready,
    output reg valid,
    output reg signed [gcn_config::ACT_BITS-1:0] prediction,
    output reg [31:0] cycles, saturations
);
    import gcn_config::*;
    typedef enum logic [3:0] {
        IDLE, GRAPH_START, GRAPH_RUN, DENSE_START, DENSE_RUN, AGG_START, AGG_RUN,
        POOL_START, POOL_RUN, SCALAR_START, SCALAR_RUN, FINISH_WAIT, FINISH
    } state_t;
    state_t state;
    logic [2:0] layer;
    logic [NODE_W-1:0] node_count;
    logic [EDGE_W-1:0] bond_count;
    logic [WEIGHT_W-1:0] weight_base;
    logic [BIAS_W-1:0] bias_base;
    wire graph_layer = layer < 3;
    wire dense_input_b = layer == 3;
    wire [7:0] dense_inputs = layer == 0 ? 8'(INPUTS_PAD) : 8'(HIDDEN);
    wire [7:0] dense_valid_inputs = layer == 0 ? 8'(INPUTS) : 8'(HIDDEN);
    wire [6:0] dense_groups = layer == 4 ? 7'(HEAD_HIDDEN/LANES) : 7'(GROUPS);
    // A layer uses the LANES-inputs-per-cycle path when its input count and weight base are
    // multiples of LANES. In version 4 layer 0 is stored padded to INPUTS_PAD inputs, so every
    // layer qualifies.
`ifdef GCN_DENSE_SERIAL
    wire dense_parallel = 1'b0;
`else
    wire dense_parallel = dense_inputs % LANES == 0 && weight_base % LANES == 0;
`endif
    wire norm_done, dense_done, agg_done, pool_done, scalar_done;

    wire row_re, edge_re;
    wire [NODE_W-2:0] row_addr, edge_source;
    wire [EDGE_W-1:0] row_start, row_end;
    wire [EDGE_W-2:0] edge_addr;
    wire signed [COEFF_BITS-1:0] edge_coeff;
    graph_normalize #(INV_FILE) normalize (
        .clk(clk), .rst(rst), .start(state == GRAPH_START), .nodes(node_count), .bonds(bond_count),
        .bond_src_we(ready && bond_src_we), .bond_dst_we(ready && bond_dst_we),
        .bond_waddr(bond_waddr), .bond_wdata(bond_wdata),
        .row_re(row_re), .row_addr(row_addr), .row_start(row_start), .row_end(row_end),
        .edge_re(edge_re), .edge_addr(edge_addr), .edge_source(edge_source), .edge_coeff(edge_coeff),
        .done(norm_done)
    );

    wire dense_re, agg_re, pool_re, scalar_re, dense_we, agg_we, pool_we;
    wire dense_weight_re, dense_bias_re, agg_bias_re, scalar_bias_re;
    wire [FEATURE_W-1:0] dense_raddr, dense_raddr_pair, agg_raddr, agg_raddr_pair, pool_raddr, scalar_raddr;
    wire [FEATURE_W-1:0] dense_waddr, agg_waddr, pool_waddr;
    wire [WEIGHT_W-1:0] dense_weight_addr, scalar_weight_addr;
    wire [BIAS_W-1:0] dense_bias_addr, agg_bias_addr, agg_bias_addr_pair;
    wire [LANES*ACT_BITS-1:0] a_data, a_data_pair, b_data, b_data_pair, dense_data, agg_data, pool_data;
    wire [LANES*WEIGHT_BITS-1:0] weights;
    wire [LANES*ACC_BITS-1:0] biases, biases_pair;
    wire [LANES-1:0] dense_sat, agg_sat;
    wire scalar_sat;
    wire signed [ACT_BITS-1:0] scalar_result;

    wire a_read = pool_re || (dense_re && !dense_input_b);
    wire b_read = agg_re || scalar_re || (dense_re && dense_input_b);
    wire a_write_dense = dense_we && dense_input_b;
    wire a_write_external = ready && feature_we;
    wire b_write_dense = dense_we && !dense_input_b;
    wire [LANES-1:0] external_lane = {{(LANES-1){1'b0}}, 1'b1} << feature_lane;
    // RAM A has a second read port so the dense engine can fetch atoms n and n+1 together.
    // Dense layers that read A never write A, so the write port is free for that read.
    banked_ram_dual #(LANES, ACT_BITS, FEATURE_DEPTH, FEATURE_W) features_a (
        .clk(clk), .we(a_write_external ? external_lane : {LANES{a_write_dense || agg_we}}),
        .waddr(a_write_external ? feature_waddr : agg_we ? agg_waddr : dense_waddr),
        .wdata(a_write_external ? {LANES{feature_wdata}} : agg_we ? agg_data : dense_data),
        .re(a_read), .raddr(pool_re ? pool_raddr : dense_raddr), .rdata(a_data),
        .pair_re(dense_re && !dense_input_b), .pair_raddr(dense_raddr_pair), .pair_rdata(a_data_pair)
    );
    // RAM B also has a second read port: the aggregation reads groups g and g+1 of the same
    // source atom together. Aggregation reads B and writes A, so B's write port is free.
    banked_ram_dual #(LANES, ACT_BITS, FEATURE_DEPTH, FEATURE_W) features_b (
        .clk(clk), .we({LANES{b_write_dense || pool_we}}),
        .waddr(pool_we ? pool_waddr : dense_waddr), .wdata(pool_we ? pool_data : dense_data),
        .re(b_read), .raddr(agg_re ? agg_raddr : scalar_re ? scalar_raddr : dense_raddr), .rdata(b_data),
        .pair_re(agg_re), .pair_raddr(agg_raddr_pair), .pair_rdata(b_data_pair)
    );
    // Word w, lane l of the packed model goes to row w/LANES, bank (w%LANES)*LANES + l.
    // A row read therefore returns weights for LANES consecutive inputs and all LANES outputs.
    wire weight_re = dense_weight_re || scalar_re;
    wire [WEIGHT_W-1:0] weight_raddr = scalar_re ? scalar_weight_addr : dense_weight_addr;
    // Model load: host word w is stored at its padded address (see gcn_config). The write is
    // registered so the constant division stays off the UART-to-RAM path.
    localparam integer HOST_W0_W = $clog2(W1);
    wire [HOST_W0_W-1:0] host_word0 = HOST_W0_W'(weight_waddr);
    wire [HOST_W0_W-1:0] host_group0 = host_word0 / INPUTS;
    wire [WEIGHT_W-1:0] stored_waddr = weight_waddr < W1 ?
        WEIGHT_W'(host_group0 * INPUTS_PAD + (host_word0 - host_group0 * INPUTS)) :
        weight_waddr + WEIGHT_W'(PAD_SHIFT);
    logic weight_we_r;
    logic [WEIGHT_W-1:0] weight_waddr_r;
    logic [LANE_W-1:0] weight_lane_r;
    logic [WEIGHT_BITS-1:0] weight_wdata_r;
    always @(posedge clk) begin
        weight_we_r <= ready && weight_we;
        weight_waddr_r <= stored_waddr;
        weight_lane_r <= weight_lane;
        weight_wdata_r <= weight_wdata;
    end
    wire [$clog2(TILE)-1:0] weight_bank = {weight_waddr_r[LANE_W-1:0], weight_lane_r};
    wire [TILE*WEIGHT_BITS-1:0] weight_row;
    logic [LANE_W-1:0] weight_read_slot;
    always @(posedge clk)
        if (weight_re) weight_read_slot <= weight_raddr[LANE_W-1:0];
    banked_ram #(TILE, WEIGHT_BITS, WEIGHT_ROWS, WEIGHT_ROW_W) weight_ram (
        .clk(clk), .we({{(TILE-1){1'b0}}, weight_we_r} << weight_bank),
        .waddr(WEIGHT_ROW_W'(weight_waddr_r >> LANE_W)), .wdata({TILE{weight_wdata_r}}),
        .re(weight_re), .raddr(WEIGHT_ROW_W'(weight_raddr >> LANE_W)), .rdata(weight_row)
    );
    // The scalar head reads one LANES-wide weight word: the slot of the row it addressed.
    assign weights = weight_row[weight_read_slot*LANES*WEIGHT_BITS +: LANES*WEIGHT_BITS];
    // The bias RAM's second port reads the bias of group g+1 for the aggregation.
    banked_ram_dual #(LANES, ACC_BITS, BIAS_DEPTH, BIAS_W) bias_ram (
        .clk(clk), .we({{(LANES-1){1'b0}}, (ready && bias_we)} << bias_lane),
        .waddr(bias_waddr), .wdata({LANES{bias_wdata}}),
        .re(dense_bias_re || agg_bias_re || scalar_bias_re),
        .raddr(scalar_bias_re ? BIAS_W'(BIAS_DEPTH-1) : agg_bias_re ? agg_bias_addr : dense_bias_addr),
        .rdata(biases),
        .pair_re(agg_bias_re), .pair_raddr(agg_bias_addr_pair), .pair_rdata(biases_pair)
    );

    dense_engine dense (
        .clk(clk), .rst(rst), .start(state == DENSE_START), .parallel(dense_parallel),
        .nodes(graph_layer ? node_count : NODE_W'(1)),
        .inputs(dense_inputs), .valid_inputs(dense_valid_inputs), .groups(dense_groups), .weight_base(weight_base), .bias_base(bias_base),
        .apply_bias_relu(!graph_layer),
        .read_features(dense_re), .feature_addr(dense_raddr), .features(dense_input_b ? b_data : a_data),
        .feature_addr_pair(dense_raddr_pair), .features_pair(a_data_pair),
        .read_weights(dense_weight_re), .weight_addr(dense_weight_addr), .weight_row(weight_row),
        .read_biases(dense_bias_re), .bias_addr(dense_bias_addr), .biases(biases),
        .write_features(dense_we), .out_addr(dense_waddr), .out_features(dense_data),
        .saturated(dense_sat), .done(dense_done)
    );
    gcn_aggregate aggregate (
        .clk(clk), .rst(rst), .start(state == AGG_START), .relu(!ARENA || layer < 2), .nodes(node_count), .bias_base(bias_base),
        .row_re(row_re), .row_addr(row_addr), .row_start(row_start), .row_end(row_end),
        .edge_re(edge_re), .edge_addr(edge_addr), .edge_source(edge_source), .edge_coeff(edge_coeff),
        .read_features(agg_re), .feature_addr(agg_raddr), .feature_addr_pair(agg_raddr_pair),
        .features(b_data), .features_pair(b_data_pair),
        .read_biases(agg_bias_re), .bias_addr(agg_bias_addr), .bias_addr_pair(agg_bias_addr_pair),
        .biases(biases), .biases_pair(biases_pair),
        .write_features(agg_we), .out_addr(agg_waddr), .out_features(agg_data),
        .saturated(agg_sat), .done(agg_done)
    );
    mean_pool pool (
        .clk(clk), .rst(rst), .start(state == POOL_START), .prepare(state == GRAPH_START), .nodes(node_count),
        .read_features(pool_re), .feature_addr(pool_raddr), .features(a_data),
        .write_features(pool_we), .out_addr(pool_waddr), .out_features(pool_data), .done(pool_done)
    );
    scalar_head scalar (
        .clk(clk), .rst(rst), .start(state == SCALAR_START),
        .read_operands(scalar_re), .feature_addr(scalar_raddr), .weight_addr(scalar_weight_addr),
        .features(b_data), .weights(weights), .read_bias(scalar_bias_re), .bias(biases[0 +: ACC_BITS]),
        .prediction(scalar_result), .saturated(scalar_sat), .done(scalar_done)
    );

    always_comb begin
        case (layer)
            0: weight_base = WEIGHT_W'(W0);
            1: weight_base = WEIGHT_W'(P1);
            2: weight_base = WEIGHT_W'(P2);
            3: weight_base = WEIGHT_W'(P3);
            default: weight_base = WEIGHT_W'(P4);
        endcase
        bias_base = BIAS_W'(layer * GROUPS);
    end

    logic [LANES-1:0] saturation_mask;
    logic scalar_saturation;
    logic [$clog2(LANES+1)-1:0] lane_saturations;
    logic [$clog2(LANES+1)-1:0] saturation_increment;
    always_comb begin
        lane_saturations = '0;
        for (integer lane = 0; lane < LANES; lane = lane + 1)
            lane_saturations = lane_saturations + saturation_mask[lane];
    end
    assign ready = state == IDLE && !rst;

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            valid <= 1'b0;
            cycles <= '0;
            saturations <= '0;
            saturation_mask <= '0;
            scalar_saturation <= 1'b0;
            saturation_increment <= '0;
        end else begin
            valid <= 1'b0;
            saturation_mask <= ({LANES{dense_we}} & dense_sat) | ({LANES{agg_we}} & agg_sat);
            scalar_saturation <= scalar_done && scalar_sat;
            saturation_increment <= lane_saturations + scalar_saturation;
            if (state != IDLE && state != FINISH_WAIT && state != FINISH)
                cycles <= cycles + 1'b1;
            if (saturation_increment != 0)
                saturations <= saturations + 32'(saturation_increment);
            case (state)
                IDLE: if (start) begin
                    node_count <= nodes;
                    bond_count <= bonds;
                    layer <= '0;
                    cycles <= '0;
                    saturations <= '0;
                    state <= GRAPH_START;
                end
                GRAPH_START: state <= GRAPH_RUN;
                GRAPH_RUN: if (norm_done) state <= DENSE_START;
                DENSE_START: state <= DENSE_RUN;
                DENSE_RUN: if (dense_done) begin
                    if (graph_layer) state <= AGG_START;
                    else if (layer == 3) begin
                        layer <= 4;
                        state <= DENSE_START;
                    end else state <= SCALAR_START;
                end
                AGG_START: state <= AGG_RUN;
                AGG_RUN: if (agg_done) begin
                    layer <= layer + 1'b1;
                    state <= layer == 2 ? POOL_START : DENSE_START;
                end
                POOL_START: state <= POOL_RUN;
                POOL_RUN: if (pool_done) state <= DENSE_START;
                SCALAR_START: state <= SCALAR_RUN;
                SCALAR_RUN: if (scalar_done) begin
                    prediction <= scalar_result;
                    state <= FINISH_WAIT;
                end
                FINISH_WAIT: state <= FINISH;
                FINISH: begin
                    valid <= 1'b1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
