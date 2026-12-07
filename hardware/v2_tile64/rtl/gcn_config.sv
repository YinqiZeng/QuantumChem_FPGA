`timescale 1ns/1ps
`ifndef GCN_LANES
`define GCN_LANES 8
`endif
`ifndef GCN_SCALAR_LANES
`define GCN_SCALAR_LANES 4
`endif
`ifndef GCN_MAX_NODES
`define GCN_MAX_NODES 256
`endif
`ifndef GCN_MAX_EDGES
`define GCN_MAX_EDGES 1024
`endif
`ifndef GCN_ACT_BITS
`define GCN_ACT_BITS 16
`endif
`ifndef GCN_WEIGHT_BITS
`define GCN_WEIGHT_BITS 16
`endif
`ifndef GCN_ACT_FRAC
`define GCN_ACT_FRAC 8
`endif
`ifndef GCN_WEIGHT_FRAC
`define GCN_WEIGHT_FRAC 12
`endif
`ifndef GCN_COEFF_FRAC
`define GCN_COEFF_FRAC 14
`endif

package gcn_config;
`ifdef GCN_ARENA
    localparam bit ARENA = 1;
`else
    localparam bit ARENA = 0;
`endif
    localparam integer INPUTS = 9;
    localparam integer HIDDEN = ARENA ? 128 : 64;
    localparam integer HEAD_HIDDEN = HIDDEN / 2;
    localparam integer LANES = `GCN_LANES;
    localparam integer SCALAR_LANES = `GCN_SCALAR_LANES;
    localparam integer MAX_NODES = `GCN_MAX_NODES;
    localparam integer MAX_EDGES = `GCN_MAX_EDGES;
    localparam integer ACT_BITS = `GCN_ACT_BITS;
    localparam integer WEIGHT_BITS = `GCN_WEIGHT_BITS;
    localparam integer ACT_FRAC = `GCN_ACT_FRAC;
    localparam integer WEIGHT_FRAC = `GCN_WEIGHT_FRAC;
    localparam integer COEFF_FRAC = `GCN_COEFF_FRAC;
    localparam integer ACC_BITS = 48;
    localparam integer COEFF_BITS = 16;
    localparam integer INV_FRAC = 16;

    localparam integer NODE_W = $clog2(MAX_NODES + 1);
    localparam integer EDGE_W = $clog2(MAX_EDGES + 1);
    localparam integer GROUPS = HIDDEN / LANES;
    localparam integer FEATURE_DEPTH = MAX_NODES * GROUPS;
    localparam integer FEATURE_W = $clog2(FEATURE_DEPTH);
    localparam integer LANE_W = $clog2(LANES);

    // Dense weights are grouped by output, then input, then output lane.
    // The scalar head stores a contiguous row of HEAD_HIDDEN weights.
    localparam integer W0 = 0;
    localparam integer W1 = W0 + INPUTS * GROUPS;
    localparam integer W2 = W1 + HIDDEN * GROUPS;
    localparam integer W3 = W2 + HIDDEN * GROUPS;
    localparam integer W4 = W3 + HIDDEN * GROUPS;
    localparam integer W5 = W4 + HIDDEN * HEAD_HIDDEN / LANES;
    localparam integer WEIGHT_DEPTH = W5 + HEAD_HIDDEN / LANES;
    localparam integer WEIGHT_W = $clog2(WEIGHT_DEPTH);
    localparam integer WEIGHT_COUNT = WEIGHT_DEPTH * LANES;
    // The weight RAM stores LANES consecutive weight words per row in LANES*LANES banks,
    // so one read returns a LANES-input by LANES-output tile. Word w lives in row w/LANES,
    // slot w%LANES. The host packet layout is unchanged.
    localparam integer WEIGHT_ROWS = (WEIGHT_DEPTH + LANES - 1) / LANES;
    localparam integer WEIGHT_ROW_W = WEIGHT_ROWS > 1 ? $clog2(WEIGHT_ROWS) : 1;
    localparam integer TILE = LANES * LANES;
    localparam integer BIAS_COUNT = 4 * HIDDEN + HEAD_HIDDEN + LANES;
    localparam integer BIAS_DEPTH = BIAS_COUNT / LANES;
    localparam integer BIAS_W = $clog2(BIAS_DEPTH);
    localparam integer MODEL_BYTES = 2 * WEIGHT_COUNT + 6 * BIAS_COUNT;
endpackage
