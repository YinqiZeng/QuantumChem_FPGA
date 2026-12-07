`timescale 1ns/1ps
module nexys_gcn_top #(
    parameter integer CLOCK_HZ = 100_000_000,
    parameter integer BAUD = 115200,
    parameter INV_FILE = "inverse_sqrt.mem"
) (
    input wire clk100mhz, cpu_resetn, uart_rx_i,
    output wire uart_tx_o
);
    import gcn_config::*;
    // The external button is asynchronous. Only the synchronized signal drives RAM enables.
    (* ASYNC_REG = "TRUE" *) reg [1:0] reset_sync = 2'b11;
    always @(posedge clk100mhz) begin
        reset_sync <= {reset_sync[0], !cpu_resetn};
    end
    wire rst = reset_sync[1];
    wire clk = clk100mhz;
    wire rx_valid, rx_error, tx_valid, tx_ready;
    wire [7:0] rx_data, tx_data;
    uart_rx #(CLOCK_HZ, BAUD) receiver (
        .clk(clk), .rst(rst), .serial(uart_rx_i), .valid(rx_valid), .framing_error(rx_error), .data(rx_data)
    );
    uart_tx #(CLOCK_HZ, BAUD) transmitter (
        .clk(clk), .rst(rst), .valid(tx_valid), .data(tx_data), .ready(tx_ready), .serial(uart_tx_o)
    );

    wire start, core_valid;
    wire [NODE_W-1:0] nodes;
    wire [EDGE_W-1:0] bonds;
    wire feature_we, weight_we, bias_we, bond_src_we, bond_dst_we;
    wire [FEATURE_W-1:0] feature_waddr;
    wire [WEIGHT_W-1:0] weight_waddr;
    wire [BIAS_W-1:0] bias_waddr;
    wire [LANE_W-1:0] feature_lane, weight_lane, bias_lane;
    wire [ACT_BITS-1:0] feature_wdata;
    wire [WEIGHT_BITS-1:0] weight_wdata;
    wire [ACC_BITS-1:0] bias_wdata;
    wire [EDGE_W-2:0] bond_waddr;
    wire [NODE_W-2:0] bond_wdata;
    wire signed [ACT_BITS-1:0] prediction;
    wire [31:0] cycles, saturations;
    uart_protocol #(CLOCK_HZ/4) protocol (.*);
    gcn_core #(INV_FILE) core (.ready(), .valid(core_valid), .*);
endmodule
