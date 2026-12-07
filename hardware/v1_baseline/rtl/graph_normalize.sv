`timescale 1ns/1ps
module graph_normalize #(
    parameter INV_FILE = "inverse_sqrt.mem"
) (
    input wire clk, rst, start,
    input wire [gcn_config::NODE_W-1:0] nodes,
    input wire [gcn_config::EDGE_W-1:0] bonds,
    input wire bond_src_we, bond_dst_we,
    input wire [gcn_config::EDGE_W-2:0] bond_waddr,
    input wire [gcn_config::NODE_W-2:0] bond_wdata,
    input wire row_re,
    input wire [gcn_config::NODE_W-2:0] row_addr,
    output reg [gcn_config::EDGE_W-1:0] row_start, row_end,
    input wire edge_re,
    input wire [gcn_config::EDGE_W-2:0] edge_addr,
    output reg [gcn_config::NODE_W-2:0] edge_source,
    output reg signed [gcn_config::COEFF_BITS-1:0] edge_coeff,
    output wire done
);
    import gcn_config::*;
    localparam integer COEFF_SHIFT = 2 * INV_FRAC - COEFF_FRAC;
    typedef enum logic [3:0] {
        IDLE, CLEAR, COUNT_ISSUE, COUNT_READ, COUNT_WRITE,
        ROW_READ, ROW_LUT, ROW_PRODUCT, ROW_WRITE,
        EDGE_ISSUE, EDGE_READ, EDGE_LUT, EDGE_PRODUCT, EDGE_WRITE, DONE
    } state_t;
    state_t state;
    logic [NODE_W-1:0] node;
    logic [EDGE_W-1:0] bond, next_row;

    (* ram_style = "block" *) reg [NODE_W-2:0] sources [0:MAX_EDGES-1];
    (* ram_style = "block" *) reg [NODE_W-2:0] destinations [0:MAX_EDGES-1];
    (* ram_style = "block" *) reg [EDGE_W-1:0] degrees [0:MAX_NODES-1];
    (* ram_style = "block" *) reg [EDGE_W-1:0] cursor [0:MAX_NODES-1];
    (* ram_style = "block" *) reg [2*EDGE_W-1:0] row_table [0:MAX_NODES-1];
    (* ram_style = "block" *) reg [NODE_W+COEFF_BITS-2:0] edge_table [0:MAX_EDGES-1];
    (* rom_style = "block" *) reg [INV_FRAC:0] inverse_root [0:MAX_EDGES-1];
    initial $readmemh(INV_FILE, inverse_root);

    logic [NODE_W-2:0] raw_src, raw_dst;
    logic [EDGE_W-1:0] degree_src, degree_dst, write_edge;
    logic [INV_FRAC:0] inv_src, inv_dst;
    logic [2*INV_FRAC+1:0] product;
    wire [COEFF_BITS-1:0] coefficient = COEFF_BITS'(
        (product + ({{(2*INV_FRAC+1){1'b0}}, 1'b1} << (COEFF_SHIFT-1))) >> COEFF_SHIFT);
    wire [NODE_W-2:0] dst_addr = state == ROW_READ ? node[NODE_W-2:0] : raw_dst;
    wire [EDGE_W-1:0] end_of_row = next_row + degree_dst + 1'b1;
    wire write_degree = state == CLEAR || state == COUNT_WRITE;
    wire [NODE_W-2:0] write_degree_addr = state == CLEAR ? node[NODE_W-2:0] : raw_dst;
    wire write_cursor = state == ROW_WRITE || state == EDGE_WRITE;
    wire [NODE_W-2:0] cursor_addr = state == ROW_WRITE ? node[NODE_W-2:0] : raw_dst;
    wire [EDGE_W-1:0] table_waddr = state == ROW_WRITE ? next_row : write_edge;
    wire [NODE_W-2:0] table_source = state == ROW_WRITE ? node[NODE_W-2:0] : raw_src;
    assign done = state == DONE;

    always @(posedge clk) begin
        if (bond_src_we)
            sources[bond_waddr] <= bond_wdata;
        if (bond_dst_we)
            destinations[bond_waddr] <= bond_wdata;
        if (state == COUNT_ISSUE || state == EDGE_ISSUE) begin
            raw_src <= sources[bond[EDGE_W-2:0]];
            raw_dst <= destinations[bond[EDGE_W-2:0]];
        end
        if (write_degree)
            degrees[write_degree_addr] <= state == CLEAR ? '0 : degree_dst + 1'b1;
        if (state == ROW_READ || state == COUNT_READ || state == EDGE_READ)
            degree_dst <= degrees[dst_addr];
        if (state == EDGE_READ)
            degree_src <= degrees[raw_src];
        if (write_cursor)
            cursor[cursor_addr] <= table_waddr + 1'b1;
        if (state == EDGE_READ)
            write_edge <= cursor[raw_dst];
        if (state == ROW_LUT || state == EDGE_LUT) begin
            // Address k stores 1/sqrt(k+1), so the raw degree includes its self-loop.
            inv_dst <= inverse_root[degree_dst[EDGE_W-2:0]];
            inv_src <= inverse_root[state == ROW_LUT ? degree_dst[EDGE_W-2:0] : degree_src[EDGE_W-2:0]];
        end
        if (state == ROW_PRODUCT || state == EDGE_PRODUCT)
            product <= inv_src * inv_dst;
        if (state == ROW_WRITE)
            row_table[node[NODE_W-2:0]] <= {next_row, end_of_row};
        if (write_cursor)
            edge_table[table_waddr[EDGE_W-2:0]] <= {table_source, coefficient};
        if (row_re)
            {row_start, row_end} <= row_table[row_addr];
        if (edge_re)
            {edge_source, edge_coeff} <= edge_table[edge_addr];
    end

    always @(posedge clk) begin
        if (rst)
            state <= IDLE;
        else case (state)
            IDLE: if (start) begin
                node <= '0;
                bond <= '0;
                next_row <= '0;
                state <= CLEAR;
            end
            CLEAR: if (node == nodes-1'b1) begin
                node <= '0;
                state <= bonds == 0 ? ROW_READ : COUNT_ISSUE;
            end else node <= node + 1'b1;
            COUNT_ISSUE: state <= COUNT_READ;
            COUNT_READ: state <= COUNT_WRITE;
            COUNT_WRITE: if (bond == bonds-1'b1) begin
                bond <= '0;
                state <= ROW_READ;
            end else begin
                bond <= bond + 1'b1;
                state <= COUNT_ISSUE;
            end
            ROW_READ: state <= ROW_LUT;
            ROW_LUT: state <= ROW_PRODUCT;
            ROW_PRODUCT: state <= ROW_WRITE;
            ROW_WRITE: begin
                next_row <= end_of_row;
                if (node == nodes-1'b1)
                    state <= bonds == 0 ? DONE : EDGE_ISSUE;
                else begin
                    node <= node + 1'b1;
                    state <= ROW_READ;
                end
            end
            EDGE_ISSUE: state <= EDGE_READ;
            EDGE_READ: state <= EDGE_LUT;
            EDGE_LUT: state <= EDGE_PRODUCT;
            EDGE_PRODUCT: state <= EDGE_WRITE;
            EDGE_WRITE: if (bond == bonds-1'b1)
                state <= DONE;
            else begin
                bond <= bond + 1'b1;
                state <= EDGE_ISSUE;
            end
            DONE: state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
