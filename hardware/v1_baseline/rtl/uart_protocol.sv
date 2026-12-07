`timescale 1ns/1ps
module uart_protocol #(
    parameter integer TIMEOUT_CYCLES = 25_000_000
) (
    input wire clk, rst, rx_valid, rx_error, tx_ready,
    input wire [7:0] rx_data,
    output wire tx_valid,
    output logic [7:0] tx_data,
    output wire start,
    output reg [gcn_config::NODE_W-1:0] nodes,
    output reg [gcn_config::EDGE_W-1:0] bonds,
    output wire feature_we, weight_we, bias_we, bond_src_we, bond_dst_we,
    output wire [gcn_config::FEATURE_W-1:0] feature_waddr,
    output wire [gcn_config::WEIGHT_W-1:0] weight_waddr,
    output wire [gcn_config::BIAS_W-1:0] bias_waddr,
    output wire [gcn_config::LANE_W-1:0] feature_lane, weight_lane, bias_lane,
    output wire [gcn_config::ACT_BITS-1:0] feature_wdata,
    output wire [gcn_config::WEIGHT_BITS-1:0] weight_wdata,
    output wire [gcn_config::ACC_BITS-1:0] bias_wdata,
    output wire [gcn_config::EDGE_W-2:0] bond_waddr,
    output wire [gcn_config::NODE_W-2:0] bond_wdata,
    input wire core_valid,
    input wire signed [gcn_config::ACT_BITS-1:0] prediction,
    input wire [31:0] cycles, saturations
);
    import gcn_config::*;
    localparam logic [7:0] CONFIG = 1, LOAD = 2, INFER = 3;
    localparam logic [7:0] OK = 0, BAD_CRC = 1, BAD_PACKET = 2, BAD_GRAPH = 3, NO_MODEL = 4;
    localparam integer MAX_GRAPH_BYTES = 4 + 2*MAX_NODES*INPUTS + 4*MAX_EDGES;
    localparam integer MAX_PAYLOAD = MODEL_BYTES > MAX_GRAPH_BYTES ? MODEL_BYTES : MAX_GRAPH_BYTES;
    localparam integer TIMEOUT_W = $clog2(TIMEOUT_CYCLES+1);
    typedef enum logic [3:0] {
        SYNC_G, SYNC_C, COMMAND, LEN_LO, LEN_HI, LEN_EXT, PAYLOAD, CHECK_CRC, EXECUTE, RUN, SEND
    } state_t;
    state_t state;
    logic [TIMEOUT_W-1:0] idle_cycles;
    logic [7:0] command, low_byte, status;
    logic [16:0] length, offset;
    logic [31:0] crc, received_crc;
    logic [1:0] crc_byte;
    logic bad_graph, model_loaded;
    logic [2:0] model_byte;
    logic [15:0] model_word;
    logic [47:0] bias_buffer;
    logic [15:0] atom_count, feature_end, source_end;
    logic [NODE_W-2:0] atom;
    logic [3:0] channel;
    logic [EDGE_W-2:0] bond;
    logic [4:0] send_index, response_length;

    function automatic [31:0] crc_update(input [31:0] old_crc, input [7:0] data);
        reg [31:0] next_crc;
        begin
            next_crc = old_crc ^ {24'b0, data};
            for (integer i = 0; i < 8; i = i + 1)
                next_crc = (next_crc >> 1) ^ (next_crc[0] ? 32'hedb88320 : 32'b0);
            crc_update = next_crc;
        end
    endfunction

    wire [15:0] incoming_word = {rx_data, low_byte};
    wire payload_byte = state == PAYLOAD && rx_valid && !rx_error;
    wire graph_word = payload_byte && command == INFER && offset[0];
    wire graph_body = graph_word && offset >= 5 && !bad_graph;
    wire model_data = payload_byte && command == LOAD && length == MODEL_BYTES;
    wire signed [15:0] extended_prediction = prediction;
    assign feature_we = graph_body && offset < feature_end;
    assign bond_src_we = graph_body && offset >= feature_end && offset < source_end && incoming_word < atom_count;
    assign bond_dst_we = graph_body && offset >= source_end && incoming_word < atom_count;
    assign feature_waddr = FEATURE_W'(atom * GROUPS + (channel >> LANE_W));
    assign feature_lane = LANE_W'(channel);
    assign feature_wdata = ACT_BITS'(incoming_word << ACT_FRAC);
    assign bond_waddr = bond;
    assign bond_wdata = incoming_word[NODE_W-2:0];

    assign weight_we = model_data && offset < 2*WEIGHT_COUNT && offset[0];
    assign bias_we = model_data && offset >= 2*WEIGHT_COUNT && model_byte == 5;
    assign weight_waddr = WEIGHT_W'(model_word >> LANE_W);
    assign bias_waddr = BIAS_W'(model_word >> LANE_W);
    assign weight_lane = LANE_W'(model_word);
    assign bias_lane = LANE_W'(model_word);
    assign weight_wdata = WEIGHT_BITS'(incoming_word);
    assign bias_wdata = {rx_data, bias_buffer[47:8]};
    assign start = state == EXECUTE && status == OK && command == INFER;
    assign tx_valid = state == SEND;

    logic [7:0] response_byte;
    always_comb begin
        response_byte = '0;
        if (send_index == 5)
            response_byte = status;
        else if (command == CONFIG) begin
            case (send_index)
                6: response_byte = ARENA ? 2 : 1;
                7: response_byte = 8'(INPUTS);
                8: response_byte = 8'(HIDDEN);
                9: response_byte = 8'(HEAD_HIDDEN);
                10: response_byte = 8'(ACT_BITS);
                11: response_byte = 8'(ACT_FRAC);
                12: response_byte = 8'(WEIGHT_BITS);
                13: response_byte = 8'(WEIGHT_FRAC);
                14: response_byte = 8'(COEFF_FRAC);
                15: response_byte = 8'(LANES);
                16: response_byte = 8'(SCALAR_LANES);
                18: response_byte = 8'(MAX_NODES);
                19: response_byte = 8'(MAX_NODES >> 8);
                20: response_byte = 8'(MAX_EDGES);
                21: response_byte = 8'(MAX_EDGES >> 8);
                default: response_byte = '0;
            endcase
        end else if (command == INFER) begin
            case (send_index)
                6: response_byte = extended_prediction[7:0];
                7: response_byte = extended_prediction[15:8];
                8: response_byte = cycles[7:0];
                9: response_byte = cycles[15:8];
                10: response_byte = cycles[23:16];
                11: response_byte = cycles[31:24];
                12: response_byte = saturations[7:0];
                13: response_byte = saturations[15:8];
                14: response_byte = saturations[23:16];
                15: response_byte = saturations[31:24];
                default: response_byte = '0;
            endcase
        end
        case (send_index)
            0: tx_data = 8'h47;
            1: tx_data = 8'h43;
            2: tx_data = command | 8'h80;
            3: tx_data = {3'b0, response_length};
            4: tx_data = 0;
            default: tx_data = send_index < 5 + response_length ? response_byte : ~crc[8*crc_byte +: 8];
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= SYNC_G;
            model_loaded <= 1'b0;
            idle_cycles <= '0;
        end else begin
            if (rx_valid || state == SYNC_G)
                idle_cycles <= '0;
            else if (state < EXECUTE)
                idle_cycles <= idle_cycles + 1'b1;
            if (state < EXECUTE && (rx_error || idle_cycles == TIMEOUT_CYCLES))
                state <= SYNC_G;
            else case (state)
                SYNC_G: if (rx_valid && rx_data == 8'h47) state <= SYNC_C;
                SYNC_C: if (rx_valid) begin
                    if (rx_data == 8'h43) state <= COMMAND;
                    else if (rx_data != 8'h47) state <= SYNC_G;
                end
                COMMAND: if (rx_valid) begin
                    command <= rx_data;
                    crc <= crc_update(32'hffffffff, rx_data);
                    state <= LEN_LO;
                end
                LEN_LO: if (rx_valid) begin
                    low_byte <= rx_data;
                    crc <= crc_update(crc, rx_data);
                    state <= LEN_HI;
                end
                LEN_HI: if (rx_valid) begin
                    length <= incoming_word;
                    crc <= crc_update(crc, rx_data);
                    status <= OK;
                    offset <= '0;
                    crc_byte <= '0;
                    model_word <= '0;
                    model_byte <= '0;
                    bad_graph <= 1'b0;
                    if (!ARENA && command == LOAD && incoming_word == MODEL_BYTES)
                        model_loaded <= 1'b0;
                    if (ARENA && command == LOAD) state <= LEN_EXT;
                    else if (incoming_word > MAX_PAYLOAD) begin
                        status <= BAD_PACKET;
                        state <= EXECUTE;
                    end else state <= incoming_word == 0 ? CHECK_CRC : PAYLOAD;
                end
                // Arena model loads carry a third length byte. Graph and response frames stay compact.
                LEN_EXT: if (rx_valid) begin
                    crc <= crc_update(crc, rx_data);
                    if ({rx_data, length[15:0]} == MODEL_BYTES) begin
                        length <= MODEL_BYTES;
                        model_loaded <= 0;
                        state <= PAYLOAD;
                    end else begin
                        status <= BAD_PACKET;
                        state <= EXECUTE;
                    end
                end
                PAYLOAD: if (rx_valid) begin
                    low_byte <= rx_data;
                    crc <= crc_update(crc, rx_data);
                    offset <= offset + 1'b1;
                    if (offset == length-1'b1) state <= CHECK_CRC;
                    if (weight_we)
                        model_word <= offset == 2*WEIGHT_COUNT-1 ? '0 : model_word + 1'b1;
                    if (model_data && offset >= 2*WEIGHT_COUNT) begin
                        bias_buffer <= {rx_data, bias_buffer[47:8]};
                        model_byte <= model_byte == 5 ? '0 : model_byte + 1'b1;
                        if (bias_we) model_word <= model_word + 1'b1;
                    end
                    if (graph_word) begin
                        if (offset == 1) begin
                            atom_count <= incoming_word;
                            nodes <= NODE_W'(incoming_word);
                            feature_end <= 4 + incoming_word * (2*INPUTS);
                            bad_graph <= incoming_word == 0 || incoming_word > MAX_NODES;
                            atom <= '0;
                            channel <= '0;
                        end else if (offset == 3) begin
                            bonds <= EDGE_W'(incoming_word);
                            source_end <= feature_end + 2*incoming_word;
                            bond <= '0;
                            bad_graph <= bad_graph || incoming_word > MAX_EDGES-atom_count ||
                                         4 + 2*INPUTS*{16'b0, atom_count} + 4*{16'b0, incoming_word} != length;
                        end else if (offset < feature_end) begin
                            if (channel == INPUTS-1) begin
                                channel <= '0;
                                atom <= atom + 1'b1;
                            end else channel <= channel + 1'b1;
                            if (incoming_word > (1 << (ACT_BITS-ACT_FRAC-1))-1)
                                bad_graph <= 1'b1;
                        end else begin
                            bond <= offset == source_end-1'b1 ? '0 : bond + 1'b1;
                            if (incoming_word >= atom_count) bad_graph <= 1'b1;
                        end
                    end
                end
                CHECK_CRC: if (rx_valid) begin
                    received_crc[8*crc_byte +: 8] <= rx_data;
                    crc_byte <= crc_byte + 1'b1;
                    if (crc_byte == 3) begin
                        state <= EXECUTE;
                        if ({rx_data, received_crc[23:0]} != ~crc) status <= BAD_CRC;
                        else case (command)
                            CONFIG: if (length != 0) status <= BAD_PACKET;
                            LOAD: if (length != MODEL_BYTES) status <= BAD_PACKET;
                            else model_loaded <= 1'b1;
                            INFER: if (length < 4 || bad_graph) status <= BAD_GRAPH;
                            else if (!model_loaded) status <= NO_MODEL;
                            default: status <= BAD_PACKET;
                        endcase
                    end
                end
                EXECUTE: begin
                    send_index <= '0;
                    crc_byte <= '0;
                    crc <= '1;
                    response_length <= status != OK ? 5'd1 : command == CONFIG ? 5'd17 : command == INFER ? 5'd11 : 5'd1;
                    state <= start ? RUN : SEND;
                end
                RUN: if (core_valid) state <= SEND;
                SEND: if (tx_ready) begin
                    if (send_index >= 2 && send_index < 5 + response_length)
                        crc <= crc_update(crc, tx_data);
                    if (send_index >= 5 + response_length) crc_byte <= crc_byte + 1'b1;
                    if (send_index == 8 + response_length) begin
                        idle_cycles <= '0;
                        state <= SYNC_G;
                    end else send_index <= send_index + 1'b1;
                end
                default: state <= SYNC_G;
            endcase
        end
    end
endmodule
