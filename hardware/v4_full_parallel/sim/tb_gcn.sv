`timescale 1ns/1ps
module tb_gcn #(
    parameter bit LIVE_BAUD = 0
);
    import gcn_config::*;
    reg clk = 0;
    always #5 clk = ~clk;
    reg cpu_resetn = 0;
    wire uart_rx_i, uart_tx_o;
    reg host_tx_valid = 0;
    reg [7:0] host_tx_data;
    wire host_tx_ready, host_rx_valid, host_rx_error;
    wire [7:0] host_rx_data;
    // Eight board clocks per UART bit keeps the full packet tests fast.
    localparam integer SIM_BAUD = LIVE_BAUD ? 115200 : 12_500_000;
    uart_tx #(100_000_000, SIM_BAUD) send_host (
        .clk(clk), .rst(!cpu_resetn), .valid(host_tx_valid), .data(host_tx_data),
        .ready(host_tx_ready), .serial(uart_rx_i)
    );
    uart_rx #(100_000_000, SIM_BAUD) receive_host (
        .clk(clk), .rst(!cpu_resetn), .serial(uart_tx_o), .valid(host_rx_valid),
        .framing_error(host_rx_error), .data(host_rx_data)
    );
    nexys_gcn_top #(.BAUD(SIM_BAUD)) dut (.clk100mhz(clk), .*);

    reg [7:0] packet [0:MODEL_BYTES+9];
    reg [7:0] response [0:31];
    integer received = 0;
    integer trace_file = 0;
    integer trace_stage, trace_address, trace_fields;
    reg [LANES*ACT_BITS-1:0] expected_word;
    // Expected RAM writes keyed by {stage, address}. The order of writes is not checked.
    reg [LANES*ACT_BITS-1:0] expected_writes [int];
    integer step_start, cycle = 0;
    reg graph_running = 0;

    function automatic [31:0] crc_update(input [31:0] old_crc, input [7:0] data);
        reg [31:0] r;
        begin
            r = old_crc ^ {24'b0, data};
            for (integer i = 0; i < 8; i = i + 1)
                r = (r >> 1) ^ (r[0] ? 32'hedb88320 : 32'b0);
            crc_update = r;
        end
    endfunction

    task automatic verify_write(input integer stage, address, input [LANES*ACT_BITS-1:0] word);
        int key;
        begin
            key = (stage << 16) | address;
            if (!expected_writes.exists(key))
                $fatal(1, "Stage %0d address %0d: unexpected or repeated write %h", stage, address, word);
            if (expected_writes[key] !== word)
                $fatal(1, "Stage %0d address %0d: expected %h, got %h",
                       stage, address, expected_writes[key], word);
            expected_writes.delete(key);
        end
    endtask

    always @(posedge clk) begin
        cycle <= cycle + 1;
        if (host_rx_valid) begin
            response[received] <= host_rx_data;
            received <= received + 1;
        end
        if (host_rx_error) $fatal(1, "UART framing error");
        if (trace_file != 0) begin
            if (dut.core.dense_we)
                verify_write(dut.core.layer < 3 ? 2*dut.core.layer : dut.core.layer+4,
                             int'(dut.core.dense_waddr), dut.core.dense_data);
            if (dut.core.agg_we)
                verify_write(2*dut.core.layer+1, int'(dut.core.agg_waddr), dut.core.agg_data);
            if (dut.core.pool_we)
                verify_write(6, int'(dut.core.pool_waddr), dut.core.pool_data);
        end
        if (graph_running) begin
            if (dut.start) step_start <= cycle;
            if (dut.core.norm_done || dut.core.dense_done || dut.core.agg_done ||
                dut.core.pool_done || dut.core.scalar_done) begin
                $display("  layer=%0d core_state=%0d cycles=%0d",
                         dut.core.layer, dut.core.state, cycle-step_start);
                step_start <= cycle;
            end
        end
    end

    task automatic exchange(input string file_name, input integer count,
                            input integer command, status, payload_bytes);
        reg [31:0] crc;
        begin
            $readmemh(file_name, packet, 0, count-1);
            received = 0;
            for (integer index = 0; index < count; index = index + 1) begin
                @(negedge clk);
                while (!host_tx_ready) @(negedge clk);
                host_tx_valid = 1;
                host_tx_data = packet[index];
            end
            @(negedge clk);
            host_tx_valid = 0;
            for (integer timeout = 0; received < payload_bytes + 9; timeout = timeout + 1) begin
                if (timeout > 2_000_000) $fatal(1, "Timed out in %s after %0d response bytes", file_name, received);
                @(negedge clk);
            end
            if ({response[0], response[1]} !== 16'h4743 || response[2] !== 8'(command | 128) ||
                {response[4], response[3]} !== 16'(payload_bytes) || response[5] !== 8'(status))
                $fatal(1, "Bad response for %s: command %h length %0d status %0d", file_name,
                       response[2], {response[4], response[3]}, response[5]);
            crc = '1;
            for (integer index = 2; index < 5+payload_bytes; index = index+1)
                crc = crc_update(crc, response[index]);
            for (integer index = 0; index < 4; index = index+1)
                if (response[5+payload_bytes+index] !== ~crc[8*index +: 8])
                    $fatal(1, "Bad response CRC for %s", file_name);
        end
    endtask

    task automatic check_graph(input integer index);
        integer size, raw, sat, info_file, fields, actual_raw;
        reg [31:0] actual_cycles, actual_sat;
        begin
            info_file = $fopen($sformatf("result%0d.txt", index), "r");
            trace_file = $fopen($sformatf("trace%0d.txt", index), "r");
            if (info_file == 0 || trace_file == 0) $fatal(1, "Missing fixture files");
            fields = $fscanf(info_file, "%d %d %d", size, raw, sat);
            $fclose(info_file);
            if (fields != 3) $fatal(1, "Malformed result file");
            expected_writes.delete();
            while ($fscanf(trace_file, "%d %d %h", trace_stage, trace_address, expected_word) == 3)
                expected_writes[(trace_stage << 16) | trace_address] = expected_word;
            graph_running = 1;
            exchange($sformatf("graph%0d.hex", index), size, 3, 0, 11);
            graph_running = 0;
            if (expected_writes.size() != 0) $fatal(1, "Expected %0d more layer writes", expected_writes.size());
            $fclose(trace_file);
            trace_file = 0;
            actual_raw = int'($signed({response[7], response[6]}));
            actual_cycles = {response[11], response[10], response[9], response[8]};
            actual_sat = {response[15], response[14], response[13], response[12]};
            if (actual_raw !== raw || actual_sat !== 32'(sat) || actual_cycles == 0)
                $fatal(1, "Fixture %0d raw=%0d expected=%0d, sat=%0d expected=%0d", index, actual_raw, raw, actual_sat, sat);
            $display("PASS fixture %0d raw=%0d saturations=%0d compute_cycles=%0d", index, actual_raw, actual_sat, actual_cycles);
        end
    endtask

    initial begin
        repeat (10) @(negedge clk);
        cpu_resetn = 1;
        repeat (10) @(negedge clk);
        exchange("config.hex", 9, 1, 0, 17);
        if ({response[6], response[7], response[8], response[9], response[10], response[11],
             response[12], response[13], response[14], response[15], response[16], response[17],
             response[18], response[19], response[20], response[21]} !== (ARENA ? 128'h020980401008100c0e08040000010004 : 128'h010940201008100c0e08040000010004))
            $fatal(1, "FPGA configuration fields did not match the host");
        if (LIVE_BAUD) begin
            $display("PASS USB UART configuration round trip at 115200 baud");
            $finish;
        end
        exchange("graph0.hex", 31, 3, 4, 1);
        exchange("load.hex", MODEL_BYTES+9+ARENA, 2, 0, 1);
        exchange("bad_graph.hex", 31, 3, 3, 1);
        exchange("bad_graph_crc.hex", 31, 3, 1, 1);
        check_graph(0);
        check_graph(1);
        check_graph(2);
        exchange("bad_load.hex", MODEL_BYTES+9+ARENA, 2, 1, 1);
        exchange("graph0.hex", 31, 3, 4, 1);
        exchange("reload.hex", MODEL_BYTES+9+ARENA, 2, 0, 1);
        check_graph(3);
        $display("PASS UART framing, CRC, configuration, model load and reload, and every inference stage");
        $finish;
    end
endmodule

module tb_gcn_live_baud;
    tb_gcn #(1'b1) test ();
endmodule
