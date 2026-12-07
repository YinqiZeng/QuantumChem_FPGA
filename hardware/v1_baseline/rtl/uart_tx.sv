`timescale 1ns/1ps
module uart_tx #(
    parameter integer CLOCK_HZ = 100_000_000,
    parameter integer BAUD = 115200,
    localparam integer TICKS = (CLOCK_HZ + BAUD/2) / BAUD,
    localparam integer TIMER_W = $clog2(TICKS)
) (
    input wire clk, rst, valid,
    input wire [7:0] data,
    output wire ready, serial
);
    reg [9:0] shift;
    reg [3:0] remaining;
    reg [TIMER_W-1:0] timer;
    assign ready = remaining == 0;
    assign serial = ready ? 1'b1 : shift[0];
    always @(posedge clk) begin
        if (rst)
            remaining <= '0;
        else if (ready) begin
            if (valid) begin
                shift <= {1'b1, data, 1'b0};
                remaining <= 10;
                timer <= TIMER_W'(TICKS-1);
            end
        end else if (timer == 0) begin
            shift <= {1'b1, shift[9:1]};
            remaining <= remaining - 1'b1;
            timer <= TIMER_W'(TICKS-1);
        end else
            timer <= timer - 1'b1;
    end
endmodule
