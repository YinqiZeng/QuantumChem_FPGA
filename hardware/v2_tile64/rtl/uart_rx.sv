`timescale 1ns/1ps
module uart_rx #(
    parameter integer CLOCK_HZ = 100_000_000,
    parameter integer BAUD = 115200,
    localparam integer TICKS = (CLOCK_HZ + BAUD/2) / BAUD,
    localparam integer TIMER_W = $clog2(TICKS)
) (
    input wire clk, rst, serial,
    output reg valid, framing_error,
    output reg [7:0] data
);
    (* ASYNC_REG = "TRUE" *) reg sync1, sync2;
    always @(posedge clk) begin
        sync1 <= serial;
        sync2 <= sync1;
    end

    typedef enum logic [1:0] {IDLE, START, BITS, STOP} state_t;
    state_t state;
    reg [2:0] bit_index;
    reg [TIMER_W-1:0] timer;
    always @(posedge clk) begin
        valid <= 1'b0;
        framing_error <= 1'b0;
        if (rst)
            state <= IDLE;
        else if (state == IDLE) begin
            if (!sync2) begin
                timer <= TIMER_W'(TICKS/2-1);
                state <= START;
            end
        end else if (timer != 0)
            timer <= timer - 1'b1;
        else begin
            timer <= TIMER_W'(TICKS-1);
            case (state)
                START: begin
                    bit_index <= '0;
                    state <= sync2 ? IDLE : BITS;
                end
                BITS: begin
                    data[bit_index] <= sync2;
                    bit_index <= bit_index + 1'b1;
                    if (bit_index == 7) state <= STOP;
                end
                STOP: begin
                    valid <= sync2;
                    framing_error <= !sync2;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
