# Digilent Nexys-A7-100T Master XDC: E3 clock, C12 reset, C4 USB TXD, D4 USB RXD.
set_property -dict {PACKAGE_PIN E3 IOSTANDARD LVCMOS33} [get_ports clk100mhz]
create_clock -name board_clock -period 10.000 [get_ports clk100mhz]
set_property -dict {PACKAGE_PIN C12 IOSTANDARD LVCMOS33} [get_ports cpu_resetn]
set_property -dict {PACKAGE_PIN C4 IOSTANDARD LVCMOS33} [get_ports uart_rx_i]
set_property -dict {PACKAGE_PIN D4 IOSTANDARD LVCMOS33 DRIVE 8 SLEW SLOW} [get_ports uart_tx_o]
# Asynchronous board inputs enter synchronizers. UART TX is sampled by the remote UART.
set_false_path -from [get_ports {cpu_resetn uart_rx_i}]
set_false_path -to [get_ports uart_tx_o]
