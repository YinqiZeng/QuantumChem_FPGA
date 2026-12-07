# Program the Nexys A7 with one bitstream over JTAG.
# Usage: vivado -mode batch -source program_fpga.tcl -tclargs <path/to/nexys_gcn.bit>
set bitfile [lindex $argv 0]
open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target
set device [lindex [get_hw_devices xc7a100t*] 0]
current_hw_device $device
set_property PROGRAM.FILE $bitfile $device
program_hw_devices $device
puts "PROGRAMMED [get_property NAME $device] with $bitfile"
close_hw_target
disconnect_hw_server
close_hw_manager
