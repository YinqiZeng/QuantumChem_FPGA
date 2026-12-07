# Vivado power estimate for each routed v1-v4 design (vectorless: default 12.5% toggle rate,
# 25 C ambient, default board).
# First build each version so its routed checkpoint exists:
#   vivado -mode batch -source hardware/<version>/gcn_build.tcl -tclargs arena
# Then, from the repository root:  vivado -mode batch -source evaluation/power/report_power.tcl
set root [file normalize [file join [file dirname [info script]] .. ..]]
foreach {name folder} {v1 v1_baseline v2 v2_tile64 v3 v3_dual_atom v4 v4_full_parallel} {
    open_checkpoint [file join $root hardware $folder gcn_generated arena_release nexys_gcn_routed.dcp]
    report_power -file [file join $root evaluation power power_$name.rpt] -hierarchical_depth 3
    puts "POWER $name done"
    close_design
}
