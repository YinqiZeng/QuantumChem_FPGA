# Batch usage: vivado -mode batch -source gcn_build.tcl -tclargs build <output-dir>
# Existing project GUI: source gcn_build.tcl (uses the default generated directory).
# Batch registration: vivado -mode batch -source gcn_build.tcl -tclargs project
set root [file dirname [file normalize [info script]]]
set rtl [file join $root rtl]
set mode [expr {[llength $argv] ? [lindex $argv 0] : "project"}]
set output [file join $root gcn_generated [expr {$mode eq "project" ? "project" : "release"}]]
if {$mode eq "arena"} { set output [file join $root gcn_generated arena_release] }
if {[llength $argv] >= 2} { set output [file normalize [lindex $argv 1]] }
file mkdir $output

set defaults [dict create ARENA 0 LANES 8 SCALAR_LANES 4 MAX_NODES 256 MAX_EDGES 1024 \
    ACT_BITS 16 ACT_FRAC 8 WEIGHT_BITS 16 WEIGHT_FRAC 12 COEFF_FRAC 14]
set settings $defaults
if {$mode eq "arena"} {
    dict set settings ARENA 1
    set mode build
}
set defines {}
foreach definition [lrange $argv 2 end] {
    if {![regexp {^GCN_([A-Z_]+)=([0-9]+)$} $definition -> key value] || ![dict exists $defaults $key]} {
        error "Invalid GCN parameter: $definition"
    }
    dict set settings $key [scan $value %d]
}
dict for {key value} $settings {
    if {$value != [dict get $defaults $key]} { lappend defines GCN_${key}=$value }
}
dict with settings {
    if {$ARENA ni {0 1}} { error "GCN_ARENA must be 0 or 1" }
    if {$LANES ni {2 4 8 16 32} || $SCALAR_LANES ni {2 4 8 16 32} || $SCALAR_LANES > $LANES} {
        error "Lane counts must be powers of two between 2 and 32. The scalar count is at most LANES."
    }
    if {$MAX_NODES < 2 || $MAX_EDGES < $MAX_NODES ||
        ($MAX_NODES & ($MAX_NODES-1)) || ($MAX_EDGES & ($MAX_EDGES-1)) ||
        4 + 18*$MAX_NODES + 4*$MAX_EDGES > 65535} {
        error "Atom and edge capacities must be powers of two and fit in one UART packet."
    }
    if {$ACT_FRAC < 1 || $ACT_FRAC > $ACT_BITS-2 || $ACT_BITS > 16 ||
        $WEIGHT_FRAC < 1 || $WEIGHT_FRAC > $WEIGHT_BITS-2 || $WEIGHT_BITS > 16 ||
        $COEFF_FRAC < 1 || $COEFF_FRAC > 14} {
        error "Invalid fixed-point widths or fractional bits."
    }
}
set hardware_json [open [file join $output hardware.json] w]
puts $hardware_json "{"
set entries {}
if {[dict get $settings ARENA]} { lappend entries {  "version": 2} {  "hidden": 128} {  "head_hidden": 64} }
dict for {key value} [dict remove $settings ARENA] { lappend entries [format {  "%s": %d} [string tolower $key] $value] }
puts $hardware_json [join $entries ",\n"]
puts $hardware_json "}"
close $hardware_json
set lut [file join $output inverse_sqrt.mem]
set rom [open $lut w]
for {set degree 1} {$degree <= [dict get $settings MAX_EDGES]} {incr degree} {
    puts $rom [format %05x [expr {int(floor(65536.0 / sqrt($degree) + 0.5))}]]
}
close $rom
set sources [list [file join $rtl gcn_config.sv]]
foreach module {
    fixed_mac requantize banked_ram dense_engine graph_normalize gcn_aggregate
    mean_pool scalar_head gcn_core uart_rx uart_tx uart_protocol nexys_gcn_top
} {
    lappend sources [file join $rtl ${module}.sv]
}
set xdc [file join $root constraints nexys_gcn.xdc]
set part xc7a100tcsg324-1

if {$mode eq "project"} {
    set opened_here [expr {[current_project -quiet] eq ""}]
    if {$opened_here} { error "No project is open. Source create_project.tcl instead." }
    if {[get_property PART [current_project]] ne $part} {
        error "Open a Vivado project targeting $part before sourcing this script."
    }
    foreach path [concat $sources [list $lut]] {
        if {![llength [get_files -quiet $path]]} { add_files -norecurse $path }
    }
    if {![llength [get_files -quiet $xdc]]} { add_files -norecurse -fileset constrs_1 $xdc }
    set_property file_type {Memory Initialization Files} [get_files $lut]
    set_property verilog_define $defines [get_filesets sources_1]
    set_property top nexys_gcn_top [get_filesets sources_1]
    update_compile_order -fileset sources_1
    if {$opened_here} { close_project }
} elseif {$mode eq "build"} {
    set_param general.maxThreads 4
    cd $output
    read_verilog -sv $sources
    read_xdc $xdc
    set define_args {}
    foreach definition $defines { lappend define_args -verilog_define $definition }
    synth_design -top nexys_gcn_top -part $part {*}$define_args
    report_utilization -file utilization_synth.rpt
    opt_design
    place_design
    phys_opt_design
    route_design
    report_utilization -file utilization_routed.rpt
    report_timing_summary -max_paths 10 -file timing_routed.rpt
    report_drc -file drc_routed.rpt
    write_checkpoint -force nexys_gcn_routed.dcp
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
    set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
    if {$wns < 0 || $whs < 0} { error "Clock constraint failed (setup slack $wns, hold slack $whs)" }
    write_bitstream -force nexys_gcn.bit
} else {
    error "Expected build or project mode"
}
