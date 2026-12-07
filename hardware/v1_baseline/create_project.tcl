# Creates a Vivado GUI project for v1_baseline so the RTL can be browsed,
# elaborated and synthesized.
#
# Vivado GUI:  Tcl Console ->  cd hardware/v1_baseline; source create_project.tcl
# Batch:       vivado -mode batch -source create_project.tcl
#
# The project is written to vivado/v1_baseline.xpr (ignored by git). RTL files are added
# by reference, so edits in Vivado change rtl/ directly.
set root [file dirname [file normalize [info script]]]
set project_dir [file join $root vivado]
set project_file [file join $project_dir v1_baseline.xpr]

if {[current_project -quiet] ne ""} { close_project }
if {[file exists $project_file]} {
    open_project $project_file
    puts "Opened existing v1_baseline project: $project_file"
    return
}

create_project v1_baseline $project_dir -part xc7a100tcsg324-1
set_property target_language Verilog [current_project]

# gcn_build.tcl in project mode adds the RTL, constraints and the generated
# inverse_sqrt.mem to the open project and sets nexys_gcn_top as top.
set argv {}
source [file join $root gcn_build.tcl]
puts "Created v1_baseline project: $project_file"
