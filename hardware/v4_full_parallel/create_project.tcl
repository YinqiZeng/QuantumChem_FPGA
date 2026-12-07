# Creates a Vivado GUI project for v4_full_parallel so the RTL can be browsed,
# elaborated and synthesized.
#
# Vivado GUI:  Tcl Console ->  cd hardware/v4_full_parallel; source create_project.tcl
# Batch:       vivado -mode batch -source create_project.tcl
#
# The project is written to vivado/v4_full_parallel.xpr (ignored by git). RTL files are added
# by reference, so edits in Vivado change rtl/ directly.
set root [file dirname [file normalize [info script]]]
set project_dir [file join $root vivado]
set project_file [file join $project_dir v4_full_parallel.xpr]

if {[current_project -quiet] ne ""} { close_project }
if {[file exists $project_file]} {
    open_project $project_file
    puts "Opened existing v4_full_parallel project: $project_file"
    return
}

create_project v4_full_parallel $project_dir -part xc7a100tcsg324-1
set_property target_language Verilog [current_project]

# gcn_build.tcl in project mode adds the RTL, constraints and the generated
# inverse_sqrt.mem to the open project and sets nexys_gcn_top as top.
set argv {}
source [file join $root gcn_build.tcl]
puts "Created v4_full_parallel project: $project_file"
