# run_ooc_project.tcl -- project-mode variant of run_ooc.tcl. Use this when the
# non-project batch flow is unavailable on the host (for example when the
# xilinx::xsim Tcl app fails to load, which aborts read_verilog in non-project mode).
#
#     vivado -mode batch -source scripts/run_ooc_project.tcl
#
# Why this exists
#   run_ooc.tcl uses non-project mode, where `read_verilog` parses HDL inside the
#   running Tcl interpreter and must load the xilinx::xsim Tcl app. If that app
#   cannot load (missing shared library, incomplete install), the flow dies before
#   synthesis starts.
#
#   This script never calls read_verilog. It uses `add_files` (which only registers
#   files) and `launch_runs` (which parses HDL in a child process). Same result,
#   different code path.
#
# The out-of-context mode is applied to the project run itself:
#     set_property STEPS.SYNTH_DESIGN.ARGS.MORE_OPTIONS {-mode out_of_context}
# so the 614 ports are never mapped to package pins.
#
# Outputs land in the package root: util.rpt, util_hier.rpt, util_synth.rpt,
# util_synth_hier.rpt, timing.rpt, timing_reg2reg.rpt, power.rpt. The project is
# created in ./ooc_project.

set SCRIPT_VER "2026-10-27d"
set part xczu7ev-ffvc1156-2-E
set period 6.667
set jobs 8

proc stage {msg} { puts "\n########## $msg ##########" ; flush stdout }

proc script_dir {} {
    set s [info script]
    if {$s eq ""} { return [pwd] }
    return [file normalize [file dirname $s]]
}

set here [script_dir]
puts "run_ooc_project.tcl ver : $SCRIPT_VER"
puts "vivado version          : [version -short]"
puts "script directory        : $here"

set root ""
foreach cand [list $here [file join $here ..] [pwd]] {
    set c [file normalize $cand]
    if {[file isdirectory [file join $c rtl core]]} { set root $c ; break }
}
if {$root eq ""} { error "no 'rtl' directory found near $here" }
cd $root
puts "package root            : [pwd]"

stage "creating project"
set projdir [file join $root ooc_project]
create_project -force ooc_run $projdir -part $part

stage "adding sources (no HDL parsing here)"
set rtl [list \
    rtl/core/conv_core_top.v \
    rtl/core/conv_layer_syn.v \
    rtl/core/acc_bank.v \
    rtl/core/CNN_engine.v \
    rtl/core/PE.v \
    rtl/core/block_sum.v \
    rtl/core/matrix_sum.v \
    rtl/core/shift_register.v \
    rtl/core/fm_bank_mem_syn.v \
    rtl/core/fm_bank.v ]
foreach f $rtl { if {![file exists $f]} { error "missing $f" } }
add_files -norecurse $rtl
set_property top conv_core_top [get_filesets sources_1]
add_files -fileset constrs_1 -norecurse constraints/zcu104_ooc.xdc
puts "top = [get_property top [get_filesets sources_1]]"

stage "forcing out_of_context synthesis"
set_property STEPS.SYNTH_DESIGN.ARGS.MORE_OPTIONS {-mode out_of_context} [get_runs synth_1]
puts "synth args: [get_property STEPS.SYNTH_DESIGN.ARGS.MORE_OPTIONS [get_runs synth_1]]"

stage "launching synthesis"
launch_runs synth_1 -jobs $jobs
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    puts "\n****************** SYNTHESIS FAILED ******************"
    puts "status: [get_property STATUS [get_runs synth_1]]"
    error "synth_1 did not complete"
}
puts "synthesis: [get_property STATUS [get_runs synth_1]]"

stage "launching implementation to routed"
launch_runs impl_1 -to_step route_design -jobs $jobs
wait_on_run impl_1
set st [get_property STATUS [get_runs impl_1]]
puts "implementation: $st"
if {[string first "Routed" $st] < 0 && [get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    puts "\n****************** IMPLEMENTATION FAILED ******************"
    puts "status: $st"
    puts "see $projdir/ooc_run.runs/impl_1/runme.log"
    error "impl_1 did not complete"
}

stage "opening routed design and writing reports"
open_run impl_1
report_utilization -file util.rpt
report_utilization -hierarchical -file util_hier.rpt
report_timing_summary -max_paths 10 -report_unconstrained -file timing.rpt
report_power -file power.rpt

catch {
    report_timing -delay_type max -max_paths 5 -file timing_reg2reg.rpt \
        -from [all_registers -clock clk] -to [all_registers -clock clk]
}

puts "\n---- utilisation ----"
puts [report_utilization -return_string]

stage "summary"
catch {
    set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    puts [format "WNS %+.3f ns at %.1f MHz" $wns [expr {1000.0/$period}]]
    set pd [expr {$period - $wns}]
    if {$pd > 0} {
        puts [format "IMPLIED MAX FREQUENCY: worst path %.3f ns -> %.1f MHz" $pd [expr {1000.0/$pd}]]
    }
}

puts "\nDONE (script $SCRIPT_VER)."
puts "Reports: util.rpt util_hier.rpt util_synth.rpt util_synth_hier.rpt timing.rpt timing_reg2reg.rpt power.rpt"
puts "files are in [pwd]"
