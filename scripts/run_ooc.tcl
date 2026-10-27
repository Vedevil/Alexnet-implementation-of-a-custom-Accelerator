# run_ooc.tcl -- out-of-context synthesis and implementation of conv_core_top
#
#     vivado -mode batch -source scripts/run_ooc.tcl
#
# NON-PROJECT MODE. Run it in a terminal. Do NOT use Tools -> Run Tcl Script
# with a project open: there `read_verilog` means "add to project" and the flow
# dies with [Common 17-53].
#
# Order matters: read_xdc must come AFTER synth_design. read_xdc executes the
# constraints immediately, and the file references [get_ports clk], which needs
# an elaborated design. Read before synthesis -> "No open design".
#
# `-mode out_of_context` is what makes a 614-port module legal: the ports are
# never mapped to package pins.
#
# Outputs (written next to this script): util.rpt, util_hier.rpt, util_synth.rpt,
# util_synth_hier.rpt, timing.rpt, timing_reg2reg.rpt, power.rpt,
# conv_core_top_synth.dcp, conv_core_top_routed.dcp

set SCRIPT_VER "2026-10-27c"
set part   xczu7ev-ffvc1156-2-E
set period 6.667

# ------------------------------------------------------------- utilities ----
proc stage {msg} { puts "\n########## $msg ##########" ; flush stdout }

proc try {label body} {
    if {[catch {uplevel 1 $body} err]} {
        puts "\n****************** FAILED IN: $label ******************"
        puts "reason: $err"
        puts "******************************************************"
        error "$label failed: $err"
    }
}

proc need_design {what} {
    if {[catch {set d [current_design]}] || $d eq ""} {
        error "no open design when trying to run '$what' -- an earlier stage failed"
    }
    return $d
}

proc script_dir {} {
    set s [info script]
    if {$s eq ""} { return [pwd] }
    return [file normalize [file dirname $s]]
}

set here [script_dir]
puts "run_ooc.tcl ver : $SCRIPT_VER"
puts "vivado version  : [version -short]"
puts "script directory: $here"
puts "initial cwd     : [pwd]"

set root ""
foreach cand [list $here [file join $here ..] [pwd] [file join [pwd] ..]] {
    set c [file normalize $cand]
    if {[file isdirectory [file join $c rtl core]]} { set root $c ; break }
}
if {$root eq ""} {
    puts "\nERROR: no 'rtl' directory found. Looked in:"
    foreach cand [list $here [file join $here ..] [pwd] [file join [pwd] ..]] {
        puts "   [file normalize $cand]"
    }
    error "package root not found"
}
cd $root
puts "package root    : [pwd]"

# ------------------------------------------------------------- clean slate ----
stage "clearing any open project or design"
set was_proj ""
catch { set was_proj [current_project -quiet] }
catch { close_project -quiet }
catch { close_design -quiet }
if {$was_proj ne "" && $was_proj ne "0"} {
    puts "NOTE: a project ($was_proj) was open and has been CLOSED."
    puts "      This script runs in non-project mode."
}
puts "done"

# ---------------------------------------------------------------- sources ----
stage "reading sources"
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

set missing {}
foreach f $rtl { if {![file exists $f]} { lappend missing $f } }
if {[llength $missing]} {
    puts "ERROR: missing from [pwd] :"
    foreach f $missing { puts "   $f" }
    puts "directory contains:"
    foreach f [lsort [glob -nocomplain rtl/core/*.v]] { puts "   $f" }
    error "missing RTL sources"
}
if {![file exists constraints/zcu104_ooc.xdc]} {
    error "missing constraints/zcu104_ooc.xdc in [pwd]"
}

try "read_verilog" { read_verilog $rtl }
puts "read [llength $rtl] files"

# --------------------------------------------------------------- synthesis ----
stage "synth_design (out_of_context)"
try "synth_design" {
    synth_design -top conv_core_top -part $part -mode out_of_context -flatten_hierarchy rebuilt
}
need_design "post-synthesis reports"

# ------------------------------------------------------------ constraints ----
# AFTER synthesis: the xdc references [get_ports clk], so it needs an elaborated
# design. Reading it earlier is what causes "[Common 17-53] No open design".
stage "applying constraints"
set xdc_ok 0
if {![catch { read_xdc constraints/zcu104_ooc.xdc } err]} {
    set xdc_ok 1
    puts "read_xdc ok"
} else {
    puts "WARNING: read_xdc failed: $err"
    puts "         falling back to an in-script clock + I/O delays"
}
# $period is authoritative either way
catch { create_clock -name clk -period $period -waveform [list 0 [expr {$period/2.0}]] [get_ports clk] }
if {!$xdc_ok} {
    catch { set_input_delay  -clock clk 1.333 [all_inputs] }
    catch { set_output_delay -clock clk 1.333 [all_outputs] }
}
catch { puts "clock: [get_property PERIOD [get_clocks clk]] ns" }

# ------------------------------------------------------ post-synth reports ----
stage "post-synthesis reports"
try "post-synthesis reports" {
    write_checkpoint -force conv_core_top_synth.dcp
    report_utilization -file util_synth.rpt
    report_utilization -hierarchical -file util_synth_hier.rpt
}
puts "\n---- post-synthesis utilisation ----"
puts [report_utilization -return_string]

# ---------------------------------------------------------- implementation ----
stage "opt / place / route"
try "opt_design"   { opt_design }
try "place_design" { place_design }
try "route_design" { route_design }
need_design "post-route reports"

# ---------------------------------------------------------------- reports ----
stage "post-route reports"
try "reports" {
    write_checkpoint -force conv_core_top_routed.dcp
    report_utilization -file util.rpt
    report_utilization -hierarchical -file util_hier.rpt
    report_timing_summary -max_paths 10 -report_unconstrained -file timing.rpt
    report_power -file power.rpt
}
puts "\n---- post-route utilisation ----"
puts [report_utilization -return_string]

puts "\n---- post-route timing (head) ----"
catch {
    set t [report_timing_summary -return_string]
    puts [join [lrange [split $t "\n"] 0 45] "\n"]
}

# Is the critical path a real datapath limit, or just an input-port cone?
stage "register-to-register worst path"
set r2r_ok 0
if {![catch {
    report_timing -delay_type max -max_paths 5 -file timing_reg2reg.rpt \
        -from [all_registers -clock clk] -to [all_registers -clock clk]
}]} {
    set r2r_ok 1
    catch {
        set rt [report_timing -delay_type max -max_paths 5 -return_string \
            -from [all_registers -clock clk] -to [all_registers -clock clk]]
        puts [join [lrange [split $rt "\n"] 0 18] "\n"]
    }
} else {
    puts "(could not report register-to-register paths; see timing.rpt instead)"
}

# --------------------------------------------------------- implied Fmax ----
stage "summary"
if {![catch {set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]}]} {
    if {$wns ne ""} {
        set path_delay [expr {$period - $wns}]
        puts [format "WNS %+.3f ns at %.1f MHz" $wns [expr {1000.0/$period}]]
        if {$path_delay > 0} {
            puts [format "IMPLIED MAX FREQUENCY: worst path %.3f ns -> %.1f MHz" \
                  $path_delay [expr {1000.0/$path_delay}]]
        } else {
            puts "IMPLIED MAX FREQUENCY: worst path exceeds the period; see timing.rpt"
        }
    }
}
if {$r2r_ok} { puts "register-to-register report : timing_reg2reg.rpt" }

puts "\nDONE (script $SCRIPT_VER)."
puts "Reports: util.rpt util_hier.rpt util_synth.rpt util_synth_hier.rpt timing.rpt timing_reg2reg.rpt power.rpt"
puts "files are in [pwd]"
