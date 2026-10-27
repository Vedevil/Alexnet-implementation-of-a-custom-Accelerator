# =============================================================================
#  build_overlay.tcl -- one command from RTL to a PYNQ-loadable .xsa on the ZCU104
#
#     vivado -mode batch -notrace -source build_overlay.tcl
#     vivado -mode batch -notrace -source build_overlay.tcl -tclargs 4       # 250 MHz probe
#
#  Builds: block design (Zynq PS + reset + conv_core_axi), address map, synthesis,
#  implementation, bitstream, and exports <outdir>/alexnet_axil.xsa for PYNQ.
#
#  Everything the accelerator needs is reachable over AXI4-Lite, so this design has
#  NO custom AXI master -- one HPM port and one interconnect. That is deliberate:
#  it is the smallest thing that can actually run a layer on the board. Weights,
#  bias and the input image are all pushed over AXI-Lite at runtime (see wt_ram.v),
#  so changing the layer does not need a rebuild.
#
#  Board: ZCU104 / XCZU7EV-FFVC1156-2-E   (free Vivado ML Standard licence)
# =============================================================================
set script_dir [file normalize [file dirname [info script]]]
set part    xczu7ev-ffvc1156-2-e
set outdir  [file join $script_dir vivado_overlay]
set period  6.667
if {[llength $argv] > 0} { set period [lindex $argv 0] }
set tag "[format %.3f $period]ns"
set run_dir [file join $outdir $tag]

file mkdir $run_dir
puts "\n=== AlexNet conv core -> ZCU104 overlay  (period $period ns) ==="
puts "    out: $run_dir\n"

# ---------------------------------------------------------------- sources ----
set root [file normalize [file join $script_dir ..]]
set srcs {}
foreach f {conv_core_axi.v wt_ram.v bias_ram.v} {
    set found [file join $root rtl axi $f]
    if {![file exists $found]} { puts "ERROR: $f not found"; exit 1 }
    lappend srcs $found
    puts "  source: $found"
}
foreach f {conv_core_top.v conv_layer_syn.v CNN_engine.v fm_bank_mem_syn.v acc_bank.v
           PE.v block_sum.v matrix_sum.v shift_register.v fm_bank.v} {
    set found [file join $root rtl core $f]
    if {![file exists $found]} { puts "ERROR: $f not found"; exit 1 }
    lappend srcs $found
    puts "  source: $found"
}

# ----------------------------------------------------------------- project ---
create_project -force conv_overlay $run_dir -part $part
set_property target_language Verilog [current_project]
add_files -norecurse $srcs
set_property top conv_core_axi [current_fileset]
update_compile_order -fileset sources_1

# ------------------------------------------------------------- block design --
create_bd_design "alexnet"
update_compile_order -fileset sources_1

# the RTL above becomes an IP so it can be dropped into the block design
ipx::package_project -root_dir $run_dir/ip_repo -vendor user.org \
    -library user -taxonomy /UserIP -import_files -force
set core_ip [ipx::current_core]
ipx::infer_bus_interfaces xilinx.com:interface:aximm_rtl:1.0 $core_ip
ipx::save_core $core_ip
set_property ip_repo_paths [list $run_dir/ip_repo] [current_project]
update_ip_catalog -rebuild

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.4 ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP0      {0} \
    CONFIG.PSU__USE__M_AXI_GP2      {1} \
    CONFIG.PSU__MAXIGP2__DATA_WIDTH {32} \
    CONFIG.PSU__FPGA_PL0_ENABLE     {1} \
] [get_bd_cells ps]

# the accelerator
create_bd_cell -type module -reference conv_core_axi conv_0

# PS master -> accelerator slave
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {Auto} Clk_xbar {Auto} \
             Master {/ps/M_AXI_HPM0_LPD} Slave {/conv_0/s_axi} \
             ddr_seg {Auto} intc_ip {New AXI SmartConnect} \
             master_apm {0}} \
    [get_bd_intf_pins conv_0/s_axi]

# the output window forces a >=17 MB aperture, so override the auto (4 KB) range
set seg_name ""
foreach s [get_bd_addr_segs -of_objects [get_bd_cells conv_0]] {
    if {[string match *s_axi* $s]} { set seg_name $s; break }
}
if {$seg_name ne ""} {
    set_property range 32M [get_bd_addr_segs $seg_name]
    puts "  address aperture: $seg_name -> 32M"
} else {
    puts "  WARNING: could not find the s_axi address segment; widen it by hand to 32M."
}

# PL clock: 150 MHz (period in ps)
set_property -dict [list CONFIG.PSU__FPGA_PL0_ENABLE {1} \
                         CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {150}] [get_bd_cells ps]

assign_bd_address -target_address_space /ps/Data [get_bd_addr_segs conv_0/*]
validate_bd_design
regenerate_bd_layout
save_bd_design

# ---------------------------------------------------------------- wrapper ----
make_wrapper -files [get_files alexnet.bd] -top -import -force
set_property top alexnet_wrapper [current_fileset]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------ XDC ------
# board pin/clock constraints come from the board preset; nothing else is needed
# because the design has no external I/O -- it is PS + AXI4-Lite only.

# ------------------------------------------------------------------- build ---
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "\n********** BUILD FAILED **********"
    puts "check [file join $run_dir conv_overlay.runs impl_1 runme.log]"
    exit 1
}

# ----------------------------------------------------------------- reports ---
open_run impl_1
report_utilization    -file [file join $run_dir utilization.rpt]
report_timing_summary -file [file join $run_dir timing_summary.rpt] -max_paths 10
report_power          -file [file join $run_dir power.rpt]
write_debug_probes    -force [file join $run_dir debug.ltx]

# ------------------------------------------------------------------- export --
write_hw_platform -fixed -include_bit -force [file join $run_dir alexnet_axil.xsa]
puts "\n=============================================================="
puts " DONE"
puts "   bitstream : $run_dir/*.bit  (in conv_overlay.runs/impl_1)"
puts "   overlay   : $run_dir/alexnet_axil.xsa"
puts "   reports   : utilization.rpt  timing_summary.rpt  power.rpt"
puts "   on the board:"
puts "     Overlay('alexnet_axil.xsa')   # PYNQ >= 2.7 loads .xsa directly"
puts "     python3 run_layer_pynq.py --overlay alexnet_axil.xsa --ip conv_0"
puts "==============================================================\n"
