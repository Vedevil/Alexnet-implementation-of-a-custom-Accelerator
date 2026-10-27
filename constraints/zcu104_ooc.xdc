# zcu104_ooc.xdc -- conv_core_top on ZCU104 (XCZU7EV-FFVC1156-2-E)
#
# FOR AN OUT-OF-CONTEXT RUN ONLY (conv_core_top as -top with -mode out_of_context).
# In that mode the ports are never mapped to package pins. If conv_core_top is the
# top of an in-context design, implementation fails at [Place 30-58]: it has 614
# ports and the package has 360 usable pins.
#
# XDC portability notes, learned the hard way on Vivado 2023/2024:
#   * `all_inputs -no_clocks`  -> rejected as an unknown option
#   * `remove_from_collection` -> not permitted in an XDC file (Tcl console only)
# So the input ports are enumerated explicitly below. Only get_ports, all_outputs,
# set_input_delay, set_output_delay and create_clock are used -- all XDC-legal.
#
# 150 MHz: period 6.667, I/O delays 1.333 (20% of the period).
# For 200 MHz use period 5.000 / delays 1.000. Change all three numbers together.

create_clock -name clk -period 6.667 -waveform {0.000 3.334} [get_ports clk]

# I/O delay is only here so the wide config buses do not become the critical path.
# clk is deliberately absent from the input list (its timing comes from create_clock).
set_input_delay -clock clk 1.333 [get_ports {
    rst start
    cfg_h[*] cfg_w[*] cfg_ic[*] cfg_oc[*] cfg_k[*] cfg_pad[*] cfg_shift[*]
    cfg_ws_in[*] cfg_ws_out[*] cfg_in_base[*] cfg_out_base[*]
    w_back_ready w_front[*] bias_data[*]
    ld_we ld_wa[*] ld_wd[*]
}]
set_output_delay -clock clk 1.333 [all_outputs]
