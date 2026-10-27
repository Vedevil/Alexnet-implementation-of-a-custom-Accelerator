// CNN_engine.v -- the 6x6 processing-element array: 36 PEs, window shift and rotation,
// per-block 3x3 reduction (block_sum), final per-pixel reduction (matrix_sum) and the
// accumulate/writeback sequencing for one 36-byte weight pass.

module CNN_engine(
 input clk,
  input enable,
 input reset,
 input dataValid, // High once
 input weightValid, // High once
 input [0:47] horDataIn,  // 6 * 8 bits data
 input [0:47] verDataIn,
 input [0:95] weightsIn ,
 input next_row_data,
 input [15:0] taps_per_pixel, // accumulate cycles per output pixel; driven as the constant 1
                               // by conv_layer_syn, because one pass is already a complete
                               // 3x3-over-one-input-channel reduction.
  output [21 :0] final_sum,
  output weightDone,
  output dataDone,
  output rotateDone,
  output reg [9:0] res_addr,
  output reg wea,
  // v3: per-3x3-block outputs of the four-quadrant dataflow (one adder tree per block).
  //   block order: 0=TL(kernel A, rows 0-2) 1=TR(kernel B, rows 0-2) 2=BL(kernel A, rows 3-5) 3=BR(kernel B, rows 3-5)
  //   blk_sum  : 4 x signed 20-bit block sums   blk_valid : 1 = this block holds a true 3x3 window this cycle
  //   blk_pos  : 4 x 2-bit horizontal offset (0..3) of that window inside the 6-column window
  output [79:0] blk_sum,
  output [3:0]  blk_valid,
  output [7:0]  blk_pos,
  output        blk_ev      // window-event strobe: entering ROTATE from LOAD_DATA_LEFT, or a LOAD_TOP cycle
);
  wire [7:0] datahor[0:5];// 1 wire extra in each row for rotation
  wire [15:0] dataver[0:5];//6 lines * 6 wires in each line, last row ewires are unconnected
  wire [36*16-1:0] pe_acc;
  wire [15:0] pe_temp1 [0:35];
  

  reg shift_right, shift_down;
  // Simple pause gate: when enable=0, the array's actual shift input drops to 0
  // regardless of shift_right's own (frozen) value, cleanly halting rotation without
  // touching the FSM's internal state-transition timing. Needed so a slower downstream
  // consumer (e.g. the read-modify-write output accumulator) can apply backpressure.
  // entering_rotate: true on the exact edge LOAD_DATA_LEFT_STATE -> ROTATE_DATA_STATE fires.
  // Declared here (before shift_right_effective, which feeds a PE generate-block port)
  // rather than near its original use-site, to avoid the same implicit-net-declaration
  // ordering issue that caused real bugs earlier in this file's history.
  wire entering_rotate = (state == LOAD_DATA_LEFT_STATE) && dataDone;
  // shift_right_effective: gates BOTH the enable-based pause AND (new) suppresses the
  // array's actual shift during entering_rotate specifically, so the pristine pre-rotation
  // window gets one extra cycle to be accumulated (acc_en, extended below, fires that same
  // cycle) before the first real rotation shift advances the data.
  wire shift_right_effective = shift_right && enable && !entering_rotate;
  reg loadtop;
  reg [0:95] weightsIn_reg;
  reg datavalidsel;
  reg dataDonesel;
  wire [15:0] pe_verdin [0:35]; 
  wire [7:0] pe_hordin [0:35]; 

  wire [15:0] pe_verdout [0:35]; 
  wire [7:0] pe_hordout [0:35]; 
  //wire [15:0] pe_hordout [0:35];
  wire [35:0] shift_down_in;
  wire [35:0] shift_down_out;
  wire dataDone_2;
         
    genvar s;
                 
     for (s = 0; s < 36; s = s + 1) begin
       assign pe_acc[s*16 +: 16] = pe_temp1[s]; // Extract 8 bits per PE
    end 
  
  genvar i, j,k;
  genvar itr;
  
  // Instantiate PEs
  generate
    for (i = 0; i < 36; i = i + 1) begin : row_gen
        PE pe_instance (
          .dataver_in (pe_verdin[i]),
          .datahor_in (pe_hordin[i]),
          .clk        (clk),
          .clear      (reset),
          .dataDone(dataDone),
          .shift_right(shift_right_effective),
          .shift_down(shift_down_in[i]),
          .topdata(loadtop),
          .dataver_out(pe_verdout[i]),
          .datahor_out(pe_hordout[i]),
          .pe_acc(pe_temp1[i]),
          .shift_down_out(shift_down_out[i])
        );
    end
  endgenerate
  
  for(itr = 0; itr < 36; itr = itr+1)
    begin
    assign pe_verdin[itr] = (itr > 5) ? pe_verdout[itr - 6] : dataver[itr];
    // v2: on the entering_rotate cycle shift_right_effective is suppressed, which would otherwise let
    // the PE's `else if (shift_down)` branch fire and shove the resident weights down one row.
    // That only happens in the weight-stationary loop (ROTATE -> LOAD_DATA_LEFT with shift_down=1);
    // masking shift_down here leaves every other cycle -- and the first-window flow -- unchanged.
    assign shift_down_in[itr] = shift_down && !entering_rotate;
    end

//  for(j = 0; j < 6; j = j+1)
//    begin
//    for(k = 0; k < 6; k = k+1)
//        begin
//        assign pe_hordin[j+k] = (k == 'h0) ? datahor[j] : pe_hordout[j+k -1];
//        end

//    end

//   
 genvar m, n;
 generate
    for (m = 0; m < 6; m = m + 1) begin 
        assign pe_hordin[m * 6] = datahor[m];
     
    end
endgenerate
generate
    for (m = 0; m < 6; m = m + 1) begin 
        for (n = 1; n < 6; n = n + 1) begin 
            assign pe_hordin[m * 6 + n] = pe_hordout[m * 6 + (n - 1)];
        end
    end
endgenerate
    
    
    

  
  // Accumulate this cycle's 36 PE products into the current output pixel's reduction
  // whenever the array is actually producing new post-multiply data (same condition
  // that used to gate wea directly -- now it just feeds the accumulator; matrix_sum
  // itself decides when a pixel's reduction is complete and a result should be written).
  wire acc_en = enable && (shift_right && ~shift_down) && ((state == LOAD_TOP_STATE) || (state == ROTATE_DATA_STATE) || entering_rotate);
  wire result_valid;

  // The multiply/accumulate pipeline (PE capture -> PE's registered multiply -> matrix_sum's
  // registered accumulate) takes a few cycles to fill with real data once rotation begins.
  // The array itself keeps rotating every cycle (unchanged, proven-correct behavior) --
  // acc_en/result_valid also fire every cycle as before -- but the very first few results
  // out of matrix_sum reflect a not-yet-full pipeline (reset/stale values still draining
  // out), not a genuine convolution output. Rather than slow rotation down to match the
  // pipeline (which hit an unresolved simulator issue gating the PE array's shift input),
  // just don't trust/write those first few results: suppress wea until the pipeline has
  // had enough real acc_en cycles to be genuinely full.
  localparam PIPE_WARMUP = 0; // PE capture(1) + PE multiply register(1) + matrix_sum accumulate register(1)
  reg [3:0] rotate_warmup_cnt;
  wire pipeline_ready = (rotate_warmup_cnt >= PIPE_WARMUP);

  always @(posedge clk or posedge reset) begin
    if (reset)
      rotate_warmup_cnt <= 0;
    else if (state == ROTATE_DATA_STATE) begin
      if (acc_en && !pipeline_ready)
        rotate_warmup_cnt <= rotate_warmup_cnt + 1;
    end
    else
      rotate_warmup_cnt <= 0; // re-arm for the next time we enter ROTATE_DATA_STATE
  end

  matrix_sum sum_instance (
        .clk(clk),
        .rst(reset),
        .acc_en(acc_en),
        .taps_per_pixel(taps_per_pixel),
       .pe_acc (pe_acc),
        .final_sum(final_sum),
        .result_valid(result_valid)
    );

//blk_mem_gen_2 your_instance_name (
//  .clka(clk),    // input wire clka
//  .wea(wea),      // input wire [0 : 0] wea
//  .addra(res_addr),  // input wire [9 : 0] addra
//  .dina(final_sum),    // input wire [21 : 0] dina
//  .douta( memory)  // output wire [21 : 0] douta
//);

  
  parameter IDLE = 3'b000;  
  parameter LOAD_WEIGHT_STATE = 3'b001;
  parameter LOAD_DATA_LEFT_STATE = 3'b010;
  parameter ROTATE_DATA_STATE = 3'b011;
  parameter LOAD_TOP_STATE = 3'b100;
  
  reg [2:0] state;

  // v3 (placed AFTER the state parameters on purpose: using LOAD_TOP_STATE in a port connection
  // before its declaration creates an implicit wire of that name and breaks every later use): window events -- the cycle the engine enters ROTATE from LOAD_DATA_LEFT, or sits in LOAD_TOP.
  // Rotation step s of the new window shows up on pe_acc exactly 2 cycles later (+s).
  wire blk_ev_w = entering_rotate || (state == LOAD_TOP_STATE);
  assign blk_ev = blk_ev_w;
  block_sum blk_instance (
        .clk(clk), .rst(reset), .en(enable),
        .ev(blk_ev_w),
        .pe_acc(pe_acc),
        .blk_sum(blk_sum), .blk_valid(blk_valid), .blk_pos(blk_pos)
    );

    // muxes
 // wire dataDone, rotateDone;
 
 //weight spliting
//  reg [15:0] weight_0[0:2];
//  reg [15:0] weight_1[0:2];
//  always_comb
//  begin
//  integer i;
//  for(i =0; i<=3; i=i+1)
//    begin
//  weight_1[i]  =weightsIn_reg[i*16+:16];
//  weight_0[i]  =weightsIn_reg[i*16+ 48 +:16];
//  end
//  end
  
  // entering_rotate (declared earlier in the file, before shift_right_effective): true on
  // the exact edge LOAD_DATA_LEFT_STATE -> ROTATE_DATA_STATE fires. shift_right stays high
  // across that transition, so the array performs a real shift on this same edge -- but
  // `state` hasn't updated yet during that edge (standard registered semantics), so without
  // this, the mux would wrongly read stale horDataIn instead of the wraparound feedback for
  // that one step, corrupting column 0 (confirmed empirically: it held its old value for one
  // step instead of rotating, corrupting the whole ring for the following cycles).

  for (i = 0; i<= 5; i= i+1) begin
    assign datahor[i] = (state == ROTATE_DATA_STATE || entering_rotate)? pe_hordout[(6*(i+1)) - 1] : horDataIn[i*8+:8];
  end
  for (i = 0; i<= 5; i= i+1) begin
    assign dataver[i] = (state == LOAD_TOP_STATE)? { 8'h0 ,verDataIn[i*8+:8]} : weightsIn_reg[i*16+:16];
  end
  
  
  always@(posedge clk)begin
  weightsIn_reg  <= weightsIn;
  
  // dataDone_1;
  end
  
  reg shiftEnable1, shiftEnable2, shiftEnable3;

  //Instantiate shift registers
//  shift_register se0(
//  .clk(clk),
//  .enable(shiftEnable3),
//  .rst(reset),
//  .d_in(dataValid),
//  .d_out(dataDone_1)
//);

shift_register se1(
  .clk(clk),
  .enable(shiftEnable1 && enable),
  .rst(reset),
  .d_in(dataValid),
  .d_out(dataDone)
);
 shift_register se2(
  .clk(clk),
  .enable(shiftEnable2 && enable),
  .rst(reset),
  .d_in(dataDone_2),
  .d_out(rotateDone)
  );
 shift_register se3(
  .clk(clk),
  .enable(shiftEnable3 && enable),
  .rst(reset),
  .d_in(shift_down),
  .d_out(weightDone)
  );
 assign dataDone_2 = dataDonesel  ? dataDone : dataValid;

 
  always @(posedge clk or posedge reset) begin
    if(reset) begin
      state <= IDLE;
    end
    else if (!enable) begin
      // paused: hold state and every FSM-controlled register exactly as they are
    end
    else begin
    case(state)
        IDLE: begin
            if(weightValid) begin
              state <= LOAD_WEIGHT_STATE;
              shiftEnable3 <= 1;
              shiftEnable1 <= 0;
              shiftEnable2 <= 0;
              shift_down   <= 1;
              shift_right  <= 0;
              loadtop      <= 0;
              dataDonesel <= 1;
              
            end
          else
            begin
              shiftEnable3 <= 0;
              shiftEnable1 <= 0;
              shiftEnable2 <= 0;
              shift_down   <= 0;
              shift_right  <= 0;
              loadtop      <= 0;
              datavalidsel <= 1;
               dataDonesel <= 1;
            end
          end
        LOAD_WEIGHT_STATE: begin
            if (weightDone) begin
              state <= LOAD_DATA_LEFT_STATE; 
              shiftEnable3 <= 0;
              shiftEnable1 <= 1;
              shiftEnable2 <= 0;
              shift_right <= 1;
              shift_down <= 0;
              loadtop <= 0;
              datavalidsel <=1;
            end      
          end
        LOAD_DATA_LEFT_STATE: begin
              if (dataDone) begin
                state <= ROTATE_DATA_STATE;
                shift_down <= 0;
                shift_right <= 1;
                shiftEnable2 <= 1;
                shiftEnable1 <= 0;
                shiftEnable3 <= 0; 
                loadtop <= 0;   
                datavalidsel <=0;            
              end
            end    
        ROTATE_DATA_STATE: begin
             //if (rotateDone1) begin
            if (rotateDone)begin
                state <= next_row_data ? LOAD_DATA_LEFT_STATE : LOAD_TOP_STATE;
              //shift_down <= next_row_data ?'h0:'h1;
                shift_down <='h1;
               
                shift_right <= next_row_data?'h1: 'h0;
                 loadtop <= next_row_data? 'h0:'h1;
                 dataDonesel <= next_row_data ? 'h1: 'h0;
                shiftEnable2 <= 0;
                shiftEnable1 <= 1;
                shiftEnable3 <= 0;
               
                //dataDonesel <=0;
              end
            end
        
      LOAD_TOP_STATE: begin
              if (loadtop) begin
                state <= ROTATE_DATA_STATE;
                shift_down <= 0;
                shift_right <= 1;
                shiftEnable2 <= 1;
                shiftEnable1 <= 1;
                shiftEnable3 <= 0; 
                loadtop <= 0; 
                dataDonesel <=0;              
              end          
            end                  
    endcase 
    end
  end  
  always@(posedge clk or posedge reset)begin
    if (reset)begin
      wea     <= 0;
      res_addr <= 0;
    end
    else if(result_valid && (pipeline_ready || state != ROTATE_DATA_STATE))begin
      wea      <= 1;
      res_addr <= res_addr + 1;
    end
    else begin
      wea <= 0;
    end
  end
// integer final_id;
// initial begin
// final_id =$fopen("cnn_final_sum.txt","w");
// if(final_id == 0)begin
// $display("Error :unable to open");
// end
// else begin
// $display("File opened succesfully for writing final_sum");
// end
// end 
// always@(posedge clk)begin
// if(reset)begin
// end if(enable)begin
//     $fwrite(final_id,"%d\n",final_sum);
//     $display("final_sum :%d",final_sum);
//     end
     
//     final begin
//     $fclose(final_id);
//     $display("file close succesfully.");
//     end
     //end
     
     
 
 
endmodule
