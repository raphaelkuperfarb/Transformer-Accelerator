`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 12/04/2026 06:03:57 PM
// Design Name: 
// Module Name: sequencer
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module sequencer #(
    parameter int N=32,
    parameter int RD_LAT = 1,
    parameter int DEPTH = 512,
    parameter int UBUF_DEPTH = 16384,
    parameter int WBUF_DEPTH = 16384,
    parameter int PARAM_DEPTH = 1024
)(
    input logic clk,
    input logic rst_n,
    input logic start_in,
    input logic [$clog2(DEPTH)-1:0] start_pc, //should be 0, base adress for pc;
    input logic [31:0] instruction_chunk,
    input logic [$clog2(DEPTH * 8)-1:0] waddr,
    input logic w_valid,
    output logic busy,
    output logic done,
    
    output logic [16:0] m, //acts is m x k, weights is k x p
    output logic [16:0] k,
    output logic [16:0] p,
    output logic [$clog2(UBUF_DEPTH)-1:0] acts_baddr,
    output logic [$clog2(WBUF_DEPTH)-1:0] w_baddr,
    output logic [$clog2(UBUF_DEPTH)-1:0] out_baddr,
    output logic [$clog2(UBUF_DEPTH)-1:0] res_baddr,
    output logic res_en,
    output logic transpose,
    output logic relu,
    output logic b_src,
    output logic gelu_en,
    output logic [1:0] gelu_sel,
    output logic [15:0] res_scale,
    output logic [15:0] y_scale,
    output logic [4:0] res_shift,
    output logic [$clog2(PARAM_DEPTH)-1:0] qp_base,
    output logic uns,
    output logic start_matmul,
    input logic done_matmul,

    output logic causal,
    output logic [$clog2(UBUF_DEPTH)-1:0] rows_sm,
    output logic [$clog2(UBUF_DEPTH)-1:0] cols_sm,
    output logic [$clog2(UBUF_DEPTH)-1:0] base_addr_sm,
    output logic start_sm,
    input logic done_sm,
    
    output logic [$clog2(UBUF_DEPTH)-1:0] rows_ln,
    output logic [$clog2(UBUF_DEPTH)-1:0] cols_ln,
    output logic [$clog2(UBUF_DEPTH)-1:0] base_addr_ln,
    output logic [$clog2(UBUF_DEPTH)-1:0] out_base_ln,
    output logic [$clog2(PARAM_DEPTH)-1:0] param_base_ln,
    output logic start_ln,
    input logic done_ln
    
    );
    
    localparam int UA = $clog2(UBUF_DEPTH);
    localparam int WA = $clog2(WBUF_DEPTH);
    localparam int PA = $clog2(PARAM_DEPTH);

    localparam logic [3:0] HALT = 4'd0;
    localparam logic [3:0] MATMUL = 4'd1;
    localparam logic [3:0] LAYERNORM = 4'd2;
    localparam logic [3:0] SOFTMAX = 4'd3;
    localparam logic [3:0] SYNC = 4'd4;
    
    typedef enum logic [2:0] {IDLE,
                              FETCH,
                              DECODE,
                              ISSUE,
                              PAUSE,
                              WAITING} state_t;
                  
    logic [2:0] next_state, current_state;
    logic [$clog2(DEPTH)-1:0] pc;
    logic [255:0] instr;
    logic [255:0] instr_q;
    
    logic [$clog2(DEPTH)-1:0] cycle_counter;
    logic w_ready;
    assign w_ready = (current_state == IDLE);
    
    xpm_memory_sdpram #(
       .ADDR_WIDTH_A       ($clog2(DEPTH * 8)),
       .ADDR_WIDTH_B       ($clog2(DEPTH)),
       .AUTO_SLEEP_TIME    (0),
       .BYTE_WRITE_WIDTH_A (32),               
       .CLOCKING_MODE      ("common_clock"),
       .ECC_MODE           ("no_ecc"),
       .MEMORY_PRIMITIVE   ("auto"),
       .MEMORY_SIZE        (256 * DEPTH),       
       .MESSAGE_CONTROL    (0),
       .READ_DATA_WIDTH_B  (256),
       .READ_LATENCY_B     (RD_LAT),
       .READ_RESET_VALUE_B ("0"),
       .WAKEUP_TIME        ("disable_sleep"),
       .WRITE_DATA_WIDTH_A (32)
    )instr_ram (
       .clka(clk), .ena(w_valid && w_ready), .wea(1'b1),
       .addra(waddr), .dina(instruction_chunk),
       .clkb(clk), .enb(1'b1), .addrb(pc), .doutb(instr),
       .regceb(1'b1), .rstb(1'b0), .sleep(1'b0),
       .injectsbiterra(1'b0), .injectdbiterra(1'b0),
       .sbiterrb(), .dbiterrb()
    );
    

    always @(posedge clk) begin
        if (!rst_n) begin
            current_state <= IDLE;
        end else begin
            current_state <= next_state;
        end
    end
    
    always @(posedge clk) begin
        if (next_state != current_state) begin
            cycle_counter <= '0;
        end else begin
            cycle_counter <= cycle_counter + 1;
        end
        if (current_state == IDLE && start_in) begin
            pc <= start_pc;
        end else if (current_state == DECODE) begin
            instr_q <= instr;
        end else if ((current_state == WAITING || current_state == PAUSE) && next_state == FETCH) begin
            pc <= pc + 1;
        end
   end
                
    always @(*) begin
        case (current_state)
            IDLE:
            begin
                if (start_in) begin
                    next_state = FETCH;
                end else begin
                    next_state = IDLE;
                end
            end
            FETCH:
            begin
                if (cycle_counter == RD_LAT-1) begin
                    next_state = DECODE;
                end else begin
                    next_state = FETCH;
                end
            end
            DECODE:
            begin
                if (instr[3:0] == SYNC) begin
                    next_state = PAUSE;
                end else if (instr[3:0] == MATMUL || instr[3:0] == LAYERNORM || instr[3:0] == SOFTMAX) begin
                    next_state = ISSUE;
                end else begin
                    next_state = IDLE;
                end
            end
            ISSUE:
            begin
                next_state = WAITING;
            end
            PAUSE:
            begin
                if (start_in == 1'b1) begin
                    next_state = FETCH;
                end else begin
                    next_state = PAUSE;
                end
            end
            WAITING:
            begin
                if (((instr_q[3:0] == MATMUL) && done_matmul) || ((instr_q[3:0] == LAYERNORM) && done_ln) || ((instr_q[3:0] == SOFTMAX) && done_sm)) begin
                    next_state = FETCH;
                end else begin
                    next_state = WAITING;
                end
            end
            default : next_state = IDLE;
        endcase
    end
    
    always @(*) begin
        busy = 1'b1;
        done = 1'b0;
        
        m = 17'b0;
        k = 17'b0;
        p = 17'b0;
        acts_baddr = '0;
        w_baddr = '0;
        out_baddr = '0;
        res_baddr = '0;
        res_en = 1'b0;
        transpose = 1'b0;
        relu = 1'b0;
        b_src = '0;
        gelu_en = 1'b0;
        gelu_sel = 2'b0;
        res_scale = 16'b0;
        y_scale = '0;
        res_shift = 5'b0;
        qp_base = '0;
        start_matmul = 1'b0;
        rows_ln = '0;
        cols_ln = '0;
        base_addr_ln = '0;
        out_base_ln = '0;
        param_base_ln = '0;
        rows_sm = '0;
        cols_sm = '0;
        base_addr_sm = '0;
        causal = 1'b0;
        start_ln = 1'b0;
        start_sm = 1'b0;
        uns = 1'b0;
        case (current_state)
            IDLE:
            begin
                busy =1'b0;
            end
            DECODE:
            begin
                if (next_state == IDLE) begin
                    done = 1'b1;
                end
            end
            ISSUE, WAITING:
            begin
                case (instr_q[3:0])
                    MATMUL:
                    begin
                        m = instr_q[20:4];
                        k = instr_q[37:21];
                        p = instr_q[54:38];
                        acts_baddr = UA'(instr_q[68:55]);
                        w_baddr = WA'(instr_q[82:69]);
                        out_baddr = UA'(instr_q[96:83]);
                        res_baddr = UA'(instr_q[110:97]);
                        res_en = instr_q[113];
                        transpose = instr_q[112];
                        relu = instr_q[114];
                        b_src = instr_q[111];
                        gelu_en = instr_q[115];
                        gelu_sel = instr_q[165:164];
                        res_scale = instr_q[132:117];
                        y_scale = instr_q[148:133];
                        res_shift = instr_q[153:149];
                        qp_base = PA'(instr_q[163:154]);
                        uns = instr_q[166];
                        start_matmul = (current_state == ISSUE);
                    end
                    LAYERNORM:
                    begin
                        rows_ln = UA'(instr_q[20:4]);
                        cols_ln = UA'(instr_q[37:21]);
                        base_addr_ln = UA'(instr_q[68:55]);
                        out_base_ln = UA'(instr_q[96:83]);
                        param_base_ln = PA'(instr_q[163:154]);
                        start_ln = (current_state == ISSUE);
                    end
                    SOFTMAX:
                    begin
                        rows_sm = UA'(instr_q[20:4]);
                        cols_sm = UA'(instr_q[37:21]);
                        base_addr_sm = UA'(instr_q[68:55]);
                        causal = instr_q[116];
                        start_sm = (current_state == ISSUE);
                    end
                    endcase
            end
            PAUSE:
            begin
                done = 1'b1;
            end
        endcase
    end
    
endmodule
