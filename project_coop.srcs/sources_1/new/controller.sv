`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/16/2026 02:23:48 PM
// Design Name: 
// Module Name: controller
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


module controller #(
    parameter int N=32,
    parameter int RD_LAT = 1,
    parameter int CHAIN_LAT = 3,
    parameter int UBUF_DEPTH = 16384,
    parameter int WBUF_DEPTH = 16384,
    parameter int ACC_DEPTH = 1024
)(
    input logic clk,
    input logic rst_n,
    input logic start,
    input logic [16:0] m, //acts is m x k, weights is k x p
    input logic [16:0] k,
    input logic [16:0] p,
    input logic [$clog2(UBUF_DEPTH)-1:0] acts_baddr,
    input logic [$clog2(WBUF_DEPTH)-1:0] w_baddr,
    input logic [$clog2(UBUF_DEPTH)-1:0] out_baddr,
    input logic [$clog2(UBUF_DEPTH)-1:0] res_baddr,
    input logic res_en_in,
    input logic transpose_in,
    input logic relu_in,
    input logic gelu_en_in,
    input logic [1:0] gelu_sel_in,
    input logic uns_in,
    output logic done,
    output logic switch_weights,
    output logic ld_en,
    output logic accumulate,
    output logic res_en,
    output logic transpose,
    output logic relu,
    output logic gelu_en,
    output logic [1:0] gelu_sel,
    output logic uns,
    output logic w_ren,
    output logic [$clog2(WBUF_DEPTH)-1:0] w_raddr,
    output logic [$clog2(UBUF_DEPTH)-1:0] act_raddr, 
    output logic act_ren,
    output logic acc_wvalid,
    output logic[$clog2(ACC_DEPTH)-1:0] acc_waddr,
    output logic acc_ren,
    output logic[$clog2(ACC_DEPTH)-1:0] acc_raddr,
    output logic rd_sel,
    output logic res_ren,
    output logic [$clog2(UBUF_DEPTH)-1:0] res_raddr,
    output logic out_wen,
    output logic [$clog2(UBUF_DEPTH)-1:0] out_waddr,
    output logic [17-$clog2(N):0] p_idx
    );
    
    localparam int AW = $clog2(UBUF_DEPTH);
    localparam int WAW = $clog2(WBUF_DEPTH);
    localparam int CW = $clog2(ACC_DEPTH);
    localparam int TW = 18 - $clog2(N);
    localparam int ACC_DLY = RD_LAT + 2*N - 1;
    localparam int DRAIN_LEN = ACC_DLY + RD_LAT + 1;
    localparam int OUT_DLY = RD_LAT + CHAIN_LAT;
    localparam int RES_DLY = CHAIN_LAT - 1;
    localparam int LOAD_START = 2*N - 2;
    localparam int STALL_LEN = 3*N - 2;
    
    typedef enum logic [3:0] {IDLE,
                              INIT,
                              PRELOAD,
                              STREAM,
                              NEXT_K, 
                              DRAIN,
                              READOUT, 
                              NEXT_P, 
                              DONE} state_t;
                              
    logic [3:0] current_state, next_state;
    logic [17:0] cycle_counter;
    logic [16:0] m_q, k_q, p_q;
    logic [AW-1:0] act_addr;
    logic [AW-1:0] acts_base_q;
    logic [AW-1:0] out_addr;
    logic [AW-1:0] res_addr;
    logic [WAW-1:0] w_p_addr;
    logic [WAW-1:0] w_addr;
    logic [WAW-1:0] w_inc_k;
    logic [WAW-1:0] w_inc_p;
    logic [TW-1:0] k_blocks;
    logic [TW-1:0] p_blocks;
    logic [TW-1:0] k_counter;
    logic [TW-1:0] p_counter;
    logic [TW-1:0] wk_counter;
    logic sw_tile;
    logic has_next;
    logic [17:0] stream_len;
    logic act_issue;
    logic acc_issue;
    logic load_issue;
    logic [17:0] load_idx;
    
    logic [RD_LAT-1:0] ld_d;
    logic [RD_LAT-1:0] sw_d;
    logic [ACC_DLY-1:0] accv_d;
    logic [ACC_DLY-1:0] acc_d;
    logic [CW-1:0] acca_d [ACC_DLY];
    logic [OUT_DLY-1:0] outv_d;
    logic [AW-1:0] outa_d [OUT_DLY];
    logic [RES_DLY-1:0] resv_d;
    logic [AW-1:0] resa_d [RES_DLY];
    
    always @(posedge clk) begin
        if (!rst_n) begin
            current_state <= IDLE;
        end else begin 
            current_state <= next_state;
        end
    end
    
    always @(posedge clk) begin
        if (!rst_n) begin
            sw_tile <= 1'b0;
        end else if (next_state == STREAM && current_state != STREAM) begin
            sw_tile <= ~sw_tile;
        end
    end
    
    always @(posedge clk) begin
        if (current_state != next_state) begin
            cycle_counter <= '0;
        end else begin
            cycle_counter <= cycle_counter + 1;
        end
        
        if (current_state == IDLE && start) begin
            m_q <= m;
            k_q <= k;
            p_q <= p;
            k_blocks <= TW'((18'(k) + N - 1) >> $clog2(N));
            p_blocks <= TW'((18'(p) + N - 1) >> $clog2(N));
            res_en <= res_en_in;
            transpose <= transpose_in;
            relu <= relu_in;
            gelu_en <= gelu_en_in;
            gelu_sel <= gelu_sel_in;
            act_addr <= acts_baddr;
            acts_base_q <= acts_baddr;
            out_addr <= out_baddr;
            res_addr <= res_baddr;
            w_p_addr <= w_baddr;
            w_addr <= w_baddr;
            k_counter <= '0;
            p_counter <= '0;
            wk_counter <= '0;
            uns <= uns_in;
        end
        
        if (current_state == INIT) begin
            w_inc_k <= transpose ? WAW'(p_q) : WAW'(N);
            w_inc_p <= transpose ? WAW'(N) : WAW'(k_q);
        end
        
        if (load_issue && load_idx == N-1) begin
            if (wk_counter == k_blocks-1) begin
                wk_counter <= '0;
                w_p_addr <= w_p_addr + w_inc_p;
                w_addr <= w_p_addr + w_inc_p;
            end else begin
                wk_counter <= wk_counter + 1;
                w_addr <= w_addr + w_inc_k;
            end
        end
        
        if (current_state == NEXT_K && k_counter != k_blocks-1) begin
            k_counter <= k_counter + 1;
            act_addr <= act_addr + AW'(m_q);
        end else if (current_state == NEXT_P) begin
            p_counter <= p_counter + 1;
            k_counter <= '0;
            act_addr <= acts_base_q;
            out_addr <= out_addr + AW'(m_q);
            res_addr <= res_addr + AW'(m_q);
        end
    end
    
    always @(posedge clk) begin
        if (!rst_n) begin
            ld_d <= '0;
            sw_d <= '0;
            accv_d <= '0;
            outv_d <= '0;
            resv_d <= '0;
        end else begin
            ld_d <= (ld_d << 1) | load_issue;
            sw_d <= (sw_d << 1) | sw_tile;
            accv_d <= (accv_d << 1) | act_issue;
            outv_d <= (outv_d << 1) | acc_issue;
            resv_d <= (resv_d << 1) | (acc_issue & res_en);
        end
    end
    
    always @(posedge clk) begin
        acc_d <= (acc_d << 1) | (k_counter != '0);
        acca_d[0] <= CW'(cycle_counter);
        outa_d[0] <= out_addr + AW'(cycle_counter);
        resa_d[0] <= res_addr + AW'(cycle_counter);
        for (int i = 1; i < ACC_DLY; i = i+1) begin
            acca_d[i] <= acca_d[i-1];
        end
        for (int i = 1; i < OUT_DLY; i = i+1) begin
            outa_d[i] <= outa_d[i-1];
        end
        for (int i = 1; i < RES_DLY; i = i+1) begin
            resa_d[i] <= resa_d[i-1];
        end
    end
    
    assign ld_en = ld_d[RD_LAT-1];
    assign switch_weights = sw_d[RD_LAT-1];
    assign acc_wvalid = accv_d[ACC_DLY-1];
    assign accumulate = acc_d[ACC_DLY-1];
    assign acc_waddr = acca_d[ACC_DLY-1];
    assign out_wen = outv_d[OUT_DLY-1];
    assign out_waddr = outa_d[OUT_DLY-1];
    assign res_ren = resv_d[RES_DLY-1];
    assign res_raddr = resa_d[RES_DLY-1];
    assign p_idx = p_counter;
    assign done = (current_state == DONE);
    
    always @(*) begin
        has_next = !(k_counter == k_blocks-1 && p_counter == p_blocks-1);
        if (has_next && m_q < STALL_LEN) begin
            stream_len = STALL_LEN;
        end else begin
            stream_len = 18'(m_q);
        end
    end
    
    always @(*) begin
        case(current_state)
            IDLE:
            begin
                if (start && (m == 0 || k == 0 || p == 0)) begin
                    next_state = DONE;
                end else if(start) begin
                    next_state = INIT;
                end else begin
                    next_state = IDLE;
                end
            end
            INIT:
            begin
                next_state = PRELOAD;
            end
            PRELOAD:
            begin
                if (cycle_counter == N-1) begin
                    next_state = STREAM;
                end else begin
                    next_state = PRELOAD;
                end
            end
            STREAM:
            begin
               if (cycle_counter == stream_len-1) begin
                    next_state = NEXT_K;
               end else begin
                    next_state = STREAM;
               end  
            end
            NEXT_K:
            begin
                if (k_counter == k_blocks-1) begin
                    next_state = DRAIN;
                 end else begin
                    next_state = STREAM;
                 end
            end
            DRAIN:
            begin
                if (cycle_counter == DRAIN_LEN-1) begin
                    next_state = READOUT;
                end else begin
                    next_state = DRAIN;
                end
            end
            READOUT:
            begin
                if (cycle_counter == 18'(m_q) + OUT_DLY - 1) begin
                    next_state = NEXT_P;
                end else begin
                    next_state = READOUT;
                end
            end
            NEXT_P:
            begin
                if (p_counter == p_blocks-1) begin
                    next_state = DONE;
                end else begin
                    next_state = STREAM;
                end
            end
            DONE:
            begin
                next_state = IDLE;
            end  
            default:
            begin
                next_state = IDLE;
            end    
        endcase
    end   
    
    always @(*) begin
        act_issue = 1'b0;
        acc_issue = 1'b0;
        load_issue = 1'b0;
        load_idx = '0;
        rd_sel = 1'b0;
        case(current_state)
            PRELOAD:
            begin
                load_issue = 1'b1;
                load_idx = cycle_counter;
            end
            STREAM:
            begin
                act_issue = (cycle_counter < 18'(m_q));
                if (has_next && cycle_counter >= LOAD_START && cycle_counter < LOAD_START + N) begin
                    load_issue = 1'b1;
                    load_idx = cycle_counter - LOAD_START;
                end
            end
            READOUT:
            begin
                acc_issue = (cycle_counter < 18'(m_q));
                rd_sel = 1'b1;
            end
            default:
            begin
            end
        endcase
        act_ren = act_issue;
        act_raddr = act_addr + AW'(cycle_counter);
        w_ren = load_issue;
        w_raddr = w_addr + WAW'(N - 1 - load_idx);
        acc_ren = acc_issue;
        acc_raddr = CW'(cycle_counter);
    end
                 
endmodule
