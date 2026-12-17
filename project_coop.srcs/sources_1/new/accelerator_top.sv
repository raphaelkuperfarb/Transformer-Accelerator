`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 12/07/2026 02:41:51 AM
// Design Name: 
// Module Name: accelerator_top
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


module accelerator_top #(
    parameter int N=32,
    parameter int RD_LAT = 1,
    parameter int INSTR_DEPTH = 512,
    parameter int UBUF_DEPTH = 16384,
    parameter int WBUF_DEPTH = 16384,
    parameter int PARAM_DEPTH = 1024,
    parameter int QP_DEPTH = 512,
    parameter int ACC_DEPTH = 1024,
    parameter int GELU_TABLES = 4
)(
    input logic clk,
    input logic rst_n,
    input logic start_in,
    input logic [$clog2(INSTR_DEPTH)-1:0] start_pc,
    output logic busy,
    output logic done,

    input logic instr_clk,
    input logic instr_rst_n,
    input logic instr_en,
    input logic [3:0] instr_we,
    input logic [$clog2(INSTR_DEPTH * 32)-1:0] instr_addr,
    input logic [31:0] instr_din,
    output logic [31:0] instr_dout,
    
    input logic wbuf_clk,
    input logic wbuf_rst_n,
    input logic wbuf_en,
    input logic [3:0] wbuf_we,
    input logic [$clog2(WBUF_DEPTH * N)-1:0] wbuf_addr,
    input logic [31:0] wbuf_din,
    output logic [31:0] wbuf_dout,
    
    input logic ubuf_clk,
    input logic ubuf_rst_n,
    input logic ubuf_en,
    input logic [3:0] ubuf_we,
    input logic [$clog2(UBUF_DEPTH * N)-1:0] ubuf_addr,
    input logic [31:0] ubuf_din,
    output logic [31:0] ubuf_dout,
    
    input logic param_clk,
    input logic param_rst_n,
    input logic param_en,
    input logic [3:0] param_we,
    input logic [$clog2(PARAM_DEPTH * N * 4)-1:0] param_addr,
    input logic [31:0] param_din,
    output logic [31:0] param_dout,
    
    input logic qp_clk,
    input logic qp_rst_n,
    input logic qp_en,
    input logic [3:0] qp_we,
    input logic [$clog2(QP_DEPTH * N * 16)-1:0] qp_addr,
    input logic [31:0] qp_din,
    output logic [31:0] qp_dout,

    input logic gtab_clk,
    input logic gtab_rst_n,
    input logic gtab_en,
    input logic [3:0] gtab_we,
    input logic [$clog2(GELU_TABLES * 256 * 4)-1:0] gtab_addr,
    input logic [31:0] gtab_din,
    output logic [31:0] gtab_dout
    );

    assign instr_dout = '0;
    assign wbuf_dout = '0;
    assign param_dout = '0;
    assign qp_dout = '0;
    assign gtab_dout = '0;
    
    logic [16:0] m; 
    logic [16:0] k;
    logic [16:0] p;
    logic [$clog2(UBUF_DEPTH)-1:0] acts_baddr;
    logic [$clog2(WBUF_DEPTH)-1:0] w_baddr;
    logic [$clog2(UBUF_DEPTH)-1:0] out_baddr;
    logic [$clog2(UBUF_DEPTH)-1:0] res_baddr;
    logic res_en;
    logic transpose;
    logic relu;
    logic b_src;
    logic gelu_en;
    logic [1:0] gelu_sel;
    logic uns;
    logic [15:0] res_scale;
    logic [15:0] y_scale;
    logic [4:0] res_shift;
    logic [$clog2(PARAM_DEPTH)-1:0] qp_base;
    logic start_matmul;
    logic done_matmul;

    logic causal;
    logic [$clog2(UBUF_DEPTH)-1:0] rows_sm;
    logic [$clog2(UBUF_DEPTH)-1:0] cols_sm;
    logic [$clog2(UBUF_DEPTH)-1:0] base_addr_sm;
    logic start_sm;
    logic done_sm;
    
    logic [$clog2(UBUF_DEPTH)-1:0] rows_ln;
    logic [$clog2(UBUF_DEPTH)-1:0] cols_ln;
    logic [$clog2(UBUF_DEPTH)-1:0] base_addr_ln;
    logic [$clog2(UBUF_DEPTH)-1:0] out_base_ln;
    logic [$clog2(PARAM_DEPTH)-1:0] param_base_ln;
    logic start_ln;
    logic done_ln;

    logic seq_done;
    
    sequencer #(.N(N), .RD_LAT(RD_LAT), .DEPTH(INSTR_DEPTH), .UBUF_DEPTH(UBUF_DEPTH), .WBUF_DEPTH(WBUF_DEPTH), .PARAM_DEPTH(PARAM_DEPTH))
              s1( .clk(clk),
                  .rst_n(rst_n),
                  .start_in(start_in),
                  .start_pc(start_pc), 
                  .instruction_chunk(instr_din),
                  .waddr(instr_addr[2 +: $clog2(INSTR_DEPTH * 8)]),
                  .w_valid(instr_en & |instr_we[3:0]),
                  .busy(busy),
                  .done(seq_done),
                
                  .m(m), 
                  .k(k),
                  .p(p),
                  .acts_baddr(acts_baddr),
                  .w_baddr(w_baddr),
                  .out_baddr(out_baddr),
                  .res_baddr(res_baddr),
                  .res_en(res_en),
                  .transpose(transpose),
                  .relu(relu),
                  .b_src(b_src),
                  .gelu_en(gelu_en),
                  .gelu_sel(gelu_sel),
                  .res_scale(res_scale),
                  .y_scale(y_scale),
                  .res_shift(res_shift),
                  .qp_base(qp_base),
                  .uns(uns),
                  .start_matmul(start_matmul),
                  .done_matmul(done_matmul),
            
                  .causal(causal),
                  .rows_sm(rows_sm),
                  .cols_sm(cols_sm),
                  .base_addr_sm(base_addr_sm),
                  .start_sm(start_sm),
                  .done_sm(done_sm),
                
                  .rows_ln(rows_ln),
                  .cols_ln(cols_ln),
                  .base_addr_ln(base_addr_ln),
                  .out_base_ln(out_base_ln),
                  .param_base_ln(param_base_ln),
                  .start_ln(start_ln),
                  .done_ln(done_ln)
    ); 

    always @(posedge clk) begin
        if (!rst_n) begin
            done <= 1'b0;
        end else if (start_in) begin
            done <= 1'b0;
        end else if (seq_done) begin
            done <= 1'b1;
        end
    end
    
    logic switch_weights;
    logic ld_en;
    logic accumulate;
    logic res_en_out;
    logic transpose_out;
    logic relu_out;
    logic gelu_en_out;
    logic [1:0] gelu_sel_out;
    logic uns_out;
    logic w_ren;
    logic [$clog2(WBUF_DEPTH)-1:0] w_raddr;
    logic [$clog2(UBUF_DEPTH)-1:0] act_raddr;
    logic act_ren;
    logic acc_wvalid;
    logic[$clog2(ACC_DEPTH)-1:0] acc_waddr;
    logic acc_ren;
    logic[$clog2(ACC_DEPTH)-1:0] acc_raddr;
    logic rd_sel;
    logic res_ren;
    logic [$clog2(UBUF_DEPTH)-1:0] res_raddr;
    logic out_wen;
    logic [$clog2(UBUF_DEPTH)-1:0] out_waddr;
    logic [17-$clog2(N):0] p_idx;
            
    controller #(.N(N), .RD_LAT(RD_LAT), .CHAIN_LAT(3), .UBUF_DEPTH(UBUF_DEPTH), .WBUF_DEPTH(WBUF_DEPTH), .ACC_DEPTH(ACC_DEPTH))
               c1( .clk(clk),
                   .rst_n(rst_n),
                   .start(start_matmul),
                   .m(m), 
                   .k(k),
                   .p(p),
                   .acts_baddr(acts_baddr),
                   .w_baddr(w_baddr),
                   .out_baddr(out_baddr),
                   .res_baddr(res_baddr),
                   .res_en_in(res_en),
                   .transpose_in(transpose),
                   .relu_in(relu),
                   .gelu_en_in(gelu_en),
                   .gelu_sel_in(gelu_sel),
                   .uns_in(uns),
                   
                   .done(done_matmul),
                   .switch_weights(switch_weights),
                   .ld_en(ld_en),
                   .accumulate(accumulate),
                   .res_en(res_en_out),
                   .transpose(transpose_out),
                   .relu(relu_out),
                   .gelu_en(gelu_en_out),
                   .gelu_sel(gelu_sel_out),
                   .uns(uns_out),
                   .w_ren(w_ren),
                   .w_raddr(w_raddr),
                   .act_raddr(act_raddr), 
                   .act_ren(act_ren),
                   .acc_wvalid(acc_wvalid),
                   .acc_waddr(acc_waddr),
                   .acc_ren(acc_ren),
                   .acc_raddr(acc_raddr),
                   .rd_sel(rd_sel),
                   .res_ren(res_ren),
                   .res_raddr(res_raddr),
                   .out_wen(out_wen),
                   .out_waddr(out_waddr),
                   .p_idx(p_idx)
    );
    
    logic signed [N-1:0][7:0] wbuf_rdata;
    logic wbuf_rvalid;        
    weight_buffer #(.N(N), .DEPTH(WBUF_DEPTH), .RD_LAT(RD_LAT))
                  wb1( .clk(clk),
                       .rst_n(rst_n),
                       .wr_valid(wbuf_en & |wbuf_we[3:0]),
                       .wr_addr(wbuf_addr[2 +: $clog2(WBUF_DEPTH * N / 4)]),
                       .wr_data(wbuf_din),     
                       .rd_en(w_ren & !b_src),
                       .rd_addr(w_raddr),
                       
                       .rd_data(wbuf_rdata),
                       .rd_valid(wbuf_rvalid)
    );
    
    logic ln_wr_valid;
    logic signed [N-1:0][7:0] ln_wdata;
    logic [$clog2(UBUF_DEPTH)-1:0] ln_raddr;
    logic [$clog2(UBUF_DEPTH)-1:0] ln_waddr;
    logic ln_rd_en;

    logic sm_wr_valid;
    logic signed [N-1:0][7:0] sm_wdata;
    logic [$clog2(UBUF_DEPTH)-1:0] sm_raddr;
    logic [$clog2(UBUF_DEPTH)-1:0] sm_waddr;
    logic sm_rd_en;

    logic [N-1:0] wra_be;
    logic ps_owns_a;
    assign ps_owns_a = !busy || seq_done;
    assign wra_be = (ubuf_en && ps_owns_a) ? (ubuf_we << (4 * ubuf_addr[$clog2(N)-1:2])) : '0;

    logic [$clog2(UBUF_DEPTH)-1:0] ubuf_ps_row;
    logic ubuf_ps_rd;
    logic [$clog2(UBUF_DEPTH)-1:0] accel_a_addr;
    logic accel_a_ren;
    logic [$clog2(UBUF_DEPTH)-1:0] addr_x;
    logic rd_ena;

    assign ubuf_ps_row = ubuf_addr[$clog2(N) +: $clog2(UBUF_DEPTH)];
    assign ubuf_ps_rd = ubuf_en && (ubuf_we == 4'b0);
    assign accel_a_ren = act_ren | res_ren | ln_rd_en | sm_rd_en;
    assign accel_a_addr = act_ren ? act_raddr : res_ren ? res_raddr : ln_rd_en ? ln_raddr : sm_raddr;
    assign addr_x = ps_owns_a ? ubuf_ps_row : accel_a_addr;
    assign rd_ena = ps_owns_a ? ubuf_ps_rd : accel_a_ren;

    logic [$clog2(N)-3:0] word_d;
    ubuf_addr_shiftreg #(.N(N), .RD_LAT(RD_LAT))
                       sr1( .clk(clk),
                            .word_in(ubuf_addr[$clog2(N)-1:2]),
                            .word_out(word_d)
    );
    logic ubuf_ravalid;
    logic ubuf_rbvalid;
    logic signed [N-1:0][7:0] ubuf_row_a;
    logic signed [N-1:0][7:0] ubuf_row_b;

    logic [N-1:0] wrb_be;
    logic [$clog2(UBUF_DEPTH)-1:0] addr_y;
    logic signed [N-1:0][7:0] wdata_y;
    logic rd_enb;
    logic signed [N-1:0][7:0] res_out;
    ubuf_portb_mux #(.N(N), .DEPTH(UBUF_DEPTH))
                   pbm1( .ctrl_wen(out_wen),
                         .ln_wr_valid(ln_wr_valid),
                         .sm_wr_valid(sm_wr_valid),
                         .weight_ren(w_ren),
                         .b_src(b_src),
                         .ctrl_waddr(out_waddr),
                         .ln_waddr(ln_waddr),
                         .sm_waddr(sm_waddr),
                         .weight_raddr($clog2(UBUF_DEPTH)'(w_raddr)),
                         .ctrl_wdata(res_out),
                         .ln_wdata(ln_wdata),
                         .sm_wdata(sm_wdata),
                         .wrb_be(wrb_be),
                         .addr_y(addr_y),
                         .wdata_y(wdata_y),
                         .rd_enb(rd_enb)
    );
    unified_buffer #(.N(N), .DEPTH(UBUF_DEPTH), .RD_LAT(RD_LAT))
                   ub1( .clk(clk),
                        .rst_n(rst_n),
                        .wra_be(wra_be),
                        .wrb_be(wrb_be),
                        .addr_x(addr_x),
                        .wdata_x({(N/4){ubuf_din}}),
                        .rdata_x(ubuf_row_a),
                        .rd_ena(rd_ena),
                        .rd_enb(rd_enb),
                        .addr_y(addr_y),
                        .wdata_y(wdata_y),
                        .rdata_y(ubuf_row_b),
                        .rda_valid(ubuf_ravalid),
                        .rdb_valid(ubuf_rbvalid)
    );
    assign ubuf_dout = ubuf_row_a[word_d*4 +: 4];
    
    logic signed [N-1:0][7:0] acts;
    logic [N-1:0] sw_out;
    acts_setup #(.N(N))
               as1( .clk(clk),
                    .rst_n(rst_n),
                    .acts_in(ubuf_row_a),
                    .acts_out(acts),
                    .sw_in(switch_weights),
                    .sw_out(sw_out)
    );

    logic signed [N-1:0][7:0] mxu_weights;
    assign mxu_weights = b_src ? ubuf_row_b : wbuf_rdata;

    logic signed [N-1:0][31:0] mxu_results;
    array #(.N(N))
          mxu1( .clk(clk),
                .switch_weights_in(sw_out),
                .weights_in(mxu_weights),
                .acts_in(acts),
                .ld_en(ld_en),
                .transpose(transpose_out),
                .uns(uns_out),
                
                .results(mxu_results)
    );
    
    logic signed [N-1:0][31:0] deskew_out;
    output_deskew #(.N(N))
                  od1( .clk(clk),
                       .y_in(mxu_results),
                       .y_out(deskew_out)
    );
    logic signed [N-1:0][31:0] acc_out;
    logic acc_rvalid;
    accumulator #(.N(N), .DEPTH(ACC_DEPTH), .RD_LAT(RD_LAT))
                acc1( .clk(clk),
                      .rst_n(rst_n),
                      .row_valid(acc_wvalid),
                      .row_addr(acc_waddr),
                      .row_data(deskew_out),
                      .accumulate(accumulate),
                      .rd_sel(rd_sel),
                      .rd_en(acc_ren),
                      .rd_addr(acc_raddr),
                      .rd_data(acc_out),
                      .rd_valid(acc_rvalid)
    );

    logic [$clog2(QP_DEPTH)-1:0] qp_raddr;
    assign qp_raddr = $clog2(QP_DEPTH)'(qp_base + p_idx);

    logic signed [N-1:0][31:0] scales;
    logic signed [N-1:0][5:0] scales_shift;
    logic signed [N-1:0][31:0] bias;
    logic qp_rvalid;
    qp_buffer #(.N(N), .DEPTH(QP_DEPTH), .RD_LAT(RD_LAT))
              qp1( .clk(clk),
                   .rst_n(rst_n),
                   .wr_valid(qp_en & |qp_we[3:0]),
                   .wr_addr(qp_addr[2 +: $clog2(QP_DEPTH * N * 4)]),
                   .wr_data(qp_din),
                   .rd_en(busy),
                   .rd_addr(qp_raddr),
                   .scales(scales),
                   .scales_shift(scales_shift),
                   .bias(bias),
                   .rd_valid(qp_rvalid)
    );
    logic signed [N-1:0][7:0] requantized;
    logic rq_valid;
    requantize #(.N(N))
               rq1( .clk(clk),
                    .rst_n(rst_n),
                    .rd_valid(acc_rvalid),
                    .data_in(acc_out),
                    .scales(scales),
                    .scales_shift(scales_shift),
                    .bias(bias),
                    .relu(relu_out),
                    .data_out(requantized),
                    .rd_valid_out(rq_valid)
    );

    logic signed [7:0] gelu_in [N-1:0];
    logic signed [7:0] gelu_out [N-1:0];
    logic signed [N-1:0][7:0] gelu_y;
    logic gelu_valid;
    for (genvar i = 0; i < N; i=i+1) begin : g_gelu //packed to unpacked
        assign gelu_in[i] = requantized[i];
        assign gelu_y[i] = gelu_out[i];
    end
    always @(posedge clk) begin
        gelu_valid <= rq_valid;
    end

    GeLU #(.N(N), .TABLES(GELU_TABLES))
         g1( .clk(clk),
             .sel(gelu_sel_out[$clog2(GELU_TABLES)-1:0]),
             .en(gelu_en_out),
             .q_in(gelu_in),
             .q_out(gelu_out),
             .table_wr_valid(gtab_en & |gtab_we[3:0]),
             .table_wr_addr(gtab_addr[2 +: $clog2(GELU_TABLES * 256)]),
             .table_wr_data(gtab_din[7:0])
    );

    logic res_valid;
    residual_add #(.N(N))
                 ra1( .clk(clk),
                      .rst_n(rst_n),
                      .in_valid(gelu_valid),
                      .res_in(ubuf_row_a),
                      .y_in(gelu_y),
                      .res_en(res_en_out),
                      .res_scale(res_scale),
                      .y_scale(y_scale),
                      .shift(res_shift),
                      .out_valid(res_valid),
                      .y_out(res_out)
    );

    logic ln_param_rd_en;
    logic [$clog2(PARAM_DEPTH)-1:0] ln_param_addr;
    logic ln_param_rd_valid;
    logic signed [N-1:0][15:0] gamma;
    logic signed [N-1:0][15:0] beta;
    param_buffer #(.N(N), .DEPTH(PARAM_DEPTH), .RD_LAT(RD_LAT))
                 pb1( .clk(clk),
                      .rst_n(rst_n),
                      .wr_valid(param_en & |param_we[3:0]),
                      .wr_addr(param_addr[2 +: $clog2(PARAM_DEPTH * N)]),
                      .wr_data(param_din),
                      .rd_en(ln_param_rd_en),
                      .rd_addr(ln_param_addr),
                      .gamma(gamma),
                      .beta(beta),
                      .rd_valid(ln_param_rd_valid)
    );

    layernorm #(.N(N), .RD_LAT(RD_LAT), .DEPTH(UBUF_DEPTH), .PARAM_DEPTH(PARAM_DEPTH))
              ln1( .clk(clk),
                   .rst_n(rst_n),
                   .rows(rows_ln),
                   .cols(cols_ln),
                   .base_addr(base_addr_ln),
                   .out_base(out_base_ln),
                   .param_base(param_base_ln),
                   .wr_valid(ln_wr_valid),
                   .rd_valid(ubuf_ravalid),
                   .wdata(ln_wdata),
                   .rdata(ubuf_row_a),
                   .raddr(ln_raddr),
                   .waddr(ln_waddr),
                   .rd_en(ln_rd_en),
                   .param_rd_en(ln_param_rd_en),
                   .param_addr(ln_param_addr),
                   .param_rd_valid(ln_param_rd_valid),
                   .gamma(gamma),
                   .beta(beta),
                   .start(start_ln),
                   .done(done_ln)
    );

    softmax #(.N(N), .RD_LAT(RD_LAT), .DEPTH(UBUF_DEPTH))
            sm1( .clk(clk),
                 .rst_n(rst_n),
                 .causal(causal),
                 .rows(rows_sm),
                 .cols(cols_sm),
                 .base_addr(base_addr_sm),
                 .wr_valid(sm_wr_valid),
                 .rd_valid(ubuf_ravalid),
                 .wdata(sm_wdata),
                 .rdata(ubuf_row_a),
                 .raddr(sm_raddr),
                 .waddr(sm_waddr),
                 .rd_en(sm_rd_en),
                 .start(start_sm),
                 .done(done_sm)
    );
           
    
endmodule
