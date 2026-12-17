`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/20/2026 01:35:41 PM
// Design Name: 
// Module Name: softmax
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


module softmax #(
    parameter int N = 32,                   
    parameter int RD_LAT = 1,
    parameter int DEPTH = 16384 ,  
    parameter string EXP_TABLES = "exp_tables.mem",
    parameter string INVERSE_TABLES = "inverse_tables.mem",
    parameter int MAX_ROW_TILES = 32     
)(
    input  logic clk,
    input  logic rst_n,
    
    input logic causal,
    input logic [$clog2(DEPTH)-1:0] rows,
    input logic [$clog2(DEPTH)-1:0] cols,
    input logic [$clog2(DEPTH)-1:0] base_addr,
    
    output logic wr_valid,
    input logic rd_valid,
    output logic [N-1:0][7:0] wdata,   
    input logic signed [N-1:0][7:0] rdata,
    output logic [$clog2(DEPTH)-1:0] raddr,
    output logic [$clog2(DEPTH)-1:0] waddr,
    output logic rd_en,
    input logic start,
    output logic done
    );
    
    logic [15:0] exp_table_rom [255:0];
    logic [15:0] inverse_table_rom [255:0];
    initial $readmemh(EXP_TABLES, exp_table_rom);
    initial $readmemh(INVERSE_TABLES, inverse_table_rom);
    localparam SUM_W = 16 + $clog2(N * MAX_ROW_TILES);
    localparam int POS_W = $clog2(SUM_W);
    
    logic [$clog2(DEPTH)-1:0] addr;
    logic [$clog2(DEPTH)-1:0] rows_q;
    logic [$clog2(DEPTH)-1:0] base_addr_q;
    logic [$clog2(DEPTH)-1:0] cols_q;
    logic causal_q;
    logic [$clog2(DEPTH)-1:0] cycle_counter;
    logic [$clog2(DEPTH)-1:0] row_count;
    logic [$clog2(DEPTH)-1:0] row_count_next;
    logic [$clog2(DEPTH)-1:0] last_col;
    logic [SUM_W-1:0] compute_sum;
    logic [SUM_W-1:0] compute_sum_next;
    logic [15:0] inverse;
    logic [15:0] inverse_q;
    logic [POS_W-1:0] lead_pos;
    logic [15:0] inverse_shift_q;
    logic signed [8:0] diff;
    logic [31:0] scaled;
    logic signed [N-1:0][7:0] data;
    logic [$clog2(DEPTH)-1:0] chunks;
    logic [$clog2(N):0][N-1:0][7:0] max_tree;

    
    typedef enum logic [3:0] {IDLE,
                              LOAD,
                              FIND_MAX,
                              COMPUTE,
                              INVERSE,
                              MULTIPLY,
                              DONE} state_t;
                              
    logic [2:0] current_state, next_state;
    always @(posedge clk) begin
       if (!rst_n) begin
           current_state <= IDLE;
           wr_valid <= 1'b0;
       end else begin
           current_state <= next_state;
           wr_valid <= (current_state == MULTIPLY);
       end
    end
    
    logic signed [N-1:0][7:0] row_buf [MAX_ROW_TILES-1:0];
    logic signed [7:0] max; 
    logic signed [7:0] max_next;
    
    always @(posedge clk) begin
        if (start && current_state == IDLE) begin
            rows_q <= rows;
            base_addr_q <= base_addr;
            cols_q <= cols;
            causal_q <= causal;
            row_count <= '0;
            cycle_counter <= '0;
        end else begin
            if (current_state != next_state) begin
                cycle_counter <= '0;
            end else begin
                cycle_counter <= cycle_counter + 1;
            end
            if (rd_valid && current_state == LOAD) begin
                row_buf[cycle_counter - RD_LAT] = rdata;
            end else if (current_state == MULTIPLY) begin
                waddr <= addr;
                wdata <= data;
            end
            max <= max_next;
            compute_sum <= compute_sum_next;
            inverse_q <= inverse;
            inverse_shift_q <= lead_pos;
            row_count <= row_count_next;
        end  
   end
         
         
   assign chunks = (cols_q + N-1) >> $clog2(N);
   assign done = (current_state == DONE);
     
    always @(*) begin //next state logic
        case(current_state)
            IDLE:
            begin
                if (start) begin
                    next_state = LOAD;
                end else begin
                    next_state = IDLE;
                end
            end
            LOAD:
            begin
                if (cycle_counter == chunks + RD_LAT-1) begin
                    next_state = FIND_MAX;
                end else begin
                    next_state = LOAD;
                end
            end
            FIND_MAX:
            begin
                if (cycle_counter == chunks-1) begin
                    next_state = COMPUTE;
                end else begin
                    next_state = FIND_MAX;
                end
            end
            COMPUTE:
            begin
                 if (cycle_counter == chunks-1) begin
                    next_state = INVERSE;
                end else begin
                    next_state = COMPUTE;
                end
            end
            INVERSE:
            begin
                next_state = MULTIPLY;
            end
            MULTIPLY:
            begin
                if (cycle_counter == chunks-1) begin
                    if (row_count == rows_q-1) begin
                        next_state = DONE;
                    end else begin
                        next_state = LOAD;
                    end
                end else begin
                    next_state = MULTIPLY;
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
    
    assign last_col = causal_q ? row_count : (cols_q-1);
    
    always @(*) begin //outputs
        max_next = max;
        compute_sum_next = compute_sum;
        row_count_next = row_count;
        inverse = inverse_q;
        rd_en = 0;
        lead_pos = inverse_shift_q;
        diff = '0;
        scaled = '0;
        data = '0;
        addr = base_addr_q + rows_q*cycle_counter + row_count;
        raddr = addr;
        max_tree = '0;
        case(current_state)
            LOAD:
            begin
                rd_en = 1'b1;
                raddr = addr;
                max_next = 8'h80;
                compute_sum_next = '0;
            end
            FIND_MAX:
            begin
                for (int i=0; i < N; i=i+1) begin
                    if ((cycle_counter * N + i) <= last_col) begin
                        max_tree[0][i] = row_buf[cycle_counter][i];
                    end else begin
                        max_tree[0][i] = 8'h80;
                    end    
                end
                for (int j = 0; j < $clog2(N); j=j+1) begin 
                    for (int i = 0; i < (N >>> (j+1)); i=i+1) begin
                        if ($signed(max_tree[j][2*i]) > $signed(max_tree[j][2*i+1])) begin
                            max_tree[j+1][i] = max_tree[j][2*i];
                        end else begin
                            max_tree[j+1][i] = max_tree[j][2*i+1];
                        end 
                    end
                end
                if ($signed(max_tree[$clog2(N)][0]) > max) begin
                    max_next = max_tree[$clog2(N)][0];
                end
            end
            COMPUTE:
            begin
                for (int j = 0; j < N; j =  j+1) begin
                    if ((cycle_counter * N + j) <= last_col) begin       
                        diff = max - row_buf[cycle_counter][j];          
                        compute_sum_next = compute_sum_next + exp_table_rom[diff[7:0]];
                    end
                end
            end
            INVERSE:
            begin
                lead_pos = '0;
                for (int i = 0; i < SUM_W; i=i+1) begin
                    if (compute_sum[i]) lead_pos = POS_W'(i);
                end
                inverse = inverse_table_rom[compute_sum[(lead_pos-1)-:8]];
            end
            MULTIPLY:
            begin
                if (cycle_counter == chunks-1) begin
                    row_count_next = row_count + 1;
                end
                for (int i = 0; i < N; i = i+1) begin
                    diff = max - row_buf[cycle_counter][i];
                    scaled = (exp_table_rom[diff[7:0]] * inverse_q + (32'b1 << (inverse_shift_q - 1))) >> inverse_shift_q ;
                    if ((cycle_counter * N + i) > last_col) begin
                        data[i] = '0;
                    end else if (scaled > 255) begin
                        data[i] = 8'd255;
                    end else begin
                        data[i] = scaled[7:0];
                    end
                end
            end
        endcase
    end                 
endmodule
