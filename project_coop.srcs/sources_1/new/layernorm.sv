`timescale 1ns / 1ps

//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/26/2026 02:23:48 PM
// Design Name: 
// Module Name: layernorm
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

module layernorm #(
    parameter int N = 32,
    parameter int RD_LAT = 1,
    parameter int DEPTH = 16384,
    parameter int PARAM_DEPTH = 1024,
    parameter string RSQRT_TABLES = "rsqrt_tables.mem",
    parameter int MAX_ROW_TILES = 32,
    parameter int GB_FRAC = 8,
    parameter int EPS = 1
)(
    input  logic clk,
    input  logic rst_n,

    input logic [$clog2(DEPTH)-1:0] rows,
    input logic [$clog2(DEPTH)-1:0] cols,
    input logic [$clog2(DEPTH)-1:0] base_addr,
    input logic [$clog2(DEPTH)-1:0] out_base,
    input logic [$clog2(PARAM_DEPTH)-1:0] param_base,

    output logic wr_valid,
    input logic rd_valid,
    output logic signed [N-1:0][7:0] wdata,
    input logic signed [N-1:0][7:0] rdata,
    output logic [$clog2(DEPTH)-1:0] raddr,
    output logic [$clog2(DEPTH)-1:0] waddr,
    output logic rd_en,

    output logic param_rd_en,
    output logic [$clog2(PARAM_DEPTH)-1:0] param_addr,
    input logic param_rd_valid,
    input logic signed [N-1:0][15:0] gamma,
    input logic signed [N-1:0][15:0] beta,

    input logic start,
    output logic done
    );

    logic [15:0] rsqrt_table_rom [511:0];
    initial $readmemh(RSQRT_TABLES, rsqrt_table_rom);
    localparam SUM_W = 8 + $clog2(N * MAX_ROW_TILES);
    localparam SQ_W = 16 + $clog2(N * MAX_ROW_TILES);
    localparam VAR_W = SQ_W + $clog2(N * MAX_ROW_TILES) + 1;
    localparam int POS_W = $clog2(VAR_W);
    localparam int Z_FRAC = 8;
    localparam int D_W = SUM_W + 2;

    logic [$clog2(DEPTH)-1:0] addr;
    logic [$clog2(DEPTH)-1:0] out_addr;
    logic [$clog2(DEPTH)-1:0] rows_q;
    logic [$clog2(DEPTH)-1:0] base_addr_q;
    logic [$clog2(DEPTH)-1:0] out_base_q;
    logic [$clog2(DEPTH)-1:0] cols_q;
    logic [$clog2(PARAM_DEPTH)-1:0] param_base_q;
    logic [$clog2(DEPTH)-1:0] cycle_counter;
    logic [$clog2(DEPTH)-1:0] row_count;
    logic [$clog2(DEPTH)-1:0] row_count_next;
    logic [$clog2(DEPTH)-1:0] chunks;
    logic signed [SUM_W-1:0] sum_x;
    logic signed [SUM_W-1:0] sum_x_next;
    logic [SQ_W-1:0] sum_x2;
    logic [SQ_W-1:0] sum_x2_next;
    logic [VAR_W-1:0] var_scaled;
    logic [15:0] rsqrt;
    logic [15:0] rsqrt_q;
    logic [POS_W-1:0] lead_pos;
    logic [15:0] rsqrt_shift_q;
    logic [15:0] rsqrt_shift;
    logic signed [2*SUM_W-1:0] sum_x_sq;
    logic [POS_W-1:0] half_pos;
    logic [8:0] mant;
    logic signed [D_W+17:0] d;
    logic signed [D_W+17:0] z;
    logic signed [D_W+33:0] y;
    logic signed [N-1:0][7:0] data;
    logic [SQ_W-1:0] dr;
    logic signed [SUM_W+15:0] rs;
    logic [SQ_W-1:0] dr_q;
    logic signed [SUM_W+15:0] rs_q;
    logic signed [N-1:0][7:0] rb;
    logic signed [N-1:0][7:0] rb_q;
    logic signed [N-1:0][15:0] gb;
    logic signed [N-1:0][15:0] bb;
    logic signed [N-1:0][15:0] gb_q;
    logic signed [N-1:0][15:0] bb_q;

    typedef enum logic [2:0] {IDLE,
                              LOAD_PARAMS,
                              SUM,
                              INVERSE,
                              PREMULTIPLY,
                              NORMALIZE,
                              DONE} state_t;

    logic [2:0] current_state, next_state;
    always @(posedge clk) begin
        if (!rst_n) begin
            current_state <= IDLE;
            wr_valid <= 1'b0;
        end else begin
            current_state <= next_state;
            wr_valid <= (current_state == NORMALIZE);
        end
    end

    logic signed [N-1:0][7:0] row_buf [MAX_ROW_TILES-1:0];
    logic signed [N-1:0][15:0] gamma_buf [MAX_ROW_TILES-1:0];
    logic signed [N-1:0][15:0] beta_buf [MAX_ROW_TILES-1:0]; 

    always @(posedge clk) begin
        if (start && current_state == IDLE) begin
            rows_q <= rows;
            base_addr_q <= base_addr;
            out_base_q <= out_base;
            cols_q <= cols; 
            param_base_q <= param_base;
            cycle_counter <= '0;
            row_count <= '0;
        end else begin
            if (current_state != next_state) begin
                cycle_counter <= '0;
            end else begin
                cycle_counter <= cycle_counter + 1;
            end
            
            if (param_rd_valid && current_state == LOAD_PARAMS) begin
                gamma_buf[cycle_counter - RD_LAT] <= gamma;
                beta_buf[cycle_counter - RD_LAT] <= beta;
            end else if (rd_valid && current_state == SUM) begin
                row_buf[cycle_counter - RD_LAT] <= rdata;
            end else if (current_state == NORMALIZE) begin
                waddr <= out_addr;
                wdata <= data;
                rb_q <= rb;
                bb_q <= bb;
                gb_q <= gb;
            end else if (current_state == PREMULTIPLY) begin
                dr_q <= dr;
                rs_q <= rs;
                rb_q <= rb;  
                bb_q <= bb;
                gb_q <= gb;
            end
            sum_x <= sum_x_next;
            sum_x2 <= sum_x2_next;
            rsqrt_q <= rsqrt;
            rsqrt_shift_q <= rsqrt_shift;
            row_count <= row_count_next;   
        end
    end
   
    assign chunks = (cols_q + N-1) >> $clog2(N);
    
    always @(*) begin
        case(current_state)
            IDLE:
            begin
                if (start) begin
                    if (cols == 0) begin
                        next_state = DONE;
                    end else begin
                        next_state = LOAD_PARAMS;
                    end
                end else begin
                    next_state = IDLE;
                end
            end
            LOAD_PARAMS:
            begin
                if (cycle_counter == chunks + RD_LAT-1) begin
                    next_state = SUM;
                end else begin
                    next_state = LOAD_PARAMS;
                end
            end
            SUM:
            begin
                if (cycle_counter == chunks + RD_LAT-1) begin
                    next_state = INVERSE;
                end else begin
                    next_state = SUM;
                end
            end
            INVERSE:
            begin
                next_state = PREMULTIPLY;
            end
            PREMULTIPLY:
            begin
                next_state = NORMALIZE;
            end
            NORMALIZE:
            begin
                if (cycle_counter == chunks-1) begin
                    if (row_count == rows_q-1) begin
                        next_state = DONE;
                    end else begin
                        next_state = SUM;
                    end
                end else begin
                    next_state = NORMALIZE;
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
    
    logic [15:0] sq;
    
    always @(*) begin
        sq='0;
        done = 1'b0;
        param_rd_en = 1'b0;
        param_addr = param_base_q + cycle_counter;
        addr = base_addr_q + rows_q * cycle_counter + row_count;
        out_addr = out_base_q + rows_q * cycle_counter + row_count;
        rd_en = 1'b0;
        rsqrt = rsqrt_q;
        rsqrt_shift = rsqrt_shift_q;
        var_scaled = '0;
        sum_x_sq = '0;
        lead_pos = '0;
        half_pos = '0;
        mant = '0;
        d = '0;
        z = '0;
        y = '0;
        sum_x_next = sum_x;
        sum_x2_next = sum_x2;
        raddr = addr;
        row_count_next = row_count;
        data = '0;
        dr = '0;
        rs = '0;
        rb = '0;
        gb = '0;
        bb = '0;
        case(current_state)
            LOAD_PARAMS:
            begin
                param_rd_en = 1'b1;
            end
            SUM:
            begin
            rd_en = 1'b1;
            raddr = addr;
                if (cycle_counter == 0) begin
                    sum_x_next = '0;
                    sum_x2_next = '0;
                end
                if (rd_valid) begin
                    for (int j = 0; j < N; j = j+1) begin
                        if (((cycle_counter - RD_LAT) * N + j) < cols_q) begin
                            sq = $signed(rdata[j]) * $signed(rdata[j]);
                            sum_x_next = sum_x_next + $signed(rdata[j]);
                            sum_x2_next = sum_x2_next + sq;
                        end
                    end
                end
            end
            INVERSE:
            begin
                sum_x_sq = sum_x * sum_x;
                var_scaled = VAR_W'(cols_q) * VAR_W'(sum_x2) - VAR_W'(sum_x_sq) + VAR_W'(EPS);
                for (int i = 0; i < VAR_W; i = i+1) begin
                    if (var_scaled[i]) begin
                        lead_pos = POS_W'(i);
                    end
                end
                half_pos = lead_pos >> 1;
                if (2*half_pos >= 7) begin
                    mant = 9'(var_scaled >> (2*half_pos - 7));
                end else begin
                    mant = 9'(var_scaled << (7 - 2*half_pos));
                end
                rsqrt = rsqrt_table_rom[mant];
                rsqrt_shift = half_pos + 15;
            end
            PREMULTIPLY:
            begin
                dr = cols_q * rsqrt_q;
                rs = $signed({1'b0, rsqrt_q}) * sum_x;
                rb = row_buf[cycle_counter];
                gb = gamma_buf[cycle_counter];
                bb = beta_buf[cycle_counter];
                
            end
            NORMALIZE:
            begin
                if (cycle_counter == chunks-1) begin
                    row_count_next = row_count + 1;
                end
                rb = row_buf[cycle_counter + 1];
                gb = gamma_buf[cycle_counter + 1];
                bb = beta_buf[cycle_counter + 1];
                for (int i = 0; i < N; i = i+1) begin
                    if ((cycle_counter * N + i) < cols_q) begin
                        d = $signed({1'b0, dr_q}) * $signed(rb_q[i]) - rs_q;
                        z = (d + (1 <<< (rsqrt_shift_q - Z_FRAC - 1))) >>> (rsqrt_shift_q - Z_FRAC);
                        y = z * $signed(gb_q[i]) + ($signed(bb_q[i]) <<< Z_FRAC);
                        y = (y + (1 <<< (Z_FRAC + GB_FRAC - 1))) >>> (Z_FRAC + GB_FRAC);
                        if (y > 127) begin
                            data[i] = 8'sd127;
                        end else if (y < -128) begin
                            data[i] = -8'sd128;
                        end else begin
                            data[i] = y[7:0];
                        end
                    end
                end
            end
            DONE:
            begin
                done = 1'b1;
            end
        endcase
    end
endmodule
