`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/09/2026 11:50:02 PM
// Design Name: 
// Module Name: array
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


module array #(parameter int N = 32)(
    input logic clk,
    input logic [N-1:0] switch_weights_in,
    input logic signed [N-1:0][7:0] weights_in,
    input logic signed [N-1:0][7:0] acts_in,
    input logic ld_en,
    input logic transpose,
    input logic uns,
    
    output logic signed [N-1:0][31:0] results
    );
    
    logic signed [31:0] psum [N-1:0][N-1:0];
    logic signed [7:0] weights [N-1:0][N-1:0];
    logic signed [8:0] acts [N-1:0][N:0];
    logic signed switch_weights [N-1:0][N-1:0];

    generate
        for (genvar r = 0; r < N; r = r+1) begin : row
            assign acts[r][0] = {uns ? 1'b0 : acts_in[r][7], acts_in[r]};
            for (genvar c = 0; c < N; c = c+1) begin : column
                mac_unit pe (.clk(clk), .switch_weights_in((c == 0) ? switch_weights_in[r] : switch_weights[r][c-1]), .ld_en(ld_en),
                             .weight_in_top((r == 0) ? weights_in[c] :  weights[r-1][c]), .weight_in_left((c == 0) ? weights_in[r] :  weights[r][c-1]),
                             .act_in(acts[r][c]), .psum_in((r == 0) ? 32'b0 : psum[r-1][c]),
                             .weight_out(weights[r][c]), .act_out(acts[r][c+1]), .psum_out(psum[r][c]),
                             .switch_weights_out(switch_weights[r][c]),
                             .transpose(transpose) );
                if (r == N-1) begin : last_row
                    assign results[c] = psum[N-1][c];
                end
            end
        end
    endgenerate
endmodule
