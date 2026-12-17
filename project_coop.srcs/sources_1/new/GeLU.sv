`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/20/2026 11:58:49 AM
// Design Name: 
// Module Name: GeLU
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


module GeLU #(
    parameter int N = 32,
    parameter int TABLES = 4
) (
    input  logic clk,
    input  logic [$clog2(TABLES)-1:0] sel,
    input  logic en,
    input  logic signed [7:0] q_in  [N-1:0],
    output logic signed [7:0] q_out [N-1:0],
    input  logic table_wr_valid,
    input  logic [$clog2(TABLES * 256)-1:0] table_wr_addr,
    input  logic signed [7:0] table_wr_data
);
    logic [$clog2(TABLES * 256)-1:0] lookup_addr [N-1:0];
    logic signed [7:0] lookup_data [N-1:0];

    gelu_table #(.N(N), .TABLES(TABLES)) u_table (
        .clk(clk),
        .wr_valid(table_wr_valid),
        .wr_addr(table_wr_addr),
        .wr_data(table_wr_data),
        .rd_addr(lookup_addr),
        .rd_data(lookup_data)
    );

    for (genvar i = 0; i < N; i=i+1) begin : g_lane
        assign lookup_addr[i] = {sel, q_in[i][7:0]};
        always @(posedge clk)
            q_out[i] <= en ? lookup_data[i] : q_in[i];
    end
endmodule
