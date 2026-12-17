`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/16/2026 11:10:00 AM
// Design Name: 
// Module Name: requantize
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


module requantize #(parameter int N=32)(
        input logic clk,
        input logic rst_n,
        input logic rd_valid,
        input logic signed[N-1:0][31:0] data_in,
        input logic signed [N-1:0][31:0] scales,
        input logic signed [N-1:0][5:0] scales_shift,
        input logic signed [N-1:0][31:0] bias,
        input logic relu,
        output logic signed [N-1:0][7:0] data_out,
        output logic rd_valid_out
    );
    logic signed [N-1:0][63:0] product;
    logic signed [N-1:0][63:0] shifted;
    logic signed [N-1:0][7:0] result;
    logic signed [N-1:0][31:0] bias_q;
    always @(*) begin
        for (int i = 0; i < N; i = i+1) begin
            product[i] = ($signed(data_in[i]) + $signed(bias_q[i]) )*$signed(scales[i])+ ((scales_shift[i]==0)? 0 : (1<<<(scales_shift[i]-1)));
            shifted[i] = $signed(product[i])>>> scales_shift[i];
            result[i] = ((shifted[i][63])? (relu ? 8'b0 : (~(&shifted[i][63:7]) ? 8'h80 : shifted[i])) : ((|shifted[i][62:7]) ? 8'd127 : shifted[i]));
        end
    end
    always @(posedge clk) begin
        if (rd_valid) begin
            data_out <= result;
        end
        bias_q <= bias;
    end
    always @(posedge clk) begin
        if (!rst_n) begin
            rd_valid_out <= 1'b0;
        end else begin
            rd_valid_out <= rd_valid;
        end
    end
        
endmodule
