`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/30/2026 11:38:31 PM
// Design Name: 
// Module Name: residual_add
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


module residual_add #(parameter int N = 32)(
    input logic  clk,
    input logic rst_n,
    input logic in_valid,
    input logic signed [N-1:0][7:0] res_in,
    input logic signed [N-1:0][7:0] y_in,
    input logic res_en,
    input logic [15:0] res_scale,
    input logic [15:0] y_scale,
    input logic [4:0] shift,
    output logic out_valid,
    output logic signed [N-1:0][7:0] y_out
    );
    
    
    logic signed [25:0] y_add [N-1:0];
    logic signed [25:0] y_round [N-1:0];

    always @(posedge clk) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
        end else begin
            out_valid <= in_valid;
        end
    end

    always @(*) begin
        for (int i = 0; i < N; i = i+1) begin
            y_add[i] = $signed(res_in[i]) * $signed({1'b0,res_scale}) + $signed(y_in[i]) * $signed({1'b0,y_scale});
            y_round[i] = (y_add[i] + (1 <<< (shift-1))) >>> shift;
        end
    end

    always @(posedge clk) begin
        for (int i = 0; i < N; i = i+1) begin
            if (!res_en) begin
                y_out[i] <= y_in[i];
            end else if (y_round[i] > 127) begin
                y_out[i] <= 8'sd127;
            end else if (y_round[i] < -128) begin
                y_out[i] <= -8'sd128;
            end else begin
                y_out[i] <= y_round[i][7:0];
            end
        end
    end
    
    
    
endmodule
