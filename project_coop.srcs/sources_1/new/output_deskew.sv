`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/12/2026 11:54:37 PM
// Design Name: 
// Module Name: output_deskew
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


module output_deskew #(parameter int N=32)(
    input logic clk,
    input logic signed [N-1:0][31:0] y_in,
    output logic signed [N-1:0][31:0] y_out
    );
    
    generate
    for (genvar i=0; i < N; i=i+1) begin : delay
        if (i==N-1) begin : no_delay
            assign y_out[N-1] = y_in[N-1];
        end else if (i==N-2) begin : one_delay
            always @(posedge clk) begin
                y_out[N-2] <= y_in[N-2];
            end
        end else begin : more_delay
            logic [N-i-2:1][31:0] delay_reg;
            always @(posedge clk) begin
                delay_reg[N-i-2] <= y_in[i];
                for (int j = 1; j < N-i-2; j = j+1) begin
                    delay_reg[j] <= delay_reg[j+1];
                end
                y_out[i] <= delay_reg[1];
            end
        end
    end
    endgenerate
    
    
endmodule
