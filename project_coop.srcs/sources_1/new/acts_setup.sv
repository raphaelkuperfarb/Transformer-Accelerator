`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/10/2026 11:45:33 PM
// Design Name: 
// Module Name: acts_setup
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


module acts_setup #(parameter int N = 32)(
    input logic clk,
    input logic rst_n,
    input logic signed [N-1:0][7:0] acts_in,
    output logic signed [N-1:0][7:0] acts_out,
    input logic sw_in,
    output logic [N-1:0] sw_out
    );
    
    generate
    for (genvar i=0; i < N; i=i+1) begin : delay
        if (i==0) begin : no_delay
            assign acts_out[0] = acts_in[0];
            assign sw_out[0] = sw_in;
        end else if (i==1) begin : one_delay
            always @(posedge clk) begin
                acts_out[1] <= acts_in[1];
                sw_out[1] <= sw_in;
            end
        end else begin : more_delay
            logic [i-1:1][7:0] delay_reg;
            logic [i-1:1][7:0] sw_reg;
            always @(posedge clk ) begin
                delay_reg[i-1] <= acts_in[i];
                sw_reg[i-1] <= sw_in;
                for (int j = 1; j < i-1; j = j+1) begin
                    delay_reg[j] <= delay_reg[j+1];
                    sw_reg[j] <= sw_reg[j+1];
                end
                acts_out[i] <= delay_reg[1];
                sw_out[i] <= sw_reg[1];
            end
        end
    end
    endgenerate
    
endmodule
