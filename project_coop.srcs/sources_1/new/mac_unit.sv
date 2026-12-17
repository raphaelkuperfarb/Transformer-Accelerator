`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/10/2026 12:30:56 AM
// Design Name: 
// Module Name: mac_unit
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

(* use_dsp = "yes" *)
module mac_unit(
    input logic clk,
    input logic switch_weights_in,
    input logic ld_en,
    input logic signed [7:0] weight_in_top,
    input logic signed [7:0] weight_in_left,
    input logic transpose,
    output logic signed [7:0] weight_out,
    input logic signed [8:0] act_in,
    output logic signed [8:0] act_out,
    input logic signed [31:0] psum_in,
    output logic signed [31:0] psum_out,
    output logic switch_weights_out
    );
    logic signed [7:0] weight_reg1;
    logic signed [7:0] weight_reg2;
    logic signed [7:0] weight_in;
    
    assign weight_in = transpose? weight_in_left : weight_in_top;
    always @(posedge clk) begin
    if (ld_en) begin
        if (switch_weights_in) begin         
            weight_reg1 <= weight_in;
        end else begin
            weight_reg2 <= weight_in;
        end
    end
        act_out <= act_in;
        switch_weights_out <= switch_weights_in;
        psum_out <= (switch_weights_in? weight_reg2 : weight_reg1) * act_in + psum_in;
    end
    assign weight_out = switch_weights_in? weight_reg1 : weight_reg2;
        
endmodule
