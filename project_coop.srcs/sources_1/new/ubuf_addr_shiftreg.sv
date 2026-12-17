`timescale 1ns / 1ps

//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 12/07/2026 11:18:12 PM
// Design Name: 
// Module Name: ubuf_portb_mux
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

module ubuf_addr_shiftreg #(
    parameter int N = 32,
    parameter int RD_LAT = 1
)(
    input  logic clk,
    input  logic [$clog2(N)-3:0] word_in,
    output logic [$clog2(N)-3:0] word_out
    );

    logic [$clog2(N)-3:0] word_d [RD_LAT];

    always @(posedge clk) begin
        word_d[0] <= word_in;
        for (int i = 1; i < RD_LAT; i++) begin
            word_d[i] <= word_d[i-1];
        end
    end

    assign word_out = word_d[RD_LAT-1];
endmodule
