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


module ubuf_portb_mux #(
    parameter int N = 32,
    parameter int DEPTH = 16384
)(
    input logic ctrl_wen,
    input logic ln_wr_valid,
    input logic sm_wr_valid,
    input logic weight_ren,
    input logic b_src,
    input logic [$clog2(DEPTH)-1:0] ctrl_waddr,
    input logic [$clog2(DEPTH)-1:0] ln_waddr,
    input logic [$clog2(DEPTH)-1:0] sm_waddr,
    input logic [$clog2(DEPTH)-1:0] weight_raddr,
    input logic signed [N-1:0][7:0] ctrl_wdata,
    input logic signed [N-1:0][7:0] ln_wdata,
    input logic signed [N-1:0][7:0] sm_wdata,
    output logic [N-1:0] wrb_be,
    output logic [$clog2(DEPTH)-1:0] addr_y,
    output logic signed [N-1:0][7:0] wdata_y,
    output logic rd_enb
    );

    assign rd_enb = weight_ren && b_src;

    always @(*) begin
        wrb_be = '0;
        addr_y = weight_raddr;
        wdata_y = '0;
        if (ctrl_wen) begin
            wrb_be = '1;
            addr_y = ctrl_waddr;
            wdata_y = ctrl_wdata;
        end else if (ln_wr_valid) begin
            wrb_be = '1;
            addr_y = ln_waddr;
            wdata_y = ln_wdata;
        end else if (sm_wr_valid) begin
            wrb_be = '1;
            addr_y = sm_waddr;
            wdata_y = sm_wdata;
        end
    end
endmodule
