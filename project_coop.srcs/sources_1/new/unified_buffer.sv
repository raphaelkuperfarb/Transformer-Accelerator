`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/17/2026 11:35:26 PM
// Design Name: 
// Module Name: unified_buffer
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


module unified_buffer #(
    parameter int N = 32,               
    parameter int DEPTH = 16384,     
    parameter int RD_LAT = 1        
)(
    input  logic clk,
    input  logic rst_n,
    input  logic [N-1:0] wra_be, //byte enable
    input  logic [N-1:0] wrb_be,
    input  logic [$clog2(DEPTH)-1:0] addr_x,
    input  logic signed [N-1:0][7:0] wdata_x,   
    output logic signed [N-1:0][7:0] rdata_x,  
    input  logic rd_ena,
    input logic rd_enb,
    input  logic [$clog2(DEPTH)-1:0] addr_y,
    input  logic signed [N-1:0][7:0] wdata_y, 
    output logic signed [N-1:0][7:0] rdata_y,
    output logic rda_valid,
    output logic rdb_valid
    );
    
    logic [RD_LAT-1:0] rdva_d;
    logic [RD_LAT-1:0] rdvb_d;
    
    assign rda_valid = rdva_d[RD_LAT-1];
    assign rdb_valid = rdvb_d[RD_LAT-1];
    
    always @(posedge clk) begin
        if (!rst_n) begin
            rdva_d <= '0;
            rdvb_d <= '0;
        end else begin
            rdva_d <= (rdva_d << 1) |  rd_ena;  
            rdvb_d <= (rdvb_d << 1) |  rd_enb; 
        end
    end
    
    xpm_memory_tdpram #(
        .MEMORY_SIZE(DEPTH*N*8),
        .ADDR_WIDTH_A($clog2(DEPTH)),
        .ADDR_WIDTH_B($clog2(DEPTH)),
        .WRITE_DATA_WIDTH_A(8*N),
        .WRITE_DATA_WIDTH_B(8*N),
        .READ_DATA_WIDTH_A(8*N),
        .READ_DATA_WIDTH_B(8*N),
        .BYTE_WRITE_WIDTH_A(8),
        .BYTE_WRITE_WIDTH_B(8),
        .READ_LATENCY_A(RD_LAT), 
        .READ_LATENCY_B(RD_LAT)
    ) u_buffer(
         .dina(wdata_x), .dinb(wdata_y), .addra(addr_x), .addrb(addr_y), .wea(wra_be), .web(wrb_be),
         .injectsbiterra(1'b0), .injectsbiterrb(1'b0), .injectdbiterra(1'b0), .injectdbiterrb(1'b0),
         .clka(clk), .clkb(clk), .rsta(1'b0), .rstb(1'b0), .ena(rd_ena | (|wra_be)), .enb(rd_enb | (|wrb_be)), .regcea(1'b1), .regceb(1'b1), .sleep(1'b0),
         .douta(rdata_x), .doutb(rdata_y), .sbiterra(), .sbiterrb(), .dbiterra(), .dbiterrb() );
    
    
endmodule
