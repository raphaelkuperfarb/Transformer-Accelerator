`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/17/2026 09:42:11 AM
// Design Name: 
// Module Name: weight_buffer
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


module weight_buffer #(
    parameter int N = 32,               
    parameter int DEPTH = 16384,     
    parameter int RD_LAT = 1        
)(
    input  logic clk,
    input  logic rst_n,
    input  logic wr_valid,
    input  logic [$clog2(DEPTH * N / 4)-1:0] wr_addr,
    input  logic signed [31:0] wr_data,     
    input  logic rd_en,
    input  logic [$clog2(DEPTH)-1:0] rd_addr,
    output logic signed [N-1:0][7:0] rd_data,
    output logic rd_valid //load weights
    );
    
    localparam int AW = $clog2(DEPTH); 
    localparam int W  = N * 8;
    localparam int WAW = $clog2(DEPTH * N/4);
    logic [RD_LAT-1:0] rdv_d;
    
    assign rd_valid = rdv_d[RD_LAT-1];
    
    always @(posedge clk) begin
        if (!rst_n) begin
            rdv_d   <= '0;
        end else begin
            rdv_d <= (rdv_d << 1) |  rd_en;  
        end
    end
    
    xpm_memory_sdpram #(
        .ADDR_WIDTH_A       (WAW),
        .ADDR_WIDTH_B       (AW),
        .AUTO_SLEEP_TIME    (0),
        .BYTE_WRITE_WIDTH_A (32),               
        .CLOCKING_MODE      ("common_clock"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_PRIMITIVE   ("auto"),
        .MEMORY_SIZE        (W * DEPTH),       
        .MESSAGE_CONTROL    (0),
        .READ_DATA_WIDTH_B  (W),
        .READ_LATENCY_B     (RD_LAT),
        .READ_RESET_VALUE_B ("0"),
        .WAKEUP_TIME        ("disable_sleep"),
        .WRITE_DATA_WIDTH_A (32)
    ) weight_ram(
        .clka(clk), .ena(1'b1), .wea(wr_valid),
        .addra(wr_addr), .dina(wr_data),
        .clkb(clk), .enb(rd_en), .addrb(rd_addr), .doutb(rd_data),
        .regceb(1'b1), .rstb(1'b0), .sleep(1'b0),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0),
        .sbiterrb(), .dbiterrb()
    );
endmodule
