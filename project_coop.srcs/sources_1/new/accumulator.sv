`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 11/15/2026 02:00:47 AM
// Design Name: 
// Module Name: accumulator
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


module accumulator #(
    parameter int N = 32,               
    parameter int DEPTH = 1024,     
    parameter int RD_LAT = 1        
)(
    input  logic clk,
    input  logic rst_n,
    input  logic row_valid,
    input  logic [$clog2(DEPTH)-1:0] row_addr,
    input  logic signed [N-1:0][31:0] row_data,
    input  logic accumulate,  
    input  logic rd_sel,      
    input  logic rd_en,
    input  logic [$clog2(DEPTH)-1:0] rd_addr,
    output logic signed [N-1:0][31:0] rd_data,
    output logic rd_valid
);
    localparam int AW = $clog2(DEPTH);
    localparam int W  = N * 32;
    logic pass_valid;
    logic rd_port_en;
    logic [AW-1:0] rd_port_addr;
    assign pass_valid = row_valid & ~rd_sel;
    assign rd_port_en = rd_sel ? rd_en : pass_valid;
    assign rd_port_addr = rd_sel ? rd_addr : row_addr;
    logic signed [N-1:0][31:0] data_d [RD_LAT];
    logic [AW-1:0]addr_d [RD_LAT];
    logic acc_d [RD_LAT];
    logic [RD_LAT-1:0] valid_d;   
    logic [RD_LAT-1:0] rdv_d;

    always @(posedge clk) begin
        data_d[0] <= row_data;
        addr_d[0] <= row_addr;
        acc_d[0]  <= accumulate;
        for (int i = 1; i < RD_LAT; i=i+1) begin
            data_d[i] <= data_d[i-1];
            addr_d[i] <= addr_d[i-1];
            acc_d[i]  <= acc_d[i-1];
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            valid_d <= '0;
            rdv_d   <= '0;
        end else begin
            valid_d <= (valid_d << 1) | pass_valid;
            rdv_d <= (rdv_d << 1) | (rd_sel & rd_en);
        end
    end

    logic [N-1:0][31:0] old_row;   
    logic signed [N-1:0][31:0] wdata;

    always @(*) begin
        for (int c = 0; c < N; c=c+1)
            wdata[c] = acc_d[RD_LAT-1] ? old_row[c] + data_d[RD_LAT-1][c] : data_d[RD_LAT-1][c];
    end

    xpm_memory_sdpram #(
        .ADDR_WIDTH_A       (AW),
        .ADDR_WIDTH_B       (AW),
        .AUTO_SLEEP_TIME    (0),
        .BYTE_WRITE_WIDTH_A (W),               
        .CLOCKING_MODE      ("common_clock"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_PRIMITIVE   ("auto"),
        .MEMORY_SIZE        (W * DEPTH),       
        .MESSAGE_CONTROL    (0),
        .READ_DATA_WIDTH_B  (W),
        .READ_LATENCY_B     (RD_LAT),
        .READ_RESET_VALUE_B ("0"),
        .WAKEUP_TIME        ("disable_sleep"),
        .WRITE_DATA_WIDTH_A (W)
    ) acc_ram (
        .clka(clk), .ena(1'b1), .wea(valid_d[RD_LAT-1]),
        .addra(addr_d[RD_LAT-1]), .dina(wdata),
        .clkb(clk), .enb(rd_port_en), .addrb(rd_port_addr), .doutb(old_row),
        .regceb(1'b1), .rstb(1'b0), .sleep(1'b0),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0),
        .sbiterrb(), .dbiterrb()
    );
    assign rd_data  = old_row;
    assign rd_valid = rdv_d[RD_LAT-1];
endmodule
