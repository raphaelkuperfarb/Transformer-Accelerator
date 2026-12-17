`timescale 1ns / 1ps

module gelu_table #(
    parameter int N = 32,
    parameter int TABLES = 2
)(
    input  logic clk,
    input  logic wr_valid,
    input  logic [$clog2(TABLES * 256)-1:0] wr_addr,
    input  logic signed [7:0] wr_data,
    input  logic [$clog2(TABLES * 256)-1:0] rd_addr [N-1:0],
    output logic signed [7:0] rd_data [N-1:0]
    );

    for (genvar i = 0; i < N; i = i+1) begin : g_lane
        (* ram_style = "distributed" *) logic signed [7:0] table_ram [TABLES * 256];

        always @(posedge clk) begin
            if (wr_valid) begin
                table_ram[wr_addr] <= wr_data;
            end
        end

        assign rd_data[i] = table_ram[rd_addr[i]];
    end
endmodule
