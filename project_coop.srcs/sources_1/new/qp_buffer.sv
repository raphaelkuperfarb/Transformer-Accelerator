`timescale 1ns / 1ps

module qp_buffer #(
    parameter int N = 32,
    parameter int DEPTH = 512,
    parameter int RD_LAT = 1
)(
    input  logic clk,
    input  logic rst_n,
    input  logic wr_valid,
    input  logic [$clog2(DEPTH * N * 4)-1:0] wr_addr,
    input  logic [31:0] wr_data,
    input  logic rd_en,
    input  logic [$clog2(DEPTH)-1:0] rd_addr,
    output logic signed [N-1:0][31:0] scales,
    output logic signed [N-1:0][5:0] scales_shift,
    output logic signed [N-1:0][31:0] bias,
    output logic rd_valid
    );

    localparam int AW_B = $clog2(DEPTH);
    localparam int AW_A = $clog2(DEPTH * N);
    logic [RD_LAT-1:0] rdv_d;
    logic [N-1:0][31:0] scale_row;
    logic [N-1:0][31:0] bias_row;
    logic [N-1:0][7:0] shift_row;
    logic [AW_A-1:0] lane_addr;
    logic [1:0] field;

    assign lane_addr = wr_addr[$bits(wr_addr)-1:2];
    assign field = wr_addr[1:0];

    assign rd_valid = rdv_d[RD_LAT-1];

    always @(posedge clk) begin
        if (!rst_n) begin
            rdv_d <= '0;
        end else begin
            rdv_d <= (rdv_d << 1) | rd_en;
        end
    end

    for (genvar i = 0; i < N; i = i+1) begin : g_split
        assign scales[i]       = scale_row[i];
        assign bias[i]         = bias_row[i];
        assign scales_shift[i] = shift_row[i][5:0];
    end

    xpm_memory_sdpram #(
        .ADDR_WIDTH_A       (AW_A),
        .ADDR_WIDTH_B       (AW_B),
        .AUTO_SLEEP_TIME    (0),
        .BYTE_WRITE_WIDTH_A (32),
        .CLOCKING_MODE      ("common_clock"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_PRIMITIVE   ("auto"),
        .MEMORY_SIZE        (N * 32 * DEPTH),
        .MESSAGE_CONTROL    (0),
        .READ_DATA_WIDTH_B  (N * 32),
        .READ_LATENCY_B     (RD_LAT),
        .READ_RESET_VALUE_B ("0"),
        .WAKEUP_TIME        ("disable_sleep"),
        .WRITE_DATA_WIDTH_A (32)
    ) scale_ram (
        .clka(clk), .ena(1'b1), .wea(wr_valid && field == 2'd0),
        .addra(lane_addr), .dina(wr_data),
        .clkb(clk), .enb(rd_en), .addrb(rd_addr), .doutb(scale_row),
        .regceb(1'b1), .rstb(1'b0), .sleep(1'b0),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0),
        .sbiterrb(), .dbiterrb()
    );

    xpm_memory_sdpram #(
        .ADDR_WIDTH_A       (AW_A),
        .ADDR_WIDTH_B       (AW_B),
        .AUTO_SLEEP_TIME    (0),
        .BYTE_WRITE_WIDTH_A (32),
        .CLOCKING_MODE      ("common_clock"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_PRIMITIVE   ("auto"),
        .MEMORY_SIZE        (N * 32 * DEPTH),
        .MESSAGE_CONTROL    (0),
        .READ_DATA_WIDTH_B  (N * 32),
        .READ_LATENCY_B     (RD_LAT),
        .READ_RESET_VALUE_B ("0"),
        .WAKEUP_TIME        ("disable_sleep"),
        .WRITE_DATA_WIDTH_A (32)
    ) bias_ram (
        .clka(clk), .ena(1'b1), .wea(wr_valid && field == 2'd1),
        .addra(lane_addr), .dina(wr_data),
        .clkb(clk), .enb(rd_en), .addrb(rd_addr), .doutb(bias_row),
        .regceb(1'b1), .rstb(1'b0), .sleep(1'b0),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0),
        .sbiterrb(), .dbiterrb()
    );

    xpm_memory_sdpram #(
        .ADDR_WIDTH_A       (AW_A),
        .ADDR_WIDTH_B       (AW_B),
        .AUTO_SLEEP_TIME    (0),
        .BYTE_WRITE_WIDTH_A (8),
        .CLOCKING_MODE      ("common_clock"),
        .ECC_MODE           ("no_ecc"),
        .MEMORY_PRIMITIVE   ("auto"),
        .MEMORY_SIZE        (N * 8 * DEPTH),
        .MESSAGE_CONTROL    (0),
        .READ_DATA_WIDTH_B  (N * 8),
        .READ_LATENCY_B     (RD_LAT),
        .READ_RESET_VALUE_B ("0"),
        .WAKEUP_TIME        ("disable_sleep"),
        .WRITE_DATA_WIDTH_A (8)
    ) shift_ram (
        .clka(clk), .ena(1'b1), .wea(wr_valid && field == 2'd2),
        .addra(lane_addr), .dina(wr_data[7:0]),
        .clkb(clk), .enb(rd_en), .addrb(rd_addr), .doutb(shift_row),
        .regceb(1'b1), .rstb(1'b0), .sleep(1'b0),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0),
        .sbiterrb(), .dbiterrb()
    );
endmodule
