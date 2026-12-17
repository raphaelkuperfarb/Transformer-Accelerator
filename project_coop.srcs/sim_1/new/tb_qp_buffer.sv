`timescale 1ns / 1ps

module tb_qp_buffer #(parameter int N = 8, parameter int RD_LAT = 1);

    localparam int DEPTH = 32;
    localparam int AW_B = $clog2(DEPTH);
    localparam int AW_A = $clog2(DEPTH * N * 4);
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic rst_n;
    logic wr_valid;
    logic [AW_A-1:0] wr_addr;
    logic [31:0] wr_data;
    logic rd_en;
    logic [AW_B-1:0] rd_addr;
    logic signed [N-1:0][31:0] scales, bias;
    logic signed [N-1:0][5:0] scales_shift;
    logic rd_valid;

    typedef struct {
        int addr;
        logic [N-1:0][127:0] data;
        int issued;
    } rd_t;

    logic [N-1:0][127:0] model [DEPTH];
    rd_t pending [$];
    int cyc = 0;
    int errors = 0;
    int checks = 0;
    bit running = 0;

    always #5 clk = ~clk;
    always @(posedge clk) cyc++;

    qp_buffer #(.N(N), .DEPTH(DEPTH), .RD_LAT(RD_LAT)) dut (.*);

    task automatic err(string msg);
        if (errors < MAX_REPORT) $display("  %s", msg);
        errors++;
    endtask

    always @(negedge clk) if (running) begin
        if (rd_valid === 1'b1) begin
            if (pending.size() == 0) err($sformatf("rd_valid high @ cycle %0d with no read outstanding", cyc));
            else begin
                automatic rd_t r = pending.pop_front();
                checks++;
                if (cyc - r.issued != RD_LAT) err($sformatf("row %0d: rd_valid after %0d cycles, expected %0d", r.addr, cyc - r.issued, RD_LAT));
                for (int i = 0; i < N; i++) begin
                    if (scales[i] !== $signed(r.data[i][31:0]))
                        err($sformatf("row %0d lane %0d: scale %0d, expected %0d", r.addr, i, scales[i], $signed(r.data[i][31:0])));
                    if (bias[i] !== $signed(r.data[i][63:32]))
                        err($sformatf("row %0d lane %0d: bias %0d, expected %0d", r.addr, i, bias[i], $signed(r.data[i][63:32])));
                    if (scales_shift[i] !== $signed(r.data[i][69:64]))
                        err($sformatf("row %0d lane %0d: shift %0d, expected %0d", r.addr, i, scales_shift[i], $signed(r.data[i][69:64])));
                end
            end
        end else if (rd_valid !== 1'b0) begin
            err($sformatf("rd_valid is %b @ cycle %0d", rd_valid, cyc));
        end
    end

    function automatic logic [31:0] rand_field(int f);
        case ($urandom_range(0, 3))
            0: return (f == 2) ? 32'd63 : 32'h7FFF_FFFF;
            1: return (f == 2) ? 32'd0 : 32'h8000_0000;
            default: return $urandom;
        endcase
    endfunction

    task automatic step(bit wr, int row, int lane, int f, bit rd, int ra);
        @(negedge clk);
        wr_valid = wr;
        rd_en = rd;
        rd_addr = AW_B'(ra);
        if (wr) begin
            wr_addr = AW_A'(row * N * 4 + lane * 4 + f);
            wr_data = rand_field(f);
            model[row][lane][f * 32 +: 32] = wr_data;
        end
        if (rd) pending.push_back('{ra, model[ra], cyc});
    endtask

    initial begin
        $display("tb_qp_buffer: N=%0d, DEPTH=%0d, RD_LAT=%0d", N, DEPTH, RD_LAT);
        rst_n = 0;
        wr_valid = 0;
        rd_en = 0;
        wr_addr = '0;
        rd_addr = '0;
        wr_data = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;
        running = 1;

        for (int a = 0; a < DEPTH; a++)
            for (int l = 0; l < N; l++)
                for (int f = 0; f < 4; f++)
                    step(1, a, l, f, 0, 0);
        for (int a = 0; a < DEPTH; a++) step(0, 0, 0, 0, 1, a);

        repeat (3000) begin
            automatic int row = $urandom_range(0, DEPTH - 1);
            automatic int ra = $urandom_range(0, DEPTH - 1);
            automatic bit wr = $urandom_range(0, 1);
            automatic bit rd = $urandom_range(0, 1);
            if (wr && rd && row == ra) ra = (ra + 1) % DEPTH;
            step(wr, row, $urandom_range(0, N - 1), $urandom_range(0, 2), rd, ra);
        end
        step(0, 0, 0, 0, 0, 0);
        repeat (RD_LAT + 3) @(negedge clk);
        if (pending.size() != 0) err($sformatf("%0d reads never returned rd_valid", pending.size()));

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d reads checked, scale/bias/shift per lane)", checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
