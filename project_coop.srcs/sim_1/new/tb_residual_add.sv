`timescale 1ns / 1ps

module tb_residual_add;

    localparam int N = 8;
    localparam int CYCLES = 3000;
    localparam int MAX_REPORT = 8;

    logic clk = 0;
    logic rst_n;
    logic in_valid;
    logic res_en;
    logic out_valid;
    logic signed [N-1:0][7:0] res_in, y_in, y_out, expected;
    logic [15:0] res_scale, y_scale;
    logic [4:0] shift;
    logic valid_expected;
    int errors = 0;
    int checks = 0;

    always #5 clk = ~clk;

    residual_add #(.N(N)) dut (.*);

    function automatic logic signed [7:0] model(int y, int x, int ys, int xs, int sh, bit en);
        longint s;
        if (!en) return 8'(y);
        s = longint'(x) * xs + longint'(y) * ys;
        s = (s + ((sh == 0) ? 0 : (longint'(1) <<< (sh - 1)))) >>> sh;
        if (s > 127) return 8'sd127;
        if (s < -128) return -8'sd128;
        return 8'(s);
    endfunction

    task automatic apply(bit en, int sh, int ys, int xs, bit random_lanes, int yv, int xv);
        @(negedge clk);
        in_valid = $urandom_range(0, 1);
        valid_expected = in_valid;
        res_en = en;
        shift = 5'(sh);
        y_scale = 16'(ys);
        res_scale = 16'(xs);
        for (int i = 0; i < N; i++) begin
            y_in[i] = random_lanes ? 8'($urandom) : 8'(yv);
            res_in[i] = random_lanes ? 8'($urandom) : 8'(xv);
            expected[i] = model($signed(y_in[i]), $signed(res_in[i]), ys, xs, sh, en);
        end
        @(posedge clk);
        #1;
        for (int i = 0; i < N; i++) begin
            checks++;
            if (y_out[i] !== expected[i]) begin
                if (errors < MAX_REPORT)
                    $display("  lane %0d y=%0d x=%0d y_scale=%0d res_scale=%0d shift=%0d res_en=%0b: got %0d, expected %0d",
                             i, $signed(y_in[i]), $signed(res_in[i]), ys, xs, sh, en, $signed(y_out[i]), $signed(expected[i]));
                errors++;
            end
        end
        if (out_valid !== valid_expected) begin
            if (errors < MAX_REPORT) $display("  out_valid %b, expected %b", out_valid, valid_expected);
            errors++;
        end
    endtask

    initial begin
        $display("tb_residual_add: N=%0d", N);
        rst_n = 0;
        in_valid = 0;
        res_en = 0;
        res_in = '0;
        y_in = '0;
        res_scale = '0;
        y_scale = '0;
        shift = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;

        apply(1, 16, 54613, 21845, 0, 40, -25);
        apply(1, 1, 2, 2, 0, 127, 127);
        apply(1, 1, 2, 2, 0, -128, -128);
        apply(1, 0, 1, 1, 0, 100, 100);
        apply(0, 16, 0, 0, 0, -77, 50);
        repeat (CYCLES)
            apply(($urandom_range(0, 4) != 0), $urandom_range(0, 20),
                  $urandom_range(0, 65535) >> $urandom_range(0, 8),
                  $urandom_range(0, 65535) >> $urandom_range(0, 8), 1, 0, 0);

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d checks)", checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
