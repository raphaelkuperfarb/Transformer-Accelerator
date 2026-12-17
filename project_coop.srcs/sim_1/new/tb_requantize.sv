`timescale 1ns / 1ps

module tb_requantize;

    localparam int N = 4;
    localparam int MAX_REPORT = 8;

    logic clk = 0;
    logic rst_n;
    logic rd_valid;
    logic signed [N-1:0][31:0] data_in, scales, bias;
    logic signed [N-1:0][5:0] scales_shift;
    logic relu;
    logic signed [N-1:0][7:0] data_out;
    logic rd_valid_out;

    logic signed [N-1:0][7:0] expected;
    int phase_errors, phase_checks;
    int total_errors = 0;
    int valid_out_errors = 0;

    always #5 clk = ~clk;

    requantize #(.N(N)) dut (.*);

    function automatic logic signed [7:0] model(logic signed [31:0] d, logic signed [31:0] s,
                                                logic signed [31:0] b, logic [5:0] sh, logic r);
        longint prod, rnd, v;
        prod = (longint'(d) + longint'(b)) * longint'(s);
        rnd = (sh == 0) ? 0 : (longint'(1) <<< (sh - 1));
        v = (prod + rnd) >>> sh;
        if (v < 0 && r) return 8'sd0;
        if (v > 127) return 8'sd127;
        if (v < -128) return -8'sd128;
        return 8'(v);
    endfunction

    task automatic apply(int dmax, int smin, int smax, int shmin, int shmax, logic r, logic v);
        @(negedge clk);
        rd_valid = 1'b0;
        for (int i = 0; i < N; i++) bias[i] = $signed($urandom_range(0, 2*1024)) - 1024;
        @(negedge clk);
        relu = r;
        rd_valid = v;
        for (int i = 0; i < N; i++) begin
            data_in[i] = $signed($urandom_range(0, 2*dmax)) - dmax;
            scales[i] = $urandom_range(smin, smax);
            scales_shift[i] = $urandom_range(shmin, shmax);
        end
        if (v) for (int i = 0; i < N; i++) expected[i] = model(data_in[i], scales[i], bias[i], scales_shift[i], r);
        @(posedge clk);
        #1;
        for (int i = 0; i < N; i++) begin
            phase_checks++;
            if (data_out[i] !== expected[i]) begin
                if (phase_errors < MAX_REPORT)
                    $display("    lane %0d: data=%0d bias=%0d scale=%0d shift=%0d relu=%0b -> got %0d, expected %0d",
                             i, data_in[i], bias[i], scales[i], scales_shift[i], r, data_out[i], expected[i]);
                phase_errors++;
            end
        end
        if (rd_valid_out !== v) valid_out_errors++;
    endtask

    task automatic begin_phase(string name);
        phase_errors = 0;
        phase_checks = 0;
        $display("\n--- %s ---", name);
    endtask

    task automatic end_phase(string name);
        if (phase_errors == 0) $display("  [%s] PASS: %0d/%0d", name, phase_checks, phase_checks);
        else                   $display("  [%s] FAIL: %0d/%0d wrong", name, phase_errors, phase_checks);
        total_errors += phase_errors;
    endtask

    initial begin
        $display("tb_requantize: N=%0d", N);
        rst_n = 0;
        rd_valid = 0;
        relu = 0;
        data_in = '0; scales = '0; bias = '0; scales_shift = '0;
        expected = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;

        begin_phase("in_range");
        repeat (300) apply(20000, 1, 4096, 8, 16, 1'($urandom_range(0, 1)), 1'b1);
        end_phase("in_range");

        begin_phase("saturate");
        repeat (200) apply(2000000, 1000, 100000, 0, 8, 1'b0, 1'b1);
        end_phase("saturate");

        begin_phase("relu");
        repeat (200) apply(2000000, 1000, 100000, 4, 12, 1'b1, 1'b1);
        end_phase("relu");

        begin_phase("shift_0_to_31");
        repeat (300) apply(1000000, 1, 1 << 20, 0, 31, 1'($urandom_range(0, 1)), 1'b1);
        end_phase("shift_0_to_31");

        begin_phase("hold_when_not_valid");
        repeat (200) apply(20000, 1, 4096, 8, 16, 1'b0, 1'($urandom_range(0, 1)));
        end_phase("hold_when_not_valid");

        begin_phase("shift_32_to_63");
        repeat (200) apply(1000000, 1 << 20, 1 << 30, 32, 63, 1'b0, 1'b1);
        end_phase("shift_32_to_63");

        if (valid_out_errors == 0) $display("\n  [rd_valid_out] PASS: follows rd_valid by 1 cycle");
        else $display("\n  [rd_valid_out] FAIL: wrong on %0d cycles (expected rd_valid delayed 1 cycle)", valid_out_errors);
        total_errors += valid_out_errors;

        $display("\n==============================================");
        if (total_errors == 0) $display(" ALL TESTS PASSED");
        else                   $display(" TESTS FAILED: %0d total errors", total_errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
