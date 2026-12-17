`timescale 1ns / 1ps

module tb_output_deskew;

    localparam int N = 8;
    localparam int CYCLES = 100;
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic signed [N-1:0][31:0] y_in, y_out;

    logic signed [N-1:0][31:0] hist [CYCLES];
    int errors = 0;
    int checks = 0;

    always #5 clk = ~clk;

    output_deskew #(.N(N)) dut (.*);

    initial begin
        $display("tb_output_deskew: N=%0d", N);
        for (int t = 0; t < CYCLES; t++) begin
            @(negedge clk);
            for (int i = 0; i < N; i++) y_in[i] = $urandom;
            hist[t] = y_in;
            #1;
            for (int i = 0; i < N; i++) begin
                automatic int d = N - 1 - i;
                if (t - d >= 0) begin
                    checks++;
                    if (y_out[i] !== hist[t-d][i]) begin
                        if (errors < MAX_REPORT)
                            $display("  lane %0d @ cycle %0d: got %0d, expected %0d (delay %0d)", i, t, $signed(y_out[i]), $signed(hist[t-d][i]), d);
                        errors++;
                    end
                end
            end
        end

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d checks)", checks);
        else             $display(" TESTS FAILED: %0d of %0d checks", errors, checks);
        $display("==============================================\n");
        $finish;
    end

endmodule
