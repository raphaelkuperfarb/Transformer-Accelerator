`timescale 1ns / 1ps

module tb_acts_setup;

    localparam int N = 8;
    localparam int CYCLES = 100;
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic rst_n = 1;
    logic signed [N-1:0][7:0] acts_in, acts_out;
    logic sw_in;
    logic [N-1:0] sw_out;

    logic signed [N-1:0][7:0] act_hist [CYCLES];
    logic sw_hist [CYCLES];
    int errors = 0;
    int checks = 0;

    always #5 clk = ~clk;

    acts_setup #(.N(N)) dut (.*);

    initial begin
        $display("tb_acts_setup: N=%0d", N);
        for (int t = 0; t < CYCLES; t++) begin
            @(negedge clk);
            for (int i = 0; i < N; i++) acts_in[i] = 8'($urandom);
            sw_in = $urandom_range(0, 1);
            act_hist[t] = acts_in;
            sw_hist[t] = sw_in;
            #1;
            for (int i = 0; i < N; i++) begin
                if (t - i >= 0) begin
                    checks += 2;
                    if (acts_out[i] !== act_hist[t-i][i]) begin
                        if (errors < MAX_REPORT)
                            $display("  acts lane %0d @ cycle %0d: got %0d, expected %0d", i, t, $signed(acts_out[i]), $signed(act_hist[t-i][i]));
                        errors++;
                    end
                    if (sw_out[i] !== sw_hist[t-i]) begin
                        if (errors < MAX_REPORT)
                            $display("  sw lane %0d @ cycle %0d: got %b, expected %b", i, t, sw_out[i], sw_hist[t-i]);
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
