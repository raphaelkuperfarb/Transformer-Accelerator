`timescale 1ns / 1ps

module tb_array;

    localparam int N          = 32;
    localparam int NUM_VEC    = 16;
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic ld_en = 0;
    logic transpose = 0;
    logic uns = 0;
    logic sw = 0;
    logic [N-1:0] sw_rows;
    logic signed [N-1:0][7:0]  weights_in;
    logic signed [N-1:0][7:0]  acts_raw;
    logic signed [N-1:0][7:0]  acts_skewed;
    logic signed [N-1:0][31:0] results;

    always #5 clk = ~clk;

    acts_setup #(.N(N)) u_skew (
        .clk      (clk),
        .rst_n    (1'b1),
        .acts_in  (acts_raw),
        .acts_out (acts_skewed),
        .sw_in    (sw),
        .sw_out   (sw_rows)
    );

    array #(.N(N)) dut (
        .clk               (clk),
        .switch_weights_in (sw_rows),
        .weights_in        (weights_in),
        .acts_in           (acts_skewed),
        .ld_en             (ld_en),
        .transpose         (transpose),
        .uns               (uns),
        .results           (results)
    );

    logic signed [7:0] reg1 [N][N];
    logic signed [7:0] reg2 [N][N];
    for (genvar r = 0; r < N; r++) begin : g_peek_r
        for (genvar c = 0; c < N; c++) begin : g_peek_c
            assign reg1[r][c] = dut.row[r].column[c].pe.weight_reg1;
            assign reg2[r][c] = dut.row[r].column[c].pe.weight_reg2;
        end
    end

    logic signed [7:0] W [2][N][N];
    logic signed [7:0] A [NUM_VEC][N];
    int total_errors = 0;

    function automatic logic signed [31:0] expected(int m, int k, int c);
        logic signed [31:0] acc = 0;
        for (int r = 0; r < N; r++) acc += 32'(W[m][r][c]) * (uns ? 32'(unsigned'(A[k][r])) : 32'(A[k][r]));
        return acc;
    endfunction

    task automatic init_inputs();
        ld_en      = 0;
        transpose  = 0;
        sw         = 0;
        weights_in = '0;
        acts_raw   = '0;
        repeat (2 * N + 4) @(negedge clk);
    endtask

    task automatic set_sw(bit s);
        sw = s;
        repeat (2 * N + 4) @(negedge clk);
    endtask

    task automatic drive_load_word(int m, bit t, int i);
        if (t) for (int r = 0; r < N; r++) weights_in[r] = W[m][r][N-1-i];
        else   for (int c = 0; c < N; c++) weights_in[c] = W[m][N-1-i][c];
    endtask

    task automatic load_weight_matrix(int m, bit t);
        transpose = t;
        ld_en = 1;
        for (int i = 0; i < N; i++) begin
            drive_load_word(m, t, i);
            @(negedge clk);
        end
        ld_en = 0;
        weights_in = '0;
    endtask

    task automatic check_loaded_weights(string name, int m, bit into_reg1);
        int errs = 0;
        logic signed [7:0] got;
        for (int r = 0; r < N; r++)
            for (int c = 0; c < N; c++) begin
                got = into_reg1 ? reg1[r][c] : reg2[r][c];
                if (got !== W[m][r][c]) begin
                    if (errs < MAX_REPORT)
                        $display("  [%s] WEIGHT MISMATCH PE[%0d][%0d] reg%0d: got %0d, expected %0d",
                                 name, r, c, into_reg1 ? 1 : 2, got, W[m][r][c]);
                    errs++;
                end
            end
        if (errs == 0) $display("  [%s] weights loaded correctly into reg%0d", name, into_reg1 ? 1 : 2);
        else           $display("  [%s] %0d weight mismatches", name, errs);
        total_errors += errs;
    endtask

    task automatic stream_and_check(string name, int m, bit load_next, int next_m, bit next_t);
        int errs = 0, checks = 0;
        for (int j = 0; j < NUM_VEC + 2*N + 1; j++) begin
            for (int c = 0; c < N; c++) begin
                int k = j - N - c;
                if (k >= 0 && k < NUM_VEC) begin
                    logic signed [31:0] exp_v = expected(m, k, c);
                    checks++;
                    if (results[c] !== exp_v) begin
                        if (errs < MAX_REPORT)
                            $display("  [%s] MISMATCH vec %0d col %0d @ %0t: got %0d, expected %0d",
                                     name, k, c, $time, results[c], exp_v);
                        errs++;
                    end
                end
            end
            for (int r = 0; r < N; r++) acts_raw[r] = (j < NUM_VEC) ? A[j][r] : 8'sd0;
            if (load_next && j < N) begin
                transpose = next_t;
                ld_en = 1;
                drive_load_word(next_m, next_t, j);
            end else begin
                ld_en = 0;
                weights_in = '0;
            end
            @(negedge clk);
        end
        ld_en = 0;
        weights_in = '0;
        if (errs == 0) $display("  [%s] PASS: %0d/%0d outputs correct", name, checks, checks);
        else           $display("  [%s] FAIL: %0d/%0d outputs wrong", name, errs, checks);
        total_errors += errs;
    endtask

    task automatic run_test(string name, bit t, bit into_reg1);
        $display("\n--- %s (transpose=%0d, reg%0d) ---", name, t, into_reg1 ? 1 : 2);
        set_sw(into_reg1);
        load_weight_matrix(0, t);
        check_loaded_weights(name, 0, into_reg1);
        set_sw(!into_reg1);
        stream_and_check(name, 0, 0, 0, 0);
    endtask

    task automatic run_all_modes(string name);
        run_test(name, 0, 1);
        run_test(name, 1, 0);
    endtask

    initial begin
        $display("tb_array: N=%0d, %0d vectors per test", N, NUM_VEC);

        init_inputs();

        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = (r == c) ? 8'sd1 : 8'sd0;
        foreach (A[k, r]) A[k][r] = 8'(k * N + r + 1);
        run_all_modes("identity");

        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = 8'(r * N + c + 1);
        foreach (A[k, r]) A[k][r] = 8'($urandom_range(0, 9));
        run_all_modes("small_positive");

        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = ((r + c) % 2) ? 8'sh80 : 8'sh7F;
        foreach (A[k, r]) A[k][r] = (k % 2) ? 8'sh80 : 8'sh7F;
        run_all_modes("signed_extremes");

        repeat (2) begin
            for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = 8'($urandom);
            foreach (A[k, r]) A[k][r] = 8'($urandom);
            run_test("random", $urandom_range(0, 1), $urandom_range(0, 1));
        end

        uns = 1;
        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = ((r + c) % 2) ? 8'sh80 : 8'sh7F;
        foreach (A[k, r]) A[k][r] = (k % 2) ? 8'shFF : 8'sh80;
        run_all_modes("unsigned_extremes");
        repeat (2) begin
            for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = 8'($urandom);
            foreach (A[k, r]) A[k][r] = 8'($urandom);
            run_test("unsigned_random", $urandom_range(0, 1), $urandom_range(0, 1));
        end
        uns = 0;

        $display("\n--- ping_pong ---");
        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[0][r][c] = 8'($urandom);
        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) W[1][r][c] = 8'($urandom);
        foreach (A[k, r]) A[k][r] = 8'($urandom);
        set_sw(1);
        load_weight_matrix(0, 0);
        check_loaded_weights("ping_pong W0", 0, 1);
        set_sw(0);
        stream_and_check("ping_pong W0 while loading W1", 0, 1, 1, 1);
        check_loaded_weights("ping_pong W1", 1, 0);
        check_loaded_weights("ping_pong W0 kept", 0, 1);
        set_sw(1);
        stream_and_check("ping_pong W1", 1, 0, 0, 0);

        $display("\n==============================================");
        if (total_errors == 0) $display(" ALL TESTS PASSED");
        else                   $display(" TESTS FAILED: %0d total errors", total_errors);
        $display("==============================================\n");
        $finish;
    end

    initial begin
        #1ms;
        $display("TIMEOUT");
        $finish;
    end

endmodule
