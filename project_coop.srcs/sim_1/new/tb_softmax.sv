`timescale 1ns / 1ps

module tb_softmax;

    localparam int N = 8;
    localparam int RD_LAT = 1;
    localparam int DEPTH = 1024;
    localparam int MAX_ROW_TILES = 8;
    localparam int MAX_COLS = N * MAX_ROW_TILES;
    localparam int MAX_ROWS = 64;
    localparam int AW = $clog2(DEPTH);
    localparam int SUM_W = 16 + $clog2(N * MAX_ROW_TILES);
    localparam real SCALE = 0.0625;
    localparam int MAX_REPORT = 8;

    logic clk = 0;
    logic rst_n;
    logic causal;
    logic [AW-1:0] rows, cols, base_addr;
    logic wr_valid, rd_valid, rd_en, start, done;
    logic signed [N-1:0][7:0] wdata, rdata;
    logic [AW-1:0] raddr, waddr;

    always #5 clk = ~clk;

    softmax #(.N(N), .RD_LAT(RD_LAT), .DEPTH(DEPTH), .MAX_ROW_TILES(MAX_ROW_TILES)) dut (.*);

    logic signed [N-1:0][7:0] mem [DEPTH];

    always @(posedge clk) begin
        rd_valid <= rd_en;
        if (rd_en) rdata <= mem[raddr];
        if (wr_valid) mem[waddr] <= wdata;
    end

    logic [15:0] exp_rom [256];
    logic [15:0] inv_rom [256];
    initial begin
        $readmemh("exp_tables.mem", exp_rom);
        $readmemh("inverse_tables.mem", inv_rom);
    end

    int x [MAX_ROWS][MAX_COLS];
    int expq [MAX_ROWS][MAX_COLS];
    int total_errors = 0;
    real worst_dev = 0.0;

    function automatic int last_col_of(int r, int ncols, bit c);
        return (c && r < ncols) ? r : ncols - 1;
    endfunction

    function automatic int gen_value(int mode, int r, int j, int ncols);
        case (mode)
            0: return int'($urandom_range(0, 255)) - 128;
            1: return 5;
            2: return (j == (r * 7) % ncols) ? 100 : -50;
            3: return int'($urandom_range(0, 32)) - 16;
            default: return (j * 255) / (ncols - 1) - 128;
        endcase
    endfunction

    task automatic model_row(int r, int ncols, bit c, int chunks, output real dev);
        int lc, mx, lead, idx, inv, sh, e, q;
        longint sum, scaled;
        real ideal_sum, ideal;
        lc = last_col_of(r, ncols, c);
        mx = -128;
        for (int j = 0; j <= lc; j++) if (x[r][j] > mx) mx = x[r][j];
        sum = 0;
        ideal_sum = 0.0;
        for (int j = 0; j <= lc; j++) begin
            sum += exp_rom[(mx - x[r][j]) & 255];
            ideal_sum += $exp(SCALE * (x[r][j] - mx));
        end
        lead = 0;
        for (int i = 0; i < SUM_W; i++) if (sum[i]) lead = i;
        idx = ((sum << 8) >> lead) & 255;
        inv = inv_rom[idx];
        sh = lead;
        dev = 0.0;
        for (int j = 0; j < chunks * N; j++) begin
            if (j > lc) begin
                expq[r][j] = 0;
            end else begin
                e = exp_rom[(mx - x[r][j]) & 255];
                scaled = (longint'(e) * inv + (longint'(1) << (sh - 1))) >> sh;
                q = (scaled > 255) ? 255 : int'(scaled);
                expq[r][j] = q;
                ideal = 256.0 * $exp(SCALE * (x[r][j] - mx)) / ideal_sum;
                if (ideal > 255.0) ideal = 255.0;
                if ((q - ideal) > dev) dev = q - ideal;
                if ((ideal - q) > dev) dev = ideal - q;
            end
        end
    endtask

    task automatic run_case(string name, int nrows, int ncols, bit c, int base, int mode);
        int chunks, errs, t, lo, hi, got;
        real dev, case_dev;
        logic signed [N-1:0][7:0] sentinel;
        chunks = (ncols + N - 1) / N;
        errs = 0;
        case_dev = 0.0;
        lo = base - 1;
        hi = base + chunks * nrows;
        for (int l = 0; l < N; l++) sentinel[l] = 8'h5A;

        for (int r = 0; r < nrows; r++)
            for (int j = 0; j < chunks * N; j++)
                x[r][j] = (j < ncols) ? gen_value(mode, r, j, ncols) : 127;

        for (int tl = 0; tl < chunks; tl++)
            for (int r = 0; r < nrows; r++)
                for (int l = 0; l < N; l++)
                    mem[base + tl * nrows + r][l] = 8'(x[r][tl * N + l]);
        if (lo >= 0) mem[lo] = sentinel;
        if (hi < DEPTH) mem[hi] = sentinel;

        for (int r = 0; r < nrows; r++) begin
            model_row(r, ncols, c, chunks, dev);
            if (dev > case_dev) case_dev = dev;
        end

        @(negedge clk);
        rows = AW'(nrows);
        cols = AW'(ncols);
        causal = c;
        base_addr = AW'(base);
        start = 1;
        @(negedge clk);
        start = 0;

        t = 0;
        while (!done && t < 100000) begin
            @(negedge clk);
            t++;
        end
        if (!done) begin
            $display("  [%s] TIMEOUT waiting for done", name);
            errs++;
        end
        repeat (2) @(negedge clk);

        for (int r = 0; r < nrows; r++)
            for (int tl = 0; tl < chunks; tl++)
                for (int l = 0; l < N; l++) begin
                    got = int'(mem[base + tl * nrows + r][l]);
                    if (got !== expq[r][tl * N + l]) begin
                        if (errs < MAX_REPORT)
                            $display("  [%s] MISMATCH row %0d col %0d: got %0d, expected %0d",
                                     name, r, tl * N + l, got, expq[r][tl * N + l]);
                        errs++;
                    end
                end
        if (lo >= 0 && mem[lo] !== sentinel) begin
            $display("  [%s] word below the matrix was overwritten", name);
            errs++;
        end
        if (hi < DEPTH && mem[hi] !== sentinel) begin
            $display("  [%s] word above the matrix was overwritten", name);
            errs++;
        end

        if (errs == 0) $display("  [%s] PASS  rows=%0d cols=%0d causal=%0d  worst error vs real softmax = %.2f LSB",
                                name, nrows, ncols, c, case_dev);
        else           $display("  [%s] FAIL: %0d errors", name, errs);
        if (case_dev > worst_dev) worst_dev = case_dev;
        total_errors += errs;
    endtask

    initial begin
        rst_n = 0;
        start = 0;
        causal = 0;
        rows = '0;
        cols = '0;
        base_addr = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);

        $display("tb_softmax: N=%0d, MAX_ROW_TILES=%0d", N, MAX_ROW_TILES);
        run_case("random",        4,  N,            0, 0,   0);
        run_case("partial_chunk", 5,  2*N + 5,      0, 40,  0);
        run_case("uniform",       3,  2*N,          0, 100, 1);
        run_case("spike",         6,  3*N,          0, 200, 2);
        run_case("small_range",   8,  4*N - 3,      0, 300, 3);
        run_case("ramp",          2,  MAX_COLS,     0, 500, 4);
        run_case("causal_square", 20, 20,           1, 600, 0);
        run_case("causal_wide",   10, MAX_COLS - 1, 1, 700, 3);
        run_case("max_width",     2,  MAX_COLS,     0, 900, 0);

        $display("\n==============================================");
        if (total_errors == 0) $display(" ALL TESTS PASSED  (worst error vs real softmax: %.2f LSB)", worst_dev);
        else                   $display(" TESTS FAILED: %0d total errors", total_errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
