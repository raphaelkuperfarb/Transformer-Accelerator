`timescale 1ns / 1ps

module tb_layernorm;

    localparam int N = 8;
    localparam int RD_LAT = 1;
    localparam int DEPTH = 1024;
    localparam int PARAM_DEPTH = 64;
    localparam int MAX_ROW_TILES = 8;
    localparam int MAX_COLS = N * MAX_ROW_TILES;
    localparam int MAX_ROWS = 32;
    localparam int AW = $clog2(DEPTH);
    localparam int PW = $clog2(PARAM_DEPTH);
    localparam int GB_FRAC = 8;
    localparam int EPS = 1;
    localparam int MAX_REPORT = 8;

    logic clk = 0;
    logic rst_n;
    logic [AW-1:0] rows, cols, base_addr, out_base;
    logic [PW-1:0] param_base;
    logic wr_valid, rd_valid, rd_en, start, done;
    logic signed [N-1:0][7:0] wdata, rdata;
    logic [AW-1:0] raddr, waddr;
    logic param_rd_en, param_rd_valid;
    logic [PW-1:0] param_addr;
    logic signed [N-1:0][15:0] gamma, beta;

    always #5 clk = ~clk;

    layernorm #(.N(N), .RD_LAT(RD_LAT), .DEPTH(DEPTH), .PARAM_DEPTH(PARAM_DEPTH),
                .MAX_ROW_TILES(MAX_ROW_TILES), .GB_FRAC(GB_FRAC), .EPS(EPS)) dut (.*);

    logic signed [N-1:0][7:0] mem [DEPTH];
    logic signed [N-1:0][15:0] pmem_g [PARAM_DEPTH];
    logic signed [N-1:0][15:0] pmem_b [PARAM_DEPTH];

    always @(posedge clk) begin
        rd_valid <= rd_en;
        if (rd_en) rdata <= mem[raddr];
        if (wr_valid) mem[waddr] <= wdata;
        param_rd_valid <= param_rd_en;
        if (param_rd_en) begin
            gamma <= pmem_g[param_addr];
            beta <= pmem_b[param_addr];
        end
    end

    logic [15:0] rs_rom [512];
    initial $readmemh("rsqrt_tables.mem", rs_rom);

    int x [MAX_ROWS][MAX_COLS];
    int g [MAX_COLS];
    int b [MAX_COLS];
    int expq [MAX_ROWS][MAX_COLS];
    int total_errors = 0;
    real worst_dev = 0.0;

    function automatic int gen_x(int mode, int r, int j);
        case (mode)
            0: return int'($urandom_range(0, 255)) - 128;
            1: return int'($urandom_range(0, 20)) - 10;
            2: return 37;
            3: return (j % 2) ? 127 : -128;
            default: return (r * 7 + j * 13) % 256 - 128;
        endcase
    endfunction

    task automatic model_row(int r, int n, int chunks, output real dev);
        longint sx, sx2, v, zp, z, y;
        int lead, k, m, t, sh, q;
        real mu, var_e, ideal;
        sx = 0;
        sx2 = 0;
        for (int j = 0; j < n; j++) begin
            sx += x[r][j];
            sx2 += x[r][j] * x[r][j];
        end
        v = n * sx2 - sx * sx + EPS;
        lead = 0;
        for (int i = 0; i < 63; i++) if (v[i]) lead = i;
        k = lead >> 1;
        if (2 * k >= 7) m = int'((v >> (2 * k - 7)) & 511);
        else            m = int'((v << (7 - 2 * k)) & 511);
        t = rs_rom[m];
        sh = k + 15;
        mu = real'(sx) / n;
        var_e = real'(v) / (real'(n) * n);
        dev = 0.0;
        for (int j = 0; j < chunks * N; j++) begin
            if (j >= n) begin
                expq[r][j] = 0;
            end else begin
                zp = longint'(n * x[r][j] - sx) * t;
                z = (zp + (longint'(1) <<< (sh - 9))) >>> (sh - 8);
                y = z * g[j] + (longint'(b[j]) <<< 8);
                y = (y + (longint'(1) <<< 15)) >>> 16;
                q = (y > 127) ? 127 : (y < -128) ? -128 : int'(y);
                expq[r][j] = q;
                ideal = (x[r][j] - mu) / $sqrt(var_e) * (g[j] / 256.0) + b[j] / 256.0;
                if (ideal > 127.0) ideal = 127.0;
                if (ideal < -128.0) ideal = -128.0;
                if ((q - ideal) > dev) dev = q - ideal;
                if ((ideal - q) > dev) dev = ideal - q;
            end
        end
    endtask

    task automatic run_case(string name, int nrows, int ncols, int base, int obase, int pbase, int mode, int gmax);
        int chunks, errs, t, lo, hi, got;
        real dev, case_dev;
        logic signed [N-1:0][7:0] sentinel;
        chunks = (ncols + N - 1) / N;
        errs = 0;
        case_dev = 0.0;
        lo = obase - 1;
        hi = obase + chunks * nrows;
        for (int l = 0; l < N; l++) sentinel[l] = 8'h5A;

        for (int j = 0; j < chunks * N; j++) begin
            g[j] = (j < ncols) ? int'($urandom_range(0, 2 * gmax)) - gmax : 16'h7FFF;
            b[j] = (j < ncols) ? int'($urandom_range(0, 2 * 2560)) - 2560 : 16'h7FFF;
        end
        for (int tl = 0; tl < chunks; tl++)
            for (int l = 0; l < N; l++) begin
                pmem_g[pbase + tl][l] = 16'(g[tl * N + l]);
                pmem_b[pbase + tl][l] = 16'(b[tl * N + l]);
            end

        for (int r = 0; r < nrows; r++)
            for (int j = 0; j < chunks * N; j++)
                x[r][j] = (j < ncols) ? gen_x(mode, r, j) : 127;
        for (int tl = 0; tl < chunks; tl++)
            for (int r = 0; r < nrows; r++)
                for (int l = 0; l < N; l++)
                    mem[base + tl * nrows + r][l] = 8'(x[r][tl * N + l]);
        if (lo >= 0) mem[lo] = sentinel;
        if (hi < DEPTH) mem[hi] = sentinel;

        for (int r = 0; r < nrows; r++) begin
            model_row(r, ncols, chunks, dev);
            if (dev > case_dev) case_dev = dev;
        end

        @(negedge clk);
        rows = AW'(nrows);
        cols = AW'(ncols);
        base_addr = AW'(base);
        out_base = AW'(obase);
        param_base = PW'(pbase);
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
                    got = $signed(mem[obase + tl * nrows + r][l]);
                    if (got !== expq[r][tl * N + l]) begin
                        if (errs < MAX_REPORT)
                            $display("  [%s] MISMATCH row %0d col %0d: got %0d, expected %0d",
                                     name, r, tl * N + l, got, expq[r][tl * N + l]);
                        errs++;
                    end
                    if (obase != base && $signed(mem[base + tl * nrows + r][l]) !== 8'(x[r][tl * N + l])) begin
                        if (errs < MAX_REPORT)
                            $display("  [%s] INPUT CHANGED row %0d col %0d: got %0d, expected %0d",
                                     name, r, tl * N + l, $signed(mem[base + tl * nrows + r][l]), x[r][tl * N + l]);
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

        if (errs == 0) $display("  [%s] PASS  rows=%0d cols=%0d  worst error vs real layernorm = %.2f LSB",
                                name, nrows, ncols, case_dev);
        else           $display("  [%s] FAIL: %0d errors", name, errs);
        if (case_dev > worst_dev) worst_dev = case_dev;
        total_errors += errs;
    endtask

    initial begin
        rst_n = 0;
        start = 0;
        rows = '0;
        cols = '0;
        base_addr = '0;
        out_base = '0;
        param_base = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;
        @(negedge clk);

        $display("tb_layernorm: N=%0d, MAX_ROW_TILES=%0d, GB_FRAC=%0d, EPS=%0d", N, MAX_ROW_TILES, GB_FRAC, EPS);
        run_case("random",        4,  N,            0,   20,  0,  0, 2560);
        run_case("partial_chunk", 5,  2*N + 3,      40,  40,  4,  0, 2560);
        run_case("small_range",   6,  3*N,          100, 160, 8,  1, 2560);
        run_case("constant_row",  3,  2*N,          200, 230, 12, 2, 2560);
        run_case("extremes",      3,  2*N,          300, 300, 16, 3, 2560);
        run_case("saturating",    4,  2*N,          400, 450, 20, 0, 32767);
        run_case("max_width",     2,  MAX_COLS,     500, 540, 24, 0, 2560);
        run_case("many_rows",     MAX_ROWS, MAX_COLS - 5, 600, 600, 40, 4, 2560);

        $display("\n==============================================");
        if (total_errors == 0) $display(" ALL TESTS PASSED  (worst error vs real layernorm: %.2f LSB)", worst_dev);
        else                   $display(" TESTS FAILED: %0d total errors", total_errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
