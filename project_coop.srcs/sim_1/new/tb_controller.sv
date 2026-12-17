`timescale 1ns / 1ps

module tb_controller #(parameter int N = 4, parameter int RD_LAT = 1);

    localparam int UD = 1024;
    localparam int WD = 1024;
    localparam int AD = 64;
    localparam int AW = $clog2(UD);
    localparam int WAW = $clog2(WD);
    localparam int WWA = $clog2(WD * N / 4);
    localparam int CW = $clog2(AD);
    localparam int TW = 18 - $clog2(N);
    localparam int MAXD = 64;
    localparam int MAXPB = 16;
    localparam int A_BASE = 0;
    localparam int R_BASE = 300;
    localparam int O_BASE = 600;
    localparam int W_BASE = 40;
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic rst_n = 0;
    always #5 clk = ~clk;

    logic start = 0;
    logic [16:0] m_in, k_in, p_in;
    logic res_en_in = 0, transpose_in = 0, relu_in = 0, gelu_en_in = 0;
    logic [1:0] gelu_sel_in = 0;
    logic done, switch_weights, ld_en, accumulate, res_en, transpose, relu, gelu_en;
    logic [1:0] gelu_sel;
    logic w_ren, act_ren, acc_wvalid, acc_ren, rd_sel, res_ren, out_wen;
    logic [WAW-1:0] w_raddr;
    logic [AW-1:0] act_raddr, res_raddr, out_waddr;
    logic [CW-1:0] acc_waddr, acc_raddr;
    logic [TW-1:0] p_idx;

    controller #(.N(N), .RD_LAT(RD_LAT), .CHAIN_LAT(3), .UBUF_DEPTH(UD), .WBUF_DEPTH(WD), .ACC_DEPTH(AD)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .m(m_in), .k(k_in), .p(p_in),
        .acts_baddr(AW'(A_BASE)), .w_baddr(WAW'(W_BASE)), .out_baddr(AW'(O_BASE)), .res_baddr(AW'(R_BASE)),
        .res_en_in(res_en_in), .transpose_in(transpose_in), .relu_in(relu_in), .gelu_en_in(gelu_en_in), .gelu_sel_in(gelu_sel_in), .uns_in(1'b0),
        .done(done), .switch_weights(switch_weights), .ld_en(ld_en), .accumulate(accumulate),
        .res_en(res_en), .transpose(transpose), .relu(relu), .gelu_en(gelu_en), .gelu_sel(gelu_sel), .w_ren(w_ren), .w_raddr(w_raddr),
        .act_raddr(act_raddr), .act_ren(act_ren), .acc_wvalid(acc_wvalid), .acc_waddr(acc_waddr),
        .acc_ren(acc_ren), .acc_raddr(acc_raddr), .rd_sel(rd_sel), .res_ren(res_ren), .res_raddr(res_raddr),
        .out_wen(out_wen), .out_waddr(out_waddr), .p_idx(p_idx));

    logic tb_mode = 1;
    logic tb_ua_wen = 0, tb_ub_ren = 0, tb_w_wen = 0;
    logic [AW-1:0] tb_ua_addr, tb_ub_addr;
    logic [WWA-1:0] tb_w_addr;
    logic signed [N-1:0][7:0] tb_ua_data;
    logic signed [31:0] tb_w_data;

    logic signed [N-1:0][7:0] ua_rdata, ub_rdata, ub_wdata, w_rdata;
    logic ua_valid, ub_valid, w_valid;

    unified_buffer #(.N(N), .DEPTH(UD), .RD_LAT(RD_LAT)) u_ubuf (
        .clk(clk), .rst_n(rst_n),
        .wra_be({N{tb_mode & tb_ua_wen}}), .wrb_be({N{~tb_mode & out_wen}}),
        .addr_x(tb_mode ? tb_ua_addr : (act_ren ? act_raddr : res_raddr)), .wdata_x(tb_ua_data), .rdata_x(ua_rdata),
        .rd_ena(~tb_mode & (act_ren | res_ren)), .rd_enb(tb_mode & tb_ub_ren),
        .addr_y(tb_mode ? tb_ub_addr : out_waddr), .wdata_y(ub_wdata), .rdata_y(ub_rdata),
        .rda_valid(ua_valid), .rdb_valid(ub_valid));

    weight_buffer #(.N(N), .DEPTH(WD), .RD_LAT(RD_LAT)) u_wbuf (
        .clk(clk), .rst_n(rst_n), .wr_valid(tb_w_wen), .wr_addr(tb_w_addr), .wr_data(tb_w_data),
        .rd_en(w_ren), .rd_addr(w_raddr), .rd_data(w_rdata), .rd_valid(w_valid));

    logic signed [N-1:0][7:0] acts_sk;
    logic [N-1:0] sw_rows;

    acts_setup #(.N(N)) u_setup (.clk(clk), .rst_n(rst_n), .acts_in(ua_rdata), .acts_out(acts_sk),
        .sw_in(switch_weights), .sw_out(sw_rows));

    logic pe_s [N][N];
    logic s_in [N][N];
    logic signed [7:0] pe_w [N][N];
    logic signed [8:0] pe_a [N][N];
    logic signed [31:0] pe_p [N][N];
    logic signed [7:0] w_top [N][N];
    logic signed [7:0] w_left [N][N];
    logic signed [8:0] a_in [N][N];
    logic signed [31:0] p_in_w [N][N];
    logic signed [N-1:0][31:0] arr_out, desk_out;

    for (genvar r = 0; r < N; r++) begin : g_r
        for (genvar c = 0; c < N; c++) begin : g_c
            if (r == 0) begin : top
                assign w_top[r][c] = w_rdata[c];
                assign p_in_w[r][c] = 32'sd0;
            end else begin : notop
                assign w_top[r][c] = pe_w[r-1][c];
                assign p_in_w[r][c] = pe_p[r-1][c];
            end
            if (c == 0) begin : left
                assign w_left[r][c] = w_rdata[r];
                assign a_in[r][c] = $signed(acts_sk[r]);
                assign s_in[r][c] = sw_rows[r];
            end else begin : noleft
                assign w_left[r][c] = pe_w[r][c-1];
                assign a_in[r][c] = pe_a[r][c-1];
                assign s_in[r][c] = pe_s[r][c-1];
            end
            mac_unit pe (.clk(clk), .switch_weights_in(s_in[r][c]), .switch_weights_out(pe_s[r][c]), .ld_en(ld_en),
                .weight_in_top(w_top[r][c]), .weight_in_left(w_left[r][c]), .transpose(transpose),
                .weight_out(pe_w[r][c]), .act_in(a_in[r][c]), .act_out(pe_a[r][c]),
                .psum_in(p_in_w[r][c]), .psum_out(pe_p[r][c]));
        end
        assign arr_out[r] = pe_p[N-1][r];
    end

    output_deskew #(.N(N)) u_desk (.clk(clk), .y_in(arr_out), .y_out(desk_out));

    logic signed [N-1:0][31:0] acc_rdata;
    logic acc_rvalid;

    accumulator #(.N(N), .DEPTH(AD), .RD_LAT(RD_LAT)) u_acc (
        .clk(clk), .rst_n(rst_n), .row_valid(acc_wvalid), .row_addr(acc_waddr), .row_data(desk_out),
        .accumulate(accumulate), .rd_sel(rd_sel), .rd_en(acc_ren), .rd_addr(acc_raddr),
        .rd_data(acc_rdata), .rd_valid(acc_rvalid));

    int scl [MAXPB][N];
    int shf [MAXPB][N];
    int bia [MAXPB][N];
    logic [15:0] rs_scale, y_scale;
    logic [4:0] rs_shift;

    logic signed [N-1:0][31:0] rq_scales, rq_bias;
    logic signed [N-1:0][5:0] rq_shift;
    logic signed [N-1:0][7:0] rq_out;
    logic rq_valid;

    for (genvar i = 0; i < N; i++) begin : g_q
        assign rq_scales[i] = scl[p_idx][i];
        assign rq_shift[i] = 6'(shf[p_idx][i]);
        assign rq_bias[i] = bia[p_idx][i];
    end

    requantize #(.N(N)) u_rq (.clk(clk), .rst_n(rst_n), .rd_valid(acc_rvalid), .data_in(acc_rdata),
        .scales(rq_scales), .scales_shift(rq_shift), .bias(rq_bias), .relu(relu),
        .data_out(rq_out), .rd_valid_out(rq_valid));

    logic signed [7:0] g_in [N-1:0];
    logic signed [7:0] g_out [N-1:0];
    logic tbl_wv = 0;
    logic [9:0] tbl_wa;
    logic signed [7:0] tbl_wd;
    logic signed [N-1:0][7:0] y_mid;
    logic y_mid_valid;

    for (genvar i = 0; i < N; i++) begin : g_g
        assign g_in[i] = rq_out[i];
        assign y_mid[i] = g_out[i];
    end
    always @(posedge clk) begin
        y_mid_valid <= rq_valid;
    end

    GeLU #(.N(N), .TABLES(4)) u_gelu (.clk(clk), .sel(gelu_sel), .en(gelu_en), .q_in(g_in), .q_out(g_out),
        .table_wr_valid(tbl_wv), .table_wr_addr(tbl_wa), .table_wr_data(tbl_wd));

    logic res_valid;
    residual_add #(.N(N)) u_res (.clk(clk), .rst_n(rst_n), .in_valid(y_mid_valid), .res_in(ua_rdata),
        .y_in(y_mid), .res_en(res_en), .res_scale(rs_scale), .y_scale(y_scale), .shift(rs_shift),
        .out_valid(res_valid), .y_out(ub_wdata));

    int A [MAXD][MAXD];
    int B [MAXD][MAXD];
    int X [MAXD][MAXD];
    int errors = 0, checks = 0, tests = 0;
    int ld_cycles, cyc;

    always @(posedge clk) if (!tb_mode) cyc++;

    function automatic int g_fn(int x);
        return (x >= 0) ? x : (x >>> 2);
    endfunction

    function automatic int g1_fn(int x);
        return (x >= 0) ? x : (x >>> 1);
    endfunction

    function automatic int gsel_fn(int s, int x);
        case (s)
            0: return g_fn(x);
            1: return g1_fn(x);
            2: return (x >= 0) ? x : (x >>> 3);
            default: return (x >= 0) ? x : (x >>> 4);
        endcase
    endfunction

    function automatic int rq_model(longint acc, int pc, int lane, bit rl);
        longint prod, sh;
        int s = shf[pc][lane];
        prod = (acc + longint'(bia[pc][lane])) * longint'(scl[pc][lane]) + ((s == 0) ? 0 : (longint'(1) <<< (s - 1)));
        sh = prod >>> s;
        if (sh < 0 && rl) return 0;
        if (sh > 127) return 127;
        if (sh < -128) return -128;
        return int'(sh);
    endfunction

    function automatic int res_model(int r, int y);
        longint t;
        t = longint'(r) * rs_scale + longint'(y) * y_scale;
        t = (t + (longint'(1) <<< (rs_shift - 1))) >>> rs_shift;
        if (t > 127) return 127;
        if (t < -128) return -128;
        return int'(t);
    endfunction

    function automatic logic signed [7:0] rnd8();
        case ($urandom_range(0, 7))
            0: return -8'sd128;
            1: return 8'sd127;
            2: return 8'sd0;
            default: return 8'($urandom);
        endcase
    endfunction

    task automatic ua_write(int addr, logic signed [N-1:0][7:0] d);
        @(negedge clk);
        tb_ua_wen = 1; tb_ua_addr = AW'(addr); tb_ua_data = d;
        @(negedge clk);
        tb_ua_wen = 0;
    endtask

    task automatic w_write(int addr, logic signed [N-1:0][7:0] d);
        for (int w = 0; w < N / 4; w++) begin
            @(negedge clk);
            tb_w_wen = 1; tb_w_addr = WWA'(addr * (N / 4) + w); tb_w_data = d[w * 4 +: 4];
        end
        @(negedge clk);
        tb_w_wen = 0;
    endtask

    task automatic ub_read(int addr, output logic signed [N-1:0][7:0] d);
        @(negedge clk);
        tb_ub_ren = 1; tb_ub_addr = AW'(addr);
        @(negedge clk);
        tb_ub_ren = 0;
        repeat (RD_LAT - 1) @(negedge clk);
        d = ub_rdata;
    endtask

    task automatic run_test(int M, int K, int P, bit tr, bit re, bit ge, bit rl);
        logic signed [N-1:0][7:0] word;
        int kb, pb, row, exp_v, got, acc_i;
        longint acc;
        int timeout;
        int test_err;
        kb = (K + N - 1) / N;
        pb = (P + N - 1) / N;
        test_err = 0;
        tests++;

        for (int i = 0; i < M; i++) for (int j = 0; j < K; j++) A[i][j] = rnd8();
        for (int i = 0; i < K; i++) for (int j = 0; j < P; j++) B[i][j] = rnd8();
        for (int i = 0; i < M; i++) for (int j = 0; j < P; j++) X[i][j] = rnd8();
        for (int c = 0; c < MAXPB; c++) for (int l = 0; l < N; l++) begin
            shf[c][l] = $urandom_range(10, 16);
            scl[c][l] = $urandom_range(1, 3 * (1 << shf[c][l]) / (64 * K + 1) + 2);
            bia[c][l] = $urandom_range(0, 4000) - 2000;
        end
        rs_scale = 16'($urandom_range(1000, 40000));
        y_scale = 16'($urandom_range(1000, 40000));
        rs_shift = 5'($urandom_range(15, 17));
        relu_in = rl;
        gelu_en_in = ge;
        gelu_sel_in = 2'($urandom);

        for (int a = 0; a < UD; a++) begin
            for (int l = 0; l < N; l++) word[l] = 8'($urandom);
            if (a >= O_BASE || a < A_BASE || (a >= A_BASE + kb * M && a < R_BASE) || a >= R_BASE + pb * M) ua_write(a, word);
        end
        for (int a = 0; a < WD; a++) begin
            for (int l = 0; l < N; l++) word[l] = 8'($urandom);
            w_write(a, word);
        end
        for (int kt = 0; kt < kb; kt++) for (int i = 0; i < M; i++) begin
            for (int l = 0; l < N; l++) word[l] = (kt * N + l < K) ? 8'(A[i][kt * N + l]) : 8'sd0;
            ua_write(A_BASE + kt * M + i, word);
        end
        for (int pt = 0; pt < pb; pt++) for (int i = 0; i < M; i++) begin
            for (int l = 0; l < N; l++) word[l] = (pt * N + l < P) ? 8'(X[i][pt * N + l]) : 8'(rnd8());
            ua_write(R_BASE + pt * M + i, word);
        end
        if (!tr) begin
            for (int pt = 0; pt < pb; pt++) for (int i = 0; i < K; i++) begin
                for (int l = 0; l < N; l++) word[l] = (pt * N + l < P) ? 8'(B[i][pt * N + l]) : 8'(rnd8());
                w_write(W_BASE + pt * K + i, word);
            end
        end else begin
            for (int kt = 0; kt < kb; kt++) for (int i = 0; i < P; i++) begin
                for (int l = 0; l < N; l++) word[l] = (kt * N + l < K) ? 8'(B[kt * N + l][i]) : 8'(rnd8());
                w_write(W_BASE + kt * P + i, word);
            end
        end

        @(negedge clk);
        tb_mode = 0;
        cyc = 0;
        m_in = 17'(M); k_in = 17'(K); p_in = 17'(P);
        transpose_in = tr; res_en_in = re;
        start = 1;
        @(negedge clk);
        start = 0;
        timeout = 0;
        while (!done && timeout < 200000) begin
            @(negedge clk);
            timeout++;
        end
        if (!done) begin
            $display("  TIMEOUT M=%0d K=%0d P=%0d", M, K, P);
            errors++;
        end
        ld_cycles = cyc;
        @(negedge clk);
        tb_mode = 1;

        for (int pt = 0; pt < pb; pt++) for (int i = 0; i < M; i++) begin
            ub_read(O_BASE + pt * M + i, word);
            for (int l = 0; l < N; l++) begin
                int c = pt * N + l;
                if (c >= P) continue;
                acc = 0;
                for (int kk = 0; kk < K; kk++) acc += longint'(A[i][kk]) * longint'(B[kk][c]);
                exp_v = rq_model(acc, pt, l, rl);
                if (ge) exp_v = gsel_fn(gelu_sel_in, exp_v);
                if (re) exp_v = res_model(X[i][c], exp_v);
                got = int'($signed(word[l]));
                checks++;
                if (got !== exp_v) begin
                    if (errors < MAX_REPORT) $display("  M=%0d K=%0d P=%0d tr=%0d res=%0d gelu=%0d relu=%0d: out[%0d][%0d] got %0d exp %0d (acc %0d)", M, K, P, tr, re, ge, rl, i, c, got, exp_v, acc);
                    errors++;
                    test_err++;
                end
            end
        end
        $display("  M=%3d K=%3d P=%3d tr=%0d res=%0d gelu=%0d relu=%0d  %6d cycles  %s", M, K, P, tr, re, ge, rl, ld_cycles, test_err == 0 ? "ok" : "FAIL");
    endtask

    initial begin
        $display("tb_controller N=%0d RD_LAT=%0d", N, RD_LAT);
        m_in = 0; k_in = 0; p_in = 0;
        repeat (4 * N + 10) @(negedge clk);
        rst_n = 1;
        for (int i = 0; i < 1024; i++) begin
            @(negedge clk);
            tbl_wv = 1; tbl_wa = 10'(i); tbl_wd = 8'(gsel_fn(i / 256, int'($signed(8'(i)))));
        end
        @(negedge clk);
        tbl_wv = 0;
        repeat (4 * N) @(negedge clk);

        run_test(1, N, N, 0, 0, 0, 0);
        run_test(N, N, N, 0, 0, 0, 0);
        run_test(5, 2 * N + 2, 2 * N - 1, 0, 0, 0, 0);
        run_test(3 * N, 3 * N, 2 * N, 0, 0, 0, 0);
        run_test(1, 3 * N - 1, 3 * N - 2, 0, 1, 0, 0);
        run_test(AD, 4 * N, 2 * N, 0, 1, 1, 0);
        run_test(7, 2 * N + 1, 3 * N + 1, 1, 0, 0, 0);
        run_test((4 * N + 3 > AD) ? AD - 1 : 4 * N + 3, 2 * N, 2 * N + 3, 1, 1, 1, 1);
        run_test(2, 1, 1, 0, 0, 0, 1);
        for (int t = 0; t < 12; t++)
            run_test($urandom_range(1, AD), $urandom_range(1, 4 * N), $urandom_range(1, 4 * N),
                     $urandom_range(0, 1), $urandom_range(0, 1), $urandom_range(0, 1), $urandom_range(0, 1));

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d tests, %0d checks)", tests, checks);
        else             $display(" TESTS FAILED: %0d of %0d checks", errors, checks);
        $display("==============================================\n");
        $finish;
    end

endmodule
