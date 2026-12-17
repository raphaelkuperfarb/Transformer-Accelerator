`timescale 1ns / 1ps

module tb_sequencer #(parameter int RD_LAT = 1);

    localparam int N = 8;
    localparam int DEPTH = 512;
    localparam int UD = 16384;
    localparam int WD = 16384;
    localparam int PD = 1024;
    localparam int UA = $clog2(UD);
    localparam int WA = $clog2(WD);
    localparam int PA = $clog2(PD);
    localparam int PCW = $clog2(DEPTH);
    localparam int WAW = $clog2(DEPTH * 8);
    localparam int MAX_REPORT = 10;
    localparam int MAX_EV = 512;
    localparam int TIMEOUT = 50000;

    localparam logic [3:0] OP_HALT = 4'd0;
    localparam logic [3:0] OP_MATMUL = 4'd1;
    localparam logic [3:0] OP_LN = 4'd2;
    localparam logic [3:0] OP_SM = 4'd3;
    localparam logic [3:0] OP_SYNC = 4'd4;

    localparam int EV_MM = 1;
    localparam int EV_LN = 2;
    localparam int EV_SM = 3;
    localparam int EV_PAUSE = 4;
    localparam int EV_END = 5;

    logic clk = 0;
    logic rst_n = 0;
    always #5 clk = ~clk;

    logic start_in = 0;
    logic [PCW-1:0] start_pc = '0;
    logic [31:0] instruction_chunk = '0;
    logic [WAW-1:0] waddr = '0;
    logic w_valid = 0;
    logic busy, done;
    logic w_ready;
    logic [16:0] m, k, p;
    logic [UA-1:0] acts_baddr, out_baddr, res_baddr;
    logic [WA-1:0] w_baddr;
    logic res_en, transpose, relu, b_src, gelu_en, uns;
    logic [1:0] gelu_sel;
    logic [15:0] res_scale, y_scale;
    logic [4:0] res_shift;
    logic [PA-1:0] qp_base;
    logic start_matmul;
    logic done_matmul = 0;
    logic causal;
    logic [UA-1:0] rows_sm, cols_sm, base_addr_sm;
    logic start_sm;
    logic done_sm = 0;
    logic [UA-1:0] rows_ln, cols_ln, base_addr_ln, out_base_ln;
    logic [PA-1:0] param_base_ln;
    logic start_ln;
    logic done_ln = 0;

    sequencer #(.N(N), .RD_LAT(RD_LAT), .DEPTH(DEPTH), .UBUF_DEPTH(UD), .WBUF_DEPTH(WD), .PARAM_DEPTH(PD)) dut (.*);
    assign w_ready = dut.w_ready;

    logic [255:0] prog [DEPTH];
    int ev_kind [MAX_EV];
    int ev_idx [MAX_EV];
    int n_ev;
    int errors = 0, checks = 0, tests = 0;

    task automatic fail(string s);
        if (errors < MAX_REPORT) $display("  %s", s);
        errors++;
    endtask

    function automatic logic [255:0] make_instr(logic [3:0] op);
        logic [255:0] w;
        for (int i = 0; i < 8; i++) w[i * 32 +: 32] = $urandom;
        w[3:0] = op;
        return w;
    endfunction

    task automatic load_instr(int i, logic [255:0] w);
        for (int j = 0; j < 8; j++) begin
            @(negedge clk);
            w_valid = 1;
            waddr = WAW'(i * 8 + j);
            instruction_chunk = w[j * 32 +: 32];
        end
        @(negedge clk);
        w_valid = 0;
        prog[i] = w;
    endtask

    task automatic build_events(int spc);
        int i;
        logic [3:0] op;
        i = spc;
        n_ev = 0;
        forever begin
            op = prog[i][3:0];
            ev_idx[n_ev] = i;
            if (op == OP_MATMUL) ev_kind[n_ev] = EV_MM;
            else if (op == OP_LN) ev_kind[n_ev] = EV_LN;
            else if (op == OP_SM) ev_kind[n_ev] = EV_SM;
            else if (op == OP_SYNC) ev_kind[n_ev] = EV_PAUSE;
            else ev_kind[n_ev] = EV_END;
            n_ev++;
            if (op != OP_MATMUL && op != OP_LN && op != OP_SM && op != OP_SYNC) break;
            i++;
        end
    endtask

    task automatic check_fields(string name, int kind, int idx);
        logic [255:0] w;
        int bad;
        w = prog[idx];
        bad = 0;
        if (kind == EV_MM) begin
            if (m !== w[20:4] || k !== w[37:21] || p !== w[54:38]) bad++;
            if (acts_baddr !== w[68:55] || w_baddr !== w[82:69] || out_baddr !== w[96:83] || res_baddr !== w[110:97]) bad++;
            if (b_src !== w[111] || transpose !== w[112] || res_en !== w[113] || relu !== w[114] || gelu_en !== w[115] || gelu_sel !== w[165:164] || uns !== w[166]) bad++;
            if (res_scale !== w[132:117] || y_scale !== w[148:133] || res_shift !== w[153:149] || qp_base !== w[163:154]) bad++;
        end else if (kind == EV_LN) begin
            if (rows_ln !== w[17:4] || cols_ln !== w[34:21] || base_addr_ln !== w[68:55] || out_base_ln !== w[96:83] || param_base_ln !== w[163:154]) bad++;
        end else begin
            if (rows_sm !== w[17:4] || cols_sm !== w[34:21] || base_addr_sm !== w[68:55] || causal !== w[116]) bad++;
        end
        checks++;
        if (bad != 0) fail($sformatf("[%s] instruction %0d: fields on the unit ports do not match the instruction", name, idx));
    endtask

    task automatic fire_done(int u);
        if (u == EV_MM) done_matmul = 1;
        else if (u == EV_LN) done_ln = 1;
        else done_sm = 1;
    endtask

    task automatic run(string name, int spc, int max_delay, bit noise, bit poke);
        int pos, pend_unit, pend_cnt, cyc, start_errs, nst, kind, e;
        bit finished;
        start_errs = errors;
        tests++;
        build_events(spc);
        pos = 0;
        pend_unit = 0;
        pend_cnt = 0;
        cyc = 0;
        finished = 0;

        @(negedge clk);
        checks++;
        if (busy !== 1'b0 || done !== 1'b0 || w_ready !== 1'b1) fail($sformatf("[%s] not idle before start", name));
        start_pc = PCW'(spc);
        start_in = 1;
        @(negedge clk);
        start_in = 0;

        while (!finished && cyc < TIMEOUT) begin
            w_valid = 0;
            done_matmul = 0;
            done_ln = 0;
            done_sm = 0;
            nst = int'(start_matmul) + int'(start_ln) + int'(start_sm);
            checks++;
            if (busy !== 1'b1 || w_ready !== 1'b0) fail($sformatf("[%s] busy=%b w_ready=%b during the run", name, busy, w_ready));
            if (nst > 1) fail($sformatf("[%s] %0d start pulses in one cycle", name, nst));

            if (pend_unit != 0) begin
                pend_cnt--;
                if (pend_cnt == 0) begin
                    fire_done(pend_unit);
                    pend_unit = 0;
                end else if (noise && $urandom_range(0, 2) == 0) begin
                    fire_done(((pend_unit - 1 + $urandom_range(1, 2)) % 3) + 1);
                end
            end

            if (nst == 1) begin
                kind = start_matmul ? EV_MM : (start_ln ? EV_LN : EV_SM);
                if (pend_unit != 0) fail($sformatf("[%s] started a new op before the previous op's done", name));
                if (pos >= n_ev || ev_kind[pos] != kind) begin
                    fail($sformatf("[%s] unexpected start of unit %0d (expected event %0d)", name, kind, pos < n_ev ? ev_kind[pos] : -1));
                end else begin
                    check_fields(name, kind, ev_idx[pos]);
                end
                pos++;
                pend_unit = kind;
                pend_cnt = $urandom_range(1, max_delay);
            end

            if (done === 1'b1) begin
                if (pend_unit != 0) fail($sformatf("[%s] done raised while an op was still running", name));
                if (pos < n_ev && ev_kind[pos] == EV_PAUSE) begin
                    pos++;
                    repeat (4) begin
                        @(negedge clk);
                        cyc++;
                        checks++;
                        if (done !== 1'b1 || busy !== 1'b1 || w_ready !== 1'b0 || start_matmul || start_ln || start_sm)
                            fail($sformatf("[%s] did not hold in PAUSE at instruction %0d", name, ev_idx[pos - 1]));
                    end
                    start_in = 1;
                    @(negedge clk);
                    cyc++;
                    start_in = 0;
                    continue;
                end else if (pos < n_ev && ev_kind[pos] == EV_END) begin
                    pos++;
                    repeat (6) begin
                        @(negedge clk);
                        checks++;
                        if (busy !== 1'b0 || done !== 1'b0 || w_ready !== 1'b1 || start_matmul || start_ln || start_sm)
                            fail($sformatf("[%s] not back in IDLE after the end at instruction %0d", name, ev_idx[pos - 1]));
                    end
                    finished = 1;
                    continue;
                end else begin
                    fail($sformatf("[%s] unexpected done (expected event %0d)", name, pos < n_ev ? ev_kind[pos] : -1));
                end
            end

            if (poke && pos < n_ev && $urandom_range(0, 1) == 1) begin
                e = $urandom_range(pos, n_ev - 1);
                w_valid = 1;
                waddr = WAW'(ev_idx[e] * 8 + $urandom_range(0, 7));
                instruction_chunk = $urandom;
            end

            @(negedge clk);
            cyc++;
        end

        w_valid = 0;
        if (!finished) begin
            fail($sformatf("[%s] TIMEOUT at event %0d of %0d", name, pos, n_ev));
            rst_n = 0;
            repeat (3) @(negedge clk);
            rst_n = 1;
            @(negedge clk);
        end
        if (pos != n_ev) fail($sformatf("[%s] saw %0d of %0d events", name, pos, n_ev));

        $display("  [%s] %0s  start_pc=%0d events=%0d cycles=%0d", name, errors == start_errs ? "PASS" : "FAIL", spc, n_ev, cyc);
    endtask

    task automatic load_random_program(int spc, int len);
        int r;
        for (int i = 0; i < len; i++) begin
            r = $urandom_range(0, 9);
            if (r == 0) load_instr(spc + i, make_instr(OP_SYNC));
            else load_instr(spc + i, make_instr(4'($urandom_range(1, 3))));
        end
        load_instr(spc + len, make_instr($urandom_range(0, 1) ? OP_HALT : 4'($urandom_range(5, 15))));
    endtask

    initial begin
        int spc, len;
        $display("tb_sequencer RD_LAT=%0d", RD_LAT);
        repeat (5) @(negedge clk);
        rst_n = 1;
        @(negedge clk);
        checks++;
        if (busy !== 1'b0 || done !== 1'b0 || w_ready !== 1'b1 || start_matmul || start_ln || start_sm)
            fail("not idle after reset");

        load_instr(0, make_instr(OP_MATMUL));
        load_instr(1, make_instr(OP_LN));
        load_instr(2, make_instr(OP_SM));
        load_instr(3, make_instr(OP_MATMUL));
        load_instr(4, make_instr(OP_HALT));
        run("basic", 0, 6, 0, 0);
        run("rerun_same_program", 0, 1, 0, 0);
        run("long_unit_delays", 0, 200, 0, 0);

        load_instr(10, make_instr(OP_MATMUL));
        load_instr(11, make_instr(OP_SYNC));
        load_instr(12, make_instr(OP_LN));
        load_instr(13, make_instr(OP_SYNC));
        load_instr(14, make_instr(OP_SYNC));
        load_instr(15, make_instr(OP_SM));
        load_instr(16, make_instr(OP_HALT));
        run("sync", 10, 4, 0, 0);

        load_instr(500, make_instr(OP_LN));
        load_instr(501, make_instr(OP_MATMUL));
        load_instr(502, make_instr(OP_SM));
        load_instr(503, make_instr(OP_HALT));
        run("high_start_pc", 500, 3, 0, 0);

        load_instr(30, make_instr(OP_HALT));
        run("halt_only", 30, 1, 0, 0);

        load_instr(31, make_instr(OP_SYNC));
        load_instr(32, make_instr(OP_HALT));
        run("sync_then_halt", 31, 1, 0, 0);

        for (int op = 5; op < 16; op++) begin
            load_instr(40, make_instr(OP_SM));
            load_instr(41, make_instr(4'(op)));
            load_instr(42, make_instr(OP_MATMUL));
            load_instr(43, make_instr(OP_HALT));
            run($sformatf("unknown_opcode_%0d", op), 40, 3, 0, 0);
        end

        run("wrong_unit_done_ignored", 0, 30, 1, 0);
        run("writes_blocked_while_busy", 10, 10, 0, 1);

        for (int t = 0; t < 12; t++) begin
            spc = $urandom_range(100, 420);
            len = $urandom_range(1, 80);
            load_random_program(spc, len);
            run($sformatf("random_%0d", t), spc, $urandom_range(1, 40), $urandom_range(0, 1), $urandom_range(0, 1));
        end

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d tests, %0d checks)", tests, checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
