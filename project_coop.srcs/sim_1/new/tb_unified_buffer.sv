`timescale 1ns / 1ps

module tb_unified_buffer;

    localparam int N = 8;
    localparam int DEPTH = 64;
    localparam int RD_LAT = 1;
    localparam int AW = $clog2(DEPTH);
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic rst_n;
    logic [N-1:0] wra_be, wrb_be;
    logic [AW-1:0] addr_x, addr_y;
    logic signed [N-1:0][7:0] wdata_x, wdata_y;
    logic signed [N-1:0][7:0] rdata_x, rdata_y;
    logic rd_ena, rd_enb;
    logic rda_valid, rdb_valid;

    typedef struct {
        int addr;
        logic signed [N-1:0][7:0] data;
        int issued;
    } rd_t;

    logic signed [N-1:0][7:0] model [DEPTH];
    rd_t pend_a [$];
    rd_t pend_b [$];
    int cyc = 0;
    int errors = 0;
    int checks = 0;
    bit running = 0;

    always #5 clk = ~clk;
    always @(posedge clk) cyc++;

    unified_buffer #(.N(N), .DEPTH(DEPTH), .RD_LAT(RD_LAT)) dut (.*);

    task automatic err(string msg);
        if (errors < MAX_REPORT) $display("  %s", msg);
        errors++;
    endtask

    task automatic check_port(string p, logic v, logic signed [N-1:0][7:0] d, ref rd_t q [$]);
        if (v === 1'b1) begin
            if (q.size() == 0) err($sformatf("port %s: valid high @ cycle %0d with no read outstanding", p, cyc));
            else begin
                rd_t r = q.pop_front();
                checks++;
                if (cyc - r.issued != RD_LAT) err($sformatf("port %s addr %0d: valid after %0d cycles, expected %0d", p, r.addr, cyc - r.issued, RD_LAT));
                if (d !== r.data) err($sformatf("port %s addr %0d: got %h, expected %h", p, r.addr, d, r.data));
            end
        end else if (v !== 1'b0) begin
            err($sformatf("port %s: valid is %b @ cycle %0d", p, v, cyc));
        end
    endtask

    always @(negedge clk) if (running) begin
        check_port("x", rda_valid, rdata_x, pend_a);
        check_port("y", rdb_valid, rdata_y, pend_b);
    end

    function automatic logic signed [N-1:0][7:0] rand_word();
        logic signed [N-1:0][7:0] w;
        for (int i = 0; i < N; i++) w[i] = 8'($urandom);
        return w;
    endfunction

    function automatic logic [N-1:0] be_for(int op);
        if (op == 2) return '1;
        if (op == 3) return N'($urandom);
        return '0;
    endfunction

    task automatic step(int op_a, int aa, int op_b, int ab);
        @(negedge clk);
        wra_be = be_for(op_a);
        rd_ena = (op_a == 1);
        wrb_be = be_for(op_b);
        rd_enb = (op_b == 1);
        addr_x = AW'(aa);
        addr_y = AW'(ab);
        if (op_a >= 2) begin
            wdata_x = rand_word();
            for (int i = 0; i < N; i++) if (wra_be[i]) model[aa][i] = wdata_x[i];
        end
        if (op_b >= 2) begin
            wdata_y = rand_word();
            for (int i = 0; i < N; i++) if (wrb_be[i]) model[ab][i] = wdata_y[i];
        end
        if (op_a == 1) pend_a.push_back('{aa, model[aa], cyc});
        if (op_b == 1) pend_b.push_back('{ab, model[ab], cyc});
    endtask

    initial begin
        $display("tb_unified_buffer: N=%0d, DEPTH=%0d, RD_LAT=%0d", N, DEPTH, RD_LAT);
        rst_n = 0;
        wra_be = '0;
        wrb_be = '0;
        rd_ena = 0;
        rd_enb = 0;
        addr_x = '0; addr_y = '0; wdata_x = '0; wdata_y = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;
        running = 1;

        for (int a = 0; a < DEPTH / 2; a++) step(2, a, 2, a + DEPTH / 2);
        for (int a = 0; a < DEPTH / 2; a++) step(1, a + DEPTH / 2, 1, a);
        for (int a = 0; a < DEPTH; a++) step(1, a, 1, a);
        for (int a = 0; a < DEPTH / 2; a++) step(2, a, 1, a + DEPTH / 2);
        for (int a = 0; a < 16; a++) begin
            step(2, a, 0, 0);
            step(0, 0, 1, a);
            step(0, 0, 2, a + 16);
            step(1, a + 16, 0, 0);
        end
        for (int a = 0; a < DEPTH; a++) begin
            step(3, a, 0, 0);
            step(0, 0, 1, a);
            step(0, 0, 3, a);
            step(1, a, 0, 0);
        end
        repeat (2000) begin
            automatic int oa = $urandom_range(0, 3);
            automatic int ob = $urandom_range(0, 3);
            automatic int aa = $urandom_range(0, DEPTH - 1);
            automatic int ab = $urandom_range(0, DEPTH - 1);
            if ((oa >= 2 || ob >= 2) && aa == ab) ab = (ab + 1) % DEPTH;
            step(oa, aa, ob, ab);
        end
        step(0, 0, 0, 0);
        repeat (RD_LAT + 3) @(negedge clk);
        if (pend_a.size() + pend_b.size() != 0) err($sformatf("%0d reads never returned valid", pend_a.size() + pend_b.size()));

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d reads checked)", checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
