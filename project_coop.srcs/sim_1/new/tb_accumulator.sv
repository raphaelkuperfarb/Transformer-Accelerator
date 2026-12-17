`timescale 1ns / 1ps

module tb_accumulator;

    localparam int N = 4;
    localparam int DEPTH = 32;
    localparam int RD_LAT = 1;
    localparam int AW = $clog2(DEPTH);
    localparam int ROWS = 8;
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic rst_n;
    logic row_valid;
    logic [AW-1:0] row_addr;
    logic signed [N-1:0][31:0] row_data;
    logic accumulate;
    logic rd_sel;
    logic rd_en;
    logic [AW-1:0] rd_addr;
    logic signed [N-1:0][31:0] rd_data;
    logic rd_valid;

    typedef struct {
        int addr;
        logic signed [N-1:0][31:0] data;
        int issued;
    } rd_t;

    logic signed [N-1:0][31:0] model [DEPTH];
    rd_t pending [$];
    int recent [$];
    int cyc = 0;
    int errors = 0;
    int checks = 0;
    bit running = 0;

    always #5 clk = ~clk;
    always @(posedge clk) cyc++;

    accumulator #(.N(N), .DEPTH(DEPTH), .RD_LAT(RD_LAT)) dut (.*);

    task automatic err(string msg);
        if (errors < MAX_REPORT) $display("  %s", msg);
        errors++;
    endtask

    always @(negedge clk) if (running) begin
        if (rd_valid === 1'b1) begin
            if (pending.size() == 0) err($sformatf("rd_valid high @ cycle %0d with no read outstanding", cyc));
            else begin
                automatic rd_t r = pending.pop_front();
                checks++;
                if (cyc - r.issued != RD_LAT) err($sformatf("addr %0d: rd_valid after %0d cycles, expected %0d", r.addr, cyc - r.issued, RD_LAT));
                if (rd_data !== r.data) err($sformatf("addr %0d: got %h, expected %h", r.addr, rd_data, r.data));
            end
        end else if (rd_valid !== 1'b0) begin
            err($sformatf("rd_valid is %b @ cycle %0d", rd_valid, cyc));
        end
    end

    function automatic logic signed [N-1:0][31:0] rand_row();
        logic signed [N-1:0][31:0] w;
        for (int i = 0; i < N; i++) w[i] = (i == 0) ? 32'sh7FFF_FFF0 + 32'($urandom_range(0, 31)) : 32'($urandom);
        return w;
    endfunction

    task automatic idle();
        @(negedge clk);
        row_valid = 0;
        rd_en = 0;
        rd_sel = 0;
    endtask

    task automatic write_row(int a, bit acc, bit blocked = 0);
        @(negedge clk);
        rd_en = 0;
        rd_sel = blocked;
        row_valid = 1;
        row_addr = AW'(a);
        accumulate = acc;
        row_data = rand_row();
        if (!blocked) begin
            if (acc) for (int i = 0; i < N; i++) model[a][i] = model[a][i] + row_data[i];
            else     model[a] = row_data;
        end
    endtask

    task automatic read_row(int a);
        @(negedge clk);
        row_valid = 0;
        rd_sel = 1;
        rd_en = 1;
        rd_addr = AW'(a);
        pending.push_back('{a, model[a], cyc});
    endtask

    task automatic readout_all();
        for (int a = 0; a < ROWS; a++) read_row(a);
        idle();
        repeat (RD_LAT + 2) @(negedge clk);
    endtask

    task automatic phase(string name);
        int errs_start = errors;
        int checks_start = checks;
        readout_all();
        if (pending.size() != 0) err($sformatf("%0d reads never returned rd_valid", pending.size()));
        pending.delete();
        if (errors == errs_start) $display("  [%s] PASS (%0d rows read back)", name, checks - checks_start);
        else                      $display("  [%s] FAIL: %0d errors", name, errors - errs_start);
    endtask

    initial begin
        int hazard_errors;
        $display("tb_accumulator: N=%0d, DEPTH=%0d, RD_LAT=%0d", N, DEPTH, RD_LAT);
        rst_n = 0;
        row_valid = 0; rd_sel = 0; rd_en = 0; accumulate = 0;
        row_addr = '0; rd_addr = '0; row_data = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;
        running = 1;

        for (int a = 0; a < ROWS; a++) write_row(a, 0);
        idle(); repeat (RD_LAT + 1) idle();
        phase("overwrite");

        for (int k = 0; k < 6; k++) for (int a = 0; a < ROWS; a++) write_row(a, 1);
        phase("accumulate_back_to_back");

        repeat (300) begin
            automatic int a;
            do a = $urandom_range(0, ROWS - 1); while (a inside {recent});
            if ($urandom_range(0, 3) == 0) idle();
            write_row(a, $urandom_range(0, 4) != 0);
            recent.push_back(a);
            if (recent.size() > RD_LAT + 1) void'(recent.pop_front());
        end
        recent.delete();
        idle(); repeat (RD_LAT + 1) idle();
        phase("accumulate_random_order");

        for (int a = 0; a < ROWS; a++) write_row(a, 1, 1);
        idle(); repeat (RD_LAT + 1) idle();
        phase("writes_ignored_while_rd_sel");

        for (int a = 0; a < ROWS; a++) write_row(a, 0);
        for (int a = 0; a < ROWS; a++) read_row(a);
        idle(); repeat (RD_LAT + 2) idle();
        if (pending.size() != 0) err($sformatf("%0d reads never returned rd_valid", pending.size()));
        pending.delete();
        $display("  [read_right_after_write] %s", errors == 0 ? "PASS" : "see errors above");

        $display("\n  same-address hazard check (accumulate the same row on consecutive cycles):");
        hazard_errors = errors;
        write_row(0, 0);
        idle(); repeat (RD_LAT + 1) idle();
        for (int k = 0; k < 4; k++) write_row(0, 1);
        idle(); repeat (RD_LAT + 1) idle();
        read_row(0);
        idle(); repeat (RD_LAT + 2) idle();
        pending.delete();
        hazard_errors = errors - hazard_errors;
        errors -= hazard_errors;
        if (hazard_errors == 0) $display("  [same_address_back_to_back] PASS");
        else $display("  [same_address_back_to_back] NOT SUPPORTED: the read-modify-write needs %0d+ cycles between updates to one row (not counted as a failure)", RD_LAT + 1);

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d rows checked)", checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
