`timescale 1ns / 1ps

module tb_GeLU;

    localparam int N = 8;
    localparam int TABLES = 4;
    localparam int ENTRIES = TABLES * 256;
    localparam int AW = $clog2(ENTRIES);
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic [$clog2(TABLES)-1:0] sel;
    logic en = 1;
    logic signed [7:0] q_in [N-1:0];
    logic signed [7:0] q_out [N-1:0];
    logic table_wr_valid = 0;
    logic [AW-1:0] table_wr_addr;
    logic signed [7:0] table_wr_data;

    logic signed [7:0] ref_rom [ENTRIES];
    logic signed [7:0] expected [N-1:0];
    int errors = 0;
    int checks = 0;

    always #5 clk = ~clk;

    GeLU #(.N(N), .TABLES(TABLES)) dut (.*);

    task automatic write_entry(int a, logic signed [7:0] v);
        @(negedge clk);
        table_wr_valid = 1;
        table_wr_addr = AW'(a);
        table_wr_data = v;
        ref_rom[a] = v;
    endtask

    task automatic apply(logic [$clog2(TABLES)-1:0] s, int base, bit random_lanes);
        @(negedge clk);
        table_wr_valid = 0;
        sel = s;
        for (int i = 0; i < N; i++) begin
            q_in[i] = random_lanes ? 8'($urandom) : 8'(base + i);
            expected[i] = ref_rom[{s, q_in[i][7:0]}];
        end
        @(posedge clk);
        #1;
        for (int i = 0; i < N; i++) begin
            checks++;
            if (q_out[i] !== expected[i]) begin
                if (errors < MAX_REPORT)
                    $display("  sel=%0d lane %0d in=%0d: got %0d, expected %0d", s, i, q_in[i], q_out[i], expected[i]);
                errors++;
            end
        end
    endtask

    task automatic apply_bypass(bit e);
        @(negedge clk);
        table_wr_valid = 0;
        en = e;
        sel = $urandom_range(0, TABLES - 1);
        for (int i = 0; i < N; i++) begin
            q_in[i] = 8'($urandom);
            expected[i] = e ? ref_rom[{sel, q_in[i][7:0]}] : q_in[i];
        end
        @(posedge clk);
        #1;
        for (int i = 0; i < N; i++) begin
            checks++;
            if (q_out[i] !== expected[i]) begin
                if (errors < MAX_REPORT)
                    $display("  en=%0d sel=%0d lane %0d in=%0d: got %0d, expected %0d", e, sel, i, q_in[i], q_out[i], expected[i]);
                errors++;
            end
        end
    endtask

    task automatic read_while_writing(int write_table, int read_table);
        for (int k = 0; k < 256; k++) begin
            @(negedge clk);
            table_wr_valid = 1;
            table_wr_addr = AW'(write_table * 256 + k);
            table_wr_data = 8'($urandom);
            ref_rom[write_table * 256 + k] = table_wr_data;
            sel = read_table;
            for (int i = 0; i < N; i++) begin
                q_in[i] = 8'($urandom);
                expected[i] = ref_rom[{sel, q_in[i][7:0]}];
            end
            @(posedge clk);
            #1;
            for (int i = 0; i < N; i++) begin
                checks++;
                if (q_out[i] !== expected[i]) begin
                    if (errors < MAX_REPORT)
                        $display("  read table %0d while writing table %0d, lane %0d: got %0d, expected %0d",
                                 read_table, write_table, i, q_out[i], expected[i]);
                    errors++;
                end
            end
        end
        @(negedge clk);
        table_wr_valid = 0;
    endtask

    initial begin
        $display("tb_GeLU: N=%0d, TABLES=%0d", N, TABLES);

        for (int a = 0; a < ENTRIES; a++) write_entry(a, 8'($urandom));
        for (int s = 0; s < TABLES; s++)
            for (int base = 0; base < 256; base += N)
                apply(s, base, 0);
        repeat (300) apply($urandom_range(0, TABLES - 1), 0, 1);
        $display("  [load_and_lookup] %0s", errors == 0 ? "PASS" : "FAIL");

        if (TABLES > 1) begin
            automatic int before_errs = errors;
            read_while_writing(1, 0);
            for (int base = 0; base < 256; base += N) apply(1, base, 0);
            $display("  [rewrite_table_1_while_reading_table_0] %0s", errors == before_errs ? "PASS" : "FAIL");
        end

        begin
            automatic int before_errs = errors;
            repeat (300) apply_bypass(0);
            repeat (300) apply_bypass(1'($urandom));
            en = 1;
            $display("  [bypass] %0s", errors == before_errs ? "PASS" : "FAIL");
        end

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d checks)", checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
