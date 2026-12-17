`timescale 1ns / 1ps

module tb_accelerator_top #(
    parameter int N = 8,
    parameter int RD_LAT = 1,
    parameter string TEST_DIR = "C:/Users/rkupt/project_coop/golden/tests/",
    parameter string TEST = "model"
);

    localparam int INSTR_DEPTH = 64;
    localparam int UBUF_DEPTH = 2048;
    localparam int WBUF_DEPTH = 2048;
    localparam int PARAM_DEPTH = 64;
    localparam int QP_DEPTH = 64;
    localparam int ACC_DEPTH = 64;
    localparam int GELU_TABLES = 4;
    localparam int MAX_REPORT = 20;
    localparam int TIMEOUT = 2000000;

    localparam int IA = $clog2(INSTR_DEPTH * 32);
    localparam int WA = $clog2(WBUF_DEPTH * N);
    localparam int UA = $clog2(UBUF_DEPTH * N);
    localparam int PA = $clog2(PARAM_DEPTH * N * 4);
    localparam int QA = $clog2(QP_DEPTH * N * 16);
    localparam int GA = $clog2(GELU_TABLES * 256 * 4);

    localparam int MEM_INSTR = 0;
    localparam int MEM_WBUF = 1;
    localparam int MEM_UBUF = 2;
    localparam int MEM_PARAM = 3;
    localparam int MEM_QP = 4;
    localparam int MEM_GTAB = 5;

    logic clk = 0;
    logic rst_n = 0;
    always #5 clk = ~clk;

    logic start_in = 0;
    logic [$clog2(INSTR_DEPTH)-1:0] start_pc = '0;
    logic busy, done;

    logic [5:0] en = '0;
    logic [3:0] we = '0;
    logic [31:0] addr = '0;
    logic [31:0] din = '0;
    logic [31:0] instr_dout, wbuf_dout, ubuf_dout, param_dout, qp_dout, gtab_dout;

    accelerator_top #(
        .N(N), .RD_LAT(RD_LAT), .INSTR_DEPTH(INSTR_DEPTH), .UBUF_DEPTH(UBUF_DEPTH),
        .WBUF_DEPTH(WBUF_DEPTH), .PARAM_DEPTH(PARAM_DEPTH), .QP_DEPTH(QP_DEPTH),
        .ACC_DEPTH(ACC_DEPTH), .GELU_TABLES(GELU_TABLES)
    ) dut (
        .clk(clk), .rst_n(rst_n), .start_in(start_in), .start_pc(start_pc), .busy(busy), .done(done),
        .instr_clk(clk), .instr_rst_n(rst_n), .instr_en(en[MEM_INSTR]), .instr_we(we),
        .instr_addr(addr[IA-1:0]), .instr_din(din), .instr_dout(instr_dout),
        .wbuf_clk(clk), .wbuf_rst_n(rst_n), .wbuf_en(en[MEM_WBUF]), .wbuf_we(we),
        .wbuf_addr(addr[WA-1:0]), .wbuf_din(din), .wbuf_dout(wbuf_dout),
        .ubuf_clk(clk), .ubuf_rst_n(rst_n), .ubuf_en(en[MEM_UBUF]), .ubuf_we(we),
        .ubuf_addr(addr[UA-1:0]), .ubuf_din(din), .ubuf_dout(ubuf_dout),
        .param_clk(clk), .param_rst_n(rst_n), .param_en(en[MEM_PARAM]), .param_we(we),
        .param_addr(addr[PA-1:0]), .param_din(din), .param_dout(param_dout),
        .qp_clk(clk), .qp_rst_n(rst_n), .qp_en(en[MEM_QP]), .qp_we(we),
        .qp_addr(addr[QA-1:0]), .qp_din(din), .qp_dout(qp_dout),
        .gtab_clk(clk), .gtab_rst_n(rst_n), .gtab_en(en[MEM_GTAB]), .gtab_we(we),
        .gtab_addr(addr[GA-1:0]), .gtab_din(din), .gtab_dout(gtab_dout)
    );

    int errors = 0;
    int checks = 0;
    int writes = 0;
    int seg_errors = 0;
    int seg_checks = 0;
    int cycles = 0;

    task automatic ps_write(int id, logic [31:0] a, logic [31:0] d);
        @(negedge clk);
        en = 6'(1 << id);
        we = 4'hF;
        addr = a;
        din = d;
        @(negedge clk);
        en = '0;
        we = '0;
        writes++;
    endtask

    task automatic ps_read_ubuf(logic [31:0] a, output logic [31:0] d);
        @(negedge clk);
        en = 6'(1 << MEM_UBUF);
        we = 4'h0;
        addr = a;
        @(negedge clk);
        en = '0;
        repeat (RD_LAT - 1) @(negedge clk);
        d = ubuf_dout;
    endtask

    task automatic pulse_start(logic [31:0] pc);
        @(negedge clk);
        start_pc = pc[$clog2(INSTR_DEPTH)-1:0];
        start_in = 1;
        @(negedge clk);
        start_in = 0;
    endtask

    task automatic wait_done(string note);
        cycles = 0;
        while (!done && cycles < TIMEOUT) begin
            @(negedge clk);
            cycles++;
        end
        if (!done) begin
            $display("  [%s] TIMEOUT after %0d cycles (busy=%b)", note, cycles, busy);
            errors++;
            $finish;
        end
        $display("  [%s] done after %0d cycles", note, cycles);
        seg_errors = 0;
        seg_checks = 0;
    endtask

    task automatic check_word(logic [31:0] a, logic [31:0] expv, string label);
        logic [31:0] got;
        ps_read_ubuf(a, got);
        checks++;
        seg_checks++;
        if (got !== expv) begin
            if (errors < MAX_REPORT) begin
                $display("    %-18s row %0d lanes %0d-%0d: got %02h %02h %02h %02h  exp %02h %02h %02h %02h",
                         label, a / N, a % N, a % N + 3,
                         got[7:0], got[15:8], got[23:16], got[31:24],
                         expv[7:0], expv[15:8], expv[23:16], expv[31:24]);
            end
            errors++;
            seg_errors++;
        end
    endtask

    initial begin
        int fd;
        int code;
        int id;
        string path;
        string cmd;
        string label;
        string note;
        string rest;
        logic [31:0] a;
        logic [31:0] d;

        path = {TEST_DIR, TEST, ".txt"};
        void'($value$plusargs("TEST=%s", path));
        $display("tb_accelerator_top N=%0d RD_LAT=%0d test=%s", N, RD_LAT, path);
        fd = $fopen(path, "r");
        if (fd == 0) begin
            $display("  cannot open %s", path);
            $finish;
        end

        repeat (10) @(negedge clk);
        rst_n = 1;
        repeat (5) @(negedge clk);
        if (busy !== 1'b0 || done !== 1'b0) begin
            $display("  not idle after reset: busy=%b done=%b", busy, done);
            errors++;
        end

        note = "";
        while (!$feof(fd)) begin
            code = $fscanf(fd, "%s", cmd);
            if (code != 1) break;
            case (cmd)
                "#": begin
                    code = $fgets(rest, fd);
                end
                "w": begin
                    code = $fscanf(fd, "%d %h %h", id, a, d);
                    ps_write(id, a, d);
                end
                "s": begin
                    code = $fscanf(fd, "%h", a);
                    if (writes != 0) begin
                        $display("  loaded %0d words", writes);
                        writes = 0;
                    end
                    pulse_start(a);
                end
                "d": begin
                    if (note != "") begin
                        $display("  [%s] %0d checks  %s", note, seg_checks, seg_errors == 0 ? "PASS" : "FAIL");
                    end
                    code = $fscanf(fd, "%s", note);
                    wait_done(note);
                end
                "c": begin
                    code = $fscanf(fd, "%h %h %s", a, d, label);
                    check_word(a, d, label);
                end
                "e": begin
                    break;
                end
                default: begin
                    $display("  unknown command '%s'", cmd);
                    errors++;
                    break;
                end
            endcase
        end
        if (note != "") begin
            $display("  [%s] %0d checks  %s", note, seg_checks, seg_errors == 0 ? "PASS" : "FAIL");
        end
        $fclose(fd);

        if (busy !== 1'b0) begin
            $display("  busy still high at the end");
            errors++;
        end

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d checks)", checks);
        else             $display(" TESTS FAILED: %0d of %0d checks", errors, checks);
        $display("==============================================\n");
        $finish;
    end

endmodule
