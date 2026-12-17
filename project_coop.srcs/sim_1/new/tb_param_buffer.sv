`timescale 1ns / 1ps

module tb_param_buffer;

    localparam int N = 8;
    localparam int DEPTH = 64;
    localparam int RD_LAT = 1;
    localparam int AW = $clog2(DEPTH);
    localparam int WWA = $clog2(DEPTH * N);
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic rst_n;
    logic wr_valid;
    logic [WWA-1:0] wr_addr;
    logic [31:0] wr_data;
    logic rd_en;
    logic [AW-1:0] rd_addr;
    logic signed [N-1:0][15:0] gamma, beta;
    logic rd_valid;

    typedef struct {
        int addr;
        logic [N-1:0][31:0] data;
        int issued;
    } rd_t;

    logic [N-1:0][31:0] model [DEPTH];
    rd_t pending [$];
    int cyc = 0;
    int errors = 0;
    int checks = 0;
    bit running = 0;

    always #5 clk = ~clk;
    always @(posedge clk) cyc++;

    param_buffer #(.N(N), .DEPTH(DEPTH), .RD_LAT(RD_LAT)) dut (.*);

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
                for (int i = 0; i < N; i++) begin
                    if (gamma[i] !== $signed(r.data[i][31:16])) err($sformatf("addr %0d lane %0d: gamma %0d, expected %0d", r.addr, i, gamma[i], $signed(r.data[i][31:16])));
                    if (beta[i]  !== $signed(r.data[i][15:0]))  err($sformatf("addr %0d lane %0d: beta %0d, expected %0d", r.addr, i, beta[i], $signed(r.data[i][15:0])));
                end
            end
        end else if (rd_valid !== 1'b0) begin
            err($sformatf("rd_valid is %b @ cycle %0d", rd_valid, cyc));
        end
    end

    function automatic logic [31:0] rand_lane();
        case ($urandom_range(0, 3))
            0: return {16'h8000, 16'h7FFF};
            1: return {16'h7FFF, 16'h8000};
            default: return $urandom;
        endcase
    endfunction

    task automatic step(bit wr, int wa, bit rd, int ra);
        @(negedge clk);
        wr_valid = wr;
        rd_en = rd;
        wr_addr = WWA'(wa);
        rd_addr = AW'(ra);
        if (wr) begin
            wr_data = rand_lane();
            model[wa / N][wa % N] = wr_data;
        end
        if (rd) pending.push_back('{ra, model[ra], cyc});
    endtask

    initial begin
        $display("tb_param_buffer: N=%0d, DEPTH=%0d, RD_LAT=%0d", N, DEPTH, RD_LAT);
        rst_n = 0;
        wr_valid = 0;
        rd_en = 0;
        wr_addr = '0;
        rd_addr = '0;
        wr_data = '0;
        repeat (3) @(negedge clk);
        rst_n = 1;
        running = 1;

        for (int a = 0; a < DEPTH * N; a++) step(1, a, 0, 0);
        for (int a = 0; a < DEPTH; a++) step(0, 0, 1, a);
        repeat (2000) begin
            automatic int wa = $urandom_range(0, DEPTH * N - 1);
            automatic int ra = $urandom_range(0, DEPTH - 1);
            automatic bit wr = $urandom_range(0, 1);
            automatic bit rd = $urandom_range(0, 1);
            if (wr && rd && wa / N == ra) ra = (ra + 1) % DEPTH;
            step(wr, wa, rd, ra);
        end
        step(0, 0, 0, 0);
        repeat (RD_LAT + 3) @(negedge clk);
        if (pending.size() != 0) err($sformatf("%0d reads never returned rd_valid", pending.size()));

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d reads checked, gamma/beta split per lane)", checks);
        else             $display(" TESTS FAILED: %0d errors", errors);
        $display("==============================================\n");
        $finish;
    end

endmodule
