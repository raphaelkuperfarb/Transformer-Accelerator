`timescale 1ns / 1ps

module tb_mac_unit;

    localparam int CYCLES = 2000;
    localparam int MAX_REPORT = 10;

    logic clk = 0;
    logic switch_weights_in, switch_weights_out;
    logic ld_en;
    logic signed [7:0] weight_in_top, weight_in_left, weight_out;
    logic transpose;
    logic signed [8:0] act_in, act_out;
    logic signed [31:0] psum_in, psum_out;

    logic signed [7:0] m_reg1 = 'x;
    logic signed [7:0] m_reg2 = 'x;
    logic signed [7:0] exp_w_out;
    logic signed [31:0] exp_psum;
    int errors = 0;
    int checks = 0;

    always #5 clk = ~clk;

    mac_unit dut (.*);

    function automatic logic signed [7:0] pick8();
        case ($urandom_range(0, 5))
            0: return 8'sh80;
            1: return 8'sh7F;
            2: return 8'sd0;
            default: return 8'($urandom);
        endcase
    endfunction

    function automatic logic signed [8:0] pick9();
        case ($urandom_range(0, 5))
            0: return -9'sd128;
            1: return 9'sd255;
            2: return 9'sd0;
            default: return 9'($urandom_range(0, 383)) - 9'sd128;
        endcase
    endfunction

    task automatic check(string what, logic signed [31:0] got, logic signed [31:0] exp, int t);
        if ($isunknown(exp)) return;
        checks++;
        if (got !== exp) begin
            if (errors < MAX_REPORT) $display("  %s @ cycle %0d: got %0d, expected %0d", what, t, got, exp);
            errors++;
        end
    endtask

    task automatic cycle(int t, logic sw, logic ld, logic signed [7:0] w, logic signed [8:0] a, logic signed [31:0] p, logic tr = 1'b0);
        @(negedge clk);
        switch_weights_in = sw;
        ld_en = ld;
        transpose = tr;
        weight_in_top = tr ? 8'($urandom) : w;
        weight_in_left = tr ? w : 8'($urandom);
        act_in = a;
        psum_in = p;
        #1;
        exp_w_out = sw ? m_reg1 : m_reg2;
        check("weight_out", weight_out, exp_w_out, t);
        exp_psum = (sw ? m_reg2 : m_reg1) * a + p;
        @(posedge clk);
        if (ld) begin
            if (sw) m_reg1 = w;
            else    m_reg2 = w;
        end
        #1;
        check("act_out", act_out, a, t);
        check("psum_out", psum_out, exp_psum, t);
    endtask

    initial begin
        $display("tb_mac_unit");
        cycle(0, 1'b0, 1'b1, 8'sd5,  8'sd0, 32'sd0);
        cycle(1, 1'b1, 1'b1, -8'sd3, 8'sd0, 32'sd0);
        cycle(2, 1'b1, 1'b0, 8'sd0,  8'sd7, 32'sd100);
        cycle(3, 1'b0, 1'b0, 8'sd0,  8'sd7, 32'sd100);
        cycle(4, 1'b0, 1'b1, 8'sh80, 8'sh80, 32'sd0);
        cycle(5, 1'b1, 1'b0, 8'sd0,  8'sh80, 32'sd0);
        cycle(6, 1'b0, 1'b1, 8'sd9,  8'sd0, 32'sd0, 1'b1);
        cycle(7, 1'b1, 1'b0, 8'sd0,  8'sd3, 32'sd1, 1'b1);
        cycle(8, 1'b1, 1'b1, -8'sd6, 8'sd2, 32'sd0, 1'b1);
        cycle(9, 1'b0, 1'b0, 8'sd0,  8'sd2, 32'sd0, 1'b0);
        cycle(10, 1'b0, 1'b1, 8'sh80, 9'sd255, 32'sd0);
        cycle(11, 1'b1, 1'b0, 8'sd0,  9'sd255, 32'sd0);
        for (int t = 12; t < CYCLES; t++)
            cycle(t, 1'($urandom_range(0, 1)), 1'($urandom_range(0, 1)), pick8(), pick9(), 32'($urandom), 1'($urandom_range(0, 1)));

        $display("\n==============================================");
        if (errors == 0) $display(" ALL TESTS PASSED  (%0d checks)", checks);
        else             $display(" TESTS FAILED: %0d of %0d checks", errors, checks);
        $display("==============================================\n");
        $finish;
    end

endmodule
