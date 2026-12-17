`timescale 1ns / 1ps

module gen_softmax_tables;

    parameter real SCALE = 0.0625;
    parameter string EXP_FILE = "exp_tables.mem";
    parameter string INV_FILE = "inverse_tables.mem";

    initial begin
        int f;
        f = $fopen(EXP_FILE, "w");
        for (int d = 0; d < 256; d++) begin
            $fdisplay(f, "%04h", $rtoi($floor(65535.0 * $exp(-d * SCALE) + 0.5)));
        end
        $fclose(f);
        f = $fopen(INV_FILE, "w");
        for (int i = 0; i < 256; i++) begin
            $fdisplay(f, "%04h", $rtoi($floor(65536.0 / (256 + i) + 0.5)));
        end
        $fclose(f);
        $display("wrote %s and %s (SCALE=%f)", EXP_FILE, INV_FILE, SCALE);
        $finish;
    end

endmodule
