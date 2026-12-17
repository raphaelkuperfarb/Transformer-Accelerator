`timescale 1ns / 1ps

module gen_layernorm_tables;

    parameter string RSQRT_FILE = "rsqrt_tables.mem";

    initial begin
        int f;
        f = $fopen(RSQRT_FILE, "w");
        for (int m = 0; m < 512; m++) begin
            if (m < 128) $fdisplay(f, "%04h", 0);
            else         $fdisplay(f, "%04h", $rtoi($floor(524288.0 / $sqrt(2.0 * m) + 0.5)));
        end
        $fclose(f);
        $display("wrote %s", RSQRT_FILE);
        $finish;
    end

endmodule
