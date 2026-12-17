# Golden model and end-to-end test

`golden.py` is a bit-exact integer model of the accelerator. For each test it builds a program, computes every result the way the hardware does, and writes a script for `tb_accelerator_top`.

## Generate tests

Run it with the MSYS2 Python (plain Python, no numpy):

```
C:\msys64\ucrt64\bin\python3.exe golden\golden.py
C:\msys64\ucrt64\bin\python3.exe golden\golden.py --n 16 --out golden\tests_n16
```

`--n` must match the testbench's `N`. Depths default to the testbench's values. Pass test names to generate only some of them, e.g. `... golden.py attention model`.

| Test | What it covers |
|---|---|
| matmul | plain matmul, weights from the weight buffer |
| matmul_ops | transpose, residual, GeLU tables 0 and 1, relu |
| layernorm | LN with cols not a multiple of N, plus a low-variance case |
| softmax | causal and non-causal, cols not a multiple of N |
| attention | QK^T and PV with `b_src` (K/V from the unified buffer), causal softmax |
| model | 2-layer, 2-head pre-LN transformer, with a SYNC after layer 0 |
| matmul_pad | chained matmuls with k and p not multiples of N |
| attention_odd, model_odd | sequence length N+5 and FFN size 3N+4 |

## Run in Vivado

Set `tb_accelerator_top` as the simulation top. Pick the test with the `TEST` generic, e.g. `TEST=attention`. `TEST_DIR` points at `golden/tests/`. Instead you can pass a full path with `-testplusarg TEST=C:/.../golden/tests/model.txt`. The `.mem` table files must be in the simulation directory, the same as for tb_layernorm and tb_softmax. Set the run time to `all`.

## Script format

The testbench reads and executes these lines in order:

- `w <mem> <byte_addr> <data>`: PS write through a BRAM port. mem: 0 instr, 1 wbuf, 2 ubuf, 3 param, 4 qp, 5 gtab
- `s <pc>`: pulse `start_in`
- `d <name>`: wait for `done`, then the checks that follow belong to checkpoint `<name>`
- `c <byte_addr> <data> <label>`: read one unified buffer word through the PS port and compare
- `e`: end

## Layout and padding

Every matrix uses the tile layout with tiles back to back: column tile t of an R-row matrix starts at `base + t*R`. That holds for weights in the weight buffer and for activations in the unified buffer, so K and V can be used as the B operand (`b_src`) directly.

The array always works in blocks of N rows, so when a dimension isn't a multiple of N, the last block reads past the matrix. That's harmless as long as padded lanes hold zeros:

- Input data is written with zero padded lanes.
- LayerNorm and softmax write 0 into padded lanes.
- A matmul writes 0 into padded output lanes because the padded qp lanes are left at zero (scale, bias and shift). GeLU(0) = 0, and the residual's padded lanes are zero too.

With that, m, k and p can be any size. `matmul_pad`, `attention_odd` and `model_odd` test this.

## Constraints

- d_head must be a multiple of N, because heads are addressed by whole column tiles (`base + h*(d_head/N)*m`).
- m <= ACC_DEPTH. LN and softmax rows can be at most MAX_ROW_TILES * N columns.
- With `b_src`, the K/V base address goes through `w_baddr`, which is `$clog2(WBUF_DEPTH)` bits, so K/V must sit below `WBUF_DEPTH` in the unified buffer.
