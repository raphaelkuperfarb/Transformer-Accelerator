# Accelerator modules

An int8 transformer accelerator for the RFSoC 4x2 (xczu48dr). The ARM A53 loads instructions, weights and parameters over AXI, starts a run over GPIO, and reads results back from the unified buffer.

![Top-level block diagram](accelerator_top.png)

All RTL is in `project_coop.srcs/sources_1/new/`. Default parameters: `N = 32` (array size), `RD_LAT = 1` (BRAM read latency), 100 MHz clock.

## Overview

| Module | Role |
|---|---|
| `accelerator_top_wrapper` | Verilog shell so the design can sit in the block design |
| `accelerator_top` | Connects everything |
| `sequencer` | Holds the program, fetches and decodes instructions |
| `controller` | Runs one matmul: tiling, weight loads, streaming, readout |
| `weight_buffer` | Weight matrices |
| `unified_buffer` | Activations, inputs and outputs of every op |
| `ubuf_portb_mux` | Picks who uses the unified buffer's port B |
| `ubuf_addr_shiftreg` | Lines up CPU reads of the unified buffer |
| `acts_setup` | Skews activation rows into the array |
| `array` | 32×32 systolic array of `mac_unit`s |
| `mac_unit` | One multiply-accumulate cell |
| `output_deskew` | Un-skews the array's results |
| `accumulator` | 32-bit partial sums across K tiles |
| `qp_buffer` | Per-column requantization scale, bias, shift |
| `requantize` | 32-bit → int8, optional ReLU |
| `GeLU` / `gelu_table` | GeLU by table lookup |
| `residual_add` | Adds a skip connection |
| `param_buffer` | LayerNorm γ and β |
| `layernorm` | LayerNorm over rows |
| `softmax` | Softmax over rows, in place |

## Data layout

Matrices in the unified and weight buffers are stored as 32-column tiles. Each buffer row is 32 bytes, one int8 per column. A matrix with `R` rows and `C` columns takes `ceil(C/32)` tiles. Tile `t` covers columns `32t … 32t+31` and starts at row `base + t·R`. Unused columns are zero.

## Instruction format

Instructions are 256 bits (8 × 32-bit words). Fields that an opcode doesn't use are ignored.

| Bits | Field | Used by |
|---|---|---|
| 3:0 | opcode: 0 HALT, 1 MATMUL, 2 LN, 3 SM, 4 SYNC | all |
| 20:4 | `m`: rows | MATMUL, LN, SM |
| 37:21 | `k`: inner size (MATMUL), columns (LN, SM) | MATMUL, LN, SM |
| 54:38 | `p`: output columns | MATMUL |
| 68:55 | `acts`: input base row | MATMUL, LN, SM |
| 82:69 | `w`: weight base row | MATMUL |
| 96:83 | `out`: output base row | MATMUL, LN |
| 110:97 | `res`: residual base row | MATMUL |
| 111 | `b_src`: weights come from the unified buffer | MATMUL |
| 112 | `transpose`: use the weight tile transposed | MATMUL |
| 113 | `res_en`: add the residual | MATMUL |
| 114 | `relu` | MATMUL |
| 115 | `gelu_en` | MATMUL |
| 116 | `causal`: mask the upper triangle | SM |
| 132:117 | `res_scale` | MATMUL |
| 148:133 | `y_scale` | MATMUL |
| 153:149 | `res_shift` | MATMUL |
| 163:154 | `qp`: qp buffer base row (MATMUL), param base row (LN) | MATMUL, LN |
| 165:164 | `gelu_sel`: which GeLU table | MATMUL |
| 166 | `uns`: activations are unsigned (0…255) | MATMUL |

`golden/golden.py` (`encode`) builds these words and is the bit-exact reference for every operation below.

---

## accelerator_top_wrapper

A plain Verilog wrapper around `accelerator_top`. Vivado's block design can't use a SystemVerilog file as a module reference, so this file passes every port through unchanged.

## accelerator_top

The top level. It instantiates every module below and adds a little glue logic:

- **Six memory ports for the CPU** (instr, wbuf, ubuf, param, qp, gtab). Each one is a 32-bit BRAM-controller interface: `*_en`, `*_we`, `*_addr`, `*_din`, `*_dout`.
- **Only `ubuf_dout` returns data.** The other five `*_dout` ports are tied to 0, so those memories are write-only from the CPU.
- **Run control:** `start_in` and `start_pc` start a run. `busy` is high while running. `done` is set when the program halts or reaches a SYNC, and is cleared by the next start. `start_in` is level-sensitive, so the CPU must pulse it.
- **Unified buffer port A:** the CPU has it whenever the accelerator is idle or finished. During a run it goes to the matmul, residual, LayerNorm or softmax reads.
- **Array weight source:** the array's weights come from the weight buffer, or from unified buffer port B when `b_src` is set.

## sequencer

Holds the program and runs it, one instruction at a time. The instruction memory is 512 × 256 bits. The CPU writes it one 32-bit word at a time, and only while the sequencer is in IDLE.

| State | Cycles | What happens | Next |
|---|---|---|---|
| IDLE | until `start_in` | `busy` low; on start, PC ← `start_pc` | FETCH |
| FETCH | `RD_LAT` | reads the instruction at PC | DECODE |
| DECODE | 1 | checks the opcode | ISSUE for MATMUL / LN / SM, PAUSE for SYNC, IDLE for HALT (pulses `done`) |
| ISSUE | 1 | drives the decoded fields and a one-cycle start to the controller, `layernorm` or `softmax` | WAITING |
| WAITING | until that unit is done | holds the fields steady | FETCH, PC + 1 |
| PAUSE | until `start_in` | `done` high, so the CPU can use the buffers mid-program | FETCH, PC + 1 |

## controller

Runs one MATMUL: `out[m×p] = acts[m×k] · W[k×p]`, followed by requantize, optional GeLU and optional residual. The matrices are split into 32×32 tiles: `k_blocks = ceil(k/32)` along K and `p_blocks = ceil(p/32)` along P.

| State | Cycles | What happens | Next |
|---|---|---|---|
| IDLE | until `start` | latches sizes, addresses and flags | INIT, or DONE if `m`, `k` or `p` is 0 |
| INIT | 1 | sets the weight address steps (different when `transpose`) | PRELOAD |
| PRELOAD | N | loads the first 32×32 weight tile, one row per cycle | STREAM |
| STREAM | `m` (at least `3N−2` if more tiles follow) | streams the `m` activation rows of this K tile through the array. From cycle `2N−2` it also loads the **next** weight tile into the cells' other register | NEXT_K |
| NEXT_K | 1 | moves to the next K tile (activation address + `m`) | STREAM, or DRAIN after the last K tile |
| DRAIN | `2N + 2` | waits for the last results to leave the array and land in the accumulator | READOUT |
| READOUT | `m + 4` | reads the `m` rows out of the accumulator through requantize → GeLU → residual add, into the unified buffer | NEXT_P |
| NEXT_P | 1 | moves to the next P tile: K back to 0, output and residual address + `m` | STREAM, or DONE after the last P tile |
| DONE | 1 | `done` pulse | IDLE |

- **No PRELOAD between tiles.** Weights are double-buffered: the next tile is already loaded during STREAM, and `switch_weights` swaps the registers. Only the first tile costs a PRELOAD.
- **K tiles accumulate.** The first K tile writes the accumulator; later ones add into it.
- **Flags:** `transpose` uses the tile transposed (`W` stored as `p×k`, for Q·Kᵀ); `uns` treats activations as unsigned (softmax probabilities in A·V).

## weight_buffer

A simple dual-port BRAM, 16K rows × 32 bytes (512 KB). The CPU writes 32-bit words. The controller reads a whole row of 32 int8 weights per cycle.

## unified_buffer

A true dual-port BRAM, 16K rows × 32 bytes (512 KB), with byte write enables on both ports. It holds the model input, all intermediate activations and the outputs.

- **Port A:** CPU reads and writes, or accelerator reads (activations, residual rows, LayerNorm and softmax input).
- **Port B:** accelerator writes (matmul results, LayerNorm and softmax output), or weight reads when `b_src` is set.

## ubuf_portb_mux

Picks what drives unified buffer port B, in priority order:

1. the matmul result write;
2. the LayerNorm write;
3. the softmax write;
4. otherwise, a weight read for `b_src` matmuls.

## ubuf_addr_shiftreg

A unified buffer row is 32 bytes, but the CPU reads 4 bytes at a time. This module delays the "which word of the row" bits by the read latency, so `ubuf_dout` returns the word the CPU actually asked for.

## acts_setup

Skews activations before they enter the array: row `i` is delayed by `i` cycles, so each value reaches its cell at the right time. The `switch_weights` signal is skewed the same way, so each row of cells swaps weight registers in step with its data.

## array

A 32×32 weight-stationary systolic array built from `mac_unit`s. Each cell holds a weight:

- activations flow left to right;
- partial sums flow top to bottom;
- the bottom row outputs one 32-bit result per column.

Activations are widened to 9 bits: sign-extended normally, zero-extended when `uns` is set.

## mac_unit

One cell of the array. Each cycle it computes `psum_out = weight × act_in + psum_in`.

- It has two weight registers. One is used for compute while the other loads, and `switch_weights` picks which.
- Weights shift in from the top, or from the left when `transpose` is set.

## output_deskew

Undoes the skew: column `i` is delayed by `N−1−i` cycles, so all 32 results of a row come out on the same cycle.

## accumulator

Stores 32-bit partial sums, 1024 rows × 32 values.

- On the first K tile, a row is written as is. On later K tiles (`accumulate`), it's read back, added to the new row, and written again.
- During readout (`rd_sel`), the read port is used to send finished rows to `requantize`.

## qp_buffer

Per-output-column requantization parameters: a 32-bit scale, a 32-bit bias and a 6-bit shift for each of the 32 columns. It has 512 rows, one row per 32-column output tile. The controller reads row `qp + p_tile`.

The CPU writes 4 words per column: word 0 is the scale, word 1 the bias, word 2 the shift (low 8 bits), and word 3 is unused.

## requantize

Turns 32-bit accumulator values into int8, per column:

`out = sat8(((acc + bias) · scale + 2^(shift−1)) >> shift)`

- Saturation clamps the result to −128…127.
- With `relu`, negative results become 0.

The result is registered, so it takes 1 cycle.

Note: This unit also handles the `1/√dk` from softmax, the quantization script includes it in the QKᵀ matmul's requant scale.

## GeLU / gelu_table

`gelu_table` holds 4 tables of 256 int8 entries. It keeps one copy per lane, in distributed RAM, so all 32 lanes look up in parallel. The CPU writes one entry per 32-bit word: the low byte is used, and the word index is `table·256 + entry`.

`GeLU` looks up entry `{gelu_sel, x}`, where the int8 input `x` is used as an unsigned byte index. When `gelu_en` is low, the value passes through unchanged. Either way it takes 1 cycle.

Different layers have different scales, which is why there are 4 tables.

## residual_add

Adds a skip connection, per lane:

`out = sat8((res · res_scale + y · y_scale + 2^(shift−1)) >> shift)`

- `res` is a row read from the unified buffer at `res + row`.
- `y` is the GeLU output.
- Both scales are unsigned 16-bit.

When `res_en` is low, `y` passes through unchanged. It takes 1 cycle.

## param_buffer

LayerNorm parameters: 1024 rows. Each row holds 32 entries of `{γ[31:16], β[15:0]}`, both signed 16-bit with 8 fractional bits. The CPU writes one entry per word, and `layernorm` reads a whole row per cycle.

## layernorm

LayerNorm over each row of an `rows × cols` matrix, written to `out`. It supports up to 1024 columns. Below, `c = ceil(cols/32)` is the number of tiles per row.

| State | Cycles | What happens | Next |
|---|---|---|---|
| IDLE | until `start` | latches sizes and addresses | LOAD_PARAMS, or DONE if `cols` is 0 |
| LOAD_PARAMS | `c + RD_LAT` | reads this layer's γ and β (`c` rows from `param_buffer`) into local buffers, once per instruction | SUM |
| SUM | `c + RD_LAT` | reads the row's `c` tiles into a row buffer and accumulates `Σx` and `Σx²` | INVERSE |
| INVERSE | 1 | `var = n·Σx² − (Σx)² + eps`, then `1/√var` from a 512-entry table (`rsqrt_tables.mem`), normalized by the leading bit | PREMULTIPLY |
| PREMULTIPLY | 1 | precomputes `n·rsqrt` and `rsqrt·Σx`, so each element needs only one multiply-subtract | NORMALIZE |
| NORMALIZE | `c` | one tile per cycle: `z = (n·x − Σx)·rsqrt`, `y = z·γ + β`, saturate to int8, write | SUM for the next row, or DONE |
| DONE | 1 | `done` pulse | IDLE |

A row takes `2c + 3` cycles (7 for 64 columns).

## softmax

Softmax over each row of an `rows × cols` matrix, written back **in place** as unsigned 8-bit values (`k/256`, saturated at 255). It supports up to 1024 columns. `c = ceil(cols/32)`.

| State | Cycles | What happens | Next |
|---|---|---|---|
| IDLE | until `start` | latches sizes, address and `causal` | LOAD |
| LOAD | `c + RD_LAT` | reads the row into a row buffer; resets the max and the sum | FIND_MAX |
| FIND_MAX | `c` | one tile per cycle through a 32-input comparator tree | COMPUTE |
| COMPUTE | `c` | sums `exp(max − x)` from a 256-entry table (`exp_tables.mem`), one tile per cycle | INVERSE |
| INVERSE | 1 | `1/sum` from a 256-entry table (`inverse_tables.mem`), normalized by the leading bit | MULTIPLY |
| MULTIPLY | `c` | writes `exp(max − x) · (1/sum)` back, one tile per cycle | LOAD for the next row, or DONE |
| DONE | 1 | `done` pulse | IDLE |

A row takes `4c + 2` cycles (10 for 64 columns). With `causal` set, columns after the row index are left out of the max and the sum, and written as 0.

The exp table fixes the input scale at 1/16 per step (inputs cover ±8). That's why the QKᵀ matmul's requant scale includes the `1/(√d · 0.0625)` factor.
