# int8 transformer accelerator on the RFSoC 4x2

A transformer accelerator written in SystemVerilog and running on the RFSoC 4x2 (Zynq UltraScale+ xczu48dr). It runs two models end to end on the FPGA fabric, with only the embedding steps left on the laptop:

- **CCT-4/3x2** (Compact Convolutional Transformer) on CIFAR-10;
- **BERT-Tiny** on SST-2 sentiment.

The board's outputs match the bit-exact Python golden model.

![Accelerator block diagram](docs/accelerator_top.png)

## Results

| Model | Float accuracy | Board accuracy (int8) | Accelerator time |
|---|---|---|---|
| CCT-4/3x2, CIFAR-10 | 91.22% | 91.14% | 0.74 ms |
| BERT-Tiny, SST-2 | 82.68% | 82.34% | 0.48 ms |

Accuracy is on the full test/validation sets (10,000 CIFAR-10 images, 872 SST-2 sentences). Accelerator time covers the accelerator alone; end-to-end time is longer due to the UART link (115200 baud).

## Architecture

- **32×32 weight-stationary systolic array**, int8 inputs with 32-bit accumulation. Weights are double-buffered, so the next tile loads while the current one computes.
- **Everything after the matmul is on chip:**
  - per-column requantization, with optional ReLU;
  - GeLU from 4 lookup tables;
  - residual add;
  - LayerNorm;
  - softmax, with optional causal mask.
- **Attention matmuls (Q·Kᵀ, A·V) read their second operand straight from the activation buffer**, with optional transpose, so they don't go back through the CPU.
- **256-bit instructions with 5 opcodes:** MATMUL, LN, SM, SYNC and HALT. A whole model is a single program in the instruction memory.
- **The ARM A53** loads the buffers over AXI, starts runs over GPIO and reads results back. It runs small bare-metal firmware that the laptop talks to over UART.

Per-module details, with state machines and cycle counts, are in [docs/modules.md](docs/modules.md).

## How it works

1. **Train** the model in PyTorch: CCT from scratch, BERT-Tiny fine-tuned on SST-2.
2. **Calibrate** with fake quantization: run the float model with int8 rounding simulated, and pick each activation's scale (99.99th percentile).
3. **Quantize:**
   - per-channel int8 weights;
   - per-column requantization scale, shift and bias;
   - residual scales;
   - LayerNorm γ/β;
   - GeLU tables.
4. **Generate the program** with the golden model. It lays out every tensor in the buffers and emits the instructions, while computing the expected output.
5. **Run:** the host script writes everything to the board, starts it, reads back the logits, and finishes the last step on the laptop.

## Repository layout

| Path | Contents |
|---|---|
| `project_coop.srcs/sources_1/new/` | RTL and the softmax/LayerNorm `.mem` tables |
| `project_coop.srcs/sim_1/new/` | Testbenches |
| `project_coop.srcs/sources_1/bd/` | Block design (PS, AXI BRAM controllers, GPIO) |
| `system_wrapper.xsa` | Exported hardware, including the bitstream |
| `platform/`, `accel_app/` | Vitis platform and the bare-metal firmware (`accel_app/src/accel_server.c`) |
| `golden/` | Bit-exact Python model and test generator ([golden/README.md](golden/README.md)) |
| `model/host.py` | Laptop side of the UART protocol |
| `model/quant_utils.py`, `model/fakequant_utils.py` | Shared quantization helpers |
| `model/cct/` | CCT pipeline: fake-quant, quantization, program generator, demo |
| `model/bert-tiny/` | BERT-Tiny pipeline: fine-tuning, fake-quant, quantization, program generator, demo |
| `model/Compact-Transformers/` | Upstream CCT code (submodule) |
| `docs/` | Module documentation and the block diagram |

## Running it

**Requirements:**
- the RFSoC 4x2 connected over USB (UART);
- Vitis 2026.1, to build `accel_app` and program the board;
- Python with PyTorch, torchvision, transformers, datasets and pyserial.

**1. Program the board** from Vitis (Run on `accel_app`). The firmware prints `READY` once it's up.

**2. Check the link:**

```
cd model
python host.py COM4
```

**3. CCT demo**, run from `model/cct`. `--load` writes the program and weights, and is only needed once after programming the board:

```
python demo_setup.py COM4 --load cct4_prog.txt --image image_cat.jpg
python demo_setup.py COM4 --index 0 --count 1000 --golden
```

**4. BERT demo**, run from `model/bert-tiny`:

```
python demo_setup_bert.py COM4 --load --text "a gripping, beautifully acted film"
python demo_setup_bert.py COM4 --interactive
python demo_setup_bert.py COM4 --count 872 --golden
```

Replace `COM4` with your board's serial port.

The scripts wait for the firmware's `READY` line, which is printed only once, at boot. Add `--no-ready` to every run after the first one.

**Rebuilding the programs** after changing a model:

- **CCT**, in `model/cct`:
  ```
  python cct_fakequant.py --ckpt cct4.pth
  python quant_cct.py
  python gen_cct.py
  ```
- **BERT**, in `model/bert-tiny`:
  ```
  python bert_finetune.py
  python bert_fakequant.py
  python quant_bert.py
  ```
  The BERT demo generates its programs itself, since instructions depend on sentence length.

## Limitations and future work

- **Ethernet instead of UART.** UART makes each run take seconds, while the accelerator itself takes under a millisecond.
- **Use DRAM.** Weights and activations currently fit in 1 MB of on-chip memory. Storing them in the board's DDR4 and streaming them in would allow much larger models. Target is GPT-2.
- **KV cache.** Might be needed for autoregressive (text-generating) models.
- **Overlapping operations.** The sequencer waits for each MATMUL, LayerNorm or softmax to finish before starting the next, so the array sits idle during LayerNorm and softmax. Running them in parallel would save cycles.
