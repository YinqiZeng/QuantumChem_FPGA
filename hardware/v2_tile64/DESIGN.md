> **Folder names in this repository.** This note was written before the files were moved into this repo.
> Old name → new folder: `mlp_fpga/` → `hardware/v1_baseline/`, `mlp_fpga_parallel/` → `hardware/v2_tile64/`,
> `mlp_fpga_v3/` → `hardware/v3_dual_atom/`, `mlp_fpga_v4/` → `hardware/v4_full_parallel/`.
> RTL is now in `rtl/` (was `rtl/gcn/`); built bitstreams and reports are in `build/` (was `gcn_generated/arena_release/`).
> The host and training scripts are in `software/`; the trained checkpoint is in `model/isc_gcn_run/`.

# How the GCN runs on the Nexys A7, and what was changed to speed it up

## 1. What the model computes

`ArenaISCGCN` (in `gcn_train_property.py`) is:

```
x (N atoms x 9 integer features)
H1 = ReLU( Â · (X  · W1) + b1 )      9  -> 128
H2 = ReLU( Â · (H1 · W2) + b2 )      128 -> 128
H3 =       Â · (H2 · W3) + b3        128 -> 128   (no ReLU)
g  = mean over atoms of H3            128
y  = W6 · ReLU(W5 · ReLU(W4 · g + b4) + b5) + b6   128 -> 128 -> 64 -> 1
```

`Â = D^-1/2 (A + I) D^-1/2` is the normalized adjacency with self-loops, the same one that PyG's `GCNConv` builds.
For an edge j→i the coefficient is `1/sqrt(deg_i · deg_j)`, where the degrees include the self-loop.

Each GCN layer is two different operations:

| Step | Math | Kind of work | FPGA module |
|---|---|---|---|
| Projection (the "combine" step) | `P = H · W` | Dense matrix multiply, N×F_in times F_in×F_out | `dense_engine.sv` |
| Aggregation | `H'_i = b + Σ_j Â_ij · P_j` | Sparse matrix multiply (SpMM): one scaled vector add per edge | `gcn_aggregate.sv` |

The order is projection first, then aggregation, which is the same as PyG's.
For layers 2 and 3 this order makes no difference to the work (128→128).
For layer 1 it matters: see suggestion C.

## 2. How the hardware is organised

```
UART -> uart_protocol -> gcn_core ------------------------------------------+
                           | graph_normalize: degree count, CSR, coeffs     |
                           | feature RAM A <-> dense_engine -> feature RAM B |
                           | feature RAM A <- gcn_aggregate <- feature RAM B |
                           | mean_pool (A -> B), MLP via dense_engine        |
                           | scalar_head (final 64 -> 1)                    |
```

* **Fixed point.** Activations are Q8.8 (16-bit with 8 fractional bits), weights are Q4.12, edge coefficients are Q2.14 and accumulators are 48-bit.
  A product of an activation and a weight has 8+12 = 20 fractional bits, so `requantize` shifts right by `WEIGHT_FRAC` (12) to get back to Q8.8.
  It rounds half away from zero, applies ReLU and saturates to int16.
  After aggregation it shifts by `COEFF_FRAC` (14) instead.
  The Python integer model `fixed_point()` in `sim/gcn_fixture.py` mirrors this bit for bit, and the testbench compares every RAM write against it.
* **Lanes.** `LANES = 8`. A feature RAM word holds 8 consecutive channels of one atom: address = `atom*GROUPS + channel/8`, with 16 "groups" for 128 channels.
  The RAM is split into 8 banks (`banked_ram.sv`), so a single read returns all 8 channels.
* **Ping-pong buffers.** Each GCN layer reads RAM A, writes its projection to B, then aggregates B back into A.
  Nothing goes off-chip, so the whole graph lives in BRAM (256 atoms × 128 channels × 16 bits = 512 Kb per buffer).
* **Graph preprocessing on chip** (`graph_normalize.sv`).
  It counts in-degrees, builds a CSR row table (destination → its range of edges, with a self-loop appended to each row), then computes each coefficient from a 1/sqrt ROM.
  This runs once per molecule and is shared by all three layers.

## 3. How the matrix multiply works (and why it was slow)

A dense layer computes, for every atom n and output channel o, `y[n,o] = b[o] + Σ_i x[n,i]·W[o,i]`.
The engine is **output-stationary**: 8 MAC lanes each own one output channel of the current (atom, output group) pair and accumulate over all inputs i before writing.

**Original schedule.** On each clock it read one feature word (8 channels), *used one of them*, and broadcast that single activation to the 8 lanes.
Each lane multiplied it by its own weight, read from an 8-bank weight RAM.
That is 8 MACs per clock, so a 128-input dot product takes 128 cycles plus about 6 cycles of control.

```
cycles per dense layer ≈ N_atoms × (F_out/8) × (F_in + 6)
layer 2 for ethanol (9 atoms): 9 × 16 × 134 = 19,296   <- measured 19,297
```

The two 128×128 projections took 79% of the ethanol run.
The board has 240 DSP48 slices and the baseline used 23 of them (10%).

Aggregation had the same kind of problem at a smaller scale.
For each (atom, group) it spent about 7 cycles on control (ROW, INIT, DRAIN, ADD_BIAS, STORE) around only deg+1 ≈ 3 cycles of useful work.

## 4. What was changed (simulation passes bit-exactly)

There are two side-by-side projects in the workspace root.
Each has its own RTL, testbenches, constraints, build and sim scripts, and generated outputs:

| Folder | Version | Arena bitstream |
|---|---|---|
| `mlp_fpga/` | Original (baseline), unchanged | `mlp_fpga/gcn_generated/arena_release/nexys_gcn.bit` |
| `mlp_fpga_parallel/` | Accelerated (this document) | `mlp_fpga_parallel/gcn_generated/arena_release/nexys_gcn.bit` |

Only four RTL files differ: `gcn_config.sv`, `gcn_core.sv`, `dense_engine.sv` and `gcn_aggregate.sv`.
Both bitstreams accept the same exported model (`weights.bin`) and the same host commands, so you can program one, run `gcn_fpga.py infer`, then program the other and compare.

Commands for the accelerated version, run from the workspace root (`mlp_fpga_parallel/gcn_build.tcl` has no Vivado project file, so use batch mode):

```powershell
.\mlp_fpga_parallel\gcn_sim.ps1 -Arena -OutputDir .\mlp_fpga_parallel\gcn_generated\arena_sim
& 'C:\Xilinx\Vivado\2022.2\bin\vivado.bat' -mode batch -source .\mlp_fpga_parallel\gcn_build.tcl -tclargs arena .\mlp_fpga_parallel\gcn_generated\arena_release
```

Keep the same commands with `mlp_fpga` for the baseline.

### 4.1 Dense engine: 8 inputs × 8 outputs per clock (64 MACs)

* The weight RAM is regrouped from 8 banks into **64 banks** (`TILE = LANES²`).
  Packed weight word `w` (8 output-lane weights) is stored in row `w/8`, slot `w%8`.
  A single read therefore returns an **8-input × 8-output weight tile**.
  The host's `weights.bin` layout, the UART protocol and `gcn_fpga.py` are **unchanged**.
  Only the address decoding in `gcn_core.sv` changed.
  BRAM use is about the same: 64 RAMB18 instead of 8 × 4 RAMB36.
* Each issue cycle the engine reads one feature word (8 input channels of an atom) and one weight row.
  Lane `o` then computes `Σ_k x[k]·W[k][o]` with 8 multipliers, a two-level adder tree and the accumulator.
  This raises throughput from 8 to 64 MACs per clock.
* Pipeline: RAM → operand registers → product registers (inside the DSPs) → half-sums → accumulate.
  The bias is loaded during the first issue cycle, so the separate BIAS_READ and INIT_MAC states are gone.
* Layer 1 has 9 inputs, so its weight groups are not 8-aligned.
  It uses a serial mode: the one activation is placed in the slot of the row that holds its weights, and the other slots are zero.
  The core picks the parallel path automatically when `inputs % LANES == 0` and the base address is aligned.
  Define `GCN_DENSE_SERIAL` to force the old one-input-per-cycle schedule for comparison.

```
new cycles per parallel dense layer ≈ N × (F_out/8) × (F_in/8 + 6)
layer 2 for ethanol: 9 × 16 × 22 = 3,168   <- measured 3,169 (6.1× faster)
```

### 4.2 Aggregation: streaming, no bubbles between channel groups

Every issued edge now carries tags through the pipeline: `first`, `last`, the group and the atom.
The first edge of a group loads `bias + product` into the accumulator.
The last edge's result is requantized and written one stage later, while the next group is already being issued.
Adding the bias first is exact because the accumulator holds exact integers.

```
cycles ≈ N × 2 + 16 × (directed edges + self-loops)
ethanol: 9×2 + 16×25 = 418   <- measured 424 per layer (was 1,265)
```

### 4.3 Measured results (XSim, Arena 128-channel build, 100 MHz)

| Fixture | Baseline cycles | New cycles | Speed-up |
|---|---:|---:|---:|
| One atom | 8,598 | 2,059 | 4.2× |
| Ethanol (9 atoms incl. H) | 48,574 (486 µs) | 11,107 (111 µs) | 4.4× |
| 256 atoms, 1,024 edges | 1,297,281 (12.97 ms) | 304,912 (3.05 ms) | 4.3× |
| Saturation test | 33,583 | 7,714 | 4.4× |

All raw outputs, saturation counts and every intermediate RAM write match the integer reference.
The 64-channel build also passes bit-exactly, and its ethanol run drops from 14,390 to 4,427 cycles.

Vivado 2022.2 implementation of the Arena build (`mlp_fpga_parallel/gcn_generated/arena_release/`) at 100 MHz:

| | Baseline | New |
|---|---:|---:|
| Setup / hold slack | +0.119 / +0.057 ns | +0.042 / +0.115 ns |
| LUTs | 4,004 | 4,802 |
| Flip-flops | 1,608 | 2,592 |
| DSP48E1 | 23 | 79 |
| Block RAM tiles | 75.5 | 75.5 |

The first implementation missed timing by 16 ps.
The path ran from the aggregation accumulator (placed in the DSP P register) through `requantize` into the RAM write port.
An output register stage fixed it, at a cost of one cycle per layer.
Setup slack is thin, so re-check timing after any further change.

Where the ethanol cycles go now:

| Stage | Cycles | Share |
|---|---:|---:|
| Layer 1 projection (9 inputs, serial) | 2,161 | 19% |
| Layer 2 + 3 projections | 6,338 | 57% |
| 3 × aggregation | 1,272 | 11% |
| Mean pool | 609 | 5% |
| MLP + scalar head | 552 | 5% |
| Graph normalize | 175 | 2% |

## 5. Further suggestions, by expected impact

**A. The UART link now dominates end-to-end latency, by about 200×.**
An ethanol request is about 240 bytes. At 115200 baud with 10 bits per byte that takes about 21 ms to send, plus about 2 ms for the response.
On top of that, the FTDI driver's default latency timer is 16 ms.
Compute now takes 0.11 ms.
* Raise `BAUD` in `nexys_gcn_top.sv` and the host's `serial.Serial(..., 115200)` to **1,000,000**.
  That gives an exact divisor of 100 clocks at 100 MHz and an exact FTDI rate, so the link is about 8.7× faster.
  3,000,000 is also an FTDI-exact rate, but 100 MHz / 3 M = 33.3 clocks per bit gives about 1% timing error. Test it on the board.
* Set the COM port's latency timer to 1 ms: Device Manager → Port → Advanced.
* Pack atom features as uint8 instead of uint16. Every value is under 128. This halves the feature payload.
* For throughput measurements, keep several requests in flight, or send a batch of molecules in one frame.

**B. Remove the remaining per-group overhead in the dense engine.**
Each group spends 6 control cycles on drain, quantize and store around 16 issue cycles.
Double-buffering the accumulator would let the next group's issue overlap the current group's drain and store, giving about 1.35× on layers 2 and 3.
Requantize from a shadow register, the same way the new aggregator does.

**C. Layer 1: aggregate first, then project.**
`Â(XW) = (ÂX)W`. With 9 input features, aggregating first costs 9 channels per edge instead of 128.
The projection could then also use parallel mode if the 9 inputs are padded to 16.
Padding needs a small change in `pack_model` in `gcn_fpga.py`, `W1` in `gcn_config.sv` and the fixture.
Together that turns about 2,160 cycles into about 300 for ethanol.
Because the layer-1 inputs are small integers (atomic number, degree and so on), you could also skip the multiplies entirely by using a lookup table of embeddings, one table per feature.

**D. Mean pool.**
It uses a bit-serial divider: 25 cycles × 16 groups.
Multiplying by a 1/N reciprocal from a ROM (like `inverse_sqrt.mem`) takes 1–2 cycles. It must be checked against the reference's rounding.

**E. Spend the spare silicon.**
After this change the design uses 79 DSPs. The board has 240.
Options:
* Process two atoms at once in the dense engine. Both share the same weight row, so this needs a second feature-RAM read port. That is 128 DSPs and close to another 2× on layers 2 and 3.
* Raise the clock. The new datapath is pipelined so that each stage has at most one wide adder.

**F. INT8 weights and activations (thesis extension).**
On a DSP48E1 you can pack two 8-bit multiplies that share one operand into a single DSP. That halves DSP use, or doubles throughput at the same DSP count.
The weight BRAM halves too.
Quantify the accuracy loss with `fixed_point()` before touching the RTL.

**G. Measuring energy.**
Board power is mostly static, so energy per molecule ≈ P_board × latency.
Faster compute only helps the end-to-end figure once A is fixed.
For the thesis, report compute-only energy (cycles / f × P_dynamic from Vivado's power report plus the measured board delta) separately from end-to-end energy.
