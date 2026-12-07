# FPGA Acceleration of a Molecular GCN: Four Architectural Designs

ECE499 Senior Thesis, Fall 2026

## 1. Summary

This report describes four FPGA designs for one graph neural network.
The network predicts the ISC(S1–T1) energy of a molecule.
It was trained on the QuantumChem-200K dataset.
All four designs run on a Nexys A7-100T board (Xilinx Artix-7 xc7a100t) at 100 MHz.

Each version keeps the same model, the same number format and the same host protocol.
Only the hardware schedule changes.
Every version gives the same answer, bit for bit.

The main result is simple.
The compute time per molecule fell from 937.7 µs (v1) to 74.0 µs (v4).
That is a 12.7× speedup.
Energy per molecule fell from 216.6 µJ to 48.1 µJ.
Accuracy did not change: the board matches the floating-point model to within 0.00215 (the ISC label range is about 0.04–0.31).

| Version | Main idea | MACs per clock | Median time (µs) | Speedup vs v1 |
|---|---|---:|---:|---:|
| v1 | Baseline: one input broadcast to 8 outputs | 8 | 937.7 | 1.0× |
| v2 | 8×8 weight tile per read; streaming aggregation | 64 | 215.1 | 4.4× |
| v3 | Two atoms share each weight tile; no pipeline bubbles | 128 | 103.1 | 9.1× |
| v4 | Parallel aggregation, mean pool and layer 1 | 128 (+16 in aggregation) | 74.0 | 12.7× |

Times are medians over 13,058 test molecules, measured on the board.

## 2. The model the hardware must run

The model is a three-layer graph convolutional network (GCN).
A molecule is a graph.
Each atom is a node, and each bond is an edge.
Hydrogen atoms are included.
Each atom has 9 integer features, such as atomic number, degree and hybridization.

The model computes the following:

```
H1 = ReLU( Â · (X  · W1) + b1 )      9   -> 128
H2 = ReLU( Â · (H1 · W2) + b2 )      128 -> 128
H3 =       Â · (H2 · W3) + b3        128 -> 128
g  = mean of H3 over all atoms        128
y  = MLP(g)                           128 -> 128 -> 64 -> 1
```

`Â` is the normalized adjacency matrix with self-loops.
For a bond from atom j to atom i, its weight is `1 / sqrt(deg_i · deg_j)`.

Each GCN layer has two very different steps:

1. **Projection.** Multiply every atom's feature vector by a weight matrix.
   This is a dense matrix multiply.
2. **Aggregation.** Each atom sums its neighbours' projected vectors, scaled by the edge weights.
   This is a sparse operation.
   The work grows with the number of bonds.

After the three layers, the hardware takes the mean over all atoms.
Then a small MLP turns that vector into one number.

## 3. What all four versions share

### 3.1 Number format

The hardware uses fixed-point integers, not floating point.

| Quantity | Format | Bits |
|---|---|---:|
| Activations | Q8.8 | 16 |
| Weights | Q4.12 | 16 |
| Edge coefficients | Q2.14 | 16 |
| Accumulators | integer | 48 |

After each layer, a `requantize` block shifts the result back to Q8.8.
It rounds to nearest, applies ReLU and saturates.
It also counts how many values saturated.
The host reads this count for every molecule.

A Python model (`fixed_point()` in `sim/gcn_fixture.py`) does the same integer math.
The testbench compares the hardware to this model at every RAM write.

### 3.2 System structure

```
Host PC  --UART-->  uart_protocol  -->  gcn_core
                                          |-- graph_normalize  (degrees, CSR table, edge coefficients)
                                          |-- dense_engine     (projections and MLP)
                                          |-- gcn_aggregate    (neighbour sums)
                                          |-- mean_pool        (graph average)
                                          |-- scalar_head      (final 64 -> 1)
                                          '-- feature RAM A, feature RAM B (ping-pong)
```

The host turns a SMILES string into a graph.
It sends the atom features and the bond list over UART.
The FPGA does all the rest on chip.
It adds self-loops, counts degrees and computes the edge coefficients.
It then runs the three GCN layers, the pooling and the MLP.
It sends back one 16-bit prediction, a cycle count and a saturation count.
The host then restores the original target scale.

All data stays in block RAM.
Two feature RAMs work as a ping-pong pair.
A projection reads RAM A and writes RAM B.
Aggregation then reads RAM B and writes RAM A.
The design supports up to 256 atoms and 1,024 directed edges.

### 3.3 Memory layout

One feature RAM word holds 8 channels of one atom.
So 128 channels fill 16 words, called "groups".
The RAM is split into 8 banks.
One read returns all 8 channels of a group at once.

## 4. Version 1: the baseline

### 4.1 Design

The dense engine is **output-stationary**.
It has 8 MAC lanes.
Each lane owns one output channel.

On each clock, the engine reads one input activation.
It broadcasts that value to all 8 lanes.
Each lane multiplies it by its own weight and adds it to its sum.
After all inputs are done, the 8 sums are rounded and written back.

This gives 8 multiply-accumulates (MACs) per clock.

Aggregation works the same way.
For each atom and each group, it walks the list of neighbours.
It multiplies each neighbour's 8 channels by the edge coefficient.

### 4.2 Cost

The time for one dense layer is about:

```
N_atoms × (F_out / 8) × (F_in + 6) cycles
```

For ethanol, layer 2 takes 9 × 16 × 134 = 19,296 cycles.
The simulation measured 19,297.

### 4.3 Limits

The projections of layers 2 and 3 took 79% of the run time.
Each clock read a full 8-channel word but used only one value.
The design used only 23 of the 240 DSP slices (10%).
Aggregation also wasted time.
It spent about 7 control cycles around only 3 useful cycles per group.

### 4.4 Results

| Item | Value |
|---|---:|
| LUTs | 4,004 |
| Flip-flops | 1,608 |
| DSP48E1 | 23 |
| Block RAM tiles | 75.5 |
| Setup slack | +0.119 ns |
| Median time per molecule | 937.7 µs |

## 5. Version 2: an 8×8 weight tile per clock

### 5.1 Idea

Use all 8 values in each feature word, not just one.

### 5.2 Design

The weight RAM is split into 64 banks instead of 8.
One read now returns an 8-input × 8-output tile of weights.
On each clock, the engine reads 8 input channels of one atom.
Each of the 8 lanes multiplies those 8 inputs by its 8 weights.
A two-level adder tree adds the 8 products.
The result goes into the lane's accumulator.

This gives 64 MACs per clock.

The weight file from the host did not change.
Only the address decoding inside `gcn_core.sv` changed.
So all four versions accept the same `weights.bin`.

Layer 1 has 9 inputs.
Nine is not a multiple of 8.
So layer 1 still runs in the old serial mode in v2.

### 5.3 Streaming aggregation

In v1, aggregation stopped between groups.
In v2, every edge carries tags down the pipeline: `first`, `last`, group and atom.
The first edge of a group loads `bias + product` into the accumulator.
The last edge's result is written while the next group already starts.
So the pipeline no longer stops between groups.
Aggregation per layer dropped from 1,265 to 424 cycles for ethanol.

### 5.4 Timing fix

The first build missed timing by 16 ps.
The slow path ran from the accumulator, through `requantize`, into the RAM write port.
An extra register stage fixed it.
The cost is one cycle per layer.

### 5.5 Results

The new dense-layer cost is about `N × (F_out / 8) × (F_in / 8 + 6)` cycles.
Layer 2 for ethanol dropped from 19,297 to 3,169 cycles (6.1×).

| Item | v1 | v2 |
|---|---:|---:|
| LUTs | 4,004 | 4,802 |
| Flip-flops | 1,608 | 2,592 |
| DSP48E1 | 23 | 79 |
| Block RAM tiles | 75.5 | 75.5 |
| Median time per molecule | 937.7 µs | 215.1 µs |

### 5.6 Limits

Layers 2 and 3 still took 57% of the time.
Two problems were left.
First, each weight tile was used for only one atom, then read again for the next atom.
The weight RAM bandwidth now set the speed, not the multipliers.
Second, the engine still stopped for 6 cycles after every group to drain and store.

## 6. Version 3: two atoms share each weight tile

### 6.1 Idea

Read each weight tile once and use it twice.

### 6.2 Weight sharing across two atoms

v3 has two 8×8 MAC arrays.
One array works on atom n.
The other works on atom n+1.
Both arrays get the same weight tile in the same clock.
This gives 128 MACs per clock with no extra weight bandwidth.

The second array needs a second feature read.
During a projection, RAM A is only read, never written.
So its write port is free.
v3 turns that port into a second read port.
Each bank becomes a true dual-port block RAM.
No extra block RAM is needed.

If the number of atoms is odd, the last pair has one empty slot.
The second array's result is then thrown away.

### 6.3 Bubble-free issue

The issue loop now runs without stopping: atom pair → output group → input slice.
Each slice carries tags: `first`, `last`, group, atom pair and `final`.
The first slice loads the bias and the partial sum in one add.
The last slice's result goes into a small two-entry output buffer.
That buffer writes atom n's word, then atom n+1's word.
Meanwhile, the next group is already accumulating.
The engine now waits only once per layer, at the very end.

### 6.4 Results

The dense-layer cost is now about `ceil(N / 2) × groups × F_in / 8 + 7` cycles.
Layer 2 for ethanol dropped from 3,169 to 1,287 cycles.

Because the write order changed, the testbench was updated.
It now checks each write by stage and address, not by order.
It still fails on any missing, repeated or unexpected write.

| Item | v2 | v3 |
|---|---:|---:|
| LUTs | 4,802 | 6,971 |
| Flip-flops | 2,592 | 4,842 |
| DSP48E1 | 79 | 143 |
| Block RAM tiles | 75.5 | 75.5 |
| Median time per molecule | 215.1 µs | 103.1 µs |

### 6.5 Limits

Now the other stages became a large share of the time.
For ethanol, aggregation took 22%, layer 1 took 13% and mean pooling took 11%.
None of these stages were parallel yet.

## 7. Version 4: parallel aggregation, pooling and layer 1

### 7.1 Idea

Speed up the three stages that were still serial.

### 7.2 Aggregation: 16 channels per edge

During aggregation, RAM B is only read.
So v4 turns B's write port into a second read port, as v3 did for RAM A.
Each edge now reads two groups (16 channels) of the source atom in one clock.
Sixteen MACs multiply them by the same edge coefficient.
This halves the number of edge steps.

Two more changes help:

- **Row prefetch.** v3 spent 2 cycles per atom to read its row of the edge table.
  v4 reads the next atom's row during the current atom's first edge.
- **Write queue.** Each finished pair of groups gives two output words.
  They are written on two clocks in a row.

Aggregation for ethanol dropped from 1,272 to 627 cycles.

### 7.3 Mean pool: a reciprocal multiply

v3 used a 25-cycle bit-serial divider for each group.
v4 replaces the divide by a multiply.
It uses this identity:

```
round(x / n) = ((2x + n) × m) >> 36,   where m = ceil(2^36 / (2n))
```

The value `m` depends only on the atom count.
So it is computed once per molecule.
The identity is exact for every numerator the design can produce.
It was also checked in Python for every atom count from 1 to 256.
Pooling then streams through the groups without stopping.
Pooling for ethanol dropped from 609 to 153 cycles.

### 7.4 Layer 1 in parallel mode

Layer 1 has 9 inputs.
v4 pads each group's 9 weights to 16 inside the FPGA.
The host file does not change.
The core remaps each weight address as it is written.
The dense engine gets a new `valid_inputs` port.
It sets inputs 9 to 15 to zero.
This mask is needed because those RAM lanes still hold old data from earlier layers.
Layer 1 for ethanol dropped from 727 to 167 cycles.

### 7.5 Results

| Item | v3 | v4 |
|---|---:|---:|
| LUTs | 6,971 | 7,851 (12%) |
| Flip-flops | 4,842 | 5,215 (4%) |
| DSP48E1 | 143 | 183 (76%) |
| Block RAM tiles | 75.5 | 79.5 (59%) |
| Setup slack | +0.143 ns | +0.098 ns |
| Median time per molecule | 103.1 µs | 74.0 µs |

The worst timing path in v4 is in a block that v4 did not change.

### 7.6 Where the time goes now (ethanol, 4,116 cycles)

| Stage | Cycles | Share |
|---|---:|---:|
| Layer 2 and 3 projections | 2,574 | 63% |
| 3 × aggregation | 627 | 15% |
| MLP and scalar head | 420 | 10% |
| Graph normalize | 175 | 4% |
| Layer 1 projection | 167 | 4% |
| Mean pool | 153 | 4% |

Layers 2 and 3 are again the main cost.
They are limited by the weight stream: one 8×8 tile per clock.
Sharing each tile across 4 atoms would need 256 DSPs.
This chip has only 240.

## 8. Testing and verification

### 8.1 Simulation

Each version has its own self-checking testbench in `sim/tb_gcn.sv`.
The test uses four fixtures: one atom, ethanol, a full 256-atom graph, and a saturation test.
The Python fixture builds a reference model and writes the expected values.
The testbench checks every write to the feature RAM against that reference.
It also checks the final output and the saturation count.
It tests bad packets, a bad CRC, a model reload and the real UART baud rate.
A small extra test (`tb_fixed_mac.sv`) checks the signed MAC.

All four versions pass in Vivado XSim with bit-exact results.

| Fixture | v1 cycles | v2 cycles | v3 cycles | v4 cycles |
|---|---:|---:|---:|---:|
| One atom | 8,598 | 2,059 | 1,657 | 1,089 |
| Ethanol (9 atoms) | 48,574 | 11,107 | 5,777 | 4,116 |
| 256 atoms, 1,024 edges | 1,297,281 | 304,912 | 147,105 | 106,210 |
| Saturation test | 33,583 | 7,714 | 3,907 | 2,704 |

### 8.2 On the board

Each bitstream was loaded on the Nexys A7.
The host sent all 13,058 test molecules over UART.

| | MAE | Pearson r | Max difference vs. float |
|---|---:|---:|---:|
| CPU, float (PyTorch) | 0.00655 | 0.9511 | 0 |
| FPGA v1–v4 | 0.00655 | 0.9512 | 0.00215 |

All four versions gave identical predictions.
The 16-bit model is as accurate as the float model.

## 9. Speed and energy

### 9.1 Compared with a CPU

The CPU baseline ran on one batch-size-1 request at a time, on 1,000 test molecules.
"PyG" is the normal PyTorch Geometric model.
"Dense" is a hand-written PyTorch version with dense matrices, which is faster on a CPU.

| | FPGA median (µs) | Speedup vs. PyG (1,150 µs) | Speedup vs. dense (232 µs) |
|---|---:|---:|---:|
| v1 | 937.7 | 1.2× | 0.2× |
| v2 | 215.1 | 5.3× | 1.1× |
| v3 | 103.1 | 10.8× | 2.2× |
| v4 | 74.0 | 15.0× | 3.0× |

v1 was slower than a good CPU code.
v2 was about even.
v3 and v4 are clearly faster.

### 9.2 Power and energy

Power comes from the Vivado power report on each routed design.
This is an estimate, not a board measurement.
Energy is power times the median compute time.

| Version | Power (W) | Time (µs) | Energy (µJ / molecule) |
|---|---:|---:|---:|
| v1 | 0.231 | 937.7 | 216.6 |
| v2 | 0.338 | 215.1 | 72.7 |
| v3 | 0.554 | 103.1 | 57.1 |
| v4 | 0.650 | 74.0 | 48.1 |

Each new version uses more power.
But it finishes much sooner.
So the energy per molecule still goes down.

### 9.3 End-to-end time

The end-to-end time is about 48 ms per molecule for every version.
Almost all of it is the 115,200-baud UART link and the USB driver.
Compute is now less than 0.2% of the total.
A faster link is the largest system-level gain left.

## 10. Precision study

A Python sweep tested lower-precision weights on the same integer pipeline.
It used the full test set.

| Weights | MAE, one scale per layer | MAE, one scale per channel |
|---|---:|---:|
| 16-bit (hardware today) | 0.006551 | — |
| 8-bit | 0.008793 (+34%) | 0.006712 (+2.5%) |
| 4-bit | 0.112355 | 0.076501 |

Layer 1 is the most sensitive layer.
Keeping layer 1 at 16 bits and using 8-bit per-channel weights elsewhere gives MAE 0.006549.
That is the same as the 16-bit result.
On a DSP48E1, two 8-bit multiplies can share one DSP.
So INT8 weights could double the MAC count without new DSPs.
This is the natural next step for this chip.

## 11. Conclusions

- Each version removed the main bottleneck of the previous one.
- v2 used the full width of each memory read.
- v3 reused each weight read for two atoms.
- v4 made the remaining serial stages parallel.
- Compute time fell 12.7×, and energy per molecule fell 4.5×.
- All versions are bit-exact with the Python integer model.
- The FPGA matches the float model's accuracy.
- v4 is 3× faster than the best CPU code at batch size 1.

### Future work

1. Use INT8 weights to double the MAC rate on the same DSPs.
2. Raise the UART baud rate, or use a faster link, to cut end-to-end latency.
3. Pipeline graph normalization, which handles one bond every 5 cycles.
4. Measure real board power, not only the Vivado estimate.

## Appendix: where to find each design

| Version | Folder | Design note |
|---|---|---|
| v1 | `hardware/v1_baseline/` | `hardware/v1_baseline/DESIGN.md` |
| v2 | `hardware/v2_tile64/` | `hardware/v2_tile64/DESIGN.md` |
| v3 | `hardware/v3_dual_atom/` | `hardware/v3_dual_atom/DESIGN.md` |
| v4 | `hardware/v4_full_parallel/` | `hardware/v4_full_parallel/DESIGN.md` |
