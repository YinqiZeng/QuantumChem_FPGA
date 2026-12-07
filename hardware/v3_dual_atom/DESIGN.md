> **Folder names in this repository.** This note was written before the files were moved into this repo.
> Old name → new folder: `mlp_fpga/` → `hardware/v1_baseline/`, `mlp_fpga_parallel/` → `hardware/v2_tile64/`,
> `mlp_fpga_v3/` → `hardware/v3_dual_atom/`, `mlp_fpga_v4/` → `hardware/v4_full_parallel/`.
> RTL is now in `rtl/` (was `rtl/gcn/`); built bitstreams and reports are in `build/` (was `gcn_generated/arena_release/`).
> The host and training scripts are in `software/`; the trained checkpoint is in `model/isc_gcn_run/`.

# Version 3: two-atom weight-shared dense array with bubble-free issue

The workspace now holds three self-contained GCN accelerator projects:

| Folder | Version | Main idea |
|---|---|---|
| `mlp_fpga/` | v1, original | 8 MACs per clock. One activation is broadcast to 8 output lanes. |
| `mlp_fpga_parallel/` | v2 | 64 MACs per clock: an 8-input × 8-output weight tile per read. Streaming aggregation. See `mlp_fpga_parallel/GCN_EXPLAINED.md`. |
| `mlp_fpga_v3/` | v3, this one | 128 MACs per clock: two atoms share each weight tile. No pipeline bubbles between output groups. |

All three accept the same exported model (`weights.bin`), the same UART protocol and the same `gcn_fpga.py` host commands.
Each folder has its own `gcn_build.tcl` and `gcn_sim.ps1` and writes into its own `gcn_generated/`.

## What limited v2

In v2 the dense projections of layers 2 and 3 still took 57% of the ethanol run.
Two structural problems remained:

1. **Each weight tile was used once per read.** A weight row (8 inputs × 8 outputs, 1,024 bits) was read for atom n, then read again for atom n+1.
   The weight RAM bandwidth, not the multipliers, set the pace: one tile per clock means 64 MACs per clock.
2. **Bubbles at every output group.** After the last input slice of a group, the engine waited for the pipeline to drain, then quantized and stored.
   Only after that did it start the next group: 6 idle cycles per 16 busy ones.

## The v3 architecture

```
                 weight RAM (64 banks)  -- 1 tile / clock --+-----------------+
                                                           v                 v
 feature RAM A port B --> atom n   operands --> [ 8x8 MAC array ]   [ 8x8 MAC array ] <-- atom n+1 operands <-- feature RAM A port A
                                                     | 8 accumulators       | 8 accumulators
                                                     v                      v
                                         requantize -> word 0       requantize -> word 1
                                                     \___ write queue: n then n+1 ___/ --> feature RAM B
```

### 1. Weight sharing across two atoms (spatial reuse)

Every weight tile read is broadcast to two 8×8 MAC arrays, one for atom n and one for atom n+1.
The arrays use 128 DSP48 slices.
In the dense layers of the GCN, feature RAM A is read-only: they write their output to RAM B.
So RAM A's write port is free, and v3 turns it into a second read port (`banked_ram_dual` in `banked_ram.sv`, one true dual-port BRAM per bank).
That port fetches atom n+1's feature word in the same cycle as atom n's.

The result is twice the arithmetic with no extra weight bandwidth and no extra BRAM.
For an odd number of atoms the last pair has only one valid atom, and the second array's result is discarded.
The MLP head has a single "atom", so there the second array idles.

### 2. Bubble-free issue (temporal overlap)

The issue loop runs node pair → output group → input slice without ever stopping.
Each issue carries tags down the pipeline: `first`, `last`, the group, the atom pair and `final`.

* The **first** slice of a group loads `bias + partial sum` into the accumulator in the same add, instead of in a separate load cycle.
  The bias RAM output is shifted along the pipeline so the next group's bias read cannot overwrite it early.
* The **last** slice's accumulator value is requantized into a two-entry output buffer one cycle later.
  The buffer writes atom n's word and then atom n+1's word to RAM B, while the next group is already accumulating.

The engine only waits once per layer, at the end, to drain.
A group must take at least 2 issue cycles so its two write-backs finish before the next group's arrive.
Every layer in both models takes 9 or more.

### Cycle model

```
v2:  N      × groups × (F_in/8 + 6)
v3:  ceil(N/2) × groups × F_in/8  + ~7 per layer
layer 2, ethanol (9 atoms): v2 9×16×22 = 3,168    v3 5×16×16 + 7 = 1,287 (measured 1,287)
```

## Results (XSim, Arena 128-channel model, 100 MHz)

Every raw output and saturation count matches the Python integer reference, and so does every intermediate feature-RAM write.
v3 writes atom n and atom n+1 for a group back to back, which is a different order from the reference trace.
So `sim/tb_gcn.sv` in this folder checks each write by (stage, address) instead of by position, and fails on any missing, repeated or unexpected write.

| Fixture | v1 cycles | v2 cycles | v3 cycles | v3 vs v1 | v3 vs v2 |
|---|---:|---:|---:|---:|---:|
| One atom | 8,598 | 2,059 | 1,657 | 5.2× | 1.24× |
| Ethanol (9 atoms) | 48,574 | 11,107 | 5,777 | 8.4× | 1.92× |
| 256 atoms, 1,024 edges | 1,297,281 | 304,912 | 147,105 | 8.8× | 2.07× |
| Saturation test | 33,583 | 7,714 | 3,907 | 8.6× | 1.97× |

The one-atom case gains least: it has no second atom to pair with, and its time is dominated by fixed costs such as pooling.

Ethanol breakdown in v3:

| Stage | v2 cycles | v3 cycles | v3 share |
|---|---:|---:|---:|
| Graph normalize | 175 | 175 | 3% |
| Layer 1 projection (9 inputs, serial) | 2,161 | 727 | 13% |
| Layer 2 + 3 projections | 6,338 | 2,574 | 45% |
| 3 × aggregation | 1,272 | 1,272 | 22% |
| Mean pool | 609 | 609 | 11% |
| MLP + scalar head | 552 | 420 | 7% |

The 64-channel build also passes bit-exactly. Its ethanol run takes 2,289 cycles (v1: 14,390; v2: 4,427).

## Implementation (Vivado 2022.2, xc7a100t, 100 MHz, Arena build)

| | v1 | v2 | v3 |
|---|---:|---:|---:|
| Setup / hold slack | +0.119 / +0.057 ns | +0.042 / +0.115 ns | +0.143 / +0.022 ns |
| LUTs | 4,004 | 4,802 | 6,971 (11%) |
| Flip-flops | 1,608 | 2,592 | 4,842 (4%) |
| DSP48E1 | 23 | 79 | 143 (60%) |
| Block RAM tiles | 75.5 | 75.5 | 75.5 |
| Ethanol compute time | 486 µs | 111 µs | 58 µs |

v3's worst setup path now runs from the UART receive register to the weight RAM during model loading, not through the datapath.
v3 adds no BRAM: the second feature read port uses the BRAM's existing second port.
v3's bitstream is `mlp_fpga_v3/gcn_generated/arena_release/nexys_gcn.bit`.

Re-simulate or rebuild from the workspace root:

```powershell
.\mlp_fpga_v3\gcn_sim.ps1 -Arena -OutputDir .\mlp_fpga_v3\gcn_generated\arena_sim
```

```powershell
& 'C:\Xilinx\Vivado\2022.2\bin\vivado.bat' -mode batch -source .\mlp_fpga_v3\gcn_build.tcl -tclargs arena .\mlp_fpga_v3\gcn_generated\arena_release
```

## What to optimize next in v3

* **Aggregation** is now 22%. It processes one edge × 8 channels per clock.
  It could pair atoms the same way: it is already bubble-free, but it reads one feature word per edge and RAM B's second port is idle during aggregation.
  Alternatively, process 16 channels per edge with 16 MACs.
* **Mean pool** (11%) still uses a 25-cycle bit-serial divide per group. A reciprocal multiply would remove most of it.
* **Layer 1** (13%): aggregate first on the 9 input features, then project with parallel mode. This needs the 9 inputs padded to 16 in the weight layout.
* **End-to-end:** the UART at 115200 baud (about 21 ms per molecule) is still about 360× longer than v3's 58 µs compute.
