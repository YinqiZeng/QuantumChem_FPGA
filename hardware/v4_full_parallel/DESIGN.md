> **Folder names in this repository.** This note was written before the files were moved into this repo.
> Old name → new folder: `mlp_fpga/` → `hardware/v1_baseline/`, `mlp_fpga_parallel/` → `hardware/v2_tile64/`,
> `mlp_fpga_v3/` → `hardware/v3_dual_atom/`, `mlp_fpga_v4/` → `hardware/v4_full_parallel/`.
> RTL is now in `rtl/` (was `rtl/gcn/`); built bitstreams and reports are in `build/` (was `gcn_generated/arena_release/`).
> The host and training scripts are in `software/`; the trained checkpoint is in `model/isc_gcn_run/`.

# Version 4: removing the non-matmul bottlenecks

The workspace now holds four self-contained GCN accelerator projects:

| Folder | Version | Main idea |
|---|---|---|
| `mlp_fpga/` | v1, original | 8 MACs per clock. One activation is broadcast to 8 output lanes. |
| `mlp_fpga_parallel/` | v2 | 64 MACs per clock: one 8×8 weight tile per read. Streaming aggregation. |
| `mlp_fpga_v3/` | v3 | 128 MACs per clock: two atoms share each weight tile. No bubbles between output groups. |
| `mlp_fpga_v4/` | v4, this one | v3, plus 16-channel aggregation, a streaming mean pool with a reciprocal multiply, and a parallel layer 1. |

All four accept the same exported model (`weights.bin`), the same UART protocol and the same `gcn_fpga.py` host commands.
`GCN_V3_reference.md` in this folder is v3's design note. Everything it describes about the dense engine still applies.

## What limited v3

v3 made layers 2 and 3 fast, so the other stages became a large share of the run.
v3 ethanol breakdown (5,777 cycles):

| Stage | v3 cycles | Share | Why it was slow |
|---|---:|---:|---|
| Layer 2 + 3 projections | 2,574 | 45% | Already 128 MACs per clock. |
| 3 × aggregation | 1,272 | 22% | One edge × 8 channels per clock, plus 2 idle cycles per atom to read its CSR row. |
| Layer 1 projection | 727 | 13% | 9 inputs is not a multiple of 8, so it ran serially: one input per clock. |
| Mean pool | 609 | 11% | A 25-cycle bit-serial divide per channel group, with no overlap. |
| MLP, head, normalize | 595 | 10% | |

v4 attacks the three stages that were not yet parallel.

## The v4 changes

### 1. Aggregation: 16 channels per edge (`gcn_aggregate.sv`)

During aggregation, feature RAM B is only read: aggregation reads B and writes A.
As in v3's dense engine, B's write port becomes a second read port (`banked_ram_dual`).
Each edge now reads the source atom's words for channel groups g and g+1 in the same clock.
They are multiplied by the same coefficient in 16 MACs.
The edge stream is halved, and so are the edge-table reads.
The bias RAM gets the same second port, so groups g and g+1 load their biases together.

Two further details:

* **CSR row prefetch.** v3 spent 2 cycles per atom reading its row of the edge list.
  v4 reads the next atom's row during the current atom's first edge, so the loop never stops between atoms.
* **Write queue.** A finished group pair produces two output words, written on consecutive clocks.
  If a last edge would follow another last edge directly, the issue waits one cycle.
  That only happens for an isolated atom, whose row holds just its self-loop.

```
edge table --coeff--+-----------------------------+
                    v                             v
RAM B port B --> group g    x coeff --> 8 acc   RAM B port A --> group g+1  x coeff --> 8 acc
                    \___ requantize -> 2-word queue -> RAM A (g, then g+1) ___/
```

### 2. Mean pool: streaming, with a reciprocal multiply (`mean_pool.sv`)

The rounded mean (half away from zero) of x = |sum| over n atoms is

```
round(x / n) = floor((2x + n) / (2n)) = ((2x + n) * m) >> K,    m = ceil(2^K / (2n)),  K = 36
```

This equals the exact division for every 27-bit numerator (Granlund–Montgomery bound: m·d − 2^K < d ≤ 2^(K−27)).
It was also checked against the exact division in Python for every atom count from 1 to 256.
m depends only on the atom count, so a small serial divider computes it once per inference, at the start of graph normalization.
Pooling then reads the features group by group without stopping.
Each group's sum goes into a 6-stage pipeline (magnitude, 2x + n, two-stage multiply, sign) while the next group accumulates.
Pool time drops from GROUPS × (N + 29) to N × GROUPS + 9.

### 3. Layer 1 in parallel mode (`gcn_config.sv`, `gcn_core.sv`, `dense_engine.sv`)

Layer 1's weights are stored on chip with each output group's 9 inputs padded to 16 words.
The host file is unchanged: the core remaps each host word as it is written (g·9 + i → g·16 + i).
Later layers move up by 112 words, which keeps them aligned to 8.
The write is registered, so the divide-by-9 stays off the UART-to-RAM timing path.
The dense engine has a new `valid_inputs` port and zeroes operands at input index 9 and above.
The padding feature lanes hold stale data from earlier layers, so the masking is needed for correctness.
Layer 1 then takes two parallel slices per group instead of nine serial ones.

The simulation RAM models now start at zero, like Xilinx block RAM after configuration.
Otherwise the never-written padding weights are X, and X × 0 is still X in simulation.

## Results (XSim, Arena 128-channel model, 100 MHz)

Every raw output, every saturation count and every intermediate feature-RAM write matches the Python integer reference.
Model load and reload over the UART also pass.

| Fixture | v1 | v2 | v3 | **v4** | v4 vs v3 | v4 vs v1 |
|---|---:|---:|---:|---:|---:|---:|
| One atom | 8,598 | 2,059 | 1,657 | **1,089** | 1.52× | 7.9× |
| Ethanol (9 atoms) | 48,574 | 11,107 | 5,777 | **4,116** | 1.40× | 11.8× |
| 256 atoms, 1,024 edges | 1,297,281 | 304,912 | 147,105 | **106,210** | 1.39× | 12.2× |
| Saturation test | 33,583 | 7,714 | 3,907 | **2,704** | 1.44× | 12.4× |
| Ethanol, 64-channel model | 14,390 | 4,427 | 2,289 | **1,448** | 1.58× | 9.9× |

Ethanol breakdown:

| Stage | v3 cycles | v4 cycles | v4 share |
|---|---:|---:|---:|
| Graph normalize | 175 | 175 | 4% |
| Layer 1 projection | 727 | **167** | 4% |
| Layer 2 + 3 projections | 2,574 | 2,574 | 63% |
| 3 × aggregation | 1,272 | **627** | 15% |
| Mean pool | 609 | **153** | 4% |
| MLP + scalar head | 420 | 420 | 10% |

## Implementation (Vivado 2022.2, xc7a100t, 100 MHz, Arena build)

| | v1 | v2 | v3 | **v4** |
|---|---:|---:|---:|---:|
| Setup / hold slack | +0.119 / +0.057 ns | +0.042 / +0.115 ns | +0.143 / +0.022 ns | **+0.098 / +0.051 ns** |
| LUTs | 4,004 | 4,802 | 6,971 | 7,851 (12%) |
| Flip-flops | 1,608 | 2,592 | 4,842 | 5,215 (4%) |
| DSP48E1 | 23 | 79 | 143 | 183 (76%) |
| Block RAM tiles | 75.5 | 75.5 | 75.5 | 79.5 (59%) |
| Ethanol compute time | 486 µs | 111 µs | 58 µs | **41 µs** |

* The 40 extra DSPs fit 8 more aggregation multipliers plus about 4 per lane for the pool's 27 × 36-bit reciprocal multiply. This is an estimate: the per-module DSP count was not broken out.
* The 4 extra BRAM tiles most likely come from the bias RAM, which now needs a second read port. This was not checked per module.
* v4's worst setup path runs from the weight RAM into the scalar head's MAC, a path v4 did not change.
  None of the new logic is critical.
* v4's bitstream is `mlp_fpga_v4/gcn_generated/arena_release/nexys_gcn.bit`.

## Rebuild

```powershell
.\mlp_fpga_v4\gcn_sim.ps1 -Arena -OutputDir .\mlp_fpga_v4\gcn_generated\arena_sim
```

```powershell
& 'C:\Xilinx\Vivado\2022.2\bin\vivado.bat' -mode batch -source .\mlp_fpga_v4\gcn_build.tcl -tclargs arena .\mlp_fpga_v4\gcn_generated\arena_release
```

## What to optimize next

* **Layers 2 and 3 are 63% again.** They are bound by the weight stream: one 8×8 tile per clock, shared by two atoms.
  Sharing each tile across 4 atoms would need two more feature reads per clock: a second copy of RAM A, or A split by atom parity.
  It would also need 256 DSPs for the MAC arrays, more than the 240 on this part.
  The next step on this part is therefore INT8 weights: two 8-bit multiplies per DSP, or LUT multipliers.
* **Normalization** (175 cycles) runs one bond per 5 cycles and could be pipelined.
* **End-to-end:** the UART at 115200 baud (about 21 ms per molecule) is still over 500× longer than the 41 µs compute.
  Raising the baud rate, or keeping the graph resident and sending only new molecules, is the biggest system-level gain left.
