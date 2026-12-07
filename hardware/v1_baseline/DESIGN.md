> **Folder names in this repository.** This note was written before the files were moved into this repo.
> Old name → new folder: `mlp_fpga/` → `hardware/v1_baseline/`, `mlp_fpga_parallel/` → `hardware/v2_tile64/`,
> `mlp_fpga_v3/` → `hardware/v3_dual_atom/`, `mlp_fpga_v4/` → `hardware/v4_full_parallel/`.
> RTL is now in `rtl/` (was `rtl/gcn/`); built bitstreams and reports are in `build/` (was `gcn_generated/arena_release/`).
> The host and training scripts are in `software/`; the trained checkpoint is in `model/isc_gcn_run/`.

# Parallel molecular GCN on the Nexys A7-100T

## MolecularArena single-output ISC model

The ISC trainer uses three GCN convolutions of widths 9 → 128 → 128 → 128, ReLU after the first two, and global mean pooling on signed channels. In inference mode the pooled dropout is disabled. The optical/quantum MLP uses widths 128 → 128 → 64 → 1 with ReLU after its first two linear layers. The FPGA evaluates the quantized model and the host restores the target scale and mean.

Run from the workspace root in PowerShell. Use the checkpoint from your ISC training run.

```powershell
& 'C:\Xilinx\Vivado\2022.2\bin\vivado.bat' -mode batch -source .\mlp_fpga\gcn_build.tcl -tclargs arena .\mlp_fpga\gcn_generated\arena_release
.\mlp_fpga\gcn_sim.ps1 -Arena -OutputDir .\mlp_fpga\gcn_generated\arena_sim
python gcn_fpga.py export .\quantumchem_200k_isc_gcn_run\best_model.pt .\isc_fpga_model --hardware .\mlp_fpga\gcn_generated\arena_release\hardware.json
```

Program the Nexys A7-100T with `arena_release/nexys_gcn.bit` in Vivado Hardware Manager. Replace COM5 with the board port. For a generated molecule, pass either its SMILES or its graph directly.

```powershell
python gcn_fpga.py infer --port COM5 --model .\isc_fpga_model --smiles 'CCO'
python gcn_fpga.py infer --port COM5 --model .\isc_fpga_model --graph molecule.npz
```

The graph format uses the same explicit-hydrogen PyG atom features as the trainer. Save the integer node matrix `x` with shape `[N,9]` and integer bond endpoints `edge_index` with shape `[2,E]` using `np.savez("molecule.npz", x=graph.x.cpu().numpy(), edge_index=graph.edge_index.cpu().numpy())`. Supply both directions of every bond. The FPGA adds self-loops and normalizes the adjacency. The default capacity is 256 atoms and 1,024 directed edges including the added loops. For an existing Python generator with an open serial port and a loaded model, call `gcn_fpga.predict_graph(port, graph, hardware, model)`.

The Arena bitstream advertises protocol version 2. Its LOAD request uses a three-byte little-endian length for the larger parameter payload. Other request and response lengths use two bytes. The host checks the architecture and fixed-point format before sending weights.

Vivado 2022.2 routed the Arena design at 100 MHz with 0.119 ns setup slack and 0.057 ns hold slack, using 4,004 LUTs, 75.5 block RAM tiles and 23 DSPs. In RTL simulation the ethanol fixture took 48,574 compute cycles (485.74 µs at 100 MHz). This excludes USB transfer and host graph preparation.

## Earlier 64-channel model

The following build results and fixture numbers apply to the 64-channel configuration. Its bitstream accepts the older ISC checkpoints and the boiling-point model. Use the Arena build above for newly trained ISC checkpoints.

## Build and inspect each block

The sources are in `rtl/gcn`. Start with `fixed_mac.sv` and `requantize.sv` for signed arithmetic. Then inspect `banked_ram.sv` and `dense_engine.sv` for the eight-output projection and MLP operations. Each issue cycle broadcasts one activation and reads a weight from each of eight banks. `graph_normalize.sv` builds destination offsets, counts degrees, adds self-loops, and computes coefficients from a Q16 inverse-square-root ROM. `gcn_aggregate.sv` broadcasts each edge coefficient to eight MACs and reads eight channels from the projected feature RAM. It adds the bias after the neighbor sum.

`mean_pool.sv` sums and divides eight channels at a time using the molecule's atom count. `scalar_head.sv` splits the final 32-input dot product across four MACs and adds the bias after combining the partial sums. `gcn_core.sv` sequences the blocks. For each GCN layer it reads the input from feature RAM A, writes the projection to B, then aggregates from B back into A. The UART modules connect this core to the Nexys board.

From the workspace root, run the self-checking arithmetic and full-system simulations. The full-system test reads Python reference values and checks each intermediate feature RAM write in order. It also tests malformed packets, model reload, and the serial link at the board baud rate.

```powershell
.\mlp_fpga\gcn_sim.ps1 -OutputDir .\mlp_fpga\gcn_generated\verified_sim
```

To build the bitstream from PowerShell with Vivado 2022.2:

```powershell
& 'C:\Xilinx\Vivado\2022.2\bin\vivado.bat' -mode batch -source .\mlp_fpga\gcn_build.tcl -tclargs build .\mlp_fpga\gcn_generated\release
```

The existing `mlp_fpga.xpr` has `nexys_gcn_top` registered as its design top. To register the same sources and constraints in another Nexys project, source `gcn_build.tcl` from its Tcl console. The batch build writes utilization, timing and DRC reports and emits `nexys_gcn.bit` when the routed design meets the clock constraint.

The default build in `gcn_generated/release` met the 100 MHz timing constraint with +0.310 ns setup slack and +0.105 ns hold slack. It used 23 DSPs, 35.5 block RAM tiles, and 3,630 LUTs. XSim matched the integer reference at every stage for the four deterministic fixtures. The 115200 baud configuration exchange passed in XSim. Physical-board and trained-checkpoint measurements require the connected board and the checkpoints from Jupyter.

## Load a model and send graphs

Use a local Python environment with NumPy, PyTorch, PyG, RDKit, and pyserial. Program the Nexys A7 with the bitstream in Vivado Hardware Manager and identify the USB serial COM port. Example commands from the workspace root:

```powershell
python gcn_fpga.py export .\quantumchem_200k_isc_gcn_run\best_model.pt .\isc_fpga_model
python gcn_fpga.py infer --port COM5 --model .\isc_fpga_model --smiles 'CCO'
python gcn_fpga.py infer --port COM5 --model .\isc_fpga_model --csv .\quantumchem_200k_isc_gcn_run\test.csv --output .\isc_fpga_predictions.csv
```

For a board check before the trained checkpoints are available, pass the generated `mlp_fpga/gcn_generated/verified_sim/model` directory to `--model`. With the fixture model, `CCO` should return raw integer `-91` (property prediction `0.13578125`), 14,390 compute cycles, and zero saturations. The host’s end-to-end time includes graph preparation, packet transfer, board inference, and reading the result. It excludes startup model loading. Use the `--model` directory for the boiling-point checkpoint to switch properties.

| Simulation fixture | Compute cycles | Compute time at 100 MHz | Absolute error vs. PyG FP32 in standardized units |
|---|---:|---:|---:|
| One atom | 2,510 | 25.1 µs | 0.00039 |
| Ethanol | 14,390 | 143.9 µs | 0.00347 |
| 256 atoms and 1,024 edges with self-loops | 389,441 | 3.894 ms | 0.00057 |

The fourth fixture deliberately clips activations and the scalar output. It verifies that the board reports all seven saturations.

The binary protocol uses 115200 baud, 8N1, with one request in flight. Each frame starts with ASCII `GC`, followed by a command byte, a uint16 payload length, the payload, and CRC-32 (IEEE) over the command, length, and payload. Multi-byte fields are little-endian. Responses set bit 7 of the command and begin with a status byte. Commands 1, 2, and 3 read configuration, replace parameters, and run inference. The graph payload contains uint16 atom and directed-bond counts, the row-major PyG `x` tensor, then the two rows of PyG `edge_index`. The FPGA adds self-loops. The payload contains no edge attributes or external normalization coefficients. The inference response after the status byte is int16 prediction, uint32 cycles, and uint32 saturations. A failed model transfer invalidates any partially overwritten model. Run the load command again before inferring.

## Change precision and parallelism

The baseline supports 256 atoms and 1,024 edges including self-loops, with 8 dense/aggregation lanes and 4 scalar lanes. A lane can issue one multiply-accumulate per clock after its operands are available. The per-molecule schedule reuses the lane arrays across the three sequential GCN layers. The default arithmetic uses 16-bit activations (8 fractional bits), 16-bit weights (12 fractional bits), 16-bit coefficients (14 fractional bits), and 48-bit accumulators. Projection and aggregation results are rounded to nearest with ties away from zero and saturated. The exporter reports values that exceed parameter ranges. The FPGA returns the number of saturated activations for each graph.

For another build, append definitions such as `GCN_LANES=4 GCN_SCALAR_LANES=4` to the batch build’s Tcl arguments and use a separate output directory. Pass that build’s `hardware.json` to the exporter with `--hardware`. Available build settings are `GCN_MAX_NODES`, `GCN_MAX_EDGES`, `GCN_LANES`, `GCN_SCALAR_LANES`, `GCN_ACT_BITS`, `GCN_ACT_FRAC`, `GCN_WEIGHT_BITS`, `GCN_WEIGHT_FRAC`, and `GCN_COEFF_FRAC`. The host verifies the exported format against the board before loading it. Recheck timing and prediction error after changing the settings.
