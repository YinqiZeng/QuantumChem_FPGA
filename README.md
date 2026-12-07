# QuantumChem_FPGA

A graph neural network that predicts the ISC(S1–T1) energy of a molecule, trained on QuantumChem-200K and run on an FPGA.
This repository holds four FPGA accelerator designs (v1–v4), their testbenches, the host software, the trained model and all evaluation scripts.

ECE499 Senior Thesis, Fall 2026.

| Version | Main idea | MACs per clock | Median compute per molecule | DSP / LUT |
|---|---|---:|---:|---|
| v1 `hardware/v1_baseline` | One input broadcast to 8 output lanes | 8 | 937.7 µs | 23 / 4,004 |
| v2 `hardware/v2_tile64` | One 8×8 weight tile per read; streaming aggregation | 64 | 215.1 µs | 79 / 4,802 |
| v3 `hardware/v3_dual_atom` | Two atoms share each weight tile; no pipeline bubbles | 128 | 103.1 µs | 143 / 6,971 |
| v4 `hardware/v4_full_parallel` | 16-channel aggregation, reciprocal mean pool, parallel layer 1 | 128 + 16 | 74.0 µs | 183 / 7,851 |

All four run at 100 MHz on a Digilent Nexys A7-100T (Artix-7 xc7a100tcsg324-1).
They use the same model file and host protocol, and they give bit-identical predictions.
On the 13,058-molecule test split, the board matches the float model: MAE 0.00655, Pearson r 0.951.

The full write-up is in [docs/architecture_report.md](docs/architecture_report.md) ([Word](docs/architecture_report.docx), [PDF](docs/architecture_report.pdf)).

## Repository layout

```
QuantumChem_FPGA/
├── docs/
│   ├── architecture_report.md      Report on the four designs (also .docx and .pdf)
│   └── presentation/               8-minute talk: speaker script and link to the slides
├── software/                       Python: training, host driver, prediction
│   ├── gcn_train_property.py       Trains the GCN (ArenaISCGCN) on a QuantumChem-200K CSV
│   ├── gcn_fpga.py                 Exports weights to fixed point; talks to the board over UART
│   ├── predict_isc.py              Float prediction on the CPU for one SMILES
│   └── edgecnn_train_isc.py        EdgeCNN baseline used for comparison
├── model/
│   ├── isc_gcn_run/                Trained checkpoint, config, loss curve, test predictions
│   └── board_model/                The exported 16-bit model the FPGA loads (weights.bin)
├── hardware/
│   ├── v1_baseline/                ┐ Each version is self-contained:
│   ├── v2_tile64/                  │   rtl/          SystemVerilog sources
│   ├── v3_dual_atom/               │   sim/          testbenches + Python reference fixture
│   └── v4_full_parallel/           │   constraints/  Nexys A7 pin and clock constraints
│                                   │   build/        bitstream, hardware.json, timing/utilization/DRC reports
│                                   │   gcn_sim.ps1   runs the XSim regression
│                                   │   gcn_build.tcl synthesizes, places, routes and writes the bitstream
│                                   ┘   DESIGN.md     design note for that version
├── evaluation/
│   ├── board_runs/                 Runs the test split on the board for v1–v4 and summarizes it
│   ├── cpu_benchmark/              CPU latency baseline (PyG and dense PyTorch)
│   ├── power/                      Vivado power reports and energy per molecule
│   └── quant_sweep/                Weight/activation precision study (16 → 4 bits)
└── data/                           Put the QuantumChem-200K CSV files here (not tracked)
```

## Tests

There are two levels of testing.

**1. RTL simulation (per version).**
Each `hardware/<version>/sim/` folder has:

- `gcn_fixture.py` builds four test graphs (one atom, ethanol, a 256-atom/1,024-edge graph and a saturation case).
  It runs a bit-accurate Python integer model and writes the expected value of every feature-RAM write.
- `tb_gcn.sv` is the self-checking full-system testbench.
  It sends real UART frames, loads the model, runs each fixture and checks every intermediate RAM write, the final output and the saturation count.
  It also tests malformed packets, a bad CRC, model reload, and the link at the board baud rate (`tb_gcn_live_baud`).
- `tb_fixed_mac.sv` checks the signed multiply-accumulate unit.
- v1 also keeps the first learning-stage blocks and their tests in `rtl/early/` and `sim/early/`.

Run one version's regression from the repository root (Vivado 2022.2 and a Python environment from `requirements.txt`):

```powershell
.\hardware\v4_full_parallel\gcn_sim.ps1 -Arena -OutputDir .\hardware\v4_full_parallel\gcn_generated\arena_sim
```

The script fails unless every testbench prints `PASS`.

**2. System evaluation (`evaluation/`).**

| Folder | What it measures | Main output |
|---|---|---|
| `board_runs/` | Accuracy and compute time of v1–v4 on the real board, 13,058 test molecules | `summary.md` |
| `cpu_benchmark/` | CPU latency of the same model at batch size 1 | `results.json` |
| `power/` | Vivado power estimate and energy per molecule | `summary.md` |
| `quant_sweep/` | Accuracy with 4- to 16-bit weights and activations | `summary.md` |

## Reproduce

1. Get QuantumChem-200K (arXiv:2511.21747) and save `quantumchem_200k_isc.csv` (columns `SMILES,ISC(S1-T1)`) in `data/`.
2. Install the Python packages: `pip install -r requirements.txt`.
3. Train (writes `model/isc_gcn_run/` with the train/validation/test splits):

   ```powershell
   python software/gcn_train_property.py --csv data/quantumchem_200k_isc.csv --output-dir model/isc_gcn_run_new
   ```

4. Export the 16-bit model for the board:

   ```powershell
   python software/gcn_fpga.py export model/isc_gcn_run/best_model.pt model/board_model --hardware hardware/v4_full_parallel/build/hardware.json
   ```

5. Build a bitstream (or use the one in `build/`):

   ```powershell
   & 'C:\Xilinx\Vivado\2022.2\bin\vivado.bat' -mode batch -source .\hardware\v4_full_parallel\gcn_build.tcl -tclargs arena
   ```

6. Program the board in Vivado Hardware Manager, then run inference (replace COM5 with your port):

   ```powershell
   python software/gcn_fpga.py infer --port COM5 --model model/board_model --smiles "CCO"
   ```

7. Run the whole test split on all four versions: `bash evaluation/board_runs/run_all.sh COM5`.

## Data

The QuantumChem-200K CSV files and the train/validation/test split files are not in this repository.
The training script recreates the same splits from the CSV with the default seed (12345).
`model/isc_gcn_run/test_predictions.csv` and `evaluation/board_runs/fpga_v*_test.csv` contain the test-split SMILES, labels and predictions used in the report.
