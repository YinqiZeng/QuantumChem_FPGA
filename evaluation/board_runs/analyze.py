"""Summarize the board runs (v1-v4) against the float CPU model.

Inputs:  evaluation/board_runs/fpga_v*_test.csv (gcn_fpga.py infer output on the test split)
         model/isc_gcn_run/test_predictions.csv (float PyTorch predictions)
         evaluation/cpu_benchmark/per_molecule_bs1.csv (CPU latency on 1,000 test molecules)
Output:  evaluation/board_runs/summary.md, evaluation/board_runs/summary.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path(__file__).resolve().parent
VERSIONS = ["v1", "v2", "v3", "v4"]


def atoms_of(smiles):
    return Chem.AddHs(Chem.MolFromSmiles(smiles)).GetNumAtoms()


def main():
    float_pred = pd.read_csv(ROOT / "model/isc_gcn_run/test_predictions.csv")
    cpu = pd.read_csv(ROOT / "evaluation/cpu_benchmark/per_molecule_bs1.csv")
    label = float_pred["correct_value"].to_numpy()
    fp = float_pred["predicted_value"].to_numpy()

    summary = {"molecules": len(float_pred),
               "float_cpu": {"mae": float(np.abs(fp - label).mean()),
                             "rmse": float(np.sqrt(((fp - label) ** 2).mean())),
                             "pearson_r": float(np.corrcoef(fp, label)[0, 1])},
               "versions": {}}
    atoms = None
    frames = {}
    for v in VERSIONS:
        path = RUNS / f"fpga_{v}_test.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        assert (df["SMILES"].to_numpy() == float_pred["SMILES"].to_numpy()).all(), f"{v} row order differs"
        if atoms is None:
            atoms = np.array([atoms_of(s) for s in df["SMILES"]])
        frames[v] = df
        pred = df["predicted_value"].to_numpy()
        us = df["compute_seconds"].to_numpy() * 1e6
        slope, intercept = np.polyfit(atoms, df["compute_cycles"], 1)
        summary["versions"][v] = {
            "rows": len(df),
            "compute_us_median": float(np.median(us)), "compute_us_mean": float(us.mean()),
            "compute_us_min": float(us.min()), "compute_us_max": float(us.max()),
            "cycles_per_atom_fit": float(slope), "cycles_fixed_fit": float(intercept),
            "end_to_end_ms_median": float(df["end_to_end_seconds"].median() * 1e3),
            "molecules_with_saturation": int((df["saturations"] > 0).sum()),
            "mae": float(np.abs(pred - label).mean()),
            "rmse": float(np.sqrt(((pred - label) ** 2).mean())),
            "pearson_r": float(np.corrcoef(pred, label)[0, 1]),
            "max_abs_diff_vs_float": float(np.abs(pred - fp).max()),
            "mean_abs_diff_vs_float": float(np.abs(pred - fp).mean()),
        }

    # Same 1,000 molecules: CPU batch-1 latency vs each FPGA version.
    same = {}
    for v, df in frames.items():
        joined = cpu.merge(df[["SMILES", "compute_seconds"]], left_on="smiles", right_on="SMILES")
        fpga_us = joined["compute_seconds"] * 1e6
        same[v] = {"molecules": len(joined), "fpga_median_us": float(fpga_us.median()),
                   "speedup_vs_pyg_median": float((joined["pyg_us"] / fpga_us).median()),
                   "speedup_vs_dense_median": float((joined["dense_us"] / fpga_us).median())}
    summary["same_1000_molecules"] = {"cpu_pyg_median_us": float(cpu["pyg_us"].median()),
                                      "cpu_dense_median_us": float(cpu["dense_us"].median()),
                                      "fpga": same}
    if atoms is not None:
        summary["atoms"] = {"median": float(np.median(atoms)), "min": int(atoms.min()), "max": int(atoms.max())}
    (RUNS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = ["# FPGA board runs vs CPU, test split", "",
             f"{summary['molecules']:,} test molecules (atoms {summary.get('atoms')}).", "",
             "| | Compute median (µs) | min–max (µs) | Cycles/atom | End-to-end median (ms) | MAE | Pearson r | Max diff vs float |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    f = summary["float_cpu"]
    lines.append(f"| CPU float (PyTorch) | — | — | — | — | {f['mae']:.5f} | {f['pearson_r']:.4f} | 0 |")
    for v, s in summary["versions"].items():
        lines.append(f"| FPGA {v} | {s['compute_us_median']:.1f} | {s['compute_us_min']:.1f}–{s['compute_us_max']:.1f} | "
                     f"{s['cycles_per_atom_fit']:.0f} | {s['end_to_end_ms_median']:.1f} | {s['mae']:.5f} | "
                     f"{s['pearson_r']:.4f} | {s['max_abs_diff_vs_float']:.5f} |")
    s1 = summary["same_1000_molecules"]
    lines += ["", f"Same 1,000 molecules, batch size 1: CPU PyG median {s1['cpu_pyg_median_us']:.0f} µs, "
                  f"CPU dense median {s1['cpu_dense_median_us']:.0f} µs.", "",
              "| | FPGA median (µs) | Speedup vs PyG | Speedup vs dense |", "|---|---:|---:|---:|"]
    for v, s in s1["fpga"].items():
        lines.append(f"| {v} | {s['fpga_median_us']:.1f} | {s['speedup_vs_pyg_median']:.1f}× | {s['speedup_vs_dense_median']:.1f}× |")
    (RUNS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
