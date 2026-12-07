"""Accuracy vs precision sweep for the FPGA GCN, using the bit-exact integer reference.

The baseline (W16A16) is exactly the arithmetic in the v1-v4 hardware: weights Q4.12,
activations Q8.8, coefficients Q2.14, 48-bit accumulation, round-half-away + saturate.
Lower precisions are emulated exactly on that pipeline:

* Weights, per-layer power of two ("pow2"): layer l is stored as a b-bit integer with f_l
  fractional bits, f_l = min(12, b-1-ceil(log2 max|W_l|)). Every such value is exactly a
  Q4.12 value, so running the Q4.12 pipeline on it gives the same result as b-bit hardware
  that shifts by f_l instead of 12. Hardware cost: a per-layer shift (free).
* Weights, per output channel ("chan"): scale s_c = max|W_c| / (2^(b-1)-1), float. Emulated
  by snapping to that grid, then to Q4.12 (error < 2^-13, far below the b-bit step).
  Hardware cost: one multiplier per output lane at requantize.
* Activations, b bits: every activation written to feature RAM (projection P, layer output
  H, pooled vector, MLP hidden) is rounded directly from the accumulator to f_s fractional
  bits and saturated to b bits, f_s = min(8, b-1-ceil(log2 max|stage s|)), with max taken
  on a calibration sample of the VALIDATION split (never the test split). The final scalar
  output stays Q8.8 (it goes to the UART, not to a feature RAM).

Usage: python evaluation/quant_sweep/quant_sweep.py [--check-board evaluation/board_runs/fpga_v4_test.csv]
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import pickle
import subprocess

import numpy as np

# Torch, PyG and RDKit are imported only in the --prepare subprocess: loading torch's OpenMP
# runtime next to NumPy's MKL one aborts the integer sweep on Windows (OMP Error #15).
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "software"))

RUN = ROOT / "model" / "isc_gcn_run"
OUT = Path(__file__).resolve().parent
WF, AF, CF = 12, 8, 14          # Arena build: weights Q4.12, activations Q8.8, coeffs Q2.14
CACHE = OUT / "cache.pkl"
STAGES = ["P1", "H1", "P2", "H2", "P3", "H3", "pool", "M1", "M2"]


def rounded_shift(values, shift):
    if shift <= 0:
        return values << -shift
    return np.sign(values) * ((np.abs(values) + (1 << (shift - 1))) >> shift)


def load_graphs(csv_path, limit=None, seed=0):
    from rdkit import Chem
    from gcn_train_property import featurize_molecule
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        pick = np.random.default_rng(seed).choice(len(rows), size=min(limit, len(rows)), replace=False)
        rows = [rows[i] for i in sorted(pick)]
    graphs = []
    for row in rows:
        g = featurize_molecule(Chem.MolFromSmiles(row["SMILES"]))
        x = g.x.numpy().astype(np.int64) << AF
        n = len(x)
        e = g.edge_index.numpy()
        src, dst = np.concatenate((e, np.tile(np.arange(n), (2, 1))), axis=1)
        deg = np.bincount(dst, minlength=n)
        inv_root = np.floor((1 << 16) / np.sqrt(deg) + 0.5).astype(np.int64)
        coeff = rounded_shift(inv_root[src] * inv_root[dst], 32 - CF)
        graphs.append((x, src, dst, coeff, float(row["ISC(S1-T1)"])))
    return graphs


def run(graph, layers, act_fracs, act_bits, record=None):
    """Integer forward pass. act_fracs[s] = fractional bits stored for stage s."""
    x, src, dst, coeff, _ = graph
    n = len(x)
    sat = 0

    def store(acc, shift, relu, stage):
        nonlocal sat
        f = act_fracs[stage]
        data = rounded_shift(acc, shift + (AF - f))
        if relu:
            data = np.maximum(data, 0)
        hi = (1 << (act_bits - 1)) - 1
        sat += int(np.count_nonzero((data > hi) | (data < -hi - 1)))
        data = data.clip(-hi - 1, hi) << (AF - f)          # back to Q8.8 units
        if record is not None:
            record[stage] = max(record[stage], int(np.abs(data).max()))
        return data

    h = x
    for i, (w, b) in enumerate(layers[:3]):
        p = store(h @ w.T, WF, False, 2 * i)
        sums = np.zeros_like(p)
        np.add.at(sums, dst, p[src] * coeff[:, None])
        h = store(sums + b, CF, i < 2, 2 * i + 1)
    s = h.sum(axis=0, keepdims=True)
    pooled = np.sign(s) * ((2 * np.abs(s) + n) // (2 * n))
    h = store(pooled << 0, 0, False, 6) if act_fracs[6] < AF else pooled
    if record is not None and act_fracs[6] >= AF:
        record[6] = max(record[6], int(np.abs(pooled).max()))
    for j, (w, b) in enumerate(layers[3:5]):
        h = store(h @ w.T + b, WF, True, 7 + j)
    w, b = layers[5]
    out = rounded_shift(h @ w.T + b, WF)                    # final scalar: Q8.8, saturate 16-bit
    out = out.clip(-(1 << 15), (1 << 15) - 1)
    return int(out.item()), sat


def quantize_weights(float_layers, bits, scheme, only=None):
    """Return float layers snapped to the chosen grid (bits=None keeps them)."""
    result = []
    for idx, (w, b) in enumerate(float_layers):
        if bits is None or (only is not None and idx not in only):
            result.append((w, b))
            continue
        q = (1 << (bits - 1)) - 1
        if scheme == "pow2":
            f = min(WF, bits - 1 - math.ceil(math.log2(np.abs(w).max())))
            wq = np.clip(np.copysign(np.floor(np.abs(w) * 2.0 ** f + 0.5), w), -q - 1, q) / 2.0 ** f
        else:  # per output channel
            s = np.abs(w).max(axis=1, keepdims=True) / q
            s = np.where(s == 0, 1.0, s)
            wq = np.copysign(np.floor(np.abs(w) / s + 0.5), w) * s
        result.append((wq, b))
    return result


def round_away(values):
    return np.copysign(np.floor(np.abs(values) + 0.5), values)


def to_int(float_layers):
    """Same as gcn_fpga.quantize_layers for the Arena build."""
    out = []
    for i, (w, b) in enumerate(float_layers):
        wi = round_away(w * (1 << WF))
        assert np.abs(wi).max() < (1 << 15), "weight overflows Q4.12"
        out.append((wi.astype(np.int64), round_away(b * (1 << (AF + (CF if i < 3 else WF)))).astype(np.int64)))
    return out


def prepare(calib_count):
    import torch
    from gcn_fpga import checkpoint_layers
    checkpoint = torch.load(RUN / "best_model.pt", map_location="cpu", weights_only=True)
    _, float_layers = checkpoint_layers(checkpoint)
    data = {"layers": float_layers, "mean": float(checkpoint["target_mean"]),
            "scale": float(checkpoint["target_scale"]),
            "test": load_graphs(RUN / "test.csv"),
            "calib": load_graphs(RUN / "validation.csv", limit=calib_count, seed=1)}
    with CACHE.open("wb") as f:
        pickle.dump(data, f)


def act_fracs_for(bits, maxima):
    if bits >= 16:
        return [AF] * len(STAGES)
    fr = []
    for m in maxima:
        real = max(m / (1 << AF), 2.0 ** -AF)
        fr.append(min(AF, bits - 1 - math.ceil(math.log2(real + 1e-12))))
    return fr


def evaluate(graphs, layers, act_fracs, act_bits, mean, scale):
    preds, sats = [], 0
    for g in graphs:
        raw, s = run(g, layers, act_fracs, act_bits)
        preds.append(raw / (1 << AF) * scale + mean)
        sats += s
    preds = np.array(preds)
    y = np.array([g[4] for g in graphs])
    return preds, {"mae": float(np.abs(preds - y).mean()),
                   "rmse": float(np.sqrt(((preds - y) ** 2).mean())),
                   "pearson_r": float(np.corrcoef(preds, y)[0, 1]),
                   "saturated_values": sats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-board", type=Path, default=ROOT / "evaluation/board_runs/fpga_v4_test.csv")
    parser.add_argument("--calib", type=int, default=2000)
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.calib)
        return
    if not CACHE.exists():
        subprocess.run([sys.executable, __file__, "--prepare", "--calib", str(args.calib)], check=True)
    with CACHE.open("rb") as f:
        data = pickle.load(f)
    float_layers, mean, scale = data["layers"], data["mean"], data["scale"]
    test, calib = data["test"], data["calib"]
    print(f"{len(test)} test + {len(calib)} calibration molecules", flush=True)

    # Calibrate activation ranges on the validation sample with the baseline model.
    base_layers = to_int(float_layers)
    full = [AF] * len(STAGES)
    maxima = [0] * len(STAGES)
    for g in calib:
        run(g, base_layers, full, 16, record=maxima)
    calibration = {s: m / (1 << AF) for s, m in zip(STAGES, maxima)}
    print("activation max |x| per stage (validation):", {k: round(v, 2) for k, v in calibration.items()}, flush=True)

    # Baseline must equal the board bit for bit.
    base_pred, base = evaluate(test, base_layers, full, 16, mean, scale)
    check = {}
    if args.check_board.exists():
        with args.check_board.open(newline="", encoding="utf-8") as f:
            board = np.array([float(r["predicted_value"]) for r in csv.DictReader(f)])
        check = {"board_file": str(args.check_board.relative_to(ROOT)),
                 "max_abs_diff_vs_board": float(np.abs(board - base_pred).max())}
        print("baseline vs board max |diff|:", check["max_abs_diff_vs_board"], flush=True)

    configs = []
    for wb in (16, 12, 10, 8, 6, 5, 4):
        for scheme in ("pow2", "chan"):
            if wb == 16 and scheme == "chan":
                continue
            configs.append({"name": f"W{wb}A16 {scheme}", "wbits": None if wb == 16 else wb,
                            "scheme": scheme, "abits": 16})
    for ab in (12, 10, 8):
        for wb in (16, 8):
            configs.append({"name": f"W{wb}A{ab} pow2", "wbits": None if wb == 16 else wb,
                            "scheme": "pow2", "abits": ab})
    names = ["L1 (gcn 9-128)", "L2 (gcn 128-128)", "L3 (gcn 128-128)", "M1 (mlp 128-128)",
             "M2 (mlp 128-64)", "M3 (head 64-1)"]
    for idx, name in enumerate(names):
        configs.append({"name": f"W4 only {name} pow2", "wbits": 4, "scheme": "pow2", "abits": 16,
                        "only": [idx]})
    configs.append({"name": "W8A16 pow2, L1 + head kept 16-bit", "wbits": 8, "scheme": "pow2",
                    "abits": 16, "only": [1, 2, 3, 4]})

    results = []
    for c in configs:
        t = time.time()
        layers = to_int(quantize_weights(float_layers, c["wbits"], c["scheme"], c.get("only")))
        fr = act_fracs_for(c["abits"], maxima)
        pred, m = evaluate(test, layers, fr, c["abits"], mean, scale)
        m["max_abs_diff_vs_W16A16"] = float(np.abs(pred - base_pred).max())
        m["act_fracs"] = dict(zip(STAGES, fr))
        results.append({**{k: v for k, v in c.items() if k != "only"}, **m})
        print(f"{c['name']:<40} MAE {m['mae']:.6f}  RMSE {m['rmse']:.6f}  r {m['pearson_r']:.4f}  "
              f"sat {m['saturated_values']}  ({time.time()-t:.0f}s)", flush=True)

    summary = {"test_molecules": len(test), "baseline_W16A16": base, "board_check": check,
               "calibration_max_abs": calibration, "results": results}
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
