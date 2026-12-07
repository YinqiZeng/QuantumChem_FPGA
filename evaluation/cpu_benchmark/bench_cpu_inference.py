"""CPU inference latency of the trained ArenaISCGCN, for comparison with the FPGA.

Times only the model forward pass (graph already featurized), which matches what the
FPGA's on-chip cycle counter measures: graph normalization -> 3 GCN layers -> mean pool
-> MLP head. RDKit featurization and data transfer are excluded on both sides.

Usage:  python bench_cpu_inference.py [--sample 1000] [--repeats 2000]
"""

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "software"))
from gcn_train_property import ArenaISCGCN, featurize_molecule  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "model" / "isc_gcn_run"

# FPGA compute cycles from XSim, Arena 128-channel build, 100 MHz (hardware/v4_full_parallel/DESIGN.md).
FPGA_CYCLES = {
    "ethanol (CCO, 9 atoms)": {"v1": 48_574, "v2": 11_107, "v3": 5_777, "v4": 4_116},
}
FPGA_HZ = 100e6


def load_model():
    checkpoint = torch.load(RUN / "best_model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["model_config"]["architecture"] == "ArenaISCGCN"
    model = ArenaISCGCN()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


def graph_of(smiles):
    return featurize_molecule(Chem.MolFromSmiles(smiles))


class DenseGCN(torch.nn.Module):
    """Same math as ArenaISCGCN written as plain dense tensor ops (no PyG message passing).

    Builds A_hat = D^-1/2 (A + I) D^-1/2 inside the timed region, like the FPGA does.
    It shows how much of the PyG time is framework overhead rather than arithmetic.
    """

    def __init__(self, model):
        super().__init__()
        self.w = [model.conv1.lin.weight.T, model.conv2.lin.weight.T, model.conv3.lin.weight.T]
        self.b = [model.conv1.bias, model.conv2.bias, model.conv3.bias]
        self.head = model.head

    def forward(self, x, edge_index):
        n = x.shape[0]
        a = torch.eye(n)
        a[edge_index[1], edge_index[0]] = 1.0
        d = a.sum(1).rsqrt()
        a_hat = d[:, None] * a * d[None, :]
        h = x.float()
        for i in range(3):
            h = a_hat @ (h @ self.w[i]) + self.b[i]
            if i < 2:
                h = h.relu()
        return self.head(h.mean(0, keepdim=True)).squeeze(-1)


def time_calls(fn, repeats, warmup=50):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - start)
    return np.array(samples) / 1e3  # microseconds


def summarize(us):
    return {"median_us": float(np.median(us)), "p10_us": float(np.percentile(us, 10)),
            "p90_us": float(np.percentile(us, 90)), "mean_us": float(us.mean())}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=1000, help="Test molecules timed at batch size 1.")
    parser.add_argument("--repeats", type=int, default=2000, help="Timed calls for the ethanol benchmark.")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation" / "cpu_benchmark")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)

    model, checkpoint = load_model()
    dense = DenseGCN(model)
    default_threads = torch.get_num_threads()
    results = {
        "machine": {"cpu": platform.processor(), "logical_cores": torch.get_num_threads(),
                    "torch": torch.__version__, "python": platform.python_version()},
    }

    # 1. Ethanol, batch size 1: the same graph as the FPGA fixture.
    ethanol = graph_of("CCO")
    ethanol_batch = Batch.from_data_list([ethanol])
    assert ethanol.num_nodes == 9
    check = abs(model(ethanol_batch).item() - dense(ethanol.x, ethanol.edge_index).item())
    assert check < 1e-4, f"dense rewrite disagrees with PyG by {check}"
    results["ethanol"] = {}
    for threads in (1, default_threads):
        torch.set_num_threads(threads)
        results["ethanol"][f"pyg_{threads}thr"] = summarize(
            time_calls(lambda: model(ethanol_batch), args.repeats))
        results["ethanol"][f"dense_{threads}thr"] = summarize(
            time_calls(lambda: dense(ethanol.x, ethanol.edge_index), args.repeats))

    # 2. Real test molecules, batch size 1, one thread (the faster setting for tiny graphs).
    torch.set_num_threads(1)
    with (RUN / "test.csv").open(newline="", encoding="utf-8") as f:
        smiles = [row["SMILES"] for row in csv.DictReader(f)]
    rng = np.random.default_rng(0)
    chosen = [smiles[i] for i in rng.choice(len(smiles), size=min(args.sample, len(smiles)), replace=False)]
    graphs = [graph_of(s) for s in chosen]
    rows = []
    for s, g in zip(chosen, graphs):
        b = Batch.from_data_list([g])
        pyg = float(np.median(time_calls(lambda: model(b), 20, warmup=3)))
        den = float(np.median(time_calls(lambda: dense(g.x, g.edge_index), 20, warmup=3)))
        rows.append({"smiles": s, "atoms": g.num_nodes, "directed_bonds": g.edge_index.shape[1],
                     "pyg_us": pyg, "dense_us": den})
    with (args.out / "per_molecule_bs1.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atoms = np.array([r["atoms"] for r in rows])
    results["test_sample_bs1_1thr"] = {
        "molecules": len(rows),
        "atoms_median": float(np.median(atoms)), "atoms_min": int(atoms.min()), "atoms_max": int(atoms.max()),
        "pyg_median_us": statistics.median(r["pyg_us"] for r in rows),
        "dense_median_us": statistics.median(r["dense_us"] for r in rows),
    }

    # 3. Throughput: whole test set in batches of 256 (forward only, batches pre-built).
    torch.set_num_threads(default_threads)
    all_graphs = [graph_of(s) for s in smiles]
    batches = [Batch.from_data_list(all_graphs[i:i+256]) for i in range(0, len(all_graphs), 256)]
    for b in batches[:3]:
        model(b)
    start = time.perf_counter()
    for b in batches:
        model(b)
    elapsed = time.perf_counter() - start
    results["test_set_bs256"] = {"molecules": len(all_graphs), "threads": default_threads,
                                 "total_s": elapsed, "per_molecule_us": elapsed / len(all_graphs) * 1e6}

    # 4. FPGA reference numbers (compute only, from simulation cycle counts).
    results["fpga_compute_us"] = {name: {v: c / FPGA_HZ * 1e6 for v, c in versions.items()}
                                  for name, versions in FPGA_CYCLES.items()}
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
