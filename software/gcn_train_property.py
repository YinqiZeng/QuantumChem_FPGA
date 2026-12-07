"""Train a GCN-to-MLP regressor on one QuantumChem-200K property per run.

Requires NumPy, PyTorch, PyTorch Geometric, and RDKit. In Jupyter, run:
    %run gcn_train_property.py --csv ../data/quantumchem_200k_boiling_point.csv
    %run gcn_train_property.py --csv ../data/quantumchem_200k_isc.csv
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils.smiles import from_rdmol, x_map


TARGETS = ("BoilingPoint", "ISC(S1-T1)")
SPLIT_NAMES = ("train", "validation", "test")


def model_config(target, mean, scale, architecture=None):
    if architecture is None:
        architecture = "ArenaISCGCN" if target == "ISC(S1-T1)" else "PropertyGCN"
    config = {
        "architecture": "PropertyGCN",
        "gcn_widths": [len(x_map), 64, 64, 64],
        "mlp_widths": [64, 64, 32, 1],
        "atom_features": {name: values for name, values in x_map.items()},
        "atom_feature_order": list(x_map),
        "explicit_hydrogens": True,
        "add_self_loops": True,
        "normalize": True,
        "pooling": "mean",
        "target": target,
        "target_mean": mean,
        "target_scale": scale,
    }
    if architecture == "ArenaISCGCN":
        config.update(architecture=architecture, gcn_widths=[len(x_map), 128, 128, 128],
                      mlp_widths=[128, 128, 64, 1], gcn_activations=["relu", "relu", "linear"],
                      pooled_dropout=0.2)
    elif architecture != "PropertyGCN":
        raise ValueError(f"Unknown GCN architecture: {architecture!r}")
    return config


def featurize_molecule(mol):
    graph = from_rdmol(Chem.AddHs(mol))
    del graph.edge_attr
    return graph


class PropertyGCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([
            GCNConv(len(x_map), 64),
            GCNConv(64, 64),
            GCNConv(64, 64),
        ])
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, batch):
        x = batch.x.float()
        for conv in self.convs:
            x = conv(x, batch.edge_index).relu()
        return self.head(global_mean_pool(x, batch.batch)).squeeze(-1)


class ArenaISCGCN(nn.Module):
    """MolecularArena GCN encoder and optical/quantum MLP restricted to ISC."""

    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(len(x_map), 128)
        self.conv2 = GCNConv(128, 128)
        self.conv3 = GCNConv(128, 128)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        x = self.conv1(batch.x.float(), batch.edge_index).relu()
        x = self.conv2(x, batch.edge_index).relu()
        x = self.conv3(x, batch.edge_index)
        pooled = global_mean_pool(x, batch.batch)
        return self.head(self.dropout(pooled)).squeeze(-1)


def read_graph_groups(csv_path):
    groups = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames not in [["SMILES", target] for target in TARGETS]:
            raise ValueError(f"{csv_path} must have header SMILES,BoilingPoint or SMILES,ISC(S1-T1).")
        target = rows.fieldnames[1]

        for row in rows:
            location = f"{csv_path}, line {rows.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{location}: expected two CSV fields, SMILES and {target}.")
            label_text = row[target]
            if not label_text.strip():
                raise ValueError(f"{location}: missing {target} label.")
            try:
                label = float(label_text)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid {target} label {label_text!r}.") from exc
            if not math.isfinite(label):
                raise ValueError(f"{location}: nonfinite {target} label {label_text!r}.")

            smiles = row["SMILES"]
            mol = Chem.MolFromSmiles(smiles.strip())
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"{location}: invalid SMILES {smiles!r}.")
            try:
                graph = featurize_molecule(mol)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"{location}: could not featurize SMILES {smiles!r}.") from exc

            graph.y = torch.tensor([label], dtype=torch.float64)
            graph.source_line = rows.line_num
            graph.smiles = smiles
            graph.label_text = label_text
            groups[Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)].append(graph)

    return target, list(groups.values())


def split_graphs(groups, seed):
    """Assign whole canonical-SMILES groups to one split, then restore source order."""
    if len(groups) < 3:
        raise ValueError("At least three distinct molecules are required for train/validation/test.")
    order = np.random.default_rng(seed).permutation(len(groups))
    holdout = max(1, len(groups) // 10)
    group_splits = (order[:-2 * holdout], order[-2 * holdout:-holdout], order[-holdout:])
    return tuple(
        sorted((graph for index in ids for graph in groups[index]), key=lambda graph: graph.source_line)
        for ids in group_splits
    )


def write_split(path, target, graphs):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["SMILES", target])
        writer.writerows((graph.smiles, graph.label_text) for graph in graphs)


def target_values(graphs):
    return np.fromiter((graph.y.item() for graph in graphs), dtype=np.float64, count=len(graphs))


def train_epoch(model, loader, optimizer, device, mean, scale, epoch, step_log):
    model.train()
    total_squared_error = 0.0
    for batch_number, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        targets = ((batch.y - mean) / scale).float()
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(batch), targets)
        batch_mse = loss.item()
        if not math.isfinite(batch_mse):
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, batch {batch_number}.")
        loss.backward()
        optimizer.step()

        global_step = (epoch - 1) * len(loader) + batch_number
        step_log.writerow([epoch, batch_number, global_step, batch_mse])
        total_squared_error += batch_mse * batch.num_graphs

    return total_squared_error / len(loader.dataset)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    predictions = [model(batch.to(device)).cpu() for batch in loader]
    return torch.cat(predictions).double().numpy()


def train(model, train_loader, val_loader, optimizer, device, mean, scale, target, args):
    val_targets = (target_values(val_loader.dataset) - mean) / scale
    step_log_path = args.output_dir / "step_loss.csv"
    epoch_log_path = args.output_dir / "epoch_loss.csv"
    best_path = args.output_dir / "best_model.pt"
    pending_path = best_path.with_suffix(".tmp")
    best_val_mse = math.inf

    with (
        step_log_path.open("w", newline="", encoding="utf-8") as steps,
        epoch_log_path.open("w", newline="", encoding="utf-8") as epochs,
    ):
        step_log = csv.writer(steps)
        epoch_log = csv.writer(epochs)
        step_log.writerow(["epoch", "batch", "global_step", "train_mse_scaled"])
        epoch_log.writerow(["epoch", "train_mse_scaled", "val_mse_scaled"])

        for epoch in range(1, args.epochs + 1):
            train_mse = train_epoch(model, train_loader, optimizer, device, mean, scale, epoch, step_log)
            val_errors = predict(model, val_loader, device) - val_targets
            val_mse = float(np.mean(np.square(val_errors)))
            if not math.isfinite(val_mse):
                raise RuntimeError(f"Nonfinite validation loss at epoch {epoch}.")

            epoch_log.writerow([epoch, train_mse, val_mse])
            steps.flush()
            epochs.flush()
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "target": target,
                    "target_mean": mean,
                    "target_scale": scale,
                    "model_config": model_config(target, mean, scale),
                    "val_mse_scaled": val_mse,
                }, pending_path)
                pending_path.replace(best_path)

            print(f"Epoch {epoch:03d} | train MSE (scaled) {train_mse:.6g} | "
                  f"validation MSE (scaled) {val_mse:.6g}", flush=True)

    return best_path


def write_test_predictions(path, test_graphs, predictions):
    correct = target_values(test_graphs)
    if predictions.shape != correct.shape or not np.isfinite(predictions).all():
        raise RuntimeError("Expected one finite prediction per test row.")

    errors = predictions - correct
    mse = float(np.mean(np.square(errors)))
    mae = float(np.mean(np.abs(errors)))
    pearson_r = None
    if len(correct) < 2:
        print("Pearson r is undefined because the test set has fewer than two rows.")
    elif np.all(correct == correct[0]) or np.all(predictions == predictions[0]):
        print("Pearson r is undefined because the test labels or predictions are constant.")
    else:
        pearson_r = float(np.corrcoef(correct, predictions)[0, 1])

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["SMILES", "correct_value", "predicted_value", "pearson_r", "mse", "mae"])
        for row_index, (graph, prediction) in enumerate(zip(test_graphs, predictions)):
            metrics = (pearson_r, mse, mae) if row_index == 0 else ("", "", "")
            writer.writerow([graph.smiles, graph.label_text, float(prediction), *metrics])

    pearson_text = f"{pearson_r:.6g}" if pearson_r is not None else "undefined"
    print(f"Test Pearson r {pearson_text} | MSE {mse:.6g} | MAE {mae:.6g}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data" / "quantumchem_200k_isc.csv",
                        help="Curated two-column property CSV (default: bundled ISC dataset).")
    parser.add_argument("--output-dir", type=Path, help="New directory, default: <CSV stem>_gcn_run.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a PyTorch device.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("Epochs and batch size must be positive, and seed must be nonnegative.")
    if args.output_dir is None:
        args.output_dir = Path(f"{args.csv.stem}_gcn_run")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}. Use a new --output-dir.")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    print(f"Reading {args.csv} | Device: {device}", flush=True)
    target, groups = read_graph_groups(args.csv)
    splits = split_graphs(groups, args.seed)
    train_graphs, val_graphs, test_graphs = splits
    targets = target_values(train_graphs)
    mean = float(targets.mean())
    scale = float(targets.std()) or 1.0
    print(f"{target} | Unique molecules: {len(groups):,} | Train/validation/test rows: "
          f"{len(train_graphs):,}/{len(val_graphs):,}/{len(test_graphs):,}", flush=True)
    del groups

    args.output_dir.mkdir(parents=True)
    for split_name, graphs in zip(SPLIT_NAMES, splits):
        write_split(args.output_dir / f"{split_name}.csv", target, graphs)

    loader_options = {
        "batch_size": args.batch_size,
        "exclude_keys": ["source_line", "smiles", "label_text"],
    }
    train_loader = DataLoader(train_graphs, shuffle=True, **loader_options)
    val_loader = DataLoader(val_graphs, shuffle=False, **loader_options)
    test_loader = DataLoader(test_graphs, shuffle=False, **loader_options)
    model = (ArenaISCGCN() if target == "ISC(S1-T1)" else PropertyGCN()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    best_path = train(model, train_loader, val_loader, optimizer, device, mean, scale, target, args)

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    (args.output_dir / "model_config.json").write_text(
        json.dumps(checkpoint["model_config"], indent=2) + "\n", encoding="utf-8"
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    predictions = predict(model, test_loader, device)
    predictions = predictions * checkpoint["target_scale"] + checkpoint["target_mean"]
    print(f"Best epoch: {checkpoint['epoch']}")
    write_test_predictions(args.output_dir / "test_predictions.csv", test_graphs, predictions)
    print(f"Saved outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
