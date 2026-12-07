"""Train a single-target PyG EdgeCNN on SMILES and ISC(S1-T1) labels."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import EdgeCNN, MLP, MessagePassing, global_mean_pool
from torch_geometric.utils.smiles import e_map, from_rdmol, x_map


TARGET = "ISC(S1-T1)"
BOND_SIZES = tuple(len(values) for values in e_map.values())


class BondEdgeConv(MessagePassing):
    """EdgeConv with the bond features appended to each directed message."""

    def __init__(self, in_channels, hidden_channels):
        super().__init__(aggr="max")
        self.mlp = MLP(
            [2 * in_channels + sum(BOND_SIZES), hidden_channels, hidden_channels],
            norm=None,
        )

    def forward(self, x, edge_index, bond_features):
        return self.propagate(edge_index, x=x, bond_features=bond_features)

    def message(self, x_i, x_j, bond_features):
        return self.mlp(torch.cat((x_i, x_j - x_i, bond_features), dim=-1))


class ISCEdgeCNN(nn.Module):
    def __init__(self, hidden_channels=32, use_bonds=True):
        super().__init__()
        self.use_bonds = use_bonds
        if use_bonds:
            self.convs = nn.ModuleList(
                BondEdgeConv(in_channels, hidden_channels)
                for in_channels in (len(x_map), hidden_channels, hidden_channels)
            )
        else:
            self.encoder = EdgeCNN(len(x_map), hidden_channels, num_layers=3)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, graph):
        x = graph.x.float()
        if self.use_bonds:
            bond_features = torch.cat(
                [F.one_hot(column, size) for column, size in
                 zip(graph.edge_attr.unbind(dim=1), BOND_SIZES)],
                dim=1,
            ).to(x.dtype)
            for conv in self.convs[:-1]:
                x = conv(x, graph.edge_index, bond_features).relu()
            x = self.convs[-1](x, graph.edge_index, bond_features)
        else:
            x = self.encoder(x, graph.edge_index)
        return self.head(global_mean_pool(x, graph.batch)).squeeze(-1)


def read_graph_groups(csv_path, drop_missing_isc):
    # Canonical SMILES keep repeated representations of the same molecule
    # together in one split while retaining each labeled row.
    groups = defaultdict(list)
    missing = 0
    zeros = 0
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if not {"SMILES", TARGET}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{csv_path} must have SMILES and {TARGET} columns.")
        for row in rows:
            value = row[TARGET]
            if value is None:
                raise ValueError(f"Line {rows.line_num} has too few CSV fields.")
            if not value.strip():
                if not drop_missing_isc:
                    raise ValueError(
                        f"Line {rows.line_num} has a blank {TARGET} label. Supply a "
                        "fully labeled CSV or pass --drop-missing-isc to use labeled rows."
                    )
                missing += 1
                continue
            try:
                target = float(value)
            except ValueError as exc:
                raise ValueError(f"Line {rows.line_num} has an invalid ISC label: {value!r}.") from exc
            if not math.isfinite(target):
                raise ValueError(f"Line {rows.line_num} has a non-finite ISC label: {value!r}.")

            smiles = (row["SMILES"] or "").strip()
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"Line {rows.line_num} has invalid SMILES: {smiles!r}.")
            try:
                # Equivalent to from_smiles(smiles, with_hydrogen=True, kekulize=False).
                graph = from_rdmol(Chem.AddHs(mol))
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Line {rows.line_num} could not be featurized: {smiles!r}.") from exc
            graph.y = torch.tensor([target], dtype=torch.float32)
            groups[Chem.MolToSmiles(mol)].append(graph)
            zeros += target == 0.0

    print(f"Graphs: {sum(map(len, groups.values())):,} | Unique molecules: {len(groups):,} "
          f"| Blank ISC rows excluded: {missing:,} | Zero ISC labels retained: {zeros:,}", flush=True)
    return list(groups.values())


def split_graphs(groups, seed):
    if len(groups) < 3:
        raise ValueError("At least three distinct labeled molecules are needed for train/val/test.")
    order = np.random.default_rng(seed).permutation(len(groups))
    holdout_size = max(1, len(groups) // 10)
    train_ids = order[:-2 * holdout_size]
    val_ids = order[-2 * holdout_size:-holdout_size]
    test_ids = order[-holdout_size:]
    return tuple(
        [graph for idx in ids for graph in groups[idx]]
        for ids in (train_ids, val_ids, test_ids)
    )


def train_epoch(model, loader, optimizer, device, mean, scale):
    model.train()
    squared_error = 0.0
    for graph in loader:
        graph = graph.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(graph)
        loss = F.mse_loss(prediction, (graph.y - mean) / scale)
        loss.backward()
        optimizer.step()
        squared_error += loss.item() * graph.num_graphs
    return squared_error / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, loader, device, mean, scale):
    model.eval()
    errors = []
    for graph in loader:
        graph = graph.to(device)
        errors.append((model(graph) * scale + mean - graph.y).cpu())
    error = torch.cat(errors).double()
    mse = error.square().mean().item()
    return mse / scale**2, error.abs().mean().item(), math.sqrt(mse)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="CSV with SMILES and ISC(S1-T1).")
    parser.add_argument("--output-dir", type=Path, default=Path("edgecnn_isc_run"),
                        help="New directory for the checkpoint and training log.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a PyTorch device.")
    parser.add_argument("--no-bond-features", action="store_true",
                        help="Use the original PyG EdgeCNN messages with atom features only.")
    parser.add_argument("--drop-missing-isc", action="store_true",
                        help="Exclude rows with blank ISC labels before training.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.hidden_channels < 2:
        parser.error("Epochs and batch size must be positive and hidden channels must be at least 2.")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        parser.error("Learning rate must be finite and positive and seed must be nonnegative.")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model_args = {"hidden_channels": args.hidden_channels, "use_bonds": not args.no_bond_features}
    model = ISCEdgeCNN(**model_args).to(device)

    print(f"Reading {args.csv} on {device} | Bond features: {model.use_bonds}", flush=True)
    train, val, test = split_graphs(read_graph_groups(args.csv, args.drop_missing_isc), args.seed)
    targets = np.fromiter((graph.y.item() for graph in train), dtype=np.float64)
    mean, scale = float(targets.mean()), float(targets.std()) or 1.0
    print(f"Train/val/test rows: {len(train):,}/{len(val):,}/{len(test):,}", flush=True)

    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=args.batch_size)
    test_loader = DataLoader(test, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=5)

    args.output_dir.mkdir(parents=True)
    best_path = args.output_dir / "isc_best.pt"
    pending_path = best_path.with_suffix(".tmp")
    best_loss = math.inf
    with (args.output_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_mse_scaled", "val_mse_scaled", "val_mae", "val_rmse"])
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, device, mean, scale)
            val_loss, val_mae, val_rmse = evaluate(model, val_loader, device, mean, scale)
            if not all(map(math.isfinite, (train_loss, val_loss))):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}.")
            scheduler.step(val_loss)
            writer.writerow([epoch, train_loss, val_loss, val_mae, val_rmse])
            file.flush()
            print(f"Epoch {epoch:03d} | train MSE (scaled) {train_loss:.6f} | "
                  f"val MAE {val_mae:.6g} | val RMSE {val_rmse:.6g}", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({
                    "epoch": epoch,
                    "model_args": model_args,
                    "model_state_dict": model.state_dict(),
                    "target": TARGET,
                    "target_mean": mean,
                    "target_scale": scale,
                }, pending_path)
                pending_path.replace(best_path)

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, test_mae, test_rmse = evaluate(model, test_loader, device, mean, scale)
    print(f"Best epoch {checkpoint['epoch']} | test MAE {test_mae:.6g} | test RMSE {test_rmse:.6g}")
    print(f"Saved {best_path}")


if __name__ == "__main__":
    main()
