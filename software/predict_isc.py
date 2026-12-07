"""Predict ISC(S1-T1) for one SMILES using a trained PropertyGCN checkpoint."""

import argparse
import math
from pathlib import Path

import torch
from rdkit import Chem
from torch_geometric.data import Batch

from gcn_train_property import ArenaISCGCN, PropertyGCN, featurize_molecule, model_config


@torch.inference_mode()
def predict_isc(smiles: str, checkpoint_path: Path) -> float:
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty SMILES: {smiles!r}")
    graph = featurize_molecule(mol)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    target = "ISC(S1-T1)"
    if checkpoint.get("target") != target:
        raise ValueError(f"Expected a {target} checkpoint, got {checkpoint.get('target')!r}.")
    mean, scale = checkpoint["target_mean"], checkpoint["target_scale"]
    architecture = checkpoint["model_config"]["architecture"]
    if checkpoint["model_config"] != model_config(target, mean, scale, architecture):
        raise ValueError("Checkpoint architecture or atom features differ from this trainer.")

    model = ArenaISCGCN() if architecture == "ArenaISCGCN" else PropertyGCN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scaled = model(Batch.from_data_list([graph])).item()
    value = scaled * scale + mean
    if not math.isfinite(value):
        raise ValueError("Model produced a nonfinite ISC prediction.")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smiles", help="One molecular SMILES string.")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parents[1] / "model" / "isc_gcn_run" / "best_model.pt")
    args = parser.parse_args()
    try:
        print(predict_isc(args.smiles, args.checkpoint))
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
