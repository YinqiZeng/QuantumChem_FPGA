"""Export a PropertyGCN checkpoint and run it on the Nexys A7 over USB UART."""

import argparse
import csv
import hashlib
import json
import math
import struct
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

from gcn_train_property import TARGETS, featurize_molecule, model_config


CONFIG, LOAD, INFER = 1, 2, 3
CONFIG_FORMAT = "<12B2H"
CONV_NAMES = tuple((f"convs.{i}.lin.weight", f"convs.{i}.bias") for i in range(3))
HEAD_NAMES = tuple((f"head.{i}.weight", f"head.{i}.bias") for i in (0, 3, 6))


@dataclass(frozen=True)
class HardwareConfig:
    version: int = 1
    inputs: int = 9
    hidden: int = 64
    head_hidden: int = 32
    act_bits: int = 16
    act_frac: int = 8
    weight_bits: int = 16
    weight_frac: int = 12
    coeff_frac: int = 14
    lanes: int = 8
    scalar_lanes: int = 4
    reserved: int = 0
    max_nodes: int = 256
    max_edges: int = 1024

    def __post_init__(self):
        if (self.version, self.inputs, self.hidden, self.head_hidden, self.reserved) not in (
                (1, 9, 64, 32, 0), (2, 9, 128, 64, 0)):
            raise ValueError("Unsupported FPGA protocol version or layer shapes.")
        if self.lanes not in (2, 4, 8, 16, 32) or self.scalar_lanes not in (2, 4, 8, 16, 32):
            raise ValueError("Lane counts must be powers of two from 2 to 32.")
        if self.scalar_lanes > self.lanes:
            raise ValueError("Scalar lanes must fit in the feature RAM lane count.")
        if self.max_nodes < 2 or self.max_nodes > 32768 or self.max_nodes & (self.max_nodes - 1):
            raise ValueError("Atom capacity must be a power of two from 2 to 32768.")
        if self.max_edges < self.max_nodes or self.max_edges & (self.max_edges - 1):
            raise ValueError("Edge capacity must be a power of two at least as large as atom capacity.")
        if 4 + 18*self.max_nodes + 4*self.max_edges > 65535:
            raise ValueError("Graph capacity exceeds the UART packet size.")
        if not (1 <= self.act_frac <= self.act_bits-2 and self.act_bits <= 16):
            raise ValueError("Unsupported activation width or fractional bits.")
        if not (1 <= self.weight_frac <= self.weight_bits-2 and self.weight_bits <= 16):
            raise ValueError("Unsupported weight width or fractional bits.")
        if not 1 <= self.coeff_frac <= 14:
            raise ValueError("Edge coefficients require 1 to 14 fractional bits.")


def round_away(values):
    return np.copysign(np.floor(np.abs(values) + 0.5), values)


def quantize_parameter(values, frac, bits, name):
    quantized = round_away(values.astype(np.float64) * (1 << frac))
    limit = 1 << (bits-1)
    if not np.isfinite(quantized).all() or np.any(quantized < -limit) or np.any(quantized >= limit):
        raise ValueError(f"{name} contains nonfinite values or overflows the selected precision.")
    return quantized.astype(np.int64)


def checkpoint_layers(checkpoint):
    target = checkpoint["target"]
    mean = float(checkpoint["target_mean"])
    scale = float(checkpoint["target_scale"])
    if target not in TARGETS or not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Checkpoint has an invalid property or target scaling.")
    architecture = checkpoint.get("model_config", {}).get("architecture", "PropertyGCN")
    config = model_config(target, mean, scale, architecture)
    if checkpoint.get("model_config", config) != config:
        raise ValueError("Checkpoint configuration does not match the current PropertyGCN featurizer.")
    state = checkpoint["model_state_dict"]
    names = CONV_NAMES + HEAD_NAMES
    if architecture == "ArenaISCGCN":
        names = tuple((f"conv{i}.lin.weight", f"conv{i}.bias") for i in (1, 2, 3))
        names += tuple((f"head.{i}.weight", f"head.{i}.bias") for i in (0, 2, 4))
    if set(state) != {name for pair in names for name in pair}:
        raise ValueError("Checkpoint must contain the six PropertyGCN weight and bias pairs.")
    layers = []
    widths = config["gcn_widths"] + config["mlp_widths"][1:]
    for (weight_name, bias_name), inputs, outputs in zip(names, widths, widths[1:]):
        weight, bias = state[weight_name], state[bias_name]
        if tuple(weight.shape) != (outputs, inputs) or tuple(bias.shape) != (outputs,):
            raise ValueError(f"Wrong tensor shapes for {weight_name} and {bias_name}.")
        layers.append((weight.detach().double().numpy(), bias.detach().double().numpy()))
    return config, layers


def quantize_layers(layers, hardware):
    quantized = []
    for index, (weight, bias) in enumerate(layers):
        bias_frac = hardware.act_frac + (hardware.coeff_frac if index < 3 else hardware.weight_frac)
        quantized.append((
            quantize_parameter(weight, hardware.weight_frac, hardware.weight_bits, f"Layer {index+1} weights"),
            # Reserve headroom for the sum of products in the 48-bit accumulator.
            quantize_parameter(bias, bias_frac, 47, f"Layer {index+1} biases"),
        ))
    return quantized


def pack_model(layers, hardware):
    lanes = hardware.lanes
    weights = []
    biases = []
    for weight, bias in layers[:-1]:
        weights.append(weight.reshape(-1, lanes, weight.shape[1]).transpose(0, 2, 1).ravel())
        biases.extend(int(value) for value in bias)
    last_weight, last_bias = layers[-1]
    weights.append(last_weight.ravel())
    biases.extend([int(last_bias[0])] + [0] * (lanes-1))
    return np.concatenate(weights).astype("<i2").tobytes() + b"".join(
        value.to_bytes(6, "little", signed=True) for value in biases
    )


def export_model(checkpoint_path, output_dir, hardware):
    with checkpoint_path.open("rb") as file:
        checksum = hashlib.sha256(file.read()).hexdigest()
        file.seek(0)
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    model, layers = checkpoint_layers(checkpoint)
    if hardware is None:
        hardware = (HardwareConfig(version=2, hidden=128, head_hidden=64)
                    if model["architecture"] == "ArenaISCGCN" else HardwareConfig())
    if model["gcn_widths"][-1] != hardware.hidden or model["mlp_widths"][-2] != hardware.head_hidden:
        raise ValueError("Checkpoint dimensions do not match this FPGA build.")
    payload = pack_model(quantize_layers(layers, hardware), hardware)
    manifest = {
        "model": model,
        "hardware": asdict(hardware),
        "checkpoint_sha256": checksum,
        "weights_sha256": hashlib.sha256(payload).hexdigest(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("weights.bin", payload),
        ("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8")),
    ):
        pending = output_dir / f"{name}.tmp"
        pending.write_bytes(data)
        pending.replace(output_dir / name)


def parse_graph(smiles):
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES {smiles!r}.")
    return featurize_molecule(mol)


def pack_graph(graph, hardware):
    nodes, channels = graph.x.shape
    rows, bonds = graph.edge_index.shape
    if not 1 <= nodes <= hardware.max_nodes or nodes + bonds > hardware.max_edges:
        raise ValueError(f"Graph exceeds hardware capacity ({nodes} atoms, {bonds} directed bonds).")
    if channels != hardware.inputs or rows != 2:
        raise ValueError("Expected the original PyG x and edge_index tensors.")
    x = graph.x.detach().cpu().numpy()
    edge_index = graph.edge_index.detach().cpu().numpy()
    if not np.issubdtype(x.dtype, np.integer) or not np.issubdtype(edge_index.dtype, np.integer):
        raise ValueError("Expected integer PyG atom features and bond indices.")
    if np.any(x < 0) or np.any(x >= 1 << (hardware.act_bits-hardware.act_frac-1)):
        raise ValueError("Atom features exceed the selected fixed-point input range.")
    if np.any(edge_index < 0) or np.any(edge_index >= nodes) or np.any(edge_index[0] == edge_index[1]):
        raise ValueError("Expected bond endpoints within the graph and no preinserted self-loops.")
    return struct.pack("<HH", nodes, bonds) + x.astype("<u2").tobytes() + edge_index.astype("<u2").tobytes()


def frame(command, payload=b""):
    length_bytes = 3 if command == LOAD and len(payload) > 65535 else 2
    data = bytes([command]) + len(payload).to_bytes(length_bytes, "little") + payload
    return b"GC" + data + struct.pack("<I", zlib.crc32(data))


def request(port, command, payload=b""):
    port.write(frame(command, payload))
    header = port.read(5)
    if len(header) != 5 or header[:3] != bytes((0x47, 0x43, command | 0x80)):
        raise IOError("Timed out or received an invalid FPGA response header.")
    size = struct.unpack_from("<H", header, 3)[0]
    if not 1 <= size <= 17:
        raise IOError("Invalid FPGA response size.")
    body = port.read(size + 4)
    if len(body) != size + 4 or struct.unpack_from("<I", body, size)[0] != zlib.crc32(header[2:] + body[:size]):
        raise IOError("Truncated or corrupt FPGA response.")
    if body[0]:
        errors = {1: "CRC mismatch", 2: "unsupported packet", 3: "invalid graph", 4: "no model loaded"}
        raise IOError(f"FPGA rejected command {command}: {errors.get(body[0], body[0])}.")
    return body[1:size]


def predict_graph(port, graph, hardware, model):
    """Run one already-featurized PyG molecular graph through the loaded FPGA."""
    start = time.perf_counter()
    payload = pack_graph(graph, hardware)
    raw, cycles, saturations = struct.unpack("<hII", request(port, INFER, payload))
    prediction = raw / (1 << hardware.act_frac) * model["target_scale"] + model["target_mean"]
    return prediction, cycles, saturations, cycles / 100_000_000, time.perf_counter() - start


def predict_smiles(port, smiles, hardware, model):
    start = time.perf_counter()
    result = predict_graph(port, parse_graph(smiles), hardware, model)
    return (*result[:-1], time.perf_counter() - start)


def infer(args):
    import serial

    model_dir = args.model
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    model = manifest["model"]
    hardware = HardwareConfig(**manifest["hardware"])
    payload = (model_dir / "weights.bin").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["weights_sha256"]:
        raise ValueError("weights.bin does not match its manifest.")
    with serial.Serial(args.port, 115200, timeout=20, write_timeout=20) as port:
        port.reset_input_buffer()
        actual = HardwareConfig(*struct.unpack(CONFIG_FORMAT, request(port, CONFIG)))
        if actual != hardware:
            raise ValueError(f"Model quantization or memory layout does not match the FPGA: {actual}")
        request(port, LOAD, payload)
        fields = ("predicted_value", "compute_cycles", "saturations", "compute_seconds", "end_to_end_seconds")
        if args.graph is not None:
            with np.load(args.graph, allow_pickle=False) as arrays:
                graph = Data(x=torch.from_numpy(arrays["x"]), edge_index=torch.from_numpy(arrays["edge_index"]))
            result = predict_graph(port, graph, hardware, model)
            print(json.dumps(dict(zip(fields, result))))
        elif args.smiles is not None:
            result = predict_smiles(port, args.smiles, hardware, model)
            print(json.dumps(dict(zip(fields, result))))
        else:
            with args.csv.open(newline="", encoding="utf-8-sig") as source:
                rows = csv.DictReader(source)
                if "SMILES" not in (rows.fieldnames or ()):
                    raise ValueError("Input CSV must contain a SMILES column.")
                if set(fields).intersection(rows.fieldnames):
                    raise ValueError("Input CSV contains a prediction output column.")
                with args.output.open("x", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=[*rows.fieldnames, *fields])
                    writer.writeheader()
                    for row in rows:
                        try:
                            result = predict_smiles(port, row["SMILES"], hardware, model)
                        except (ValueError, OSError) as exc:
                            raise ValueError(f"{args.csv}, line {rows.line_num}: {exc}") from exc
                        writer.writerow({**row, **dict(zip(fields, result))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Quantize a trained checkpoint.")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output_dir", type=Path)
    export.add_argument("--hardware", type=Path, help="JSON overrides for a custom FPGA build.")
    run = commands.add_parser("infer", help="Load a model and send graphs over UART.")
    run.add_argument("--port", required=True)
    run.add_argument("--model", type=Path, required=True)
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--smiles")
    inputs.add_argument("--graph", type=Path, help="Generated graph .npz with integer x and edge_index arrays.")
    inputs.add_argument("--csv", type=Path)
    run.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        board = HardwareConfig(**json.loads(args.hardware.read_text(encoding="utf-8"))) if args.hardware else None
        export_model(args.checkpoint, args.output_dir, board)
    else:
        if args.csv is not None and args.output is None:
            parser.error("--csv requires --output.")
        infer(args)


if __name__ == "__main__":
    main()
