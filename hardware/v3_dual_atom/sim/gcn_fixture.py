"""Generate deterministic XSim vectors and compare the floating-point path to PyG."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from gcn_fpga import (
    CONFIG, INFER, LOAD, HardwareConfig, checkpoint_layers, export_model,
    frame, pack_graph, pack_model, parse_graph, quantize_layers,
)
from gcn_train_property import ArenaISCGCN, PropertyGCN, model_config


def rounded_shift(values, shift):
    return np.sign(values) * ((np.abs(values) + (1 << (shift-1))) >> shift)


def fixed_point(graph, layers, hw):
    """Integer reference. Return each stage's RAM writes and the final result."""
    features = graph.x.numpy().astype(np.int64) << hw.act_frac
    nodes = len(features)
    edges = graph.edge_index.numpy()
    src, dst = np.concatenate((edges, np.tile(np.arange(nodes), (2, 1))), axis=1)
    degrees = np.bincount(dst, minlength=nodes)
    inv_root = np.floor((1 << 16) / np.sqrt(degrees) + 0.5).astype(np.int64)
    coefficients = rounded_shift(inv_root[src] * inv_root[dst], 32-hw.coeff_frac)
    traces = []
    saturated = 0
    upper = (1 << (hw.act_bits-1))-1
    lower = -upper-1

    def quantize(acc, bits, relu):
        nonlocal saturated
        data = rounded_shift(acc, bits)
        if relu:
            data = np.maximum(data, 0)
        saturated += int(np.count_nonzero((data < lower) | (data > upper)))
        return data.clip(lower, upper)

    for index, (weight, bias) in enumerate(layers[:3]):
        projected = quantize(features @ weight.T, hw.weight_frac, False)
        traces.append(projected)
        sums = np.zeros_like(projected)
        np.add.at(sums, dst, projected[src] * coefficients[:, None])
        features = quantize(sums + bias, hw.coeff_frac, hw.version == 1 or index < 2)
        traces.append(features)
    sums = features.sum(axis=0, keepdims=True)
    features = np.sign(sums) * ((2 * np.abs(sums) + nodes) // (2 * nodes))
    traces.append(features)
    for weight, bias in layers[3:]:
        features = quantize(features @ weight.T + bias, hw.weight_frac, len(bias) > 1)
        traces.append(features)
    return traces, int(features.item()), saturated


def check_float(graph, model, layers):
    with torch.inference_mode():
        x = graph.x.float()
        src, dst = torch.cat((graph.edge_index, torch.arange(len(x)).repeat(2, 1)), dim=1)
        inv_root = torch.bincount(dst, minlength=len(x)).float().rsqrt()
        coefficients = inv_root[src] * inv_root[dst]
        arena = isinstance(model, ArenaISCGCN)
        convs = (model.conv1, model.conv2, model.conv3) if arena else model.convs
        for index, (conv, (weight, bias)) in enumerate(zip(convs, layers)):
            expected = conv(x, graph.edge_index)
            projected = x @ torch.tensor(weight, dtype=x.dtype).T
            summed = torch.zeros_like(projected)
            summed.index_add_(0, dst, projected[src]*coefficients[:, None])
            actual = summed + torch.tensor(bias, dtype=x.dtype)
            if not arena or index < 2:
                actual, expected = actual.relu(), expected.relu()
            torch.testing.assert_close(expected, actual, atol=2e-5, rtol=2e-5)
            x = actual
        x = x.mean(dim=0, keepdim=True)
        for index, (weight, bias) in enumerate(layers[3:]):
            x = x @ torch.tensor(weight, dtype=x.dtype).T + torch.tensor(bias, dtype=x.dtype)
            if index < 2:
                x = x.relu()
        expected = model(Batch.from_data_list([graph]))
        torch.testing.assert_close(expected, x.view(-1), atol=2e-5, rtol=2e-5)
        return float(expected.item())


def write_bytes(path, values):
    path.write_text("".join(f"{value:02x}\n" for value in values), encoding="ascii")


def write_trace(path, trace, hw):
    mask = (1 << hw.act_bits)-1
    padded_digits = (hw.act_bits * hw.lanes + 3) // 4
    with path.open("w", encoding="ascii") as file:
        for index, stage in enumerate(trace[:-1]):
            for node, row in enumerate(stage):
                for group, start in enumerate(range(0, len(row), hw.lanes)):
                    word = sum((int(value) & mask) << (hw.act_bits*lane)
                               for lane, value in enumerate(row[start:start+hw.lanes]))
                    address = node * (hw.hidden//hw.lanes) + group
                    file.write(f"{index} {address} {word:0{padded_digits}x}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arena", action="store_true")
    args = parser.parse_args()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    hw = HardwareConfig(version=2, hidden=128, head_hidden=64) if args.arena else HardwareConfig()
    torch.set_num_threads(2)
    torch.manual_seed(314159)
    model = (ArenaISCGCN() if args.arena else PropertyGCN()).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.23, 0.23)
        model.head[-1].bias.fill_(-0.5)
    checkpoint = {
        "model_state_dict": model.state_dict(), "target": "ISC(S1-T1)",
        "target_mean": 0.15, "target_scale": 0.04,
    }
    checkpoint["model_config"] = model_config("ISC(S1-T1)", 0.15, 0.04, type(model).__name__)
    _, float_layers = checkpoint_layers(checkpoint)
    torch.save(checkpoint, directory / "fixture.pt")
    export_model(directory / "fixture.pt", directory / "model", hw)
    layers = quantize_layers(float_layers, hw)
    payload = pack_model(layers, hw)
    assert (directory / "model" / "weights.bin").read_bytes() == payload

    # Packet tests use a tiny graph, ordinary molecules,
    # and an exact capacity graph with 256 nodes and 768 incoming bond entries.
    nodes = torch.arange(256, dtype=torch.long)
    max_edges = torch.stack((nodes.repeat(3), torch.cat(((nodes+1)%256, (nodes-1)%256, (nodes+128)%256))))
    maximum = Data(x=(nodes[:, None] + torch.arange(9)) % 12, edge_index=max_edges)
    graphs = [parse_graph("[He]"), parse_graph("CCO"), maximum, parse_graph("C=C")]
    graph_packets = []
    for index, graph in enumerate(graphs):
        if index == 3:
            # Exercise reloading, wide signed bias bytes, and saturation through the scalar result.
            with torch.no_grad():
                (model.conv1 if args.arena else model.convs[0]).bias[0] = 400.0
                model.head[-1].bias.fill_(-400.0)
            _, float_layers = checkpoint_layers(checkpoint)
            layers = quantize_layers(float_layers, hw)
            write_bytes(directory / "reload.hex", frame(LOAD, pack_model(layers, hw)))
        reference = check_float(graph, model, float_layers)
        trace, raw, sat = fixed_point(graph, layers, hw)
        write_trace(directory / f"trace{index}.txt", trace, hw)
        graph_packet = frame(INFER, pack_graph(graph, hw))
        graph_packets.append(graph_packet)
        write_bytes(directory / f"graph{index}.hex", graph_packet)
        print(f"Fixture {index} | PyG FP32 {reference:.7f} | fixed point {raw/(1 << hw.act_frac):.7f}"
              f" | raw {raw} | saturations {sat}")
        (directory / f"result{index}.txt").write_text(f"{len(graph_packet)} {raw} {sat}\n", encoding="ascii")

    write_bytes(directory / "config.hex", frame(CONFIG))
    write_bytes(directory / "load.hex", frame(LOAD, payload))
    bad_crc = bytearray(frame(LOAD, payload))
    bad_crc[-1] ^= 1
    write_bytes(directory / "bad_load.hex", bad_crc)
    bad_graph = bytearray(pack_graph(graphs[0], hw))
    bad_graph[0] = 0
    write_bytes(directory / "bad_graph.hex", frame(INFER, bad_graph))
    write_bytes(directory / "bad_graph_crc.hex", graph_packets[0][:-1] + bytes((graph_packets[0][-1] ^ 1,)))
    assert len(payload) == (120624 if args.arena else 31664)


if __name__ == "__main__":
    main()
