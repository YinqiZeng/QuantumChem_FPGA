# 8-minute presentation

Slides: https://claude.ai/artifact/LiPt6HVKk6Z7fNi2gKwUV1 (download as PowerPoint or PDF from the deck's Share menu).

Part 1 is about 3 minutes (QuantumChem-200K and the model).
Part 2 is about 5 minutes (the four FPGA designs).
The same script is in each slide's speaker notes.

| # | Slide | Time | Script |
|---:|---|---|---|
| 1 | Title | 0:00–0:15 | Hi, I’m Yinqi. My project has two parts. First, about three minutes on the data and the model. Then about five minutes on four FPGA designs that run this network. |
| 2 | QuantumChem-200K | 0:15–0:55 | QuantumChem-200K is a 2025 dataset with over 200,000 organic molecules. Its properties come from DFT, semi-empirical excited-state methods and neural predictors. It was built to screen photoinitiators for two-photon polymerization. I predict one property: ISC S1–T1, the gap between the first singlet and first triplet excited states. 130,616 molecules have this label. The values are tightly spread: mean 0.173, standard deviation 0.031. |
| 3 | Molecule → graph | 0:55–1:25 | The host reads the SMILES with RDKit and adds hydrogens. Ethanol becomes 9 atoms and 8 bonds. Each atom gets 9 integer features. Each bond is stored in both directions. This graph is exactly what the host sends to the FPGA. |
| 4 | Model | 1:25–2:15 | Three GCN layers turn 9 features into 128 channels per atom. Each atom adds up its neighbours, weighted by the degree term. A mean over atoms gives one vector. A small MLP outputs the prediction. I split by unique molecule, 80/10/10, trained 100 epochs with AdamW; the best epoch was 84. |
| 5 | Results | 2:15–3:00 | Test MAE is 0.0066; guessing the mean gives 0.025. Pearson r is 0.95 and R² is 0.90. On a harder bank of 744 new molecules, every model does worse, but this GCN has the highest correlation of the 12 models compared. So it is a good model to put in hardware. |
| 6 | System | 3:00–3:35 | The host only builds the graph and sends it over UART. The FPGA does everything else on chip and returns one 16-bit number. All four versions share the model file, protocol and answers; only the schedule changes. |
| 7 | Bottleneck | 3:35–4:15 | Each GCN layer is a dense projection plus a sparse aggregation. v1 had 8 MAC lanes and used one value per memory read. The projections took 79% of the time while 90% of the DSPs sat idle. |
| 8 | Four designs | 4:15–5:05 | v2 reads an 8×8 weight tile per clock: 64 MACs, 938 → 215 µs. v3 feeds each tile to two atoms with no pipeline stops: 128 MACs, 103 µs. v4 parallelizes aggregation, pooling and layer 1: 74 µs. |
| 9 | Key ideas | 5:05–5:50 | Reuse every memory read, and use every memory port. RAM A’s idle write port becomes a second read port, so the second atom costs no extra BRAM. v4 does the same for aggregation, replaces the divider with a reciprocal multiply, and pads layer 1 for the fast path. |
| 10 | Speed | 5:50–6:25 | On the board, v4 takes 74 µs: 12.7× faster than v1, 15× faster than PyG and 3× faster than the best CPU code. This is compute time; the UART still takes about 48 ms. |
| 11 | Cost | 6:25–6:55 | v4 uses 8× more DSPs and about 2.8× more power, but finishes almost 13× sooner, so energy per molecule falls from 217 to 48 µJ. All designs meet timing at 100 MHz. Power is a Vivado estimate. |
| 12 | Correctness | 6:55–7:30 | Every version is bit-exact with a Python integer model at every RAM write. On the board, all four bitstreams match the float model’s MAE. 8-bit per-channel weights, with layer 1 at 16 bits, keep the same error. |
| 13 | Summary | 7:30–8:00 | 12.7× faster compute, 3× faster than the CPU, no accuracy lost. Next: INT8 weights to double the MACs, and a faster link, since the UART takes about 650× longer than compute. Thank you. |
