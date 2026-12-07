# Precision sweep: ArenaISCGCN on the FPGA integer pipeline

Test split: 13,058 molecules never seen in training. Activation ranges calibrated on 2,000 validation molecules.
Baseline W16A16 = the v1–v4 hardware arithmetic; it matches the board's predictions exactly (max |diff| 0.0).
"pow2" = one power-of-two scale per layer (a shift). "chan" = one scale per output channel (a multiply at requantize).
The per-channel results emulate the scale in floating point (snapped to Q4.12); a fixed-point scale multiplier in hardware would differ by rounding only.
Float CPU model for reference: MAE 0.006555, Pearson r 0.9511.

## Weight bits (activations 16-bit)

| Weights | MAE, per-layer pow2 | MAE, per-channel | r, per-channel |
|---|---:|---:|---:|
| 16 (baseline) | 0.006551 | — | 0.9512 |
| 12 | 0.006566 | 0.006557 | 0.9511 |
| 10 | 0.006645 | 0.006549 | 0.9511 |
| 8 | 0.008793 (+34%) | 0.006712 (+2.5%) | 0.9493 |
| 6 | 0.028463 | 0.008357 | 0.9198 |
| 5 | 0.032530 | 0.013108 | 0.8385 |
| 4 | 0.112355 | 0.076501 | 0.2425 |

## Layer sensitivity (only that layer at 4-bit pow2)

| Layer | MAE | r |
|---|---:|---:|
| L1 gcn 9→128 | 0.139310 | 0.100 |
| L2 gcn 128→128 | 0.026776 | 0.303 |
| L3 gcn 128→128 | 0.010657 | 0.881 |
| M1 mlp 128→128 | 0.006985 | 0.946 |
| M2 mlp 128→64 | 0.013160 | 0.923 |
| M3 head 64→1 | 0.007039 | 0.950 |

## Mixed precision and activations

| Configuration | MAE | RMSE | r |
|---|---:|---:|---:|
| **W8 per-channel, L1 kept 16-bit, A16** | **0.006549** | 0.009377 | 0.9511 |
| W8 per-channel, only L2+L3 8-bit, A16 | 0.006545 | 0.009376 | 0.9511 |
| W8 pow2, only L2+L3 8-bit, A16 | 0.007087 | 0.010120 | 0.9435 |
| W6 per-channel, L1 kept 16-bit, A16 | 0.007103 | 0.010074 | 0.9435 |
| W16, A12 | 0.006563 | 0.009387 | 0.9510 |
| W16, A8 | 0.007017 | 0.010136 | 0.9432 |
| W8 per-channel, A12 | 0.006720 | 0.009573 | 0.9492 |
| W8 per-channel, A8 | 0.007177 | 0.010337 | 0.9412 |
| W8 pow2, A8 | 0.009407 | 0.013759 | 0.9015 |

Reproduce: `python quant_sweep/quant_sweep.py` then `python quant_sweep/extra_configs.py` (run from `quant_sweep/`).
