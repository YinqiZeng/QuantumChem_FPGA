# FPGA power and energy per molecule (v1-v4, Arena build, 100 MHz)

Power: Vivado 2022.2 report_power on each routed design, vectorless estimate (default 12.5% toggle rate, 25 C ambient), confidence Medium.
Time: median compute time per molecule measured on the board over the 13,058-molecule test split.
Energy = power x time. It assumes the chip draws its estimated active power for the whole inference.

| Version | Total on-chip power (W) | Dynamic (W) | Static (W) | Median time (µs) | Energy, total (µJ/molecule) | Energy, dynamic only (µJ) |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 0.231 | 0.130 | 0.101 | 937.7 | 216.6 | 121.9 |
| v2 | 0.338 | 0.236 | 0.102 | 215.1 | 72.7 | 50.8 |
| v3 | 0.554 | 0.451 | 0.103 | 103.1 | 57.1 | 46.5 |
| v4 | 0.650 | 0.546 | 0.104 | 74.0 | 48.1 | 40.4 |
