# FPGA board runs vs CPU, test split

13,058 test molecules (atoms {'median': 18.0, 'min': 4, 'max': 29}).

| | Compute median (µs) | min–max (µs) | Cycles/atom | End-to-end median (ms) | MAE | Pearson r | Max diff vs float |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU float (PyTorch) | — | — | — | — | 0.00655 | 0.9511 | 0 |
| FPGA v1 | 937.7 | 235.9–1485.1 | 4998 | 48.0 | 0.00655 | 0.9512 | 0.00215 |
| FPGA v2 | 215.1 | 54.5–337.3 | 1132 | 48.0 | 0.00655 | 0.9512 | 0.00215 |
| FPGA v3 | 103.1 | 28.8–160.8 | 524 | 48.0 | 0.00655 | 0.9512 | 0.00215 |
| FPGA v4 | 74.0 | 19.4–117.4 | 388 | 48.0 | 0.00655 | 0.9512 | 0.00215 |

Same 1,000 molecules, batch size 1: CPU PyG median 1150 µs, CPU dense median 232 µs.

| | FPGA median (µs) | Speedup vs PyG | Speedup vs dense |
|---|---:|---:|---:|
| v1 | 937.7 | 1.2× | 0.2× |
| v2 | 215.1 | 5.3× | 1.1× |
| v3 | 103.1 | 10.8× | 2.2× |
| v4 | 74.0 | 15.0× | 3.0× |
