#!/bin/bash
# Program each version (v1-v4) and run the full test split on the board.
# Run from the repository root in Git Bash:  bash evaluation/board_runs/run_all.sh [COM5]
# Needs: Vivado 2022.2, a Nexys A7-100T on USB, the bitstreams in hardware/*/build/,
# and model/isc_gcn_run/test.csv (written by software/gcn_train_property.py).
set -u
PORT=${1:-COM5}
VIVADO=${VIVADO:-/c/Xilinx/Vivado/2022.2/bin/vivado.bat}
cd "$(dirname "$0")/../.."
declare -A HW=( [v1]=v1_baseline [v2]=v2_tile64 [v3]=v3_dual_atom [v4]=v4_full_parallel )
for v in v1 v2 v3 v4; do
  bit="hardware/${HW[$v]}/build/nexys_gcn.bit"
  "$VIVADO" -mode batch -nojournal -nolog -source evaluation/board_runs/program_fpga.tcl -tclargs "$bit" 2>&1 | grep -E "^PROGRAMMED|ERROR"
  out=evaluation/board_runs/fpga_${v}_test.csv
  rm -f "$out"
  start=$(date +%s)
  python software/gcn_fpga.py infer --port "$PORT" --model model/board_model \
      --csv model/isc_gcn_run/test.csv --output "$out" || echo "FAILED $v"
  echo "$v done in $(( $(date +%s) - start )) s, rows: $(( $(wc -l < "$out") - 1 ))"
done
python evaluation/board_runs/analyze.py
