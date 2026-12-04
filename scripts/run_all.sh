#!/usr/bin/env bash
# Full sweep plus the two remaining ablations, into output/.
set -euo pipefail
cd "$(dirname "$0")/.."

echo '=== unit tests ==='
python -m unittest discover tests

echo
echo '=== main sweep: 5 systems x 6 models x 2 batch x 2 dataset (mean lengths) ==='
python run_experiment.py

echo
echo '=== variable-length ablation: real trace lengths ==='
python run_experiment.py --seq-mode sample \
    --out output/sample

echo
echo '=== optical-electronic overlap ablation ==='
python run_experiment.py \
    --systems wafer_lightening_16,wafer_lightening_16_no_overlap \
    --out output/overlap_ablation

echo
echo '=== GEMM-collective overlap: conservative paper-calibrated projection ==='
python run_experiment.py \
    --gemm-collective-overlap on \
    --overlap-scenario conservative \
    --out output/comm_overlap/conservative

echo
echo '=== GEMM-collective overlap: optimistic transfer ==='
python run_experiment.py \
    --gemm-collective-overlap on \
    --overlap-scenario optimistic \
    --out output/comm_overlap/optimistic

echo
echo '=== GEMM-collective overlap: ideal pipeline bound ==='
python run_experiment.py \
    --gemm-collective-overlap on \
    --overlap-scenario ideal \
    --out output/comm_overlap/ideal

echo
echo 'done; results under output/'
