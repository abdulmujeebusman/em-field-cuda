#!/usr/bin/env bash
# bench.sh — same as bench.ps1, for Linux (e.g. the cloud T4 later).
set -euo pipefail
mkdir -p out results
csv="results/bench_$(hostname).csv"
echo "device,N,charges,cpu_ms,gpu_kernel_ms,gpu_total_ms,speedup_kernel,max_rel_err" > "$csv"
for k in 2 64 512; do
  for n in 256 512 1024 2048; do
    echo "N=$n charges=$k ..."
    ./field "$n" --random "$k" --bench | tee -a "$csv"
  done
done
echo "Saved $csv"
