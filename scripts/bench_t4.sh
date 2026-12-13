#!/usr/bin/env bash
# bench_t4.sh — Build and run Part 1 + Part 2 CUDA benchmarks on Linux / Tesla T4
# Works identically on an AWS g4dn.xlarge instance or a free Google Colab Tesla T4 runtime.
set -euo pipefail

echo "=== GPU & Toolchain ==="
nvidia-smi --query-gpu=name,compute_cap,clocks.sm,clocks.max.sm,memory.total --format=csv
nvcc --version | tail -n 4

mkdir -p out results

echo ""
echo "=== Building Part 1 (field) and Part 2 (dft_cpu, dft_gpu) ==="
nvcc -O3 -lineinfo -arch=sm_75 -o field src/field.cu
g++  -O3 -o dft_cpu src/dft_cpu.cpp -lm
nvcc -O3 -arch=sm_75 -o dft_gpu src/dft_gpu.cu -lcufft

echo ""
echo "=== Part 1: EM Field Solver Benchmark -> results/bench_T4.csv ==="
csv1="results/bench_T4.csv"
echo "device,N,charges,cpu_ms,gpu_kernel_ms,gpu_total_ms,speedup_kernel,max_rel_err" > "$csv1"
for k in 2 64 512; do
  for n in 256 512 1024 2048; do
    ./field "$n" --random "$k" --bench | tee -a "$csv1"
  done
done

echo ""
echo "=== Part 2: Spectrum Analyser (CPU DFT, numpy.fft, CUDA DFT, cuFFT) ==="
for n in 1000 4096 16384; do
  echo "--- dft_cpu $n ---"
  ./dft_cpu "$n"
done

for n in 1000 4096 16384 65536; do
  echo "--- dft_gpu $n ---"
  ./dft_gpu "$n"
done

if command -v python3 >/dev/null 2>&1; then
  echo "--- numpy.fft.rfft (float32) ---"
  python3 - <<'PY'
import time, numpy as np
for N in (1000, 4096, 16384, 65536):
    t = np.arange(N, dtype=np.float32) / N
    x = (np.sin(2*np.pi*50*t) + 0.5*np.sin(2*np.pi*120*t)).astype(np.float32)
    np.fft.rfft(x)
    reps = 200 if N <= 16384 else 50
    t0 = time.perf_counter()
    for _ in range(reps):
        np.fft.rfft(x)
    ms = (time.perf_counter() - t0) * 1000 / reps
    print(f"N={N:5d}  numpy.fft.rfft (f32): {ms:8.4f} ms")
PY
fi

echo ""
echo "=== Done! Copy the output above (or results/bench_T4.csv) ==="
