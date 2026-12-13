# em-field-cuda

GPU-accelerated 2D electric field and potential solver in CUDA C++.
Place point charges anywhere and the GPU computes **E** and **V** at every point of an
N×N grid, with one CUDA thread per grid point. The result is checked against a
double-precision CPU reference and plotted in Python.

![dipole](docs/dipole.png)

## The physics

In normalised units (k = 1/4πε₀ = 1), a point charge q at displacement **r** gives

- **E** = q · **r** / |r|³  (vector form of Coulomb's law)
- V = q / |r|

and for many charges, superposition: **E**_total = Σ **E**ᵢ, V_total = Σ Vᵢ.

Two numerical details:

- **Softening:** |r|² is replaced by |r|² + ε² (ε² = 1e-4), so grid points that land on a
  charge stay finite.
- **Normalised units:** k ≈ 8.99×10⁹ multiplied by tiny SI charges loses precision in
  `float`, so we compute with k = 1 and scale afterwards.

## Why it suits a GPU

Each grid point only needs the charge list and its own coordinates, and no point depends on
any other. That makes it *embarrassingly parallel*. The kernel launches a 2D grid of
16×16-thread blocks covering the N×N domain:

```
col = blockIdx.x * blockDim.x + threadIdx.x
row = blockIdx.y * blockDim.y + threadIdx.y
if (row >= N || col >= N) return;     // the grid is rounded up to whole blocks
```

The charges are stored in global memory and loaded cooperatively into `__shared__` memory
in tiles of 256 charges (`TILE_CHARGES = 256`), avoiding the 64 KB `__constant__` memory
cap (previously 4096 charges) and constant-cache misses when many blocks share an SM.

## Build and run (Windows, Dell Precision 5540 / Quadro T2000)

Requirements: Visual Studio 2022 (workload *Desktop development with C++*), CUDA Toolkit
12.x and Python with `numpy` and `matplotlib`.

From **x64 Native Tools Command Prompt / Developer PowerShell for VS 2022**, in the repo root:

```powershell
nvcc -O3 -arch=sm_75 -o field.exe src\field.cu      # sm_75 = Turing (T2000, T4)
mkdir out
.\field.exe 1024 charges\dipole.txt                  # compute + verify vs CPU
python scripts\plot_field.py out\field.bin           # -> out\field.png
.\field.exe 2048 --random 512                        # stress test
.\scripts\bench.ps1                                  # full CPU vs GPU table -> results\
```

Expected output shape:

```
GPU: Quadro T2000  (16 SMs)
Grid: 1024 x 1024 = 1048576 points, 2 charges
Launch: 64 x 64 blocks of 16 x 16 threads
GPU kernel        :     x.xxx ms
GPU incl. copy    :     x.xxx ms
CPU (1 core, f64) :   xxx.xxx ms
Speed-up (kernel) :     xxx.x x
Max error vs CPU  :  x.xxe-07  (relative to max |E|) PASS
```

Own charge layouts go in a text file, one `x y q` per line (see `charges/`). The domain is
[-2, 2] × [-2, 2].

## Results

| Device | N | Charges | CPU (ms) | GPU kernel (ms) | Speed-up |
|---|---|---|---|---|---|
| Quadro T2000 (laptop) | | | | | |
| Tesla T4 (AWS g4dn) | | | | | |

*Fill in from `results/*.csv`.*

## Notes on the benchmark

- The CPU reference is single-threaded and runs in double precision, so it measures
  correctness first and serves as a speed baseline second. A multithreaded or SIMD CPU
  version would narrow the gap.
- "GPU incl. copy" adds the device→host copy of three N×N float arrays. With only 2
  charges the copy can cost more than the kernel itself. That comparison shows when a
  GPU is and isn't worth using.

## What I learned

- **Block size matters once the kernel is compute-bound (Quadro T2000, `N=1024`):**
  I tested block sizes of 8×8, 16×16 and 32×32 at N=1024. With 2 charges all three took
  about 0.22 ms, so block size made no difference. Scaling supports a large fixed cost at
  that size: in the 2-charge sweep for N = 256, 512, 1024, 2048, kernel times were 0.072,
  0.111, 0.207 and 0.561 ms—each step has 4× more data, yet time grew only 1.5×, 1.9× and
  2.7×. At N=2048 the kernel writes ~50 MB in 0.56 ms (~90 GB/s, close to the T2000's
  ~128 GB/s), while at N=1024 it reaches only ~63 GB/s. Note that the `GPU kernel` timer
  in `src/field.cu` starts before `cudaMemcpyToSymbol`, so it includes the charge upload
  plus launch overhead (negligible at 512 charges, not at 2). With 512 charges, 8×8 took
  16.81 ms, 16×16 took 10.90 ms and 32×32 took 10.58 ms. I don't know yet why 8×8 was
  slower. To find out I would test a 32×2 block (same 64 threads, full-width warp) and
  profile with Nsight Compute (`ncu`) to compare achieved occupancy (in theory 8×8 can
  fill a Turing SM: 16 blocks × 2 warps = 32 warps, so the question is whether it does in
  practice), warp stall reasons, and issue-slot utilisation.
- **Missing bounds guards fail silently—use `compute-sanitizer` and a tight tolerance:**
  For N=1000 with 16x16 blocks, CUDA launches 63 blocks per side, which
  is 1008 threads per side instead of 1000. Without the guard
  `if (row >= N || col >= N) return;`, the extra threads in the extra
  columns compute the field at points outside the domain and write into the
  start of the next row (since `idx = row * 1000 + col` wraps around
  in-bounds), overwriting real values—that is where the `6.24e-05` error
  comes from. The extra threads in the extra rows write past the end of the
  4,000,000-byte allocation (out of bounds). The error went from `2.98e-07`
  to `6.24e-05`, but the program still passed with exit code `0` (because
  the old threshold was `1e-3`). Rebuilding the no-guard version with the
  tighter `1e-5` threshold now catches the bug and exits with code `2`.
  This did not show up at N=1024 because 1024 is an exact multiple of 16
  (`64 × 16 = 1024`), so there were no extra threads. `compute-sanitizer`
  reported 1,537 errors, but it can only see out-of-bounds / invalid memory
  accesses (not in-bounds overwrites caused by row wrap-around). So to test
  a kernel I need both `compute-sanitizer` (memory safety) and a reference
  correctness check with a tight tolerance (`1e-5` in `src/field.cu`) on
  non-multiple-of-block-size `N`.
- **Copy time dominates small workloads:**
  For `N=1024` with 2 charges, the kernel itself runs in **~0.20 ms**, but
  `GPU incl. copy` takes **~4.1–4.7 ms** (>20× longer)—almost all spent copying `Ex`,
  `Ey`, and `V` back from device to host. The GPU only wins once compute per element
  amortizes the transfer.

### Nsight Compute profiling & shared-memory tiling

Raw profiler outputs, the charge sweep, the clock log, and the block-shape run are
saved under [results/profiles/](results/profiles/).

- **Memory-bound vs. compute-bound (`N=2048`, `16×16`, `1.61 GHz` locked clock — established):**
  - **2 charges (`prof_k2.txt`):** `491.90 µs`, **90.52% of DRAM peak** vs. **39.18% Compute (SM)** — memory-bound.
  - **512 charges (`prof_k512.txt`):** `31.85 ms`, **79.41% Compute (SM)** vs. **1.43% of DRAM peak** — compute-bound. Because DRAM sits at 1.4% while compute is at 79%, faster memory access would barely move runtime; gains require reducing arithmetic work. *(Testing `rsqrtf` in place of `1 / sqrt` gave `10.85 ms` vs. `10.86 ms` at `N=1024`, so `1 / sqrt` was kept.)*
- **Clock throttling explains benchmark vs. `ncu` speed (established):**
  - At `K=512`, `16×16` took `10.88 ms` at **1200 MHz** vs. `7.00 ms` at **1860 MHz** — a **1.55×** time ratio matching the **1.55×** SM clock ratio, independently confirming the kernel is compute-bound.
  - During a plain `2048 --random 512` run (`43.16 ms`), `nvidia-smi` recorded **1200 MHz** (`10.35 W`, `52 °C`), whereas `ncu` locked **1610 MHz** (`31.85 ms`; `1610 / 1200 = 1.34×` vs. `43.16 / 31.85 = 1.35×`). Because unlocked clock swings (`1.55×`) are as large as kernel differences (`1.5×`), comparisons between variants must use `ncu`'s locked clocks.
- **Why `8×8` was slower under `__constant__` memory (`N=1024`, 512 charges — established vs. open):**
  - **Established (`prof_16*.txt`, `prof_8*.txt`):** `8×8` took `11.44 ms` vs. `7.99 ms` for `16×16` (`1.43×` slower). Achieved warps/SM dropped `27.89 → 25.55` (`87.15% → 79.85%`), cycles per issued instruction rose `8.75 → 9.96`, executed instructions were identical (`627.27M` vs. `627.26M`), issued instructions rose **+95.1M** (`654.5M → 749.6M`), **`imc_miss` (constant-cache miss) jumped 9.6× (`0.43 → 4.13`)**, and `math_pipe_throttle` + `not_selected` fell (`1.61 → 0.54`, `2.58 → 1.10`).
  - **Established (charge sweep, `sweep_k_T2000.txt`):** At matched clocks, the `8×8 ÷ 16×16` penalty was **flat at `1.50×–1.56×`** from `K=64` (768 B) through `K=1024` (12 KB), contradicting a simple cache-capacity overflow model (`K=16` at `0.3–0.5 ms` was overhead/jitter noise).
  - **Established (block-shape test under `ncu`, `shape_T2000.txt`):** Under `__constant__` memory, all three **64-thread** shapes were slow (`8×8`: `11.33 ms`, `16×4`: `11.10 ms`, `32×2`: `11.52 ms`; `77–78%` occupancy), while all three **256-thread** shapes were fast (`8×32`: `7.99 ms`, `16×16`: `7.98 ms`, `32×8`: `7.98 ms`; `87–89%` occupancy). **64 threads/block**, not 8-wide warps, triggered the slowdown.
  - **Open question:** Why 64-thread blocks reading `__constant__` memory incur higher `imc_miss` stalls and extra issued instructions than 256-thread blocks is still unknown.
- **Shared-memory tiling fix (`TILE_CHARGES = 256` — established):**
  Moving charges from `__constant__` to global memory + `__shared__ Charge s_charges[256]` in `src/field.cu` eliminated the 64-thread slowdown (`shape_T2000.txt`: `8×8` = `7.90 ms` at `99.32%` occupancy vs. `16×16` = `7.87 ms` at `99.43%` occupancy), removed the `4096`-charge limit (verified at `K=8192`), and passed `compute-sanitizer` with `0` errors.

## Part 2: Spectrum analyser (DFT vs. cuFFT)

Added a double-precision CPU DFT baseline (`src/dft_cpu.cpp`) and a hand-written CUDA DFT
kernel benchmarked against cuFFT (`src/dft_gpu.cu`). All runs use a 1-second window of
`sin(2π·50t) + 0.5·sin(2π·120t)` on the **Quadro T2000**.

### Build and run

```powershell
cl /nologo /O2 /EHsc /Fe:dft_cpu.exe src\dft_cpu.cpp
.\dft_cpu.exe 1000 --out out\dft_cpu_1000.txt
python scripts\plot_spectrum.py out\dft_cpu_1000.txt   # numpy cross-check -> out\spectrum.png
nvcc -O3 -arch=sm_75 -o dft_gpu.exe src\dft_gpu.cu -lcufft
.\dft_gpu.exe 65536
.\dft_cpu.exe 1000 --f1 50.5       # spectral leakage test
```

Full benchmark numbers are saved in [results/dft_bench_T2000.csv](results/dft_bench_T2000.csv).

### Benchmark (after hoisting `w = 2.0f / N` and `#pragma unroll 4`)

| `N` | CPU DFT (f64, `O(N²)`) | `numpy.fft.rfft` (f32, `O(N log N)`) | My GPU DFT (f32, `O(N²)`) | cuFFT (f32, `O(N log N)`) | `max \|mine - cuFFT\|` |
|---:|---:|---:|---:|---:|---:|
| 1000 | 12.51 ms | 0.0178 ms | 0.0415 ms | 0.0073 ms | `5.36e-07` |
| 4096 | 218.04 ms | 0.0439 ms | 0.1617 ms | 0.0087 ms | `2.84e-07` |
| 16384 | 3460.04 ms | 0.3841 ms | 1.7818 ms | 0.0121 ms | `6.54e-07` |
| 65536 | *(skipped, ~55 s)* | 1.6205 ms | 32.0423 ms | 0.0301 ms | `5.69e-06` |

Sub-0.1 ms timings varied up to 2× between runs of the same binary (for example, `cuFFT`
at `N=65536` ranged from `0.0301` to `0.0551 ms`).

- Every `N` recovered `50.00 Hz` at `1.0000` and `120.00 Hz` at `0.5000`.
- The CPU DFT matched `numpy.fft.rfft` to `9.99e-16` at `N=1000` and scaled as `O(N²)`
  (`17.4×` from `1000 → 4096`, `15.9×` from `4096 → 16384`).
- `cuFFT` vs. `numpy.fft.rfft` timings above are device-only (excluding host↔device
  copies).

### What I learned (Part 2)

- **Hoisting division beats unrolling:** Replacing `sincospif(2.0f * kn / N, ...)` with
  `const float w = 2.0f / N;` + `sincospif(w * kn, ...)` gave **3.86×** at `N=1000`
  (`0.2973 → 0.0771 ms`) and **1.46×** at `N=65536` (`48.77 → 33.42 ms`). Adding
  `#pragma unroll 4` gave an extra **1.86×** at `N=1000` (`0.0415 ms`, **7.16×** total)
  but only **1.04×** at `N=65536` (`32.04 ms`) — why the unroll gain shrinks at large
  `N` is not profiled yet (hypothesis: `sincospif` throughput).
- **Spectral leakage (`50.5 Hz` at `N=1000`):** Energy spread across **44–56 Hz**, with
  peaks at `50.00 Hz` (`0.6397`) and `51.00 Hz` (`0.6336`), while `120.00 Hz` stayed at
  `0.5000`.
- **cuFFT beats a naive GPU DFT by >1,000× at `N=65536`:** Even after optimizing the
  inner loop, `O(N²)` loses decisively to `O(N log N)` once `N` grows (`32.04 ms` vs.
  `0.0301 ms`).

## Roadmap

- [x] Field + potential kernel, CPU verification, plots, benchmark
- [x] Shared-memory tiling of charges (for > 4096 charges, beyond constant memory)
- [x] Profile with Nsight Compute: compute-bound or memory-bound?
- [ ] Moving charges, animated (CUDA–OpenGL interop for live display)
- [ ] Run on a Terraform-provisioned AWS T4 and compare
- [x] Part 2: spectrum analyser, with a hand-written DFT kernel benchmarked against cuFFT
