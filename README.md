# em-field-cuda

I built a 2D CUDA electric-field solver and a CUDA-vs-cuFFT spectrum analyser from
scratch in C++, and measured both on a laptop Quadro T2000. The most surprising thing
I found was that moving charges from `__constant__` memory into `__shared__`-memory
tiles eliminated a 1.43× slowdown on 64-thread blocks (`11.33 ms → 7.90 ms`) and lifted
achieved occupancy to `99.3%`, and I know it's true because locked-clock Nsight Compute
profiles and `compute-sanitizer` verified both. One thing I still don't understand is
why 64-thread blocks under `__constant__` memory trigger 9.6× higher constant-cache
miss stalls (`imc_miss`) and +95.1M extra issued instructions than 256-thread blocks
across every block shape I tested (`8×8`, `16×4`, `32×2`).

---

GPU-accelerated 2D electric field and potential solver in CUDA C++ (Part 1), plus a
hand-written CUDA DFT vs. cuFFT spectrum analyser (Part 2). Place point charges anywhere
and the GPU computes **E** and **V** at every point of an N×N grid, with one CUDA thread
per grid point, checked against a double-precision CPU reference and plotted in Python.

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
in tiles of 256 charges (`TILE_CHARGES = 256`), removing the 64 KB `__constant__` cap
(previously 4096 charges). This replaced an earlier `__constant__`-memory version
(tagged `v1-constant-memory`), where 64-thread blocks showed high constant-cache miss
stalls; the cause isn't understood.

## Build and run (Windows, Dell Precision 5540 / Quadro T2000)

Requirements: Visual Studio 2022 (workload *Desktop development with C++*), CUDA Toolkit
12.x+ (tested on 13.5) and Python with `numpy` and `matplotlib`.

From **x64 Native Tools Command Prompt / Developer PowerShell for VS 2022**, in the repo root:

```powershell
nvcc -O3 -arch=sm_75 -o field.exe src\field.cu      # sm_75 = Turing (T2000, T4)
mkdir out
.\field.exe 1024 charges\dipole.txt                  # compute + verify vs CPU
python scripts\plot_field.py out\field.bin           # -> out\field.png
.\field.exe 2048 --random 512                        # stress test
.\scripts\bench.ps1                                  # full CPU vs GPU table -> results\
```

Sample output (`.\field.exe 1024 charges\dipole.txt`):

```
GPU: Quadro T2000  (16 SMs)
Grid: 1024 x 1024 = 1048576 points, 2 charges
Launch: 64 x 64 blocks of 16 x 16 threads
GPU kernel        :     0.166 ms
GPU incl. copy    :     3.837 ms
CPU (1 core, f64) :    17.544 ms
Speed-up (kernel) :     105.5x
Max error vs CPU  :  2.72e-07  (relative to max |E|) PASS
Wrote out/field.bin
```

Own charge layouts go in a text file, one `x y q` per line (see `charges/`). The domain is
[-2, 2] × [-2, 2].

## Results

Measured with the shared-memory tiled kernel (`src/field.cu`) on the laptop **Quadro T2000**
(16 SMs, [results/bench_DESKTOP-KP129QL.csv](results/bench_DESKTOP-KP129QL.csv)) and a cloud
**Tesla T4** (40 SMs, [results/bench_T4.csv](results/bench_T4.csv)), both Turing `sm_75`:

| N | Charges | T2000 CPU (ms) | T2000 GPU kernel (ms) | T4 GPU kernel (ms) | T4 vs. T2000 | T4 Max rel. err |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2 | 0.971 | 0.029 | 0.026 | 1.12× | `1.46e-07` |
| 512 | 2 | 5.444 | 0.076 | 0.033 | 2.30× | `1.84e-07` |
| 1024 | 2 | 16.334 | 0.193 | 0.086 | 2.24× | `2.67e-07` |
| 2048 | 2 | 75.227 | 0.562 | 0.275 | 2.04× | `2.70e-07` |
| 256 | 64 | 17.454 | 0.121 | 0.053 | 2.28× | `3.88e-07` |
| 512 | 64 | 73.871 | 0.375 | 0.134 | 2.80× | `3.67e-07` |
| 1024 | 64 | 295.824 | 1.443 | 0.447 | 3.23× | `4.06e-07` |
| 2048 | 64 | 1363.393 | 5.567 | 1.693 | 3.29× | `4.86e-07` |
| 256 | 512 | 141.303 | 0.714 | 0.384 | 1.86× | `5.41e-07` |
| 512 | 512 | 558.159 | 2.722 | 1.063 | 2.56× | `5.00e-07` |
| 1024 | 512 | 2357.672 | 10.709 | 3.467 | 3.09× | `6.16e-07` |
| 2048 | 512 | 9094.437 | 42.538 | 17.398 | 2.45× | `7.34e-07` |

## Notes on the benchmark

- The CPU reference is single-threaded and runs in double precision, so it measures
  correctness first and serves as a speed baseline second. A multithreaded or SIMD CPU
  version would narrow the gap.
- "GPU incl. copy" adds the device→host copy of three N×N float arrays. With only 2
  charges the copy can cost more than the kernel itself. That comparison shows when a
  GPU is and isn't worth using.

## What I learned

- **Block size matters once the kernel is compute-bound (measured on `v1-constant-memory`, unlocked clocks, `N=1024`):**
  With 2 charges (`v1-constant-memory`), `8×8`, `16×16`, and `32×32` all took about
  `0.22 ms`. In the 2-charge scaling sweep for `N = 256, 512, 1024, 2048`, kernel times
  were `0.072`, `0.111`, `0.207`, and `0.561 ms`—each step has 4× more data, yet time
  grew only `1.5×`, `1.9×`, and `2.7×`, showing a fixed launch/upload cost at smaller
  `N`. Note that in `src/field.cu` (both `v1-constant-memory` and the tiled kernel), the
  `GPU kernel` timer starts before the host→device charge copy (`cudaMemcpyToSymbol` in
  `v1`, `cudaMemcpy` in the tiled build), so at 2 charges it includes that upload plus
  launch overhead. With 512 charges on `v1-constant-memory` (unlocked clocks), `8×8` took
  `16.81 ms`, `16×16` took `10.90 ms`, and `32×32` took `10.58 ms` — see the Nsight
  Compute profiling section below for the locked-clock investigation and the
  shared-memory tiling fix.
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
  - **512 charges (`prof_k512.txt`):** `31.85 ms`, **79.41% Compute (SM)** vs. **1.43% of DRAM peak** — compute-bound. Because DRAM sits at 1.4% while compute is at 79%, faster memory access would barely move runtime; gains require reducing arithmetic work. *(Testing `rsqrtf` in place of `1 / sqrt` gave `10.85 ms` vs. `10.86 ms` at `N=1024`, 512 charges, under unlocked clocks where swings reach `1.55×`, so `rsqrtf` vs. `1 / sqrt` is inconclusive without a locked-clock `ncu` test.)*
- **Clock throttling explains benchmark vs. `ncu` speed (established):**
  - At `K=512`, `16×16` took `10.88 ms` at **1200 MHz** vs. `7.00 ms` at **1860 MHz** — a **1.55×** time ratio matching the **1.55×** SM clock ratio, independently confirming the kernel is compute-bound.
  - During a plain `2048 --random 512` run (`43.16 ms`), `nvidia-smi` recorded **1200 MHz** (`10.35 W`, `52 °C`), whereas `ncu` locked **1610 MHz** (`31.85 ms`; `1610 / 1200 = 1.34×` vs. `43.16 / 31.85 = 1.35×`). Because unlocked clock swings (`1.55×`) are as large as kernel differences (`1.5×`), comparisons between variants must use `ncu`'s locked clocks.
- **Why `8×8` was slower under `__constant__` memory (`N=1024`, 512 charges — established vs. open):**
  - **Established (`prof_16*.txt`, `prof_8*.txt`):** `8×8` took `11.44 ms` vs. `7.99 ms` for `16×16` (`1.43×` slower). Achieved warps/SM dropped `27.89 → 25.55` (`87.15% → 79.85%`), cycles per issued instruction rose `8.75 → 9.96`, executed instructions were identical (`627.27M` vs. `627.26M`), issued instructions rose **+95.1M** (`654.5M → 749.6M`), **`imc_miss` (constant-cache miss) jumped 9.6× (`0.43 → 4.13`)**, and `math_pipe_throttle` + `not_selected` fell (`1.61 → 0.54`, `2.58 → 1.10`).
  - **Established (charge sweep, `sweep_k_T2000.txt`):** At matched clocks, the `8×8 ÷ 16×16` penalty was **flat at `1.50×–1.56×`** from `K=64` (768 B) through `K=1024` (12 KB), contradicting a simple cache-capacity overflow model (`K=16` at `0.3–0.5 ms` was overhead/jitter noise).
  - **Established (block-shape test under `ncu`, `shape_T2000.txt`):** Under `__constant__` memory, all three **64-thread** shapes were slow (`8×8`: `11.33 ms`, `16×4`: `11.10 ms`, `32×2`: `11.52 ms`; `77–78%` occupancy), while all three **256-thread** shapes were fast (`8×32`: `7.99 ms`, `16×16`: `7.98 ms`, `32×8`: `7.98 ms`; `87–89%` occupancy). **64 threads/block**, not 8-wide warps, triggered the slowdown; this is consistent with a per-block effect (untested), whereas the flat charge sweep refutes a simple cache-capacity overflow model.
  - **Open question:** Why 64-thread blocks reading `__constant__` memory incur higher `imc_miss` stalls and extra issued instructions than 256-thread blocks is still unknown.
- **Shared-memory tiling fix (`TILE_CHARGES = 256` — established):**
  Moving charges from `__constant__` to global memory + `__shared__ Charge s_charges[256]` in `src/field.cu` eliminated the 64-thread slowdown (`shape_T2000.txt`: `8×8` = `7.90 ms` at `99.32%` occupancy vs. `16×16` = `7.87 ms` at `99.43%` occupancy), removed the `4096`-charge limit (verified at `K=8192`), and passed `compute-sanitizer` with `0` errors.

### Live animated display (CUDA–OpenGL interop)

[src/field_live.cu](src/field_live.cu) adds a real-time interactive sandbox using Win32
+ WGL + OpenGL Pixel Buffer Object (PBO) interop (`<cuda_gl_interop.h>`), with zero
external library dependencies and zero host-side pixel copies per frame:

```powershell
nvcc -O3 -arch=sm_75 -o field_live.exe src\field_live.cu -lopengl32 -luser32 -lgdi32
.\field_live.exe
```

- **Two-pass GPU pipeline + race-free physics:**
  1. Double-buffered **Velocity Verlet** (`verlet_drift_kernel` + `verlet_kick_kernel`)
     advances moving charges without inter-block data races and supports pinned charges.
  2. `compute_field_kernel` runs the shared-memory tiled `field_at<float>` solver into a
     single coalesced `float4` field buffer `(Ex, Ey, V, signed_min_r2)`.
  3. `render_pbo_kernel` maps the OpenGL PBO (`cudaGraphicsMapResources` →
     `cudaGraphicsResourceGetMappedPointer`) and renders **animated GPU Line Integral
     Convolution (LIC)** field lines flowing from `+` to `-`, gradient-normalized
     equipotentials, or direction-colored LIC directly into `uchar4` RGBA pixels.
  4. `glTexSubImage2D` uploads PBO → OpenGL texture inside VRAM, followed by OpenGL
     overlays (motion trails, GPU-sampled `24×24` vector arrows, charge markers, launch
     preview arrow, and an on-screen HUD).
- **Controls:** Left/Right click-drag to slingshot `+q`/`-q` charges, `Ctrl+click` to
  drop a pinned charge, `Shift+drag` (or middle-drag) to move a charge, mouse wheel for
  `|q|`, `1`/`2`/`3` for views (*Potential + Equipotentials*, *Flowing Field Lines (LIC)*,
  *E-Direction + LIC*), `P` to cycle presets (*Orbiting Dipole*, *Quadrupole Dance*,
  *Capacitor + Free Charges*, *64-Charge Plasma*, *256-Charge Ring*), `A` vector arrows,
  `T` trails, `H` HUD, `Space` pause, `[`/`]` sim speed, `S` save `out/live_capture.ppm`,
  `C`/`R` clear/reset, `V` VSync, `Esc` quit.
- **Verified on Quadro T2000 (`900×900`, `--bench-frames`):** `82.1 FPS` (`2.26 ms` CUDA)
  at 2 charges, `74.3 FPS` (`3.00 ms` CUDA) on the 32-charge capacitor (LIC), `53.9 FPS`
  (`8.98 ms` CUDA) at 256 charges (E-Direction + LIC), and `0` errors under
  `compute-sanitizer --tool memcheck`.

#### Flagship Studio edition (`src/field_studio.cu`)

[src/field_studio.cu](src/field_studio.cu) unites Part 1 and Part 2 in a zero-overlap
**Full Studio Workbench** (still zero external libraries beyond Windows SDK + CUDA + `cuFFT`):

![studio_workbench](docs/studio_workbench.png)

```powershell
nvcc -O3 -arch=sm_75 -o field_studio.exe src\field_studio.cu -lcufft -lopengl32 -luser32 -lgdi32
.\field_studio.exe
```

- **Zero-overlap docked workbench:** Dedicated scrollable **Left Control Rail** (transport
  controls, 5 tool modes, 2×2 render shader selector, 4 draggable sliders with double-click
  reset, and a direct 1-click 7-preset list) + docked **Bottom Telemetry Strip** (charge/probe
  inspector, graticuled dual-channel oscilloscope, and live 512-point GPU `cuFFT` spectrum),
  while the simulation viewport is isolated with `glViewport` + `glScissor`.
- **Smart context mouse + explicit tool modes:** Hovering any charge or the green Probe
  Antenna highlights it and switches the cursor so Left-drag moves it directly (Right-click
  deletes or pins a charge, and selecting a charge exposes `[Pin]`, `[Flip +/-]`, and
  `[Delete]` inspector actions); dragging empty space slingshots `+q`/`-q` with a live
  velocity arrow and speed badge. Press `?` or `F1` for the in-app shortcuts modal.
- **Magnetized plasma physics (`Boris Pusher`):** Shared-memory tiled symplectic Boris
  integrator for **F** = q(**E** + **v** × **B**z) with a bipolar `B_z` slider, enabling
  cyclotron spirals and **E** × **B** Hall drift across a parallel-plate capacitor.
- **16,384 GPU flux-tracer sparks + 4 HDR modes (`1`–`4`):** RK2 bilinear flux sparks
  splatting into an HDR phosphor persistence buffer with ACES tonemapping, bilinear LIC,
  **3D Illuminated Potential Relief** (analytical normals from ∇V = −**E**), and vector
  phase + Maxwell energy density.
- **Verified on Quadro T2000 (`1280×860` workbench, `1024×720` PBO):** `173.3 FPS`
  (`0.79 ms` CUDA) on Binary Dipole (Flux+V), `137.2 FPS` (`1.40 ms` CUDA) on E×B Hall
  Capacitor (3D Relief), and `0` errors under `compute-sanitizer --tool memcheck`.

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
- **cuFFT beats a naive GPU DFT by roughly 500 to 1,000× at `N=65536`:** Even after
  optimizing the inner loop, `O(N²)` loses decisively to `O(N log N)` once `N` grows
  (`32.04 ms` vs. `0.0301–0.0551 ms` on T2000; `17.35 ms` vs. `0.0158 ms` = `1,100×` on
  Tesla T4).

## Cloud Tesla T4 vs. Laptop Quadro T2000 (`infra/` & `scripts/bench_t4.sh`)

- **Cost-guarded AWS Terraform module ([infra/](infra/)):** Provisions a one-time Spot
  `g4dn.xlarge` (Tesla T4) on the AWS Deep Learning GPU AMI with a hard 25-minute
  self-terminating timer (`shutdown -h +25` + `instance_initiated_shutdown_behavior =
  "terminate"`), SSH CIDR validation rejecting `0.0.0.0/0`, `delete_on_termination = true`,
  and zero persistent network charges.
- **Measured on Tesla T4 (`sm_75`, 40 SMs, 15 GB GDDR6, CUDA 13.0 via Colab T4 runtime,
  [results/bench_T4.csv](results/bench_T4.csv) & [results/dft_bench_T4.csv](results/dft_bench_T4.csv)):**
  - **2.0×–3.3× faster on the 2D field solver:** Both GPUs are Turing `sm_75`, with
    **40 SMs vs. 16 SMs (`2.50×`)** and **320 vs. 128 GB/s (`2.50×`)**. At `2048 × 512`
    the T4 ran in `17.398 ms` vs. `42.538 ms` (**`2.45×`**), matching the `2.5×` SM ratio;
    at `1024 × 512` it reached **`3.09×`** (`3.467 ms` vs. `10.709 ms`) because the 70 W
    T4 boosts higher (`up to 1590 MHz`) than the laptop T2000's `1200 MHz` sustained clock.
  - **Compare GPU kernel times directly, not CPU speed-up ratios:** The cloud Xeon single
    core was ~1.6× slower than the laptop CPU (`14,921 ms` vs. `9,094 ms` at `2048 × 512`),
    which pushed the T4's `speedup_kernel` column up to `1,333×` even though the GPU-to-GPU
    gain was `2.0×–3.3×`.
  - **Under-occupied kernels don't benefit from extra SMs:** In Part 2 (`dft_gpu`), `N=1000`
    launches only 4 blocks and `N=4096` launches 16 blocks, leaving ≥24 of the T4's 40 SMs
    idle (`0.0687 ms` and `0.2291 ms` — no faster than T2000). Once `N=65536` launched
    256 blocks across all 40 SMs, the T4 pulled ahead **`1.85×`** (`17.35 ms` vs.
    `32.04 ms`), and `cuFFT` dropped to **`0.0158 ms`** (with identical `max |mine - cuFFT|`
    values across all four sizes because both devices are `sm_75`).

## Roadmap

- [x] Field + potential kernel, CPU verification, plots, benchmark
- [x] Shared-memory tiling of charges (for > 4096 charges, beyond constant memory)
- [x] Profile with Nsight Compute: compute-bound or memory-bound?
- [x] Moving charges, animated (CUDA–OpenGL interop for live display)
- [x] Cloud Tesla T4 benchmark comparison + cost-guarded AWS Terraform module (`infra/`)
- [x] Part 2: spectrum analyser, with a hand-written DFT kernel benchmarked against cuFFT
