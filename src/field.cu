// field.cu — GPU-accelerated 2D electric field + potential solver.
//
// Every grid point is independent, so: one CUDA thread = one grid point.
// Each thread loops over all charges and sums their contributions.
//
// Usage:
//   field.exe [N] [charges.txt | --random K] [--bench] [--no-cpu] [--out file]
//     N           grid is N x N points (default 1024)
//     charges.txt one "x y q" per line, '#' for comments (default: dipole)
//     --random K  K random charges instead of a file (stress test)
//     --bench     print one CSV line instead of the human-readable report
//     --no-cpu    skip the CPU reference (for huge N)
//     --out file  where to write the binary result (default out/field.bin)

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>
#include "field_math.h"

// ---------------------------------------------------------------------------
// Error checking: every CUDA call returns a status. Ignoring it is how you end
// up with silent garbage. This macro prints file:line and exits on failure.
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                    __LINE__, cudaGetErrorString(err_));                       \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Charges live in global memory and are loaded cooperatively into __shared__
// memory in tiles of TILE_CHARGES. That removes the 64 KB __constant__ cap
// (previously 4096 charges) and avoids constant-cache misses when many blocks
// share an SM at different loop positions.
#define TILE_CHARGES 256

// ---------------------------------------------------------------------------
// The kernel. Launched as a 2D grid of 2D blocks covering the N x N points.
// All threads in a block participate in loading each shared-memory tile and
// __syncthreads(); only threads inside N x N accumulate and write outputs.
__global__ void field_kernel(float* Ex, float* Ey, float* V,
                             int N, float L, const Charge* __restrict__ charges,
                             int n_charges)
{
    __shared__ Charge s_charges[TILE_CHARGES];

    int col = blockIdx.x * blockDim.x + threadIdx.x;   // x direction
    int row = blockIdx.y * blockDim.y + threadIdx.y;   // y direction
    bool inside = (row < N && col < N);

    float px = inside ? grid_coord(col, N, L) : 0.0f;
    float py = inside ? grid_coord(row, N, L) : 0.0f;
    float ex = 0.0f, ey = 0.0f, v = 0.0f;

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int nthreads = blockDim.x * blockDim.y;

    for (int base = 0; base < n_charges; base += TILE_CHARGES) {
        int count = n_charges - base;
        if (count > TILE_CHARGES) count = TILE_CHARGES;

        for (int i = tid; i < count; i += nthreads) {
            s_charges[i] = charges[base + i];
        }
        __syncthreads();

        if (inside) {
            float tex, tey, tv;
            field_at<float>(px, py, s_charges, count, &tex, &tey, &tv);
            ex += tex;
            ey += tey;
            v  += tv;
        }
        __syncthreads();
    }

    if (inside) {
        int idx = row * N + col;   // row-major
        Ex[idx] = ex;
        Ey[idx] = ey;
        V[idx]  = v;
    }
}

// ---------------------------------------------------------------------------
// CPU reference: same physics, double precision, plain nested loops.
// This is the "ground truth" the GPU result is checked against.
static void field_cpu(std::vector<double>& Ex, std::vector<double>& Ey,
                      std::vector<double>& V, int N, float L,
                      const std::vector<Charge>& c)
{
    for (int row = 0; row < N; row++)
        for (int col = 0; col < N; col++) {
            double ex, ey, v;
            field_at<double>(grid_coord(col, N, L), grid_coord(row, N, L),
                             c.data(), (int)c.size(), &ex, &ey, &v);
            int idx = row * N + col;
            Ex[idx] = ex; Ey[idx] = ey; V[idx] = v;
        }
}

// ---------------------------------------------------------------------------
static std::vector<Charge> load_charges(const char* path)
{
    std::vector<Charge> c;
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    char line[256];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        Charge ch;
        if (sscanf(line, "%f %f %f", &ch.x, &ch.y, &ch.q) == 3) c.push_back(ch);
    }
    fclose(f);
    return c;
}

static std::vector<Charge> random_charges(int k, float L)
{
    std::vector<Charge> c(k);
    srand(42);   // fixed seed: same charges every run, so benchmarks compare
    for (int i = 0; i < k; i++) {
        c[i].x = (2.0f * (float)rand() / (float)RAND_MAX - 1.0f) * 0.8f * L;
        c[i].y = (2.0f * (float)rand() / (float)RAND_MAX - 1.0f) * 0.8f * L;
        c[i].q = (rand() % 2) ? 1.0f : -1.0f;
    }
    return c;
}

// File layout (little-endian): int32 N, float32 L, int32 n_charges,
// n_charges * (x, y, q) float32, then Ex[N*N], Ey[N*N], V[N*N] float32.
static void write_result(const char* path, int N, float L,
                         const std::vector<Charge>& c,
                         const float* Ex, const float* Ey, const float* V)
{
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s (does the folder exist?)\n", path); exit(1); }
    int nc = (int)c.size();
    size_t NN = (size_t)N * N;
    fwrite(&N, sizeof(int), 1, f);
    fwrite(&L, sizeof(float), 1, f);
    fwrite(&nc, sizeof(int), 1, f);
    fwrite(c.data(), sizeof(Charge), nc, f);
    fwrite(Ex, sizeof(float), NN, f);
    fwrite(Ey, sizeof(float), NN, f);
    fwrite(V,  sizeof(float), NN, f);
    fclose(f);
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv)
{
    int N = 1024;
    float L = 2.0f;               // domain is [-L, L] x [-L, L]
    const char* charge_file = nullptr;
    const char* out_path = "out/field.bin";
    int random_k = 0;
    int bx = 16, by = 16;
    bool bench = false, run_cpu = true;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--bench")) bench = true;
        else if (!strcmp(argv[i], "--no-cpu")) run_cpu = false;
        else if (!strcmp(argv[i], "--random") && i + 1 < argc) random_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--bx") && i + 1 < argc) bx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--by") && i + 1 < argc) by = atoi(argv[++i]);
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') N = atoi(argv[i]);
        else charge_file = argv[i];
    }

    std::vector<Charge> charges;
    if (random_k > 0) charges = random_charges(random_k, L);
    else if (charge_file) charges = load_charges(charge_file);
    else charges = { {-0.5f, 0.0f, 1.0f}, {0.5f, 0.0f, -1.0f} };   // dipole

    int nc = (int)charges.size();
    if (nc == 0) {
        fprintf(stderr, "need >= 1 charge, got %d\n", nc);
        return 1;
    }

    size_t NN = (size_t)N * N;
    size_t bytes = NN * sizeof(float);

    // ---- GPU ---------------------------------------------------------------
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    float *d_Ex, *d_Ey, *d_V;
    Charge* d_charges = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Ex, bytes));
    CUDA_CHECK(cudaMalloc(&d_Ey, bytes));
    CUDA_CHECK(cudaMalloc(&d_V,  bytes));
    CUDA_CHECK(cudaMalloc(&d_charges, nc * sizeof(Charge)));

    dim3 block(bx, by);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    // Warm-up launch: the first launch pays one-off driver/JIT costs that
    // would otherwise pollute the timing.
    CUDA_CHECK(cudaMemcpy(d_charges, charges.data(), nc * sizeof(Charge), cudaMemcpyHostToDevice));
    field_kernel<<<grid, block>>>(d_Ex, d_Ey, d_V, N, L, d_charges, nc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1, t2;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventCreate(&t2));

    std::vector<float> Ex(NN), Ey(NN), V(NN);

    CUDA_CHECK(cudaEventRecord(t0));
    CUDA_CHECK(cudaMemcpy(d_charges, charges.data(), nc * sizeof(Charge), cudaMemcpyHostToDevice));
    field_kernel<<<grid, block>>>(d_Ex, d_Ey, d_V, N, L, d_charges, nc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaMemcpy(Ex.data(), d_Ex, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(Ey.data(), d_Ey, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(V.data(),  d_V,  bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(t2));
    CUDA_CHECK(cudaEventSynchronize(t2));

    float kernel_ms, total_ms;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, t0, t1));
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, t0, t2));

    // ---- CPU reference + correctness check --------------------------------
    double cpu_ms = -1, max_rel_err = -1;
    if (run_cpu) {
        std::vector<double> cEx(NN), cEy(NN), cV(NN);
        auto c0 = std::chrono::high_resolution_clock::now();
        field_cpu(cEx, cEy, cV, N, L, charges);
        auto c1 = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(c1 - c0).count();

        // Error relative to the largest |E| in the domain. (A point-by-point
        // relative error is meaningless where E is ~0, e.g. between charges.)
        double max_mag = 0, max_diff = 0;
        for (size_t i = 0; i < NN; i++) {
            double m = sqrt(cEx[i] * cEx[i] + cEy[i] * cEy[i]);
            if (m > max_mag) max_mag = m;
            double d = fmax(fabs(Ex[i] - cEx[i]), fabs(Ey[i] - cEy[i]));
            if (d > max_diff) max_diff = d;
        }
        max_rel_err = max_diff / max_mag;
    }

    if (bench) {
        // CSV: device,N,charges,cpu_ms,gpu_kernel_ms,gpu_total_ms,speedup_kernel,max_rel_err
        printf("%s,%d,%d,%.3f,%.3f,%.3f,%.1f,%.2e\n", prop.name, N, nc, cpu_ms,
               kernel_ms, total_ms, cpu_ms > 0 ? cpu_ms / kernel_ms : -1.0,
               max_rel_err);
    } else {
        printf("GPU: %s  (%d SMs)\n", prop.name, prop.multiProcessorCount);
        printf("Grid: %d x %d = %zu points, %d charges\n", N, N, NN, nc);
        printf("Launch: %u x %u blocks of %u x %u threads\n",
               grid.x, grid.y, block.x, block.y);
        printf("GPU kernel        : %9.3f ms\n", kernel_ms);
        printf("GPU incl. copy    : %9.3f ms\n", total_ms);
        if (run_cpu) {
            printf("CPU (1 core, f64) : %9.3f ms\n", cpu_ms);
            printf("Speed-up (kernel) : %9.1fx\n", cpu_ms / kernel_ms);
            printf("Max error vs CPU  : %9.2e  (relative to max |E|) %s\n",
                   max_rel_err, max_rel_err < 1e-5 ? "PASS" : "FAIL");
        }
        write_result(out_path, N, L, charges, Ex.data(), Ey.data(), V.data());
        printf("Wrote %s\n", out_path);
    }

    CUDA_CHECK(cudaFree(d_Ex));
    CUDA_CHECK(cudaFree(d_Ey));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_charges));
    return (run_cpu && max_rel_err >= 1e-5) ? 2 : 0;
}
