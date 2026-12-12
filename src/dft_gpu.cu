// dft_gpu.cu: hand-written CUDA DFT vs cuFFT
// Build (CUDA x64 terminal):  nvcc -O3 -arch=sm_75 -o dft_gpu.exe src\dft_gpu.cu -lcufft
// Run:                        dft_gpu.exe [N]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, \
            cudaGetErrorString(e_)); exit(1); } } while (0)
#define CUFFT_CHECK(call) do { cufftResult r_ = (call); if (r_ != CUFFT_SUCCESS) { \
    fprintf(stderr, "cuFFT error %d at %s:%d\n", (int)r_, __FILE__, __LINE__); \
    exit(1); } } while (0)

static const double PI = 3.14159265358979323846;

// One thread = one output bin k. Each thread loops over all N samples.
__global__ void dft_kernel(const float* __restrict__ x, float* amp, int N)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= N / 2) return;

    float sr = 0.f, si = 0.f;
    int kn = 0;                               // (k*n) mod N, kept without a multiply or modulo
    const float w = 2.0f / N;                 // hoist division out of the hot loop
    #pragma unroll 4
    for (int n = 0; n < N; n++) {
        float s, c;
        sincospif(w * kn, &s, &c);            // sin and cos of pi * (2*kn/N); kn < N keeps the angle in [0, 2*pi)
        sr += x[n] * c;
        si -= x[n] * s;
        kn += k;
        if (kn >= N) kn -= N;
    }
    amp[k] = 2.0f * hypotf(sr, si) / N;
}

int main(int argc, char** argv)
{
    int N = (argc > 1) ? atoi(argv[1]) : 1000;
    int half = N / 2, reps = 20;
    double fs = N;                            // 1-second window: bin k is k Hz

    std::vector<float> x(N);
    for (int n = 0; n < N; n++) {
        double t = n / fs;
        x[n] = (float)(sin(2 * PI * 50 * t) + 0.5 * sin(2 * PI * 120 * t));
    }

    float *d_x, *d_amp;
    cufftComplex* d_X;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_amp, half * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_X, (N / 2 + 1) * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    cufftHandle plan;
    CUFFT_CHECK(cufftPlan1d(&plan, N, CUFFT_R2C, 1));

    int threads = 128, blocks = (half + threads - 1) / threads;
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    float ms_dft, ms_fft;

    // my DFT: one warm-up launch, then the average of `reps` launches
    dft_kernel<<<blocks, threads>>>(d_x, d_amp, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++) dft_kernel<<<blocks, threads>>>(d_x, d_amp, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_dft, t0, t1));
    ms_dft /= reps;

    // cuFFT: same procedure
    CUFFT_CHECK(cufftExecR2C(plan, d_x, d_X));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++) CUFFT_CHECK(cufftExecR2C(plan, d_x, d_X));
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_fft, t0, t1));
    ms_fft /= reps;

    // correctness: compare my amplitudes with cuFFT's
    std::vector<float> amp(half);
    std::vector<cufftComplex> X(N / 2 + 1);
    CUDA_CHECK(cudaMemcpy(amp.data(), d_amp, half * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(X.data(), d_X, (N / 2 + 1) * sizeof(cufftComplex), cudaMemcpyDeviceToHost));
    double maxdiff = 0;
    for (int k = 0; k < half; k++) {
        double ref = 2.0 * hypot((double)X[k].x, (double)X[k].y) / N;
        maxdiff = fmax(maxdiff, fabs(amp[k] - ref));
    }

    printf("N = %d samples, %d bins\n", N, half);
    printf("my DFT kernel : %10.4f ms\n", ms_dft);
    printf("cuFFT         : %10.4f ms\n", ms_fft);
    printf("cuFFT is %.1fx faster\n", ms_dft / ms_fft);
    printf("max |mine - cuFFT| = %.2e  (amplitude units)\n", maxdiff);
    printf("Peaks (amplitude > 0.05):\n");
    for (int k = 1; k < half; k++)
        if (amp[k] > 0.05f) printf("  %8.2f Hz   amplitude %.4f\n", k * fs / N, amp[k]);

    CUFFT_CHECK(cufftDestroy(plan));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_amp));
    CUDA_CHECK(cudaFree(d_X));
    return 0;
}
