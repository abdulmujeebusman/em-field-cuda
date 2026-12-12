// dft_cpu.cpp: double-precision CPU DFT baseline + spectral leakage test
// Build (VS x64 terminal): cl /O2 /EHsc /Fe:dft_cpu.exe src\dft_cpu.cpp
// Run:                     dft_cpu.exe [N] [--f1 Hz] [--out bins.csv]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>

static const double PI = 3.14159265358979323846;

int main(int argc, char** argv)
{
    int N = 1000;
    double f1 = 50.0;
    const char* out_path = nullptr;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--f1") && i + 1 < argc) f1 = atof(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') N = atoi(argv[i]);
    }

    int half = N / 2;
    double fs = N; // 1-second window: bin k corresponds to k Hz

    std::vector<double> x(N), amp(half);
    for (int n = 0; n < N; n++) {
        double t = n / fs;
        x[n] = sin(2.0 * PI * f1 * t) + 0.5 * sin(2.0 * PI * 120.0 * t);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int k = 0; k < half; k++) {
        double sr = 0.0, si = 0.0;
        for (int n = 0; n < N; n++) {
            long long kn = (long long)k * n % N;
            double ang = 2.0 * PI * kn / N;
            sr += x[n] * cos(ang);
            si -= x[n] * sin(ang);
        }
        amp[k] = 2.0 * hypot(sr, si) / N;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (out_path) {
        FILE* f = fopen(out_path, "w");
        if (f) {
            for (int k = 0; k < half; k++) fprintf(f, "%.17g\n", amp[k]);
            fclose(f);
        }
    }

    printf("N = %d samples, %d bins, f1 = %.2f Hz, f2 = 120.00 Hz\n", N, half, f1);
    printf("CPU DFT (f64) : %10.4f ms\n", ms);
    printf("Peaks (amplitude > 0.05):\n");
    for (int k = 1; k < half; k++) {
        if (amp[k] > 0.05) {
            printf("  %8.2f Hz   amplitude %.4f\n", k * fs / N, amp[k]);
        }
    }
    return 0;
}
