// field_math.h — the physics, shared by the CPU reference and the GPU kernel.
//
// Normalised units: k = 1/(4*pi*eps0) = 1, so a point charge q at distance r
// gives |E| = q / r^2 and V = q / r. Scale by 8.99e9 afterwards for SI.
#pragma once
#include <math.h>

#ifdef __CUDACC__
#define HD __host__ __device__   // compile for both CPU and GPU
#else
#define HD
#endif

struct Charge {
    float x, y, q;
};

// Softening: r^2 + EPS2 instead of r^2, so a grid point that lands exactly
// on a charge gives a large-but-finite value instead of inf/NaN.
#define EPS2 1e-4f

// Field (Ex, Ey) and potential V at point (px, py) from n charges,
// by superposition. T = float on the GPU, double for the CPU reference.
template <typename T>
HD inline void field_at(T px, T py, const Charge* c, int n,
                        T* ex, T* ey, T* v)
{
    T sx = 0, sy = 0, sv = 0;
    for (int i = 0; i < n; i++) {
        T dx = px - (T)c[i].x;
        T dy = py - (T)c[i].y;
        T r2 = dx * dx + dy * dy + (T)EPS2;
        T inv_r = (T)1 / sqrt(r2);          // 1/r
        T inv_r3 = inv_r * inv_r * inv_r;   // 1/r^3
        T q = (T)c[i].q;
        // E = q * r_vec / r^3   (r_vec / r is the unit vector, / r^2 is Coulomb)
        sx += q * dx * inv_r3;
        sy += q * dy * inv_r3;
        sv += q * inv_r;
    }
    *ex = sx; *ey = sy; *v = sv;
}

// Grid point (row, col) -> physical coordinate in [-L, L].
// Row-major layout: idx = row * N + col; row 0 is y = -L (bottom).
HD inline float grid_coord(int k, int N, float L)
{
    return -L + 2.0f * L * (float)k / (float)(N - 1);
}
