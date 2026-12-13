// field_studio.cu — All-out CUDA-OpenGL EM Field & Magnetized Plasma Studio + Live cuFFT Probe.
//
// Unites Part 1 (2D GPU EM solver + shared-memory tiling) and Part 2 (live GPU cuFFT spectrum)
// in one zero-dependency Win32 + WGL + OpenGL PBO interop application:
//
//   nvcc -O3 -arch=sm_75 -o field_studio.exe src\field_studio.cu -lcufft -lopengl32 -luser32 -lgdi32
//
// Highlights:
//   - Shared-memory tiled symplectic Boris Pusher for F = q(E + v x B_z) magnetized plasma
//   - 16,384 GPU flux-tracer sparks + HDR phosphor persistence buffer + ACES filmic tonemapping
//   - 4 GPU render modes:
//       1: Neon Flux Sparks + Potential + gradient-normalized 1px equipotentials
//       2: Bilinear-interpolated animated GPU Line Integral Convolution (LIC)
//       3: 3D Illuminated Potential Relief (analytical surface normals from grad V = -E)
//       4: Vector Phase Hue + Maxwell energy-density contours + LIC
//   - Draggable Virtual Probe Antenna -> live oscilloscope + live 512-pt GPU cuFFT spectrum
//     with interactive Hann vs. Rectangular window toggle (watch spectral leakage live!)
//   - Aspect-correct widescreen camera with smooth scroll-wheel zoom & pan + clickable toolbar
//
// CLI / headless verification:
//   field_studio.exe [W] [H] [--preset 0..6] [--mode 0..3] [--bench-frames F]

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <GL/gl.h>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <deque>
#include <string>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cufft.h>
#include "field_math.h"

extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,   \
                    __LINE__, cudaGetErrorString(err_));                       \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CUFFT_CHECK(call)                                                      \
    do {                                                                       \
        cufftResult r_ = (call);                                               \
        if (r_ != CUFFT_SUCCESS) {                                             \
            fprintf(stderr, "cuFFT error %d at %s:%d\n", (int)r_,              \
                    __FILE__, __LINE__);                                       \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define TILE_CHARGES      256
#define MAX_STUDIO_CHARGES 4096
#define NUM_TRACERS       16384
#define ARROW_GRID_X      28
#define ARROW_GRID_Y      20
#define TRAIL_MAX_CHARGES 96
#define TRAIL_LEN         64
#define FFT_N             512
#define TOOLBAR_H         38

#ifndef GL_PIXEL_UNPACK_BUFFER
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#endif
#ifndef GL_STREAM_DRAW
#define GL_STREAM_DRAW 0x88E0
#endif

typedef ptrdiff_t GLsizeiptr_t;
typedef void (APIENTRY* PFNGLGENBUFFERSPROC)(GLsizei n, GLuint* buffers);
typedef void (APIENTRY* PFNGLDELETEBUFFERSPROC)(GLsizei n, const GLuint* buffers);
typedef void (APIENTRY* PFNGLBINDBUFFERPROC)(GLenum target, GLuint buffer);
typedef void (APIENTRY* PFNGLBUFFERDATAPROC)(GLenum target, GLsizeiptr_t size, const void* data, GLenum usage);
typedef BOOL (APIENTRY* PFNWGLSWAPINTERVALEXTPROC)(int interval);

static PFNGLGENBUFFERSPROC       p_glGenBuffers = nullptr;
static PFNGLDELETEBUFFERSPROC    p_glDeleteBuffers = nullptr;
static PFNGLBINDBUFFERPROC       p_glBindBuffer = nullptr;
static PFNGLBUFFERDATAPROC       p_glBufferData = nullptr;
static PFNWGLSWAPINTERVALEXTPROC p_wglSwapIntervalEXT = nullptr;

struct ChargeState {
    float vx, vy;
    float inv_mass; // 0.0f = pinned, >0 = 1/mass
};

struct ViewTransform {
    float cam_x, cam_y;
    float rx, ry; // world half-width and half-height (aspect-corrected)
};

// ---------------------------------------------------------------------------
// Fast GPU PCG random helper
__device__ __forceinline__ unsigned int pcg_hash(unsigned int v)
{
    unsigned int state = v * 747796405u + 2891336453u;
    unsigned int word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ float rand01(unsigned int& seed)
{
    seed = pcg_hash(seed);
    return (float)(seed & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Shared-memory tiled symplectic Boris Pusher for F = q(E + v x B_z) + trap.
// Double-buffered (in_charges -> out_charges) so zero read/write data races occur.
__global__ void boris_step_kernel(const Charge* __restrict__ in_charges,
                                  Charge* __restrict__ out_charges,
                                  ChargeState* __restrict__ state,
                                  int n_charges, float dt,
                                  float bound_x, float bound_y,
                                  float trap_k, float damping,
                                  float force_scale, float Bz, bool bounce_walls)
{
    __shared__ Charge s_tile[TILE_CHARGES];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (i < n_charges);

    Charge ci = active ? in_charges[i] : Charge{0.0f, 0.0f, 0.0f};
    ChargeState st = active ? state[i] : ChargeState{0.0f, 0.0f, 0.0f};

    float fx = -trap_k * ci.x;
    float fy = -trap_k * ci.y;
    const float soft2 = 0.02f;

    for (int base = 0; base < n_charges; base += TILE_CHARGES) {
        int count = n_charges - base;
        if (count > TILE_CHARGES) count = TILE_CHARGES;

        for (int t = threadIdx.x; t < count; t += blockDim.x) {
            s_tile[t] = in_charges[base + t];
        }
        __syncthreads();

        if (active && st.inv_mass > 0.0f) {
            for (int t = 0; t < count; t++) {
                int j = base + t;
                if (j == i) continue;
                Charge cj = s_tile[t];
                float dx = ci.x - cj.x;
                float dy = ci.y - cj.y;
                float r2 = dx * dx + dy * dy + soft2;
                float inv_r = rsqrtf(r2);
                float inv_r3 = inv_r * inv_r * inv_r;
                float coeff = force_scale * ci.q * cj.q * inv_r3;
                fx += coeff * dx;
                fy += coeff * dy;
            }
        }
        __syncthreads();
    }

    if (!active) return;

    if (st.inv_mass > 0.0f) {
        // Boris Pusher: half E-kick -> exact Bz rotation -> half E-kick
        float ax = fx * st.inv_mass;
        float ay = fy * st.inv_mass;

        float vmx = st.vx + 0.5f * ax * dt;
        float vmy = st.vy + 0.5f * ay * dt;

        // Magnetic rotation vector t_z = (q * Bz * inv_mass) * dt / 2
        float tz = 0.5f * ci.q * Bz * st.inv_mass * dt;
        float sz = (2.0f * tz) / (1.0f + tz * tz);

        float vpx_tmp = vmx + vmy * tz;
        float vpy_tmp = vmy - vmx * tz;

        float vpx = vmx + vpy_tmp * sz;
        float vpy = vmy - vpx_tmp * sz;

        st.vx = (vpx + 0.5f * ax * dt) * damping;
        st.vy = (vpy + 0.5f * ay * dt) * damping;

        ci.x += st.vx * dt;
        ci.y += st.vy * dt;

        if (bounce_walls) {
            if (ci.x < -bound_x) { ci.x = -bound_x; st.vx =  fabsf(st.vx); }
            if (ci.x >  bound_x) { ci.x =  bound_x; st.vx = -fabsf(st.vx); }
            if (ci.y < -bound_y) { ci.y = -bound_y; st.vy =  fabsf(st.vy); }
            if (ci.y >  bound_y) { ci.y =  bound_y; st.vy = -fabsf(st.vy); }
        }
        state[i] = st;
    }
    out_charges[i] = ci;
}

// ---------------------------------------------------------------------------
// Pass 1: Shared-memory tiled field evaluation across aspect-corrected camera view.
__device__ __forceinline__ void pixel_to_world_dev(int col, int row, int W, int H,
                                                   ViewTransform vt, float& px, float& py)
{
    px = vt.cam_x - vt.rx + 2.0f * vt.rx * (float)col / (float)(W - 1);
    py = vt.cam_y - vt.ry + 2.0f * vt.ry * (float)row / (float)(H - 1);
}

__device__ __forceinline__ void world_to_pixel_dev(float px, float py, int W, int H,
                                                   ViewTransform vt, float& fx, float& fy)
{
    fx = ((px - (vt.cam_x - vt.rx)) / (2.0f * vt.rx)) * (float)(W - 1);
    fy = ((py - (vt.cam_y - vt.ry)) / (2.0f * vt.ry)) * (float)(H - 1);
}

__global__ void compute_field_view_kernel(float4* __restrict__ field, int W, int H,
                                          ViewTransform vt,
                                          const Charge* __restrict__ charges,
                                          int n_charges)
{
    __shared__ Charge s_charges[TILE_CHARGES];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    bool inside = (col < W && row < H);

    float px = 0.0f, py = 0.0f;
    if (inside) pixel_to_world_dev(col, row, W, H, vt, px, py);

    float ex = 0.0f, ey = 0.0f, v = 0.0f;
    float min_r2 = 1e9f, min_q = 1.0f;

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

            for (int i = 0; i < count; i++) {
                float dx = px - s_charges[i].x;
                float dy = py - s_charges[i].y;
                float d2 = dx * dx + dy * dy;
                if (d2 < min_r2) {
                    min_r2 = d2;
                    min_q = s_charges[i].q;
                }
            }
        }
        __syncthreads();
    }

    if (inside) {
        float signed_r2 = (min_q >= 0.0f) ? min_r2 : -min_r2;
        field[row * W + col] = make_float4(ex, ey, v, signed_r2);
    }
}

// Bilinear sampler on d_field for staircase-free LIC and smooth tracer advection.
__device__ __forceinline__ float4 sample_field_bilinear(const float4* __restrict__ field,
                                                        int W, int H, float fx, float fy)
{
    fx = fminf(fmaxf(fx, 0.0f), (float)(W - 1));
    fy = fminf(fmaxf(fy, 0.0f), (float)(H - 1));
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;

    float4 f00 = field[y0 * W + x0];
    float4 f10 = field[y0 * W + x1];
    float4 f01 = field[y1 * W + x0];
    float4 f11 = field[y1 * W + x1];

    float ex0 = f00.x + tx * (f10.x - f00.x);
    float ex1 = f01.x + tx * (f11.x - f01.x);
    float ey0 = f00.y + tx * (f10.y - f00.y);
    float ey1 = f01.y + tx * (f11.y - f01.y);
    float v0  = f00.z + tx * (f10.z - f00.z);
    float v1  = f01.z + tx * (f11.z - f01.z);

    return make_float4(ex0 + ty * (ex1 - ex0),
                       ey0 + ty * (ey1 - ey0),
                       v0  + ty * (v1  - v0),
                       f00.w);
}

// ---------------------------------------------------------------------------
// Pass 1.5: HDR Phosphor Glow Decay + 16,384 GPU Flux-Tracer Sparks
__global__ void decay_glow_kernel(float4* __restrict__ glow, int n_pixels, float decay)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_pixels) return;
    float4 g = glow[idx];
    glow[idx] = make_float4(g.x * decay, g.y * decay, g.z * decay, 0.0f);
}

__device__ __forceinline__ void splat_bilinear_glow(float4* __restrict__ glow, int W, int H,
                                                    float fx, float fy, float r, float g, float b)
{
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    if (x0 < 0 || x0 >= W - 1 || y0 < 0 || y0 >= H - 1) return;
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    int i00 = y0 * W + x0;
    atomicAdd(&glow[i00].x,         r * w00);
    atomicAdd(&glow[i00].y,         g * w00);
    atomicAdd(&glow[i00].z,         b * w00);
    atomicAdd(&glow[i00 + 1].x,     r * w10);
    atomicAdd(&glow[i00 + 1].y,     g * w10);
    atomicAdd(&glow[i00 + 1].z,     b * w10);
    atomicAdd(&glow[i00 + W].x,     r * w01);
    atomicAdd(&glow[i00 + W].y,     g * w01);
    atomicAdd(&glow[i00 + W].z,     b * w01);
    atomicAdd(&glow[i00 + W + 1].x, r * w11);
    atomicAdd(&glow[i00 + W + 1].y, g * w11);
    atomicAdd(&glow[i00 + W + 1].z, b * w11);
}

__global__ void step_tracers_kernel(float4* __restrict__ tracers, int n_tracers,
                                    const float4* __restrict__ field,
                                    float4* __restrict__ glow,
                                    int W, int H, ViewTransform vt,
                                    const Charge* __restrict__ charges, int n_charges,
                                    unsigned int frame_seed, bool emit_glow)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n_tracers) return;
    if (n_charges <= 0) return;

    float4 tr = tracers[id];
    unsigned int rng = (unsigned int)id * 1973u ^ (frame_seed * 9277u + 17u);

    float fx, fy;
    world_to_pixel_dev(tr.x, tr.y, W, H, vt, fx, fy);

    bool respawn = (tr.z <= 0.0f) || (tr.z > 140.0f) ||
                   (fx < 1.0f || fx >= (float)(W - 2) || fy < 1.0f || fy >= (float)(H - 2));

    if (!respawn) {
        float4 f = sample_field_bilinear(field, W, H, fx, fy);
        float emag = hypotf(f.x, f.y);
        float sink_r2 = 0.0014f * vt.ry * vt.ry;
        // Terminate when reaching a negative sink or dead stagnation point
        if (emag < 1e-4f || (f.w < 0.0f && fabsf(f.w) < sink_r2)) {
            respawn = true;
        } else {
            // RK2 midpoint step along +E in world units
            float world_px = (2.0f * vt.ry) / (float)(H - 1);
            float speed_px = 2.1f + 2.4f * tanhf(0.32f * log1pf(emag));
            float step_w = speed_px * world_px;

            float ux = f.x / emag;
            float uy = f.y / emag;
            float mx = tr.x + 0.5f * ux * step_w;
            float my = tr.y + 0.5f * uy * step_w;

            float mfx, mfy;
            world_to_pixel_dev(mx, my, W, H, vt, mfx, mfy);
            float4 fm = sample_field_bilinear(field, W, H, mfx, mfy);
            float mmag = hypotf(fm.x, fm.y);
            if (mmag > 1e-5f) {
                ux = fm.x / mmag;
                uy = fm.y / mmag;
            }

            float nx = tr.x + ux * step_w;
            float ny = tr.y + uy * step_w;

            if (emit_glow) {
                float nfx, nfy;
                world_to_pixel_dev(nx, ny, W, H, vt, nfx, nfy);
                // Fade in at birth and fade out near max age
                float life = fminf(tr.z * 0.14f, 1.0f) * fminf((140.0f - tr.z) * 0.05f, 1.0f);
                float tv = tanhf(0.35f * f.z);
                // Warm solar-gold near +V transitioning to electric cyan-violet near -V
                float cr = (0.35f + 0.65f * fmaxf(tv, 0.0f) + 0.25f * fmaxf(-tv, 0.0f)) * 0.085f * life;
                float cg = (0.62f + 0.25f * (1.0f - fabsf(tv))) * 0.085f * life;
                float cb = (0.30f + 0.70f * fmaxf(-tv, 0.0f) + 0.18f * fmaxf(tv, 0.0f)) * 0.085f * life;

                splat_bilinear_glow(glow, W, H, 0.5f * (fx + nfx), 0.5f * (fy + nfy), cr * 0.5f, cg * 0.5f, cb * 0.5f);
                splat_bilinear_glow(glow, W, H, nfx, nfy, cr, cg, cb);
            }

            tr.x = nx;
            tr.y = ny;
            tr.z += 1.0f;
        }
    }

    if (respawn) {
        // Pick a positive charge to emit from (up to 12 random probes); otherwise spawn on perimeter
        int chosen = -1;
        int start = (int)(rand01(rng) * n_charges) % n_charges;
        for (int attempt = 0; attempt < 16 && attempt < n_charges; attempt++) {
            int idx = (start + attempt * 7) % n_charges;
            if (charges[idx].q > 0.0f) { chosen = idx; break; }
        }

        if (chosen >= 0) {
            float ang = 6.2831853f * rand01(rng);
            float rad = (0.025f + 0.045f * rand01(rng)) * vt.ry;
            tr.x = charges[chosen].x + rad * cosf(ang);
            tr.y = charges[chosen].y + rad * sinf(ang);
        } else {
            // Only negative charges: field lines enter from infinity (perimeter)
            float p = 4.0f * rand01(rng);
            if (p < 1.0f)      { tr.x = vt.cam_x - vt.rx + 2.0f * vt.rx * p;        tr.y = vt.cam_y - 0.98f * vt.ry; }
            else if (p < 2.0f) { tr.x = vt.cam_x - vt.rx + 2.0f * vt.rx * (p - 1.f); tr.y = vt.cam_y + 0.98f * vt.ry; }
            else if (p < 3.0f) { tr.x = vt.cam_x - 0.98f * vt.rx; tr.y = vt.cam_y - vt.ry + 2.0f * vt.ry * (p - 2.f); }
            else               { tr.x = vt.cam_x + 0.98f * vt.rx; tr.y = vt.cam_y - vt.ry + 2.0f * vt.ry * (p - 3.f); }
        }
        tr.z = 1.0f + 25.0f * rand01(rng);
    }

    tracers[id] = tr;
}

// ---------------------------------------------------------------------------
// GPU samplers for 28x20 arrow overlay & Virtual Probe Antenna
__global__ void sample_arrows_studio_kernel(const float4* __restrict__ field, int W, int H,
                                            float2* __restrict__ arrows, int GX, int GY)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= GX || gy >= GY) return;

    float fx = ((gx + 0.5f) / (float)GX) * (float)(W - 1);
    float fy = ((gy + 0.5f) / (float)GY) * (float)(H - 1);
    float4 f = sample_field_bilinear(field, W, H, fx, fy);
    arrows[gy * GX + gx] = make_float2(f.x, f.y);
}

__global__ void sample_probe_kernel(const Charge* __restrict__ charges, int n_charges,
                                    float px, float py, float3* __restrict__ out_ev)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float ex = 0.0f, ey = 0.0f, v = 0.0f;
        if (n_charges > 0) field_at<float>(px, py, charges, n_charges, &ex, &ey, &v);
        out_ev[0] = make_float3(ex, ey, v);
    }
}

// ---------------------------------------------------------------------------
// Pass 2: 4-Mode HDR Studio Shader + ACES Filmic Tonemapping -> OpenGL PBO
__device__ __forceinline__ unsigned char to_u8_srgb(float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return (unsigned char)(x * 255.0f + 0.5f);
}

__device__ __forceinline__ float3 aces_tonemap(float3 c)
{
    const float a = 2.51f, b = 0.03f, cc = 2.43f, d = 0.59f, e = 0.14f;
    float r = (c.x * (a * c.x + b)) / (c.x * (cc * c.x + d) + e);
    float g = (c.y * (a * c.y + b)) / (c.y * (cc * c.y + d) + e);
    float bl= (c.z * (a * c.z + b)) / (c.z * (cc * c.z + d) + e);
    return make_float3(fminf(fmaxf(r, 0.0f), 1.0f),
                       fminf(fmaxf(g, 0.0f), 1.0f),
                       fminf(fmaxf(bl, 0.0f), 1.0f));
}

__device__ __forceinline__ float hash21_s(int ix, int iy)
{
    unsigned int h = (unsigned int)ix * 374761393u + (unsigned int)iy * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float value_noise_s(float x, float y)
{
    int ix = (int)floorf(x);
    int iy = (int)floorf(y);
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float n00 = hash21_s(ix, iy),     n10 = hash21_s(ix + 1, iy);
    float n01 = hash21_s(ix, iy + 1), n11 = hash21_s(ix + 1, iy + 1);
    return (n00 + fx * (n10 - n00)) + fy * ((n01 + fx * (n11 - n01)) - (n00 + fx * (n10 - n00)));
}

// Bilinear-interpolated animated GPU Line Integral Convolution (zero staircase artifacts).
__device__ float compute_bilinear_lic(const float4* __restrict__ field, int W, int H,
                                      int col, int row, float anim_phase)
{
    const int STEPS = 12;
    const float STEP_PX = 1.35f;
    const float NOISE_SCALE = 0.25f;
    const float WAVE_FREQ = 0.50f;

    float accum = value_noise_s(col * NOISE_SCALE, row * NOISE_SCALE) * (0.55f + 0.45f * cosf(anim_phase));
    float wsum  = 0.55f + 0.45f * cosf(anim_phase);

    for (int dir = -1; dir <= 1; dir += 2) {
        float x = (float)col;
        float y = (float)row;
        for (int s = 1; s <= STEPS; s++) {
            float4 f = sample_field_bilinear(field, W, H, x, y);
            float mag = hypotf(f.x, f.y);
            if (mag < 1e-6f) break;
            float inv_m = (float)dir * STEP_PX / mag;
            x += f.x * inv_m;
            y += f.y * inv_m;
            if (x < 0.0f || x > (float)(W - 1) || y < 0.0f || y > (float)(H - 1)) break;

            float k = (float)(dir * s);
            float hanning = 0.5f * (1.0f + cosf(3.14159265f * (float)s / (float)(STEPS + 1)));
            float pulse = 0.50f + 0.50f * cosf(WAVE_FREQ * k + anim_phase);
            float w = hanning * pulse;
            accum += value_noise_s(x * NOISE_SCALE, y * NOISE_SCALE) * w;
            wsum += w;
        }
    }

    float lic = (wsum > 1e-5f) ? (accum / wsum) : 0.5f;
    return fminf(fmaxf((lic - 0.5f) * 2.25f + 0.5f, 0.0f), 1.0f);
}

__device__ __forceinline__ float3 inferno_hdr(float t)
{
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float r = 1.65f * powf(t, 0.75f);
    float g = 1.35f * powf(t, 1.95f) + 0.03f * t;
    float b = 0.08f + 0.65f * sinf(3.14159f * powf(t, 0.82f)) + 0.80f * powf(t, 3.8f);
    return make_float3(fmaxf(r, 0.0f), fmaxf(g, 0.0f), fmaxf(b, 0.0f));
}

__device__ __forceinline__ float equipotential_line(float v, float emag, float world_px, float spacing)
{
    float vs = v / spacing;
    float dv = fabsf(vs - roundf(vs));
    float grad_px = fmaxf(emag * world_px / spacing, 1e-5f);
    float px_dist = dv / grad_px;
    float fade = fminf(fmaxf(1.0f - grad_px * 2.1f, 0.0f), 1.0f);
    return (1.0f - fminf(fmaxf((px_dist - 0.30f) / 1.15f, 0.0f), 1.0f)) * fade;
}

__global__ void render_studio_pbo_kernel(uchar4* __restrict__ pbo_rgba,
                                         const float4* __restrict__ field,
                                         const float4* __restrict__ glow,
                                         int W, int H, ViewTransform vt,
                                         int mode, float anim_phase, bool show_sparks)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= W || row >= H) return;

    int idx = row * W + col;
    float4 f = field[idx];
    float ex = f.x, ey = f.y, v = f.z;
    float min_r2 = fabsf(f.w);
    float min_q  = (f.w >= 0.0f) ? 1.0f : -1.0f;
    float emag = hypotf(ex, ey);
    float world_px = (2.0f * vt.ry) / (float)(H - 1);

    float3 hdr = make_float3(0.0f, 0.0f, 0.0f);

    if (mode == 0) {
        // Mode 1: Neon Flux Sparks + Deep Space Potential + Crisp 1px Equipotentials
        float tv = tanhf(0.42f * v);
        if (tv >= 0.0f) {
            hdr.x = 0.020f + 0.72f * powf(tv, 0.80f);
            hdr.y = 0.028f + 0.28f * tv * tv;
            hdr.z = 0.055f + 0.08f * tv * (1.0f - tv);
        } else {
            float u = -tv;
            hdr.x = 0.020f + 0.07f * u * (1.0f - u);
            hdr.y = 0.028f + 0.42f * powf(u, 0.90f);
            hdr.z = 0.060f + 0.78f * powf(u, 0.76f);
        }

        float line = equipotential_line(v, emag, world_px, 0.40f);
        hdr.x += 0.36f * line;
        hdr.y += 0.44f * line;
        hdr.z += 0.52f * line;
    } else if (mode == 1) {
        // Mode 2: Bilinear Animated LIC + Inferno HDR
        float lic = compute_bilinear_lic(field, W, H, col, row, anim_phase);
        float te = tanhf(0.30f * log1pf(emag * 1.5f));
        float3 inf = inferno_hdr(te);
        float tv = tanhf(0.35f * v);
        inf.x += 0.10f * fmaxf(tv, 0.0f);
        inf.z += 0.18f * fmaxf(-tv, 0.0f);

        float shade = 0.22f + 1.25f * lic;
        hdr = make_float3(inf.x * shade, inf.y * shade, inf.z * shade);
    } else if (mode == 2) {
        // Mode 3: 3D Illuminated Potential Relief (analytical surface normal from grad V = -E!)
        // Height z(x,y) = h * tanh(alpha * V) => dz/dx = -h * alpha * sech^2(alpha*V) * Ex
        const float alpha = 0.32f;
        const float height_scale = 0.55f;
        float tv = tanhf(alpha * v);
        float sech2 = 1.0f - tv * tv;
        float dzdx = -height_scale * alpha * sech2 * ex;
        float dzdy = -height_scale * alpha * sech2 * ey;
        float inv_n = rsqrtf(dzdx * dzdx + dzdy * dzdy + 1.0f);
        float nx = -dzdx * inv_n;
        float ny = -dzdy * inv_n;
        float nz =  1.0f * inv_n;

        // Key light from top-left + cool cyan rim light from bottom-right
        float diff1 = fmaxf(nx * (-0.52f) + ny * 0.58f + nz * 0.62f, 0.0f);
        float diff2 = fmaxf(nx * 0.60f + ny * (-0.45f) + nz * 0.66f, 0.0f);
        // Blinn-Phong half-vector specular
        float spec = powf(fmaxf(nx * (-0.30f) + ny * 0.34f + nz * 0.89f, 0.0f), 28.0f);

        // Base material albedo: warm terracotta/gold hills (+V), deep sapphire valleys (-V)
        float3 alb;
        if (tv >= 0.0f) {
            alb = make_float3(0.14f + 0.82f * tv, 0.15f + 0.46f * tv, 0.20f + 0.10f * tv);
        } else {
            float u = -tv;
            alb = make_float3(0.12f - 0.05f * u, 0.16f + 0.44f * u, 0.24f + 0.72f * u);
        }

        float line = equipotential_line(v, emag, world_px, 0.32f);
        float light = 0.16f + 0.92f * diff1;
        hdr.x = alb.x * light + 0.12f * diff2 + 0.55f * spec + 0.32f * line;
        hdr.y = alb.y * light + 0.22f * diff2 + 0.52f * spec + 0.36f * line;
        hdr.z = alb.z * light + 0.34f * diff2 + 0.48f * spec + 0.40f * line;
    } else {
        // Mode 4: Vector Direction Phase Wheel + Maxwell Energy Density Contours + LIC
        float ang = atan2f(ey, ex);
        float hue = (ang + 3.14159265f) / 1.04719755f;
        int sector = (int)floorf(hue) % 6;
        if (sector < 0) sector += 6;
        float frac = hue - floorf(hue);

        float cr = 0, cg = 0, cb = 0;
        switch (sector) {
            case 0: cr = 1.0f; cg = frac;        cb = 0.0f;        break;
            case 1: cr = 1.0f - frac; cg = 1.0f; cb = 0.0f;        break;
            case 2: cr = 0.0f; cg = 1.0f;        cb = frac;        break;
            case 3: cr = 0.0f; cg = 1.0f - frac; cb = 1.0f;        break;
            case 4: cr = frac; cg = 0.0f;        cb = 1.0f;        break;
            default: cr = 1.0f; cg = 0.0f;       cb = 1.0f - frac; break;
        }

        float lic = compute_bilinear_lic(field, W, H, col, row, anim_phase);
        float u_energy = 0.5f * emag * emag;
        float lum = (0.12f + 1.05f * tanhf(0.22f * log1pf(u_energy))) * (0.58f + 0.72f * lic);
        float contour = powf(fmaxf(1.0f - fabsf(sinf(1.8f * log1pf(u_energy))), 0.0f), 18.0f);
        hdr.x = cr * lum + 0.32f * contour;
        hdr.y = cg * lum + 0.32f * contour;
        hdr.z = cb * lum + 0.32f * contour;
    }

    // Composite HDR flux-tracer glow buffer (with soft 5-tap cross bloom)
    if (show_sparks) {
        float4 g0 = glow[idx];
        float4 gx0 = glow[row * W + max(col - 1, 0)];
        float4 gx1 = glow[row * W + min(col + 1, W - 1)];
        float4 gy0 = glow[max(row - 1, 0) * W + col];
        float4 gy1 = glow[min(row + 1, H - 1) * W + col];

        float boost = (mode == 0) ? 1.45f : 0.75f;
        hdr.x += boost * (0.60f * g0.x + 0.10f * (gx0.x + gx1.x + gy0.x + gy1.x));
        hdr.y += boost * (0.60f * g0.y + 0.10f * (gx0.y + gx1.y + gy0.y + gy1.y));
        hdr.z += boost * (0.60f * g0.z + 0.10f * (gx0.z + gx1.z + gy0.z + gy1.z));
    }

    // Crisp glowing core halo around charges (scaled to current zoom level)
    float r2_norm = min_r2 / (vt.ry * vt.ry * 0.25f);
    if (r2_norm < 0.0055f) {
        float core = expf(-r2_norm / 0.00075f);
        float hr = (min_q >= 0.0f) ? 1.85f : 0.35f;
        float hg = (min_q >= 0.0f) ? 1.05f : 1.45f;
        float hb = (min_q >= 0.0f) ? 0.35f : 1.95f;
        hdr.x += hr * core;
        hdr.y += hg * core;
        hdr.z += hb * core;
    }

    float3 ldr = aces_tonemap(hdr);
    pbo_rgba[idx] = make_uchar4(to_u8_srgb(ldr.x), to_u8_srgb(ldr.y), to_u8_srgb(ldr.z), 255);
}

// ---------------------------------------------------------------------------
// Studio Presets & Application State
enum StudioPreset {
    PRESET_BINARY_DIPOLE   = 0,
    PRESET_QUADRUPOLE      = 1,
    PRESET_EXB_CAPACITOR   = 2,
    PRESET_CYCLOTRON       = 3,
    PRESET_RUTHERFORD      = 4,
    PRESET_VORTEX_128      = 5,
    PRESET_GALAXY_512      = 6,
    PRESET_STUDIO_COUNT    = 7
};

static const char* preset_title(int p)
{
    switch (p) {
        case PRESET_BINARY_DIPOLE: return "Binary Dipole";
        case PRESET_QUADRUPOLE:    return "Quadrupole Braid";
        case PRESET_EXB_CAPACITOR: return "ExB Hall Capacitor";
        case PRESET_CYCLOTRON:     return "Cyclotron Bottle";
        case PRESET_RUTHERFORD:    return "Rutherford Beam";
        case PRESET_VORTEX_128:    return "128 Plasma Vortex";
        case PRESET_GALAXY_512:    return "512 Galaxy Merger";
        default:                   return "Custom";
    }
}

static const char* mode_title(int m)
{
    switch (m) {
        case 0: return "1:Flux+V";
        case 1: return "2:LIC";
        case 2: return "3:3D Relief";
        default: return "4:Phase+U";
    }
}

struct UIButton {
    int id;
    float x0, y0, x1, y1;
    std::string label;
    bool active;
};

struct StudioApp {
    int   W = 1120, H = 820;          // GPU PBO internal resolution
    int   win_w = 1120, win_h = 820;  // Window client size
    float cam_x = 0.0f, cam_y = 0.0f;
    float cam_scale = 2.0f;           // world half-height

    int   mode = 0;                   // Default to Neon Flux Sparks + Potential!
    int   preset = PRESET_BINARY_DIPOLE;
    bool  paused = false;
    bool  vsync = true;
    bool  show_sparks = true;
    bool  show_arrows = false;
    bool  show_trails = true;
    bool  show_probe  = true;         // Live Oscilloscope + GPU cuFFT dock!
    bool  hann_window = true;         // Toggle Hann vs Rectangular window on live cuFFT
    bool  show_hud    = true;
    bool  bounce_walls = true;
    bool  running = true;
    bool  request_snapshot = false;

    float sim_speed = 1.0f;
    float next_q_mag = 1.0f;
    float Bz = 0.0f;                  // Out-of-plane magnetic field B_z
    float trap_k = 0.0f;
    float damping = 1.0f;
    float force_scale = 1.0f;
    float anim_phase = 0.0f;
    unsigned int frame_idx = 1;

    // Virtual Probe Antenna world coordinates + rolling 512-sample time series
    float probe_x = 0.0f, probe_y = 0.85f;
    float3 latest_probe = {0.0f, 0.0f, 0.0f};
    std::deque<float2> probe_hist;
    std::vector<float> spectrum_amp;
    int   peak_bin = 0;
    float peak_amp = 0.0f;

    std::vector<Charge>      h_charges;
    std::vector<ChargeState> h_state;
    std::vector<std::deque<float2>> trails;

    Charge*      d_charges = nullptr;
    Charge*      d_charges_next = nullptr;
    ChargeState* d_state = nullptr;
    ChargeState* d_state_dummy = nullptr;
    bool         dirty_upload = true;
    bool         clear_glow = true;

    // Mouse interaction state
    int   mouse_px = 0, mouse_py = 0;
    bool  dragging_spawn = false;
    bool  dragging_move  = false;
    bool  dragging_pan   = false;
    bool  dragging_probe = false;
    int   drag_idx = -1;
    float drag_q = 1.0f;
    bool  drag_pinned = false;
    float drag_x0 = 0.0f, drag_y0 = 0.0f;
    float drag_x1 = 0.0f, drag_y1 = 0.0f;
    int   pan_mx0 = 0, pan_my0 = 0;
    float pan_cx0 = 0.0f, pan_cy0 = 0.0f;

    std::vector<UIButton> buttons;

    double hud_fps = 0.0;
    double hud_cuda_ms = 0.0;
    char   gpu_name[128] = "CUDA GPU";
};

static ViewTransform get_view(const StudioApp& s)
{
    float aspect = (float)std::max(s.win_w, 1) / (float)std::max(s.win_h, 1);
    return { s.cam_x, s.cam_y, s.cam_scale * aspect, s.cam_scale };
}

static void screen_to_world(const StudioApp& s, int mx, int my, float& wx, float& wy)
{
    ViewTransform vt = get_view(s);
    int cw = std::max(s.win_w - 1, 1);
    int ch = std::max(s.win_h - 1, 1);
    wx = vt.cam_x - vt.rx + 2.0f * vt.rx * (float)mx / (float)cw;
    wy = vt.cam_y + vt.ry - 2.0f * vt.ry * (float)my / (float)ch;
}

static void world_to_ndc(const StudioApp& s, float wx, float wy, float& nx, float& ny)
{
    ViewTransform vt = get_view(s);
    nx = (wx - vt.cam_x) / vt.rx;
    ny = (wy - vt.cam_y) / vt.ry;
}

static void reset_trails(StudioApp& s)
{
    s.trails.clear();
    int n = std::min((int)s.h_charges.size(), TRAIL_MAX_CHARGES);
    s.trails.resize(n);
    for (int i = 0; i < n; i++) {
        s.trails[i].push_back(make_float2(s.h_charges[i].x, s.h_charges[i].y));
    }
}

static void sync_charges_from_gpu(StudioApp& s)
{
    int nc = (int)s.h_charges.size();
    if (nc > 0 && !s.dirty_upload) {
        CUDA_CHECK(cudaMemcpy(s.h_charges.data(), s.d_charges, nc * sizeof(Charge), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s.h_state.data(),   s.d_state,   nc * sizeof(ChargeState), cudaMemcpyDeviceToHost));
    }
}

static void load_studio_preset(StudioApp& s, int preset)
{
    s.h_charges.clear();
    s.h_state.clear();
    s.probe_hist.clear();
    s.dragging_spawn = s.dragging_move = s.dragging_pan = s.dragging_probe = false;
    s.cam_x = 0.0f; s.cam_y = 0.0f; s.cam_scale = 2.0f;
    s.bounce_walls = true;

    s.preset = ((preset % PRESET_STUDIO_COUNT) + PRESET_STUDIO_COUNT) % PRESET_STUDIO_COUNT;
    switch (s.preset) {
        case PRESET_BINARY_DIPOLE: {
            s.Bz = 0.0f;
            s.trap_k = 0.0f;
            s.damping = 1.0f;
            s.force_scale = 1.0f;
            float r = 0.58f;
            float d2 = (2.0f * r) * (2.0f * r) + 0.02f;
            float f = (2.0f * r) / (d2 * sqrtf(d2));
            float v = sqrtf(f * r);
            s.h_charges = { {-r, 0.0f, 1.0f}, {r, 0.0f, -1.0f} };
            s.h_state   = { {0.0f, v, 1.0f}, {0.0f, -v, 1.0f} };
            s.probe_x = 0.0f; s.probe_y = 1.05f;
            break;
        }
        case PRESET_QUADRUPOLE: {
            s.Bz = 0.0f;
            s.trap_k = 0.55f;
            s.damping = 0.9997f;
            s.force_scale = 0.55f;
            s.h_charges = {
                {-0.65f, -0.65f,  1.0f},
                { 0.65f, -0.65f, -1.0f},
                { 0.65f,  0.65f,  1.0f},
                {-0.65f,  0.65f, -1.0f}
            };
            s.h_state = {
                { 0.52f, -0.52f, 1.0f},
                { 0.52f,  0.52f, 1.0f},
                {-0.52f,  0.52f, 1.0f},
                {-0.52f, -0.52f, 1.0f}
            };
            s.probe_x = 0.0f; s.probe_y = 1.15f;
            break;
        }
        case PRESET_EXB_CAPACITOR: {
            // Parallel-plate capacitor WITH perpendicular Bz = 1.6 -> textbook E x B Hall cycloid drift!
            s.Bz = 1.60f;
            s.trap_k = 0.0f;
            s.damping = 1.0f;
            s.force_scale = 0.09f;
            const int per_plate = 17;
            for (int i = 0; i < per_plate; i++) {
                float x = -1.8f + 3.6f * (float)i / (per_plate - 1);
                s.h_charges.push_back({x,  0.90f,  0.50f});
                s.h_state.push_back({0.0f, 0.0f, 0.0f}); // pinned + plate
                s.h_charges.push_back({x, -0.90f, -0.50f});
                s.h_state.push_back({0.0f, 0.0f, 0.0f}); // pinned - plate
            }
            // Inject both + and - charges on the left: under E_y and B_z, BOTH signs drift +x!
            for (int i = 0; i < 8; i++) {
                float y = -0.52f + 1.04f * (float)i / 7.0f;
                float q = (i % 2 == 0) ? 1.0f : -1.0f;
                s.h_charges.push_back({-1.55f + 0.12f * (i % 3), y, q});
                s.h_state.push_back({0.15f, 0.0f, 1.0f});
            }
            s.probe_x = 0.25f; s.probe_y = 0.0f;
            break;
        }
        case PRESET_CYCLOTRON: {
            // Strong out-of-plane magnetic field Bz = 2.4 -> tight Larmor cyclotron orbits!
            s.Bz = 2.40f;
            s.trap_k = 0.08f;
            s.damping = 1.0f;
            s.force_scale = 0.05f;
            const int K = 18;
            for (int i = 0; i < K; i++) {
                float a = 6.2831853f * i / K;
                float rad = 0.45f + 0.55f * (i % 3) * 0.5f;
                float q = (i % 2 == 0) ? 1.0f : -1.0f;
                s.h_charges.push_back({rad * cosf(a), rad * sinf(a), q});
                s.h_state.push_back({-1.15f * sinf(a), 1.15f * cosf(a), 1.0f});
            }
            s.probe_x = 0.55f; s.probe_y = 0.55f;
            break;
        }
        case PRESET_RUTHERFORD: {
            // Heavy pinned +4.0 nucleus at origin + volley of fast +0.6 alpha particles scattering!
            s.Bz = 0.0f;
            s.trap_k = 0.0f;
            s.damping = 1.0f;
            s.force_scale = 0.28f;
            s.h_charges.push_back({0.0f, 0.0f, 4.0f});
            s.h_state.push_back({0.0f, 0.0f, 0.0f}); // pinned gold nucleus
            for (int i = 0; i < 18; i++) {
                float impact_b = -0.85f + 1.70f * (float)i / 17.0f;
                if (fabsf(impact_b) < 0.04f) impact_b += 0.05f;
                float x0 = -2.1f - 0.14f * (i % 4);
                s.h_charges.push_back({x0, impact_b, 0.65f});
                s.h_state.push_back({1.45f, 0.0f, 1.0f});
            }
            s.probe_x = -0.45f; s.probe_y = 0.45f;
            break;
        }
        case PRESET_VORTEX_128: {
            srand(42);
            s.Bz = 1.10f;
            s.trap_k = 0.75f;
            s.damping = 0.9985f;
            s.force_scale = 0.045f;
            for (int i = 0; i < 128; i++) {
                float x = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 1.35f;
                float y = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 1.35f;
                float q = (i % 2 == 0) ? 1.0f : -1.0f;
                s.h_charges.push_back({x, y, q});
                s.h_state.push_back({-0.65f * y, 0.65f * x, 1.0f});
            }
            s.probe_x = 0.6f; s.probe_y = 0.0f;
            break;
        }
        case PRESET_GALAXY_512: {
            srand(7);
            s.Bz = 0.65f;
            s.trap_k = 0.45f;
            s.damping = 0.9985f;
            s.force_scale = 0.015f;
            s.cam_scale = 2.4f;
            for (int g = 0; g < 2; g++) {
                float cx = (g == 0) ? -0.95f : 0.95f;
                float cy = (g == 0) ? -0.35f : 0.35f;
                float vx0 = (g == 0) ? 0.38f : -0.38f;
                float vy0 = (g == 0) ? 0.15f : -0.15f;
                float spin = (g == 0) ? 0.85f : -0.85f;
                for (int i = 0; i < 256; i++) {
                    float a = 6.2831853f * (float)rand() / RAND_MAX;
                    float r = 0.12f + 0.72f * sqrtf((float)rand() / RAND_MAX);
                    float dx = r * cosf(a), dy = r * sinf(a);
                    float q = (i % 2 == 0) ? 1.0f : -1.0f;
                    s.h_charges.push_back({cx + dx, cy + dy, q});
                    s.h_state.push_back({vx0 - spin * dy, vy0 + spin * dx, 1.0f});
                }
            }
            s.probe_x = 0.0f; s.probe_y = 0.0f;
            break;
        }
    }

    reset_trails(s);
    s.dirty_upload = true;
    s.clear_glow = true;
}

// ---------------------------------------------------------------------------
// Clickable Top Toolbar Layout & Action Dispatch
enum BtnId {
    BTN_M0 = 1, BTN_M1, BTN_M2, BTN_M3,
    BTN_PRESET, BTN_PLAY,
    BTN_BZ_DEC, BTN_BZ_ZERO, BTN_BZ_INC,
    BTN_SPARKS, BTN_ARROWS, BTN_TRAILS,
    BTN_PROBE, BTN_HANN,
    BTN_CLEAR, BTN_RESET
};

static void rebuild_toolbar(StudioApp& s)
{
    s.buttons.clear();
    float x = 10.0f, y0 = 6.0f, y1 = 32.0f, pad = 5.0f;
    auto add = [&](int id, const char* txt, float w, bool act) {
        s.buttons.push_back({id, x, y0, x + w, y1, txt, act});
        x += w + pad;
    };

    add(BTN_M0, "1:Flux+V",    68, s.mode == 0);
    add(BTN_M1, "2:LIC",       52, s.mode == 1);
    add(BTN_M2, "3:3D Relief", 82, s.mode == 2);
    add(BTN_M3, "4:Phase+U",   74, s.mode == 3);

    char pbuf[64];
    snprintf(pbuf, sizeof(pbuf), "P: %s", preset_title(s.preset));
    add(BTN_PRESET, pbuf, 146, false);

    add(BTN_PLAY, s.paused ? "Play" : "Pause", 52, s.paused);

    char bbuf[48];
    snprintf(bbuf, sizeof(bbuf), "Bz:%.1f", s.Bz);
    add(BTN_BZ_DEC,  "B-",  28, false);
    add(BTN_BZ_ZERO, bbuf,  56, fabsf(s.Bz) > 0.01f);
    add(BTN_BZ_INC,  "B+",  28, false);

    add(BTN_SPARKS, "Sparks[F]", 72, s.show_sparks);
    add(BTN_ARROWS, "Arrows[A]", 72, s.show_arrows);
    add(BTN_TRAILS, "Trails[T]", 70, s.show_trails);
    add(BTN_PROBE,  "cuFFT[Tab]",78, s.show_probe);
    add(BTN_HANN,   s.hann_window ? "Win:Hann[W]" : "Win:Rect[W]", 88, s.hann_window);
    add(BTN_CLEAR,  "Clear",     48, false);
    add(BTN_RESET,  "Reset",     48, false);
}

static bool handle_toolbar_click(StudioApp& s, int mx, int my)
{
    if (!s.show_hud || my > TOOLBAR_H) return false;
    for (const auto& b : s.buttons) {
        if (mx >= b.x0 && mx <= b.x1 && my >= b.y0 && my <= b.y1) {
            switch (b.id) {
                case BTN_M0: s.mode = 0; break;
                case BTN_M1: s.mode = 1; break;
                case BTN_M2: s.mode = 2; break;
                case BTN_M3: s.mode = 3; break;
                case BTN_PRESET: load_studio_preset(s, s.preset + 1); break;
                case BTN_PLAY:   s.paused = !s.paused; break;
                case BTN_BZ_DEC: s.Bz = fmaxf(s.Bz - 0.3f, -4.0f); break;
                case BTN_BZ_ZERO:s.Bz = 0.0f; break;
                case BTN_BZ_INC: s.Bz = fminf(s.Bz + 0.3f,  4.0f); break;
                case BTN_SPARKS: s.show_sparks = !s.show_sparks; s.clear_glow = true; break;
                case BTN_ARROWS: s.show_arrows = !s.show_arrows; break;
                case BTN_TRAILS: s.show_trails = !s.show_trails; if (s.show_trails) reset_trails(s); break;
                case BTN_PROBE:  s.show_probe  = !s.show_probe; break;
                case BTN_HANN:   s.hann_window = !s.hann_window; break;
                case BTN_CLEAR:
                    s.h_charges.clear(); s.h_state.clear(); s.trails.clear();
                    s.dirty_upload = true; s.clear_glow = true;
                    break;
                case BTN_RESET:  load_studio_preset(s, s.preset); break;
            }
            return true;
        }
    }
    return true; // swallow clicks inside the top toolbar strip
}

// ---------------------------------------------------------------------------
// Font, Overlays, Clickable Toolbar, and Live Oscilloscope + cuFFT Dock
static GLuint g_font_sm = 0;

static void init_studio_font(HDC hdc)
{
    HFONT font = CreateFontA(
        -13, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");
    HFONT old_f = (HFONT)SelectObject(hdc, font);
    g_font_sm = glGenLists(96);
    wglUseFontBitmapsA(hdc, 32, 96, g_font_sm);
    SelectObject(hdc, old_f);
    DeleteObject(font);
}

static void draw_text_px(float x, float y, const char* s)
{
    if (!g_font_sm || !s) return;
    glRasterPos2f(x, y);
    glPushAttrib(GL_LIST_BIT);
    glListBase(g_font_sm - 32);
    glCallLists((GLsizei)strlen(s), GL_UNSIGNED_BYTE, s);
    glPopAttrib();
}

static void draw_ndc_circle(float cx, float cy, float rx, float ry, int segs)
{
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < segs; i++) {
        float a = 6.2831853f * i / segs;
        glVertex2f(cx + rx * cosf(a), cy + ry * sinf(a));
    }
    glEnd();
}

static void save_ppm_studio(const char* path, const uchar4* rgba, int W, int H)
{
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Could not write %s\n", path); return; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::vector<unsigned char> row_rgb(W * 3);
    for (int y = H - 1; y >= 0; y--) {
        const uchar4* src = rgba + y * W;
        for (int x = 0; x < W; x++) {
            row_rgb[x * 3 + 0] = src[x].x;
            row_rgb[x * 3 + 1] = src[x].y;
            row_rgb[x * 3 + 2] = src[x].z;
        }
        fwrite(row_rgb.data(), 1, row_rgb.size(), f);
    }
    fclose(f);
    printf("Saved snapshot to %s\n", path);
}

static void draw_studio_overlays(StudioApp& app, const std::vector<float2>& h_arrows)
{
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);

    float aspect = (float)std::max(app.win_w, 1) / (float)std::max(app.win_h, 1);

    // 1. Optional 28x20 GPU-sampled vector arrows
    if (app.show_arrows && (int)h_arrows.size() == ARROW_GRID_X * ARROW_GRID_Y) {
        glLineWidth(1.25f);
        float cell_x = 2.0f / ARROW_GRID_X;
        float cell_y = 2.0f / ARROW_GRID_Y;
        float max_len = std::min(cell_x * aspect, cell_y) * 0.44f;
        glBegin(GL_LINES);
        for (int gy = 0; gy < ARROW_GRID_Y; gy++) {
            for (int gx = 0; gx < ARROW_GRID_X; gx++) {
                float2 e = h_arrows[gy * ARROW_GRID_X + gx];
                float mag = hypotf(e.x, e.y);
                if (mag < 1e-4f) continue;
                float ux = e.x / mag, uy = e.y / mag;
                float len = max_len * (0.42f + 0.58f * tanhf(0.32f * log1pf(mag)));
                float dx = (ux * len) / aspect;
                float dy = uy * len;
                float cx = -1.0f + (gx + 0.5f) * cell_x;
                float cy = -1.0f + (gy + 0.5f) * cell_y;
                float x0 = cx - 0.5f * dx, y0 = cy - 0.5f * dy;
                float x1 = cx + 0.5f * dx, y1 = cy + 0.5f * dy;
                float alpha = 0.28f + 0.55f * tanhf(0.40f * log1pf(mag));

                glColor4f(0.95f, 0.98f, 1.0f, alpha);
                glVertex2f(x0, y0); glVertex2f(x1, y1);
                float px = -dy * 0.22f / aspect, py = dx * aspect * 0.22f;
                glVertex2f(x1, y1); glVertex2f(x1 - 0.30f * dx + px, y1 - 0.30f * dy + py);
                glVertex2f(x1, y1); glVertex2f(x1 - 0.30f * dx - px, y1 - 0.30f * dy - py);
            }
        }
        glEnd();
    }

    // 2. Glowing charge motion trails
    if (app.show_trails && !app.trails.empty()) {
        glLineWidth(2.0f);
        int nt = std::min((int)app.trails.size(), (int)app.h_charges.size());
        for (int i = 0; i < nt; i++) {
            const auto& tr = app.trails[i];
            if (tr.size() < 2) continue;
            bool pos = app.h_charges[i].q >= 0.0f;
            glBegin(GL_LINE_STRIP);
            int m = (int)tr.size();
            for (int k = 0; k < m; k++) {
                float a = (float)(k + 1) / (float)m;
                a = a * a * 0.70f;
                if (pos) glColor4f(1.0f, 0.75f, 0.32f, a);
                else     glColor4f(0.32f, 0.92f, 1.0f, a);
                float nx, ny;
                world_to_ndc(app, tr[k].x, tr[k].y, nx, ny);
                glVertex2f(nx, ny);
            }
            glEnd();
        }
    }

    // 3. Charge +/- crosshairs & pinned rings
    if ((int)app.h_charges.size() <= 160) {
        glLineWidth(1.6f);
        for (int i = 0; i < (int)app.h_charges.size(); i++) {
            const Charge& c = app.h_charges[i];
            float nx, ny;
            world_to_ndc(app, c.x, c.y, nx, ny);
            float sy = 0.011f * (0.75f + 0.22f * fminf(fabsf(c.q), 4.0f));
            float sx = sy / aspect;
            bool pinned = (i < (int)app.h_state.size() && app.h_state[i].inv_mass <= 0.0f);

            glColor4f(0.06f, 0.07f, 0.11f, 0.92f);
            glBegin(GL_LINES);
            glVertex2f(nx - sx, ny); glVertex2f(nx + sx, ny);
            if (c.q >= 0.0f) {
                glVertex2f(nx, ny - sy); glVertex2f(nx, ny + sy);
            }
            glEnd();

            if (pinned) {
                glColor4f(1.0f, 1.0f, 1.0f, 0.85f);
                draw_ndc_circle(nx, ny, sx * 1.85f, sy * 1.85f, 18);
            }
        }
    }

    // 4. Virtual Probe Antenna crosshair on canvas
    if (app.show_probe) {
        float px, py;
        world_to_ndc(app, app.probe_x, app.probe_y, px, py);
        float ry = 0.022f, rx = ry / aspect;
        glLineWidth(1.8f);
        glColor4f(0.35f, 1.0f, 0.65f, 0.92f);
        draw_ndc_circle(px, py, rx, ry, 24);
        draw_ndc_circle(px, py, rx * 0.35f, ry * 0.35f, 14);
        glBegin(GL_LINES);
        glVertex2f(px - rx * 1.45f, py); glVertex2f(px - rx * 0.55f, py);
        glVertex2f(px + rx * 0.55f, py); glVertex2f(px + rx * 1.45f, py);
        glVertex2f(px, py - ry * 1.45f); glVertex2f(px, py - ry * 0.55f);
        glVertex2f(px, py + ry * 0.55f); glVertex2f(px, py + ry * 1.45f);
        glEnd();
    }

    // 5. Slingshot preview arrow
    if (app.dragging_spawn) {
        float x0, y0, x1, y1;
        world_to_ndc(app, app.drag_x0, app.drag_y0, x0, y0);
        world_to_ndc(app, app.drag_x1, app.drag_y1, x1, y1);
        glLineWidth(2.2f);
        if (app.drag_q >= 0.0f) glColor4f(1.0f, 0.78f, 0.35f, 0.95f);
        else                    glColor4f(0.38f, 0.95f, 1.0f, 0.95f);
        draw_ndc_circle(x0, y0, 0.022f / aspect, 0.022f, 24);
        if (!app.drag_pinned && hypotf((x1 - x0) * aspect, y1 - y0) > 0.02f) {
            glBegin(GL_LINES);
            glVertex2f(x0, y0); glVertex2f(x1, y1);
            glEnd();
        }
    }

    // ---- Switch to pixel-space ortho for Toolbar, Status Card, & cuFFT Dock ----
    if (app.show_hud) {
        rebuild_toolbar(app);

        glMatrixMode(GL_PROJECTION);
        glPushMatrix();
        glLoadIdentity();
        glOrtho(0.0, (double)app.win_w, (double)app.win_h, 0.0, -1.0, 1.0);
        glMatrixMode(GL_MODELVIEW);
        glPushMatrix();
        glLoadIdentity();

        // Top toolbar background strip
        glColor4f(0.03f, 0.05f, 0.09f, 0.86f);
        glBegin(GL_QUADS);
        glVertex2f(0.0f, 0.0f); glVertex2f((float)app.win_w, 0.0f);
        glVertex2f((float)app.win_w, (float)TOOLBAR_H); glVertex2f(0.0f, (float)TOOLBAR_H);
        glEnd();
        glColor4f(0.28f, 0.55f, 0.88f, 0.45f);
        glBegin(GL_LINES);
        glVertex2f(0.0f, (float)TOOLBAR_H); glVertex2f((float)app.win_w, (float)TOOLBAR_H);
        glEnd();

        // Clickable buttons
        for (const auto& b : app.buttons) {
            bool hover = (app.mouse_px >= b.x0 && app.mouse_px <= b.x1 &&
                          app.mouse_py >= b.y0 && app.mouse_py <= b.y1);
            if (b.active)      glColor4f(0.16f, 0.44f, 0.78f, hover ? 0.95f : 0.85f);
            else if (hover)    glColor4f(0.18f, 0.25f, 0.36f, 0.90f);
            else               glColor4f(0.09f, 0.12f, 0.19f, 0.80f);

            glBegin(GL_QUADS);
            glVertex2f(b.x0, b.y0); glVertex2f(b.x1, b.y0);
            glVertex2f(b.x1, b.y1); glVertex2f(b.x0, b.y1);
            glEnd();

            glColor4f(b.active ? 0.55f : 0.28f, b.active ? 0.85f : 0.42f, 1.0f, 0.65f);
            glBegin(GL_LINE_LOOP);
            glVertex2f(b.x0, b.y0); glVertex2f(b.x1, b.y0);
            glVertex2f(b.x1, b.y1); glVertex2f(b.x0, b.y1);
            glEnd();

            glColor4f(0.95f, 0.98f, 1.0f, 0.98f);
            draw_text_px(b.x0 + 6.0f, b.y0 + 17.0f, b.label.c_str());
        }

        // Compact telemetry card (top-left below toolbar)
        float cx0 = 12.0f, cy0 = TOOLBAR_H + 10.0f, cx1 = 540.0f, cy1 = cy0 + 74.0f;
        glColor4f(0.03f, 0.05f, 0.09f, 0.76f);
        glBegin(GL_QUADS);
        glVertex2f(cx0, cy0); glVertex2f(cx1, cy0);
        glVertex2f(cx1, cy1); glVertex2f(cx0, cy1);
        glEnd();
        glColor4f(0.30f, 0.60f, 0.92f, 0.40f);
        glBegin(GL_LINE_LOOP);
        glVertex2f(cx0, cy0); glVertex2f(cx1, cy0);
        glVertex2f(cx1, cy1); glVertex2f(cx0, cy1);
        glEnd();

        char s1[180], s2[180], s3[180];
        snprintf(s1, sizeof(s1), "%s | %.1f FPS | CUDA %.2f ms | Charges: %zu | Zoom: %.2fx",
                 app.gpu_name, app.hud_fps, app.hud_cuda_ms, app.h_charges.size(), 2.0f / app.cam_scale);
        snprintf(s2, sizeof(s2), "Next |q|: %.2f [Q/E] | Speed: %.2fx [[/]] | B_z: %+.2f [-/=] | 0: Reset Cam",
                 app.next_q_mag, app.sim_speed, app.Bz);
        snprintf(s3, sizeof(s3), "L/R Drag: Slingshot +q/-q | Shift+Drag: Move | Alt+Click: Probe | MDrag: Pan | Wheel: Zoom");

        glColor4f(0.95f, 0.98f, 1.0f, 0.96f); draw_text_px(cx0 + 10.0f, cy0 + 19.0f, s1);
        glColor4f(0.72f, 0.92f, 1.0f, 0.94f); draw_text_px(cx0 + 10.0f, cy0 + 39.0f, s2);
        glColor4f(0.68f, 0.76f, 0.86f, 0.88f); draw_text_px(cx0 + 10.0f, cy0 + 59.0f, s3);

        // ---- Live Probe Oscilloscope + GPU cuFFT Spectrum Dock (bottom-right) ----
        if (app.show_probe) {
            float dw = 400.0f, dh = 210.0f;
            float dx0 = (float)app.win_w - dw - 14.0f;
            float dy0 = (float)app.win_h - dh - 14.0f;
            float dx1 = dx0 + dw, dy1 = dy0 + dh;

            glColor4f(0.03f, 0.05f, 0.09f, 0.84f);
            glBegin(GL_QUADS);
            glVertex2f(dx0, dy0); glVertex2f(dx1, dy0);
            glVertex2f(dx1, dy1); glVertex2f(dx0, dy1);
            glEnd();
            glColor4f(0.32f, 0.95f, 0.65f, 0.50f);
            glBegin(GL_LINE_LOOP);
            glVertex2f(dx0, dy0); glVertex2f(dx1, dy0);
            glVertex2f(dx1, dy1); glVertex2f(dx0, dy1);
            glEnd();

            char phdr[160];
            snprintf(phdr, sizeof(phdr), "Probe (%.2f, %.2f) | Ex:%+.2f Ey:%+.2f V:%+.2f",
                     app.probe_x, app.probe_y,
                     app.latest_probe.x, app.latest_probe.y, app.latest_probe.z);
            glColor4f(0.45f, 1.0f, 0.72f, 0.96f);
            draw_text_px(dx0 + 10.0f, dy0 + 17.0f, phdr);

            // Oscilloscope box (time-domain Ex in amber, Ey in cyan)
            float ox0 = dx0 + 10.0f, oy0 = dy0 + 25.0f, ox1 = dx1 - 10.0f, oy1 = dy0 + 102.0f;
            float oym = 0.5f * (oy0 + oy1);
            glColor4f(0.18f, 0.24f, 0.32f, 0.55f);
            glBegin(GL_LINES);
            glVertex2f(ox0, oym); glVertex2f(ox1, oym);
            glEnd();

            if (app.probe_hist.size() >= 2) {
                float max_e = 0.25f;
                for (const auto& p : app.probe_hist) {
                    max_e = fmaxf(max_e, fmaxf(fabsf(p.x), fabsf(p.y)));
                }
                int n = (int)app.probe_hist.size();
                glLineWidth(1.5f);
                // Ex(t) amber
                glColor4f(1.0f, 0.76f, 0.30f, 0.95f);
                glBegin(GL_LINE_STRIP);
                for (int i = 0; i < n; i++) {
                    float tx = ox0 + (ox1 - ox0) * (float)i / (float)(FFT_N - 1);
                    float ty = oym - (app.probe_hist[i].x / max_e) * (0.44f * (oy1 - oy0));
                    glVertex2f(tx, ty);
                }
                glEnd();
                // Ey(t) cyan
                glColor4f(0.32f, 0.90f, 1.0f, 0.95f);
                glBegin(GL_LINE_STRIP);
                for (int i = 0; i < n; i++) {
                    float tx = ox0 + (ox1 - ox0) * (float)i / (float)(FFT_N - 1);
                    float ty = oym - (app.probe_hist[i].y / max_e) * (0.44f * (oy1 - oy0));
                    glVertex2f(tx, ty);
                }
                glEnd();
            }

            // Live GPU cuFFT Magnitude Spectrum bars
            char fhdr[160];
            snprintf(fhdr, sizeof(fhdr), "Live GPU cuFFT (N=%d, %s) | Peak bin k=%d (%.3f)",
                     FFT_N, app.hann_window ? "Hann" : "Rect - leakage!",
                     app.peak_bin, app.peak_amp);
            glColor4f(0.88f, 0.93f, 1.0f, 0.94f);
            draw_text_px(dx0 + 10.0f, dy0 + 118.0f, fhdr);

            float sx0 = dx0 + 10.0f, sy0 = dy0 + 126.0f, sx1 = dx1 - 10.0f, sy1 = dy1 - 10.0f;
            glColor4f(0.18f, 0.24f, 0.32f, 0.60f);
            glBegin(GL_LINE_LOOP);
            glVertex2f(sx0, sy0); glVertex2f(sx1, sy0);
            glVertex2f(sx1, sy1); glVertex2f(sx0, sy1);
            glEnd();

            const int SHOW_BINS = 80;
            if ((int)app.spectrum_amp.size() >= SHOW_BINS) {
                float s_max = 0.02f;
                for (int k = 1; k < SHOW_BINS; k++) s_max = fmaxf(s_max, app.spectrum_amp[k]);

                float bw = (sx1 - sx0) / (float)SHOW_BINS;
                glBegin(GL_QUADS);
                for (int k = 1; k < SHOW_BINS; k++) {
                    float h_norm = fminf(app.spectrum_amp[k] / s_max, 1.0f);
                    float bx0 = sx0 + k * bw;
                    float bx1 = bx0 + fmaxf(bw - 1.0f, 1.0f);
                    float by0 = sy1 - h_norm * (sy1 - sy0 - 4.0f);
                    if (k == app.peak_bin) glColor4f(1.0f, 0.80f, 0.32f, 0.96f);
                    else                   glColor4f(0.32f, 0.82f, 1.0f, 0.80f);
                    glVertex2f(bx0, by0); glVertex2f(bx1, by0);
                    glVertex2f(bx1, sy1); glVertex2f(bx0, sy1);
                }
                glEnd();
            }
        }

        glPopMatrix();
        glMatrixMode(GL_PROJECTION);
        glPopMatrix();
        glMatrixMode(GL_MODELVIEW);
    }

    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_BLEND);
}

// ---------------------------------------------------------------------------
// Win32 Event Loop
static StudioApp* g_studio = nullptr;

static int find_charge_near(const StudioApp& s, float wx, float wy)
{
    int best = -1;
    float max_r = 0.06f * s.cam_scale;
    float best_d2 = max_r * max_r;
    for (int i = 0; i < (int)s.h_charges.size(); i++) {
        float dx = s.h_charges[i].x - wx;
        float dy = s.h_charges[i].y - wy;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    return best;
}

static void spawn_slingshot_charge(StudioApp& s)
{
    if ((int)s.h_charges.size() >= MAX_STUDIO_CHARGES) return;
    sync_charges_from_gpu(s);
    float vx = s.drag_pinned ? 0.0f : (s.drag_x1 - s.drag_x0) * 1.9f;
    float vy = s.drag_pinned ? 0.0f : (s.drag_y1 - s.drag_y0) * 1.9f;
    if (hypotf(vx, vy) < 0.04f * s.cam_scale) { vx = 0.0f; vy = 0.0f; }

    s.h_charges.push_back({s.drag_x0, s.drag_y0, s.drag_q});
    s.h_state.push_back({vx, vy, s.drag_pinned ? 0.0f : 1.0f});
    if ((int)s.trails.size() < TRAIL_MAX_CHARGES) {
        std::deque<float2> tr;
        tr.push_back(make_float2(s.drag_x0, s.drag_y0));
        s.trails.push_back(std::move(tr));
    }
    s.dirty_upload = true;
}

static LRESULT CALLBACK StudioWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    StudioApp* s = g_studio;
    switch (msg) {
        case WM_CLOSE:
        case WM_DESTROY:
            if (s) s->running = false;
            PostQuitMessage(0);
            return 0;
        case WM_SIZE:
            if (s) {
                s->win_w = std::max((int)LOWORD(lp), 1);
                s->win_h = std::max((int)HIWORD(lp), 1);
                s->clear_glow = true;
            }
            return 0;
        case WM_MOUSEWHEEL:
            if (s) {
                // Cursor-centered smooth camera zoom!
                POINT pt = { GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
                ScreenToClient(hwnd, &pt);
                float wx_before, wy_before;
                screen_to_world(*s, pt.x, pt.y, wx_before, wy_before);

                int delta = GET_WHEEL_DELTA_WPARAM(wp);
                float factor = (delta > 0) ? 0.86f : (1.0f / 0.86f);
                s->cam_scale = fminf(fmaxf(s->cam_scale * factor, 0.35f), 8.0f);

                float wx_after, wy_after;
                screen_to_world(*s, pt.x, pt.y, wx_after, wy_after);
                s->cam_x += (wx_before - wx_after);
                s->cam_y += (wy_before - wy_after);
                s->clear_glow = true;
            }
            return 0;
        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
            if (s) {
                int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
                s->mouse_px = mx; s->mouse_py = my;
                if (msg == WM_LBUTTONDOWN && handle_toolbar_click(*s, mx, my)) return 0;

                float wx, wy;
                screen_to_world(*s, mx, my, wx, wy);
                bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
                bool ctrl  = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
                bool alt   = (GetKeyState(VK_MENU) & 0x8000) != 0;

                if (msg == WM_MBUTTONDOWN || (msg == WM_RBUTTONDOWN && shift)) {
                    s->dragging_pan = true;
                    s->pan_mx0 = mx; s->pan_my0 = my;
                    s->pan_cx0 = s->cam_x; s->pan_cy0 = s->cam_y;
                    SetCapture(hwnd);
                } else if (alt) {
                    s->dragging_probe = true;
                    s->probe_x = wx; s->probe_y = wy;
                    s->probe_hist.clear();
                    SetCapture(hwnd);
                } else if (msg == WM_LBUTTONDOWN && shift) {
                    sync_charges_from_gpu(*s);
                    int idx = find_charge_near(*s, wx, wy);
                    if (idx >= 0) {
                        s->dragging_move = true;
                        s->drag_idx = idx;
                        SetCapture(hwnd);
                    }
                } else {
                    s->dragging_spawn = true;
                    s->drag_q = (msg == WM_LBUTTONDOWN) ? s->next_q_mag : -s->next_q_mag;
                    s->drag_pinned = ctrl;
                    s->drag_x0 = s->drag_x1 = wx;
                    s->drag_y0 = s->drag_y1 = wy;
                    SetCapture(hwnd);
                }
            }
            return 0;
        case WM_MOUSEMOVE:
            if (s) {
                int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
                s->mouse_px = mx; s->mouse_py = my;
                float wx, wy;
                screen_to_world(*s, mx, my, wx, wy);

                if (s->dragging_pan) {
                    ViewTransform vt = get_view(*s);
                    float dx = (float)(mx - s->pan_mx0) / (float)std::max(s->win_w - 1, 1) * (2.0f * vt.rx);
                    float dy = (float)(my - s->pan_my0) / (float)std::max(s->win_h - 1, 1) * (2.0f * vt.ry);
                    s->cam_x = s->pan_cx0 - dx;
                    s->cam_y = s->pan_cy0 + dy;
                    s->clear_glow = true;
                } else if (s->dragging_probe) {
                    s->probe_x = wx; s->probe_y = wy;
                } else if (s->dragging_spawn) {
                    s->drag_x1 = wx; s->drag_y1 = wy;
                } else if (s->dragging_move && s->drag_idx >= 0 && s->drag_idx < (int)s->h_charges.size()) {
                    sync_charges_from_gpu(*s);
                    s->h_charges[s->drag_idx].x = wx;
                    s->h_charges[s->drag_idx].y = wy;
                    s->h_state[s->drag_idx].vx = 0.0f;
                    s->h_state[s->drag_idx].vy = 0.0f;
                    s->dirty_upload = true;
                }
            }
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_MBUTTONUP:
            if (s) {
                if (s->dragging_spawn) {
                    screen_to_world(*s, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), s->drag_x1, s->drag_y1);
                    s->dragging_spawn = false;
                    ReleaseCapture();
                    spawn_slingshot_charge(*s);
                } else if (s->dragging_move || s->dragging_pan || s->dragging_probe) {
                    s->dragging_move = s->dragging_pan = s->dragging_probe = false;
                    s->drag_idx = -1;
                    ReleaseCapture();
                }
            }
            return 0;
        case WM_SYSKEYDOWN:
            if (wp == VK_MENU) return 0; // prevent Alt key from freezing loop in Win32 menu focus
            break;
        case WM_KEYDOWN:
            if (!s) break;
            switch (wp) {
                case VK_ESCAPE: s->running = false; PostQuitMessage(0); break;
                case VK_SPACE:  s->paused = !s->paused; break;
                case VK_TAB:    s->show_probe = !s->show_probe; break;
                case '1':       s->mode = 0; break;
                case '2':       s->mode = 1; break;
                case '3':       s->mode = 2; break;
                case '4':       s->mode = 3; break;
                case 'F':       s->show_sparks = !s->show_sparks; s->clear_glow = true; break;
                case 'A':       s->show_arrows = !s->show_arrows; break;
                case 'T':       s->show_trails = !s->show_trails; if (s->show_trails) reset_trails(*s); break;
                case 'W':       s->hann_window = !s->hann_window; break;
                case 'H':       s->show_hud = !s->show_hud; break;
                case 'S':       s->request_snapshot = true; break;
                case 'P':       load_studio_preset(*s, s->preset + 1); break;
                case 'R':       load_studio_preset(*s, s->preset); break;
                case '0':       s->cam_x = 0.0f; s->cam_y = 0.0f; s->cam_scale = 2.0f; s->clear_glow = true; break;
                case 'Q':       s->next_q_mag = fmaxf(s->next_q_mag - 0.25f, 0.25f); break;
                case 'E':       s->next_q_mag = fminf(s->next_q_mag + 0.25f, 4.0f);  break;
                case VK_OEM_MINUS: s->Bz = fmaxf(s->Bz - 0.25f, -4.0f); break; // '-'
                case VK_OEM_PLUS:  s->Bz = fminf(s->Bz + 0.25f,  4.0f); break; // '='
                case VK_OEM_4:  s->sim_speed = fmaxf(s->sim_speed * 0.75f, 0.125f); break; // '['
                case VK_OEM_6:  s->sim_speed = fminf(s->sim_speed * 1.33f, 4.0f);   break; // ']'
                case 'C':
                    s->h_charges.clear(); s->h_state.clear(); s->trails.clear();
                    s->dirty_upload = true; s->clear_glow = true;
                    break;
                case 'V':
                    s->vsync = !s->vsync;
                    if (p_wglSwapIntervalEXT) p_wglSwapIntervalEXT(s->vsync ? 1 : 0);
                    break;
            }
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

static bool load_gl_ext_studio()
{
    p_glGenBuffers       = (PFNGLGENBUFFERSPROC)wglGetProcAddress("glGenBuffers");
    p_glDeleteBuffers    = (PFNGLDELETEBUFFERSPROC)wglGetProcAddress("glDeleteBuffers");
    p_glBindBuffer       = (PFNGLBINDBUFFERPROC)wglGetProcAddress("glBindBuffer");
    p_glBufferData       = (PFNGLBUFFERDATAPROC)wglGetProcAddress("glBufferData");
    p_wglSwapIntervalEXT = (PFNWGLSWAPINTERVALEXTPROC)wglGetProcAddress("wglSwapIntervalEXT");
    return p_glGenBuffers && p_glDeleteBuffers && p_glBindBuffer && p_glBufferData;
}

int main(int argc, char** argv)
{
    StudioApp app;
    g_studio = &app;
    int bench_frames = 0;
    int start_preset = PRESET_BINARY_DIPOLE;
    int pos_arg = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--preset") && i + 1 < argc) start_preset = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) app.mode = std::min(std::max(atoi(argv[++i]), 0), 3);
        else if (!strcmp(argv[i], "--bench-frames") && i + 1 < argc) bench_frames = atoi(argv[++i]);
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            int val = atoi(argv[i]);
            if (pos_arg == 0) { app.W = app.win_w = val; app.H = app.win_h = (val * 3) / 4; pos_arg++; }
            else              { app.H = app.win_h = val; pos_arg++; }
        }
    }

    if (bench_frames > 0) app.vsync = false;
    load_studio_preset(app, start_preset);

    // ---- Win32 + WGL setup ------------------------------------------------
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = StudioWndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_CROSS);
    wc.lpszClassName = "EmFieldStudioClass";
    RegisterClassA(&wc);

    DWORD style = WS_OVERLAPPEDWINDOW;
    RECT rc = {0, 0, app.win_w, app.win_h};
    AdjustWindowRect(&rc, style, FALSE);

    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, "EM Field & Plasma Studio (CUDA-OpenGL + Live cuFFT)",
        style | (bench_frames > 0 ? 0 : WS_VISIBLE),
        CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd) { fprintf(stderr, "Failed to create Win32 window\n"); return 1; }

    HDC hdc = GetDC(hwnd);
    PIXELFORMATDESCRIPTOR pfd = {};
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 32;
    SetPixelFormat(hdc, ChoosePixelFormat(hdc, &pfd), &pfd);

    HGLRC hglrc = wglCreateContext(hdc);
    wglMakeCurrent(hdc, hglrc);

    if (!load_gl_ext_studio()) {
        fprintf(stderr, "OpenGL PBO extensions unavailable\n");
        return 1;
    }
    if (p_wglSwapIntervalEXT) p_wglSwapIntervalEXT(app.vsync ? 1 : 0);
    init_studio_font(hdc);

    printf("GL Renderer : %s (%s)\n",
           (const char*)glGetString(GL_RENDERER),
           (const char*)glGetString(GL_VENDOR));

    unsigned int gl_dev_count = 0;
    int gl_devs[4] = {};
    CUDA_CHECK(cudaGLGetDevices(&gl_dev_count, gl_devs, 4, cudaGLDeviceListAll));
    if (gl_dev_count == 0) {
        fprintf(stderr, "No CUDA device backs the current OpenGL context\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(gl_devs[0]));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, gl_devs[0]));
    snprintf(app.gpu_name, sizeof(app.gpu_name), "%s", prop.name);
    printf("CUDA Device : %s (%d SMs), Studio Buffer: %dx%d, Preset: %s, Mode: %s\n",
           prop.name, prop.multiProcessorCount, app.W, app.H,
           preset_title(app.preset), mode_title(app.mode));

    // ---- OpenGL PBO + Texture + CUDA Interop Registration -----------------
    GLuint pbo = 0, tex = 0;
    p_glGenBuffers(1, &pbo);
    p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    p_glBufferData(GL_PIXEL_UNPACK_BUFFER, (GLsizeiptr_t)app.W * app.H * 4, nullptr, GL_STREAM_DRAW);
    p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, app.W, app.H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    cudaGraphicsResource* cuda_pbo = nullptr;
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cuda_pbo, pbo, cudaGraphicsMapFlagsWriteDiscard));

    // ---- GPU Buffers + Live 512-point cuFFT Plan --------------------------
    size_t n_pix = (size_t)app.W * app.H;
    float4* d_field   = nullptr;
    float4* d_glow    = nullptr;
    float4* d_tracers = nullptr;
    float2* d_arrows  = nullptr;
    float3* d_probe   = nullptr;
    float*  d_fft_in  = nullptr;
    cufftComplex* d_fft_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_field,            n_pix * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_glow,             n_pix * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_tracers,          NUM_TRACERS * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_arrows,           ARROW_GRID_X * ARROW_GRID_Y * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_probe,            sizeof(float3)));
    CUDA_CHECK(cudaMalloc(&d_fft_in,           FFT_N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fft_out,          (FFT_N / 2 + 1) * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMalloc(&app.d_charges,      MAX_STUDIO_CHARGES * sizeof(Charge)));
    CUDA_CHECK(cudaMalloc(&app.d_charges_next, MAX_STUDIO_CHARGES * sizeof(Charge)));
    CUDA_CHECK(cudaMalloc(&app.d_state,        MAX_STUDIO_CHARGES * sizeof(ChargeState)));

    CUDA_CHECK(cudaMemset(d_glow,    0, n_pix * sizeof(float4)));
    CUDA_CHECK(cudaMemset(d_tracers, 0, NUM_TRACERS * sizeof(float4)));

    cufftHandle fft_plan;
    CUFFT_CHECK(cufftPlan1d(&fft_plan, FFT_N, CUFFT_R2C, 1));

    std::vector<float2> h_arrows(ARROW_GRID_X * ARROW_GRID_Y);
    std::vector<float>  h_fft_in(FFT_N, 0.0f);
    std::vector<cufftComplex> h_fft_out(FFT_N / 2 + 1);
    app.spectrum_amp.assign(FFT_N / 2, 0.0f);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    dim3 block(16, 16);
    dim3 grid((app.W + 15) / 16, (app.H + 15) / 16);
    dim3 a_block(8, 8);
    dim3 a_grid((ARROW_GRID_X + 7) / 8, (ARROW_GRID_Y + 7) / 8);

    auto t_fps0 = std::chrono::high_resolution_clock::now();
    auto t_bench0 = t_fps0;
    int frames_since_hud = 0, total_frames = 0;
    double cuda_ms_acc = 0.0, total_cuda_ms = 0.0;

    // ---- Main Studio Loop -------------------------------------------------
    while (app.running) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
        }
        if (!app.running) break;

        int nc = (int)app.h_charges.size();
        if (app.dirty_upload && nc > 0) {
            CUDA_CHECK(cudaMemcpy(app.d_charges, app.h_charges.data(), nc * sizeof(Charge), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(app.d_state,   app.h_state.data(),   nc * sizeof(ChargeState), cudaMemcpyHostToDevice));
            app.dirty_upload = false;
        }
        if (app.clear_glow) {
            CUDA_CHECK(cudaMemset(d_glow, 0, n_pix * sizeof(float4)));
            app.clear_glow = false;
        }

        ViewTransform vt = get_view(app);
        if (!app.paused) {
            app.anim_phase += 0.16f;
            app.frame_idx++;
        }

        uchar4* d_rgba = nullptr;
        size_t mapped_bytes = 0;
        CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_pbo, 0));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_rgba, &mapped_bytes, cuda_pbo));

        CUDA_CHECK(cudaEventRecord(ev0));

        // 1. Symplectic Boris Pusher physics substeps
        if (!app.paused && nc > 0) {
            int p_blocks = (nc + 127) / 128;
            float dt = 0.006f * app.sim_speed;
            float bx = 0.96f * vt.rx, by = 0.96f * vt.ry;
            for (int sub = 0; sub < 2; sub++) {
                boris_step_kernel<<<p_blocks, 128>>>(
                    app.d_charges, app.d_charges_next, app.d_state, nc, dt,
                    bx, by, app.trap_k, app.damping, app.force_scale, app.Bz, app.bounce_walls);
                std::swap(app.d_charges, app.d_charges_next);
            }
        }

        // 2. Shared-memory tiled 2D EM field solve across current camera view
        compute_field_view_kernel<<<grid, block>>>(d_field, app.W, app.H, vt, app.d_charges, nc);

        // 3. HDR phosphor decay + 16,384 GPU flux sparks
        if (app.show_sparks) {
            int g_blocks = (int)((n_pix + 255) / 256);
            decay_glow_kernel<<<g_blocks, 256>>>(d_glow, (int)n_pix, app.paused ? 0.96f : 0.90f);
            if (!app.paused && nc > 0) {
                step_tracers_kernel<<<NUM_TRACERS / 256, 256>>>(
                    d_tracers, NUM_TRACERS, d_field, d_glow,
                    app.W, app.H, vt, app.d_charges, nc, app.frame_idx, true);
            }
        }

        // 4. Studio shader + ACES tonemapping directly into OpenGL PBO
        render_studio_pbo_kernel<<<grid, block>>>(
            d_rgba, d_field, d_glow, app.W, app.H, vt, app.mode, app.anim_phase, app.show_sparks);

        // 5. Optional vector arrows + Virtual Probe Antenna + Live GPU cuFFT!
        if (app.show_arrows) {
            sample_arrows_studio_kernel<<<a_grid, a_block>>>(d_field, app.W, app.H, d_arrows, ARROW_GRID_X, ARROW_GRID_Y);
        }
        if (app.show_probe) {
            sample_probe_kernel<<<1, 1>>>(app.d_charges, nc, app.probe_x, app.probe_y, d_probe);
        }

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float frame_cuda_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&frame_cuda_ms, ev0, ev1));

        // Update rolling probe history & execute live GPU cuFFT!
        if (app.show_probe) {
            CUDA_CHECK(cudaMemcpy(&app.latest_probe, d_probe, sizeof(float3), cudaMemcpyDeviceToHost));
            if (!app.paused) {
                app.probe_hist.push_back(make_float2(app.latest_probe.x, app.latest_probe.y));
                if ((int)app.probe_hist.size() > FFT_N) app.probe_hist.pop_front();
            }

            int n_hist = (int)app.probe_hist.size();
            if (n_hist >= 32) {
                // Remove DC mean and apply Hann or Rectangular window before cuFFT
                float mean_x = 0.0f;
                for (int i = 0; i < n_hist; i++) mean_x += app.probe_hist[i].x;
                mean_x /= (float)n_hist;

                std::fill(h_fft_in.begin(), h_fft_in.end(), 0.0f);
                float win_gain = 1.0f;
                if (app.hann_window) win_gain = 2.0f; // coherent gain compensation for Hann
                for (int i = 0; i < n_hist; i++) {
                    float w = app.hann_window
                        ? (0.5f * (1.0f - cosf(6.2831853f * (float)i / (float)std::max(n_hist - 1, 1))))
                        : 1.0f;
                    h_fft_in[FFT_N - n_hist + i] = (app.probe_hist[i].x - mean_x) * w;
                }

                CUDA_CHECK(cudaMemcpy(d_fft_in, h_fft_in.data(), FFT_N * sizeof(float), cudaMemcpyHostToDevice));
                CUFFT_CHECK(cufftExecR2C(fft_plan, d_fft_in, d_fft_out));
                CUDA_CHECK(cudaMemcpy(h_fft_out.data(), d_fft_out, (FFT_N / 2 + 1) * sizeof(cufftComplex), cudaMemcpyDeviceToHost));

                app.peak_bin = 1;
                app.peak_amp = 0.0f;
                for (int k = 1; k < FFT_N / 2; k++) {
                    float amp = (2.0f * win_gain * hypotf(h_fft_out[k].x, h_fft_out[k].y)) / (float)n_hist;
                    app.spectrum_amp[k] = amp;
                    if (k < 80 && amp > app.peak_amp) {
                        app.peak_amp = amp;
                        app.peak_bin = k;
                    }
                }
            }
        }

        cuda_ms_acc += frame_cuda_ms;
        total_cuda_ms += frame_cuda_ms;

        if (app.request_snapshot) {
            std::vector<uchar4> h_img(n_pix);
            CUDA_CHECK(cudaMemcpy(h_img.data(), d_rgba, n_pix * 4, cudaMemcpyDeviceToHost));
            save_ppm_studio("out/studio_capture.ppm", h_img.data(), app.W, app.H);
            app.request_snapshot = false;
        }

        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_pbo, 0));

        // Tiny readbacks for trails/markers/arrows
        if (nc > 0 && nc <= 160) {
            CUDA_CHECK(cudaMemcpy(app.h_charges.data(), app.d_charges, nc * sizeof(Charge), cudaMemcpyDeviceToHost));
            if (app.show_trails && !app.paused) {
                int nt = std::min(nc, TRAIL_MAX_CHARGES);
                if ((int)app.trails.size() < nt) app.trails.resize(nt);
                for (int i = 0; i < nt; i++) {
                    app.trails[i].push_back(make_float2(app.h_charges[i].x, app.h_charges[i].y));
                    if ((int)app.trails[i].size() > TRAIL_LEN) app.trails[i].pop_front();
                }
            }
        }
        if (app.show_arrows) {
            CUDA_CHECK(cudaMemcpy(h_arrows.data(), d_arrows, h_arrows.size() * sizeof(float2), cudaMemcpyDeviceToHost));
        }

        // Render OpenGL fullscreen quad + Studio HUD/Oscilloscope/cuFFT Dock
        glViewport(0, 0, app.win_w, app.win_h);
        glEnable(GL_TEXTURE_2D);
        glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
        glBindTexture(GL_TEXTURE_2D, tex);
        p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, app.W, app.H, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        p_glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

        glBegin(GL_QUADS);
        glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, -1.0f);
        glTexCoord2f(1.0f, 0.0f); glVertex2f( 1.0f, -1.0f);
        glTexCoord2f(1.0f, 1.0f); glVertex2f( 1.0f,  1.0f);
        glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f,  1.0f);
        glEnd();

        draw_studio_overlays(app, h_arrows);
        SwapBuffers(hdc);

        frames_since_hud++;
        total_frames++;

        auto now = std::chrono::high_resolution_clock::now();
        double elapsed_s = std::chrono::duration<double>(now - t_fps0).count();
        if (elapsed_s >= 0.25) {
            app.hud_fps = frames_since_hud / elapsed_s;
            app.hud_cuda_ms = cuda_ms_acc / frames_since_hud;
            char title[256];
            snprintf(title, sizeof(title),
                     "EM Field & Plasma Studio | %dx%d | %s | %d charges | Bz=%+.2f | %.1f FPS | CUDA %.2f ms",
                     app.win_w, app.win_h, preset_title(app.preset), nc, app.Bz, app.hud_fps, app.hud_cuda_ms);
            SetWindowTextA(hwnd, title);
            t_fps0 = now;
            frames_since_hud = 0;
            cuda_ms_acc = 0.0;
        }

        if (bench_frames > 0 && total_frames >= bench_frames) break;
    }

    if (bench_frames > 0) {
        double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_bench0).count();
        printf("Studio bench: %d frames in %.1f ms (%.1f FPS), mean CUDA %.3f ms, cuFFT peak bin=%d (amp=%.4f)\n",
               total_frames, total_ms, 1000.0 * total_frames / total_ms,
               total_cuda_ms / total_frames, app.peak_bin, app.peak_amp);
    }

    // ---- Cleanup ----------------------------------------------------------
    CUFFT_CHECK(cufftDestroy(fft_plan));
    CUDA_CHECK(cudaGraphicsUnregisterResource(cuda_pbo));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_field));
    CUDA_CHECK(cudaFree(d_glow));
    CUDA_CHECK(cudaFree(d_tracers));
    CUDA_CHECK(cudaFree(d_arrows));
    CUDA_CHECK(cudaFree(d_probe));
    CUDA_CHECK(cudaFree(d_fft_in));
    CUDA_CHECK(cudaFree(d_fft_out));
    CUDA_CHECK(cudaFree(app.d_charges));
    CUDA_CHECK(cudaFree(app.d_charges_next));
    CUDA_CHECK(cudaFree(app.d_state));

    if (g_font_sm) glDeleteLists(g_font_sm, 96);
    glDeleteTextures(1, &tex);
    p_glDeleteBuffers(1, &pbo);
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(hglrc);
    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}
