// field_studio.cu — Full Studio Workbench: CUDA-OpenGL EM Field & Magnetized Plasma + Live cuFFT.
//
// Zero external dependencies beyond Windows SDK + CUDA Toolkit:
//   nvcc -O3 -arch=sm_75 -o field_studio.exe src\field_studio.cu -lcufft -lopengl32 -luser32 -lgdi32
//
// Architecture & Front-End:
//   - Zero-overlap Full Studio Workbench:
//       * Docked Left Control Rail (scrollable, rounded dark-glass cards, Segmented Tool Modes,
//         2x2 Render Shader selector, 4 draggable Physics Sliders, and 1-click 7-Preset list)
//       * Docked Bottom Telemetry Strip (Selected-Charge / Probe Inspector, Dual-Channel
//         Oscilloscope with graticule, and Live 512-pt GPU cuFFT Spectrum Analyser)
//       * Dedicated Simulation Viewport clipped via glViewport + glScissor (UI never covers
//         the physics canvas, and trails/markers never bleed onto UI panels)
//   - Smart Context Mouse + Explicit Tool Modes:
//       * Hovering any charge or the green Probe Antenna highlights it and switches the cursor;
//         Left-drag moves it directly, Right-click deletes (or pins) a charge
//       * Clicking/dragging empty space slingshots +q (Left) or -q (Right) with a live velocity
//         vector arrow, speed badge, and ghost charge preview
//       * Explicit tool palette: Spawn (+/-), Grab/Edit, Pin Fixed, Move Probe, Pan View
//   - High-DPI crisp typography: Segoe UI Semibold for centered UI controls + Consolas for live numbers
//
// CLI / headless verification:
//   field_studio.exe [W H] [--preset 0..6] [--mode 0..3] [--bench-frames F]
//                    [--ui-snapshot out\workbench.ppm]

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

#define TILE_CHARGES       256
#define MAX_STUDIO_CHARGES 4096
#define NUM_TRACERS        16384
#define ARROW_GRID_X       28
#define ARROW_GRID_Y       20
#define TRAIL_MAX_CHARGES  96
#define TRAIL_LEN          64
#define FFT_N              512

#define RAIL_W             284
#define BOTTOM_H           188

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
    float rx, ry; // world half-width and half-height (aspect-corrected to simulation viewport)
};

struct ViewportRect {
    int x, y;     // top-left in Win32 client pixel coords
    int w, h;
    int gl_y;     // bottom-left Y for OpenGL glViewport / glScissor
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
        float ax = fx * st.inv_mass;
        float ay = fy * st.inv_mass;

        float vmx = st.vx + 0.5f * ax * dt;
        float vmy = st.vy + 0.5f * ay * dt;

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
        if (emag < 1e-4f || (f.w < 0.0f && fabsf(f.w) < sink_r2)) {
            respawn = true;
        } else {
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
                float life = fminf(tr.z * 0.14f, 1.0f) * fminf((140.0f - tr.z) * 0.05f, 1.0f);
                float tv = tanhf(0.35f * f.z);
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
        float lic = compute_bilinear_lic(field, W, H, col, row, anim_phase);
        float te = tanhf(0.30f * log1pf(emag * 1.5f));
        float3 inf = inferno_hdr(te);
        float tv = tanhf(0.35f * v);
        inf.x += 0.10f * fmaxf(tv, 0.0f);
        inf.z += 0.18f * fmaxf(-tv, 0.0f);

        float shade = 0.22f + 1.25f * lic;
        hdr = make_float3(inf.x * shade, inf.y * shade, inf.z * shade);
    } else if (mode == 2) {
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

        float diff1 = fmaxf(nx * (-0.52f) + ny * 0.58f + nz * 0.62f, 0.0f);
        float diff2 = fmaxf(nx * 0.60f + ny * (-0.45f) + nz * 0.66f, 0.0f);
        float spec = powf(fmaxf(nx * (-0.30f) + ny * 0.34f + nz * 0.89f, 0.0f), 28.0f);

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
// Presets, Tool Modes, Interactive Widgets, & Application State
enum StudioPreset {
    PRESET_BINARY_DIPOLE = 0,
    PRESET_QUADRUPOLE    = 1,
    PRESET_EXB_CAPACITOR = 2,
    PRESET_CYCLOTRON     = 3,
    PRESET_RUTHERFORD    = 4,
    PRESET_VORTEX_128    = 5,
    PRESET_GALAXY_512    = 6,
    PRESET_STUDIO_COUNT  = 7
};

enum ToolMode {
    TOOL_SPAWN = 0,   // Smart context: hover grabs charge/probe; empty space slingshots +q/-q
    TOOL_GRAB  = 1,   // Move/select charges; Right-click toggles Pin
    TOOL_PIN   = 2,   // Place pinned fixed electrodes (+q Left, -q Right)
    TOOL_PROBE = 3,   // Place / drag Virtual Probe Antenna
    TOOL_PAN   = 4    // Drag to pan camera
};

static const char* preset_title(int p)
{
    switch (p) {
        case PRESET_BINARY_DIPOLE: return "Binary Orbiting Dipole";
        case PRESET_QUADRUPOLE:    return "Quadrupole Braid";
        case PRESET_EXB_CAPACITOR: return "E x B Hall Capacitor";
        case PRESET_CYCLOTRON:     return "Cyclotron Mag Bottle";
        case PRESET_RUTHERFORD:    return "Rutherford Alpha Beam";
        case PRESET_VORTEX_128:    return "128 Magnetized Vortex";
        case PRESET_GALAXY_512:    return "512 Galaxy Merger";
        default:                   return "Custom Sandbox";
    }
}

static const char* tool_hint(int t)
{
    switch (t) {
        case TOOL_SPAWN: return "Empty: L/R slingshot | Hover: grab";
        case TOOL_GRAB:  return "L-drag moves charge | R-click pins";
        case TOOL_PIN:   return "L/R click places fixed +/- electrode";
        case TOOL_PROBE: return "L-drag moves live cuFFT antenna";
        default:         return "L-drag pans view | Wheel zooms";
    }
}

enum BtnStyle {
    STYLE_NORMAL  = 0,
    STYLE_PRIMARY = 1, // Play/Pause accent
    STYLE_AMBER   = 2, // Warm active accent
    STYLE_EMERALD = 3, // Probe / cuFFT accent
    STYLE_DANGER  = 4, // Delete / Clear
    STYLE_LIST    = 5  // Left-aligned preset list item
};

struct UIButton {
    int   id;
    float x0, y0, x1, y1;
    std::string label;
    bool  active;
    int   style;
    bool  in_rail; // true = scrolled & clipped inside left rail
};

enum SliderId {
    SLD_Q_MAG = 1,
    SLD_BZ    = 2,
    SLD_SPEED = 3,
    SLD_DAMP  = 4
};

struct UISlider {
    int   id;
    float x0, y0, x1, y1; // track bounding box (in window coords, already scroll-adjusted)
    const char* title;
    float val, vmin, vmax, vdef;
    bool  bipolar;
    char  val_str[32];
};

struct StudioApp {
    int   W = 1024, H = 720;          // GPU PBO internal resolution
    int   win_w = 1280, win_h = 860;  // Client window size
    float cam_x = 0.0f, cam_y = 0.0f;
    float cam_scale = 2.0f;

    int   tool = TOOL_SPAWN;
    int   mode = 0;
    int   preset = PRESET_BINARY_DIPOLE;
    bool  paused = false;
    bool  vsync = true;
    bool  show_sparks = true;
    bool  show_arrows = false;
    bool  show_trails = true;
    bool  show_grid   = false;
    bool  show_probe  = true;         // Docked bottom Oscilloscope + cuFFT strip
    bool  hann_window = true;
    bool  show_hud    = true;         // Full workbench panels (H toggles cinema fullscreen canvas)
    bool  show_help   = false;        // '?' / F1 modal controls reference
    bool  bounce_walls = true;
    bool  running = true;
    bool  request_snapshot = false;
    bool  request_ui_snapshot = false;
    std::string ui_snapshot_path = "out/studio_workbench.ppm";

    float sim_speed = 1.0f;
    float next_q_mag = 1.0f;
    float Bz = 0.0f;
    float trap_k = 0.0f;
    float damping = 1.0f;             // 1.0 = lossless, 0.98 = heavy damping
    float force_scale = 1.0f;
    float anim_phase = 0.0f;
    unsigned int frame_idx = 1;

    // Virtual Probe Antenna
    float  probe_x = 0.0f, probe_y = 0.85f;
    float3 latest_probe = {0.0f, 0.0f, 0.0f};
    std::deque<float2> probe_hist;
    std::vector<float> spectrum_amp;
    int    peak_bin = 0;
    float  peak_amp = 0.0f;

    std::vector<Charge>      h_charges;
    std::vector<ChargeState> h_state;
    std::vector<std::deque<float2>> trails;

    Charge*      d_charges = nullptr;
    Charge*      d_charges_next = nullptr;
    ChargeState* d_state = nullptr;
    bool         dirty_upload = true;
    bool         clear_glow = true;

    // Smart Context Hover, Selection & Drag State
    int   mouse_px = 0, mouse_py = 0;
    float cursor_wx = 0.0f, cursor_wy = 0.0f;
    bool  mouse_in_vp = false;
    int   hover_charge = -1;
    bool  hover_probe  = false;
    int   selected_charge = -1;

    float rail_scroll = 0.0f;
    float rail_content_h = 840.0f;
    float sec_y_tool = 0.0f, sec_y_hint = 0.0f;
    float sec_y_view = 0.0f, sec_y_phys = 0.0f, sec_y_presets = 0.0f;
    int   active_slider = 0;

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
    std::vector<UISlider> sliders;

    double hud_fps = 0.0;
    double hud_cuda_ms = 0.0;
    std::string toast_msg;
    int    toast_frames = 0;
    char   gpu_name[128] = "CUDA GPU";
};

// ---------------------------------------------------------------------------
// Docked Viewport Math (Zero UI Overlap!)
static ViewportRect get_sim_viewport(const StudioApp& s)
{
    int left = s.show_hud ? RAIL_W : 0;
    int bot  = (s.show_hud && s.show_probe) ? BOTTOM_H : 0;
    int w    = std::max(s.win_w - left, 64);
    int h    = std::max(s.win_h - bot,  64);
    return { left, 0, w, h, bot };
}

static bool point_in_sim_viewport(const StudioApp& s, int mx, int my)
{
    ViewportRect vp = get_sim_viewport(s);
    return (mx >= vp.x && mx < vp.x + vp.w && my >= vp.y && my < vp.y + vp.h);
}

static ViewTransform get_view(const StudioApp& s)
{
    ViewportRect vp = get_sim_viewport(s);
    float aspect = (float)std::max(vp.w, 1) / (float)std::max(vp.h, 1);
    return { s.cam_x, s.cam_y, s.cam_scale * aspect, s.cam_scale };
}

static void screen_to_world(const StudioApp& s, int mx, int my, float& wx, float& wy)
{
    ViewportRect vp = get_sim_viewport(s);
    ViewTransform vt = get_view(s);
    float lx = (float)(mx - vp.x);
    float ly = (float)(my - vp.y);
    wx = vt.cam_x - vt.rx + 2.0f * vt.rx * lx / (float)std::max(vp.w - 1, 1);
    wy = vt.cam_y + vt.ry - 2.0f * vt.ry * ly / (float)std::max(vp.h - 1, 1);
}

static void world_to_screen(const StudioApp& s, float wx, float wy, float& sx, float& sy)
{
    ViewportRect vp = get_sim_viewport(s);
    ViewTransform vt = get_view(s);
    sx = (float)vp.x + ((wx - (vt.cam_x - vt.rx)) / (2.0f * vt.rx)) * (float)(vp.w - 1);
    sy = (float)vp.y + (((vt.cam_y + vt.ry) - wy) / (2.0f * vt.ry)) * (float)(vp.h - 1);
}

static void world_to_ndc(const StudioApp& s, float wx, float wy, float& nx, float& ny)
{
    ViewTransform vt = get_view(s);
    nx = (wx - vt.cam_x) / vt.rx;
    ny = (wy - vt.cam_y) / vt.ry;
}

static void show_toast(StudioApp& s, const char* msg)
{
    s.toast_msg = msg;
    s.toast_frames = 150;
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

static void delete_charge_at(StudioApp& s, int idx)
{
    if (idx < 0 || idx >= (int)s.h_charges.size()) return;
    sync_charges_from_gpu(s);
    s.h_charges.erase(s.h_charges.begin() + idx);
    s.h_state.erase(s.h_state.begin() + idx);
    if (idx < (int)s.trails.size()) s.trails.erase(s.trails.begin() + idx);
    if (s.selected_charge == idx) s.selected_charge = -1;
    else if (s.selected_charge > idx) s.selected_charge--;
    s.hover_charge = -1;
    s.dirty_upload = true;
    s.clear_glow = true;
}

static void load_studio_preset(StudioApp& s, int preset)
{
    s.h_charges.clear();
    s.h_state.clear();
    s.probe_hist.clear();
    s.dragging_spawn = s.dragging_move = s.dragging_pan = s.dragging_probe = false;
    s.selected_charge = -1;
    s.hover_charge = -1;
    s.cam_x = 0.0f; s.cam_y = 0.0f; s.cam_scale = 2.0f;
    s.bounce_walls = true;

    s.preset = ((preset % PRESET_STUDIO_COUNT) + PRESET_STUDIO_COUNT) % PRESET_STUDIO_COUNT;
    switch (s.preset) {
        case PRESET_BINARY_DIPOLE: {
            s.Bz = 0.0f; s.trap_k = 0.0f; s.damping = 1.0f; s.force_scale = 1.0f;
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
            s.Bz = 0.0f; s.trap_k = 0.55f; s.damping = 0.9997f; s.force_scale = 0.55f;
            s.h_charges = {
                {-0.65f, -0.65f,  1.0f}, { 0.65f, -0.65f, -1.0f},
                { 0.65f,  0.65f,  1.0f}, {-0.65f,  0.65f, -1.0f}
            };
            s.h_state = {
                { 0.52f, -0.52f, 1.0f}, { 0.52f,  0.52f, 1.0f},
                {-0.52f,  0.52f, 1.0f}, {-0.52f, -0.52f, 1.0f}
            };
            s.probe_x = 0.0f; s.probe_y = 1.15f;
            break;
        }
        case PRESET_EXB_CAPACITOR: {
            s.Bz = 1.60f; s.trap_k = 0.0f; s.damping = 1.0f; s.force_scale = 0.09f;
            const int per_plate = 17;
            for (int i = 0; i < per_plate; i++) {
                float x = -1.8f + 3.6f * (float)i / (per_plate - 1);
                s.h_charges.push_back({x,  0.90f,  0.50f}); s.h_state.push_back({0, 0, 0.0f});
                s.h_charges.push_back({x, -0.90f, -0.50f}); s.h_state.push_back({0, 0, 0.0f});
            }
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
            s.Bz = 2.40f; s.trap_k = 0.08f; s.damping = 1.0f; s.force_scale = 0.05f;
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
            s.Bz = 0.0f; s.trap_k = 0.0f; s.damping = 1.0f; s.force_scale = 0.28f;
            s.h_charges.push_back({0.0f, 0.0f, 4.0f});
            s.h_state.push_back({0.0f, 0.0f, 0.0f});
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
            s.Bz = 1.10f; s.trap_k = 0.75f; s.damping = 0.9985f; s.force_scale = 0.045f;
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
            s.Bz = 0.65f; s.trap_k = 0.45f; s.damping = 0.9985f; s.force_scale = 0.015f;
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
            s.probe_x = 0.0f; s.probe_y = 0.95f;
            break;
        }
    }

    reset_trails(s);
    s.dirty_upload = true;
    s.clear_glow = true;
}

// ---------------------------------------------------------------------------
// Modern Typography (Segoe UI Semibold + Consolas) & Rounded OpenGL Primitives
struct BitmapFont {
    GLuint base = 0;
    int    widths[96] = {};
    int    height = 14;
};

static BitmapFont g_font_ui;
static BitmapFont g_font_mono;

static void build_win_font(HDC hdc, BitmapFont& out, const char* face, int h_px, int weight)
{
    HFONT font = CreateFontA(
        -h_px, 0, 0, 0, weight, FALSE, FALSE, FALSE,
        ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, face);
    if (!font) {
        font = CreateFontA(-h_px, 0, 0, 0, weight, FALSE, FALSE, FALSE,
                           ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                           ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");
    }
    HFONT old_f = (HFONT)SelectObject(hdc, font);
    out.base = glGenLists(96);
    out.height = h_px;
    wglUseFontBitmapsA(hdc, 32, 96, out.base);
    for (int i = 0; i < 96; i++) {
        char ch = (char)(32 + i);
        SIZE sz = {8, h_px};
        GetTextExtentPoint32A(hdc, &ch, 1, &sz);
        out.widths[i] = (int)sz.cx;
    }
    SelectObject(hdc, old_f);
    DeleteObject(font);
}

static void init_studio_fonts(HDC hdc)
{
    build_win_font(hdc, g_font_ui,   "Segoe UI", 14, FW_SEMIBOLD);
    build_win_font(hdc, g_font_mono, "Consolas", 13, FW_SEMIBOLD);
}

static int measure_text(const BitmapFont& f, const char* s)
{
    if (!s) return 0;
    int w = 0;
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        if (*p >= 32 && *p < 128) w += f.widths[*p - 32];
    }
    return w;
}

static void draw_text_font(const BitmapFont& f, float x, float y, const char* s,
                           int win_w, int win_h)
{
    if (!f.base || !s || !*s) return;
    // Guard glRasterPos2f so offscreen scrolled items never fail silently or wrap
    if (x < -2.0f || y < 4.0f || x >= (float)(win_w - 4) || y >= (float)(win_h + 4)) return;
    glRasterPos2f(floorf(x), floorf(y));
    glPushAttrib(GL_LIST_BIT);
    glListBase(f.base - 32);
    glCallLists((GLsizei)strlen(s), GL_UNSIGNED_BYTE, s);
    glPopAttrib();
}

static void draw_text_centered(const BitmapFont& f, float x0, float y0, float x1, float y1,
                               const char* s, int win_w, int win_h)
{
    int tw = measure_text(f, s);
    float tx = 0.5f * (x0 + x1) - 0.5f * (float)tw;
    float ty = 0.5f * (y0 + y1) + 0.34f * (float)f.height;
    draw_text_font(f, tx, ty, s, win_w, win_h);
}

static void emit_rounded_vertices(float x0, float y0, float x1, float y1, float r)
{
    r = fminf(r, 0.5f * fminf(x1 - x0, y1 - y0));
    const int SEG = 4;
    const float PI_HALF = 1.5707963f;
    // Top-left, top-right, bottom-right, bottom-left in screen pixel ortho (Y down)
    struct Corner { float cx, cy, a0; } corners[4] = {
        { x0 + r, y0 + r, 3.14159265f },
        { x1 - r, y0 + r, 4.71238898f },
        { x1 - r, y1 - r, 0.0f        },
        { x0 + r, y1 - r, 1.57079633f }
    };
    for (int c = 0; c < 4; c++) {
        for (int s = 0; s <= SEG; s++) {
            float a = corners[c].a0 + PI_HALF * ((float)s / (float)SEG);
            glVertex2f(corners[c].cx + r * cosf(a), corners[c].cy + r * sinf(a));
        }
    }
}

static void draw_rounded_fill(float x0, float y0, float x1, float y1, float r,
                              float cr, float cg, float cb, float ca)
{
    glColor4f(cr, cg, cb, ca);
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(0.5f * (x0 + x1), 0.5f * (y0 + y1));
    emit_rounded_vertices(x0, y0, x1, y1, r);
    // Close fan back to first vertex of top-left corner (angle = pi -> x0, y0+r)
    float rr = fminf(r, 0.5f * fminf(x1 - x0, y1 - y0));
    glVertex2f(x0, y0 + rr);
    glEnd();
}

static void draw_rounded_stroke(float x0, float y0, float x1, float y1, float r, float lw,
                                float cr, float cg, float cb, float ca)
{
    glLineWidth(lw);
    glColor4f(cr, cg, cb, ca);
    glBegin(GL_LINE_LOOP);
    emit_rounded_vertices(x0, y0, x1, y1, r);
    glEnd();
}

static void draw_px_disc(float cx, float cy, float r, int segs,
                         float cr, float cg, float cb, float ca)
{
    glColor4f(cr, cg, cb, ca);
    glBegin(GL_TRIANGLE_FAN);
    glVertex2f(cx, cy);
    for (int i = 0; i <= segs; i++) {
        float a = 6.2831853f * (float)i / (float)segs;
        glVertex2f(cx + r * cosf(a), cy + r * sinf(a));
    }
    glEnd();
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

// ---------------------------------------------------------------------------
// Workbench Button & Slider Layout + Dispatch
enum WidgetId {
    BTN_PLAY = 1, BTN_RESET, BTN_CLEAR, BTN_SNAP, BTN_HELP,
    BTN_TOOL_SPAWN, BTN_TOOL_GRAB, BTN_TOOL_PIN, BTN_TOOL_PROBE, BTN_TOOL_PAN, BTN_CAM_FIT,
    BTN_M0, BTN_M1, BTN_M2, BTN_M3,
    BTN_SPARKS, BTN_TRAILS, BTN_ARROWS, BTN_GRID,
    BTN_BZ_ZERO, BTN_WALLS, BTN_VSYNC,
    BTN_PRESET_BASE = 100, // 100..106
    // Bottom dock buttons (in_rail = false)
    BTN_DOCK_TOGGLE = 200,
    BTN_HANN_WIN    = 201,
    BTN_RECT_WIN    = 202,
    BTN_SCOPE_CLR   = 203,
    BTN_SEL_PIN     = 204,
    BTN_SEL_FLIP    = 205,
    BTN_SEL_DEL     = 206
};

static void rebuild_workbench_ui(StudioApp& s)
{
    s.buttons.clear();
    s.sliders.clear();
    if (!s.show_hud) return;

    const float pad = 12.0f;
    const float w_full = RAIL_W - 2.0f * pad; // 260 px
    const float w_half = (w_full - 6.0f) * 0.5f;
    const float w_third = (w_full - 12.0f) / 3.0f;

    float y = 46.0f - s.rail_scroll;

    auto add_rail_btn = [&](int id, float x0, float y0, float w, float h,
                            const char* lbl, bool act, int style = STYLE_NORMAL) {
        s.buttons.push_back({id, x0, y0, x0 + w, y0 + h, lbl, act, style, true});
    };

    // Fixed header [?] help button (not scrolled)
    s.buttons.push_back({BTN_HELP, RAIL_W - 36.0f, 10.0f, RAIL_W - 12.0f, 32.0f, "?", s.show_help, STYLE_NORMAL, false});

    // 1. Transport controls
    add_rail_btn(BTN_PLAY,  pad, y, w_half + 16.0f, 30.0f,
                 s.paused ? "PLAY  [Space]" : "PAUSE [Space]", !s.paused,
                 s.paused ? STYLE_AMBER : STYLE_PRIMARY);
    add_rail_btn(BTN_RESET, pad + w_half + 22.0f, y, w_half - 16.0f, 30.0f, "Reset [R]", false);
    y += 35.0f;
    add_rail_btn(BTN_CLEAR, pad, y, w_half, 26.0f, "Clear All [C]", false, STYLE_DANGER);
    add_rail_btn(BTN_SNAP,  pad + w_half + 6.0f, y, w_half, 26.0f, "Save PPM [S]", false);
    y += 38.0f;

    // 2. Tool Mode Palette
    s.sec_y_tool = y + 13.0f;
    y += 20.0f;
    add_rail_btn(BTN_TOOL_SPAWN, pad, y, w_half, 27.0f, "+/- Slingshot", s.tool == TOOL_SPAWN, STYLE_PRIMARY);
    add_rail_btn(BTN_TOOL_GRAB,  pad + w_half + 6.0f, y, w_half, 27.0f, "Grab / Edit", s.tool == TOOL_GRAB, STYLE_PRIMARY);
    y += 31.0f;
    add_rail_btn(BTN_TOOL_PIN,   pad, y, w_half, 27.0f, "Pin Electrode", s.tool == TOOL_PIN, STYLE_AMBER);
    add_rail_btn(BTN_TOOL_PROBE, pad + w_half + 6.0f, y, w_half, 27.0f, "Place Probe", s.tool == TOOL_PROBE, STYLE_EMERALD);
    y += 31.0f;
    add_rail_btn(BTN_TOOL_PAN,   pad, y, w_half, 26.0f, "Pan Camera", s.tool == TOOL_PAN, STYLE_NORMAL);
    add_rail_btn(BTN_CAM_FIT,    pad + w_half + 6.0f, y, w_half, 26.0f, "Reset View [0]", false, STYLE_NORMAL);
    s.sec_y_hint = y + 42.0f;
    y += 52.0f;

    // 3. Render Shader 2x2 + Layer Toggles
    s.sec_y_view = y + 13.0f;
    y += 20.0f;
    add_rail_btn(BTN_M0, pad, y, w_half, 27.0f, "1  Flux + V",  s.mode == 0, STYLE_PRIMARY);
    add_rail_btn(BTN_M1, pad + w_half + 6.0f, y, w_half, 27.0f, "2  Flow LIC", s.mode == 1, STYLE_PRIMARY);
    y += 31.0f;
    add_rail_btn(BTN_M2, pad, y, w_half, 27.0f, "3  3D Relief", s.mode == 2, STYLE_PRIMARY);
    add_rail_btn(BTN_M3, pad + w_half + 6.0f, y, w_half, 27.0f, "4  Phase + U", s.mode == 3, STYLE_PRIMARY);
    y += 32.0f;
    add_rail_btn(BTN_SPARKS, pad, y, w_third, 25.0f, "Sparks", s.show_sparks);
    add_rail_btn(BTN_TRAILS, pad + w_third + 6.0f, y, w_third, 25.0f, "Trails", s.show_trails);
    add_rail_btn(BTN_ARROWS, pad + 2.0f * (w_third + 6.0f), y, w_third, 25.0f, "Arrows", s.show_arrows);
    y += 35.0f;

    // 4. Interactive Physics Sliders
    s.sec_y_phys = y + 13.0f;
    y += 20.0f;
    auto add_slider = [&](int id, const char* title, float val, float vmin, float vmax,
                          float vdef, bool bipolar, const char* fmt, float right_trim = 0.0f) {
        UISlider sl = {};
        sl.id = id;
        sl.x0 = pad;
        sl.x1 = pad + w_full - right_trim;
        sl.y0 = y + 17.0f;
        sl.y1 = y + 31.0f;
        sl.title = title;
        sl.val = val; sl.vmin = vmin; sl.vmax = vmax; sl.vdef = vdef;
        sl.bipolar = bipolar;
        snprintf(sl.val_str, sizeof(sl.val_str), fmt, val);
        s.sliders.push_back(sl);
        y += 37.0f;
    };

    add_slider(SLD_Q_MAG, "Spawn Charge |q|", s.next_q_mag, 0.25f, 4.00f, 1.00f, false, "%.2f");
    add_rail_btn(BTN_BZ_ZERO, pad + w_full - 32.0f, y + 11.0f, 32.0f, 22.0f, "0", fabsf(s.Bz) < 0.01f);
    add_slider(SLD_BZ,    "Mag Field B_z",    s.Bz,        -4.00f, 4.00f, 0.00f, true,  "%+.2f", 38.0f);
    add_slider(SLD_SPEED, "Sim Speed",        s.sim_speed,  0.10f, 3.00f, 1.00f, false, "%.2fx");
    float drag_pct = (1.0f - s.damping) * 1000.0f;
    add_slider(SLD_DAMP,  "Plasma Drag",      drag_pct,     0.00f, 15.0f, 0.00f, false, "%.1f");

    add_rail_btn(BTN_WALLS, pad, y + 2.0f, w_third + 14.0f, 25.0f,
                 s.bounce_walls ? "Walls: ON" : "Walls: OFF", s.bounce_walls);
    add_rail_btn(BTN_GRID,  pad + w_third + 20.0f, y + 2.0f, w_third - 6.0f, 25.0f, "Grid [G]", s.show_grid);
    add_rail_btn(BTN_VSYNC, pad + 2.0f * w_third + 20.0f, y + 2.0f, w_third - 8.0f, 25.0f, "VSync", s.vsync);
    y += 36.0f;

    // 5. Direct 1-Click Scene Presets List
    s.sec_y_presets = y + 13.0f;
    y += 20.0f;
    for (int p = 0; p < PRESET_STUDIO_COUNT; p++) {
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "%d.  %s", p + 1, preset_title(p));
        add_rail_btn(BTN_PRESET_BASE + p, pad, y, w_full, 25.0f, lbl, s.preset == p, STYLE_LIST);
        y += 28.5f;
    }

    s.rail_content_h = (y + s.rail_scroll) + 14.0f;
    float max_scroll = fmaxf(0.0f, s.rail_content_h - (float)s.win_h);
    if (s.rail_scroll > max_scroll) s.rail_scroll = max_scroll;

    // ---- Bottom Telemetry & cuFFT Strip Controls (not scrolled) ----
    if (s.show_probe) {
        float by0 = (float)(s.win_h - BOTTOM_H);
        float rx0 = (float)RAIL_W;
        float avail_w = (float)(s.win_w - RAIL_W);
        float card1_w = 246.0f;
        float rem_w   = fmaxf(avail_w - card1_w - 36.0f, 320.0f);
        float scope_w = floorf(rem_w * 0.48f);
        float fft_x0  = rx0 + 12.0f + card1_w + 10.0f + scope_w + 10.0f;
        float fft_x1  = (float)s.win_w - 12.0f;

        // Oscilloscope [Clear] + Dock [Hide]
        float scope_x1 = rx0 + 12.0f + card1_w + 10.0f + scope_w;
        s.buttons.push_back({BTN_SCOPE_CLR, scope_x1 - 56.0f, by0 + 11.0f, scope_x1 - 8.0f, by0 + 29.0f,
                             "Clear", false, STYLE_NORMAL, false});

        // cuFFT Window segmented toggle: [Hann] [Rect] + [Hide]
        s.buttons.push_back({BTN_HANN_WIN, fft_x1 - 154.0f, by0 + 11.0f, fft_x1 - 100.0f, by0 + 29.0f,
                             "Hann", s.hann_window, STYLE_EMERALD, false});
        s.buttons.push_back({BTN_RECT_WIN, fft_x1 - 98.0f,  by0 + 11.0f, fft_x1 - 46.0f,  by0 + 29.0f,
                             "Rect", !s.hann_window, STYLE_AMBER, false});
        s.buttons.push_back({BTN_DOCK_TOGGLE, fft_x1 - 40.0f, by0 + 11.0f, fft_x1 - 6.0f, by0 + 29.0f,
                             "Hide", false, STYLE_NORMAL, false});

        // Selected-charge quick action pills inside Inspector Card
        if (s.selected_charge >= 0 && s.selected_charge < (int)s.h_charges.size()) {
            bool pinned = (s.h_state[s.selected_charge].inv_mass <= 0.0f);
            float ix0 = rx0 + 20.0f;
            float iy  = (float)s.win_h - 38.0f;
            s.buttons.push_back({BTN_SEL_PIN,  ix0,          iy, ix0 + 72.0f,  iy + 24.0f,
                                 pinned ? "Unpin" : "Pin", pinned, STYLE_AMBER, false});
            s.buttons.push_back({BTN_SEL_FLIP, ix0 + 78.0f,  iy, ix0 + 150.0f, iy + 24.0f,
                                 "Flip +/-", false, STYLE_NORMAL, false});
            s.buttons.push_back({BTN_SEL_DEL,  ix0 + 156.0f, iy, ix0 + 226.0f, iy + 24.0f,
                                 "Delete", false, STYLE_DANGER, false});
        }
    } else {
        // Small floating pill in bottom-right corner to reopen the cuFFT dock
        s.buttons.push_back({BTN_DOCK_TOGGLE, (float)s.win_w - 148.0f, (float)s.win_h - 36.0f,
                             (float)s.win_w - 12.0f, (float)s.win_h - 10.0f,
                             "Show cuFFT [Tab]", false, STYLE_EMERALD, false});
    }
}

static void apply_slider_value(StudioApp& s, const UISlider& sl, int mx)
{
    float t = ((float)mx - sl.x0) / fmaxf(sl.x1 - sl.x0, 1.0f);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float v = sl.vmin + t * (sl.vmax - sl.vmin);
    switch (sl.id) {
        case SLD_Q_MAG:
            s.next_q_mag = roundf(v * 20.0f) / 20.0f; // crisp 0.05 increments
            break;
        case SLD_BZ:
            if (fabsf(v) < 0.08f) v = 0.0f;           // magnetic center detent at 0.00!
            s.Bz = roundf(v * 20.0f) / 20.0f;
            break;
        case SLD_SPEED:
            s.sim_speed = roundf(v * 20.0f) / 20.0f;
            break;
        case SLD_DAMP:
            s.damping = 1.0f - (v / 1000.0f);
            break;
    }
}

static bool dispatch_ui_press(StudioApp& s, int mx, int my)
{
    if (!s.show_hud) return false;
    rebuild_workbench_ui(s);

    // Check sliders first (inside left rail)
    if (mx < RAIL_W && my > 40) {
        for (const auto& sl : s.sliders) {
            if (mx >= sl.x0 - 6.0f && mx <= sl.x1 + 6.0f &&
                my >= sl.y0 - 8.0f && my <= sl.y1 + 6.0f) {
                s.active_slider = sl.id;
                apply_slider_value(s, sl, mx);
                return true;
            }
        }
    }

    // Check buttons
    for (const auto& b : s.buttons) {
        if (b.in_rail && my <= 40) continue; // clipped under fixed rail title bar
        if (mx >= b.x0 && mx <= b.x1 && my >= b.y0 && my <= b.y1) {
            if (b.id >= BTN_PRESET_BASE && b.id < BTN_PRESET_BASE + PRESET_STUDIO_COUNT) {
                load_studio_preset(s, b.id - BTN_PRESET_BASE);
                return true;
            }
            switch (b.id) {
                case BTN_PLAY:   s.paused = !s.paused; break;
                case BTN_RESET:  load_studio_preset(s, s.preset); break;
                case BTN_CLEAR:
                    s.h_charges.clear(); s.h_state.clear(); s.trails.clear();
                    s.selected_charge = -1; s.dirty_upload = true; s.clear_glow = true;
                    break;
                case BTN_SNAP:   s.request_snapshot = true; show_toast(s, "Saved out/studio_capture.ppm"); break;
                case BTN_HELP:   s.show_help = !s.show_help; break;
                case BTN_TOOL_SPAWN: s.tool = TOOL_SPAWN; break;
                case BTN_TOOL_GRAB:  s.tool = TOOL_GRAB;  break;
                case BTN_TOOL_PIN:   s.tool = TOOL_PIN;   break;
                case BTN_TOOL_PROBE: s.tool = TOOL_PROBE; s.show_probe = true; break;
                case BTN_TOOL_PAN:   s.tool = TOOL_PAN;   break;
                case BTN_CAM_FIT:
                    s.cam_x = 0.0f; s.cam_y = 0.0f; s.cam_scale = 2.0f; s.clear_glow = true;
                    break;
                case BTN_M0: s.mode = 0; break;
                case BTN_M1: s.mode = 1; break;
                case BTN_M2: s.mode = 2; break;
                case BTN_M3: s.mode = 3; break;
                case BTN_SPARKS: s.show_sparks = !s.show_sparks; s.clear_glow = true; break;
                case BTN_TRAILS: s.show_trails = !s.show_trails; if (s.show_trails) reset_trails(s); break;
                case BTN_ARROWS: s.show_arrows = !s.show_arrows; break;
                case BTN_GRID:   s.show_grid   = !s.show_grid;   break;
                case BTN_BZ_ZERO:s.Bz = 0.0f; break;
                case BTN_WALLS:  s.bounce_walls = !s.bounce_walls; break;
                case BTN_VSYNC:
                    s.vsync = !s.vsync;
                    if (p_wglSwapIntervalEXT) p_wglSwapIntervalEXT(s.vsync ? 1 : 0);
                    break;
                case BTN_DOCK_TOGGLE: s.show_probe = !s.show_probe; s.clear_glow = true; break;
                case BTN_HANN_WIN:    s.hann_window = true;  break;
                case BTN_RECT_WIN:    s.hann_window = false; break;
                case BTN_SCOPE_CLR:   s.probe_hist.clear(); std::fill(s.spectrum_amp.begin(), s.spectrum_amp.end(), 0.0f); break;
                case BTN_SEL_PIN:
                    if (s.selected_charge >= 0 && s.selected_charge < (int)s.h_state.size()) {
                        sync_charges_from_gpu(s);
                        auto& st = s.h_state[s.selected_charge];
                        st.inv_mass = (st.inv_mass <= 0.0f) ? 1.0f : 0.0f;
                        st.vx = st.vy = 0.0f;
                        s.dirty_upload = true;
                    }
                    break;
                case BTN_SEL_FLIP:
                    if (s.selected_charge >= 0 && s.selected_charge < (int)s.h_charges.size()) {
                        sync_charges_from_gpu(s);
                        s.h_charges[s.selected_charge].q = -s.h_charges[s.selected_charge].q;
                        s.dirty_upload = true;
                        s.clear_glow = true;
                    }
                    break;
                case BTN_SEL_DEL:
                    delete_charge_at(s, s.selected_charge);
                    break;
            }
            return true;
        }
    }

    // Swallow any click that landed on the docked Left Rail or Docked Bottom Strip!
    if (mx < RAIL_W) return true;
    if (s.show_probe && my >= s.win_h - BOTTOM_H) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Rendering: Simulation Canvas Overlays + Docked Workbench Front-End
static void save_ppm_bottom_up(const char* path, const uchar4* rgba, int W, int H)
{
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Could not write %s\n", path); return; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::vector<unsigned char> row_rgb(W * 3);
    for (int y = H - 1; y >= 0; y--) {
        const uchar4* src = rgba + (size_t)y * W;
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

static void draw_styled_button(const StudioApp& app, const UIButton& b)
{
    bool hover = (app.mouse_px >= b.x0 && app.mouse_px <= b.x1 &&
                  app.mouse_py >= b.y0 && app.mouse_py <= b.y1);
    if (b.in_rail && app.mouse_py <= 40) hover = false;

    float br = 0.09f, bg = 0.13f, bb = 0.20f, ba = 0.92f;
    float sr = 0.22f, sg = 0.30f, sb = 0.44f, sa = 0.65f;

    if (b.active) {
        switch (b.style) {
            case STYLE_AMBER:
                br = 0.44f; bg = 0.27f; bb = 0.07f;
                sr = 0.98f; sg = 0.72f; sb = 0.28f; sa = 0.95f;
                break;
            case STYLE_EMERALD:
                br = 0.08f; bg = 0.38f; bb = 0.28f;
                sr = 0.30f; sg = 0.95f; sb = 0.68f; sa = 0.95f;
                break;
            case STYLE_LIST:
                br = 0.13f; bg = 0.30f; bb = 0.54f;
                sr = 0.42f; sg = 0.76f; sb = 1.00f; sa = 0.92f;
                break;
            default:
                br = 0.14f; bg = 0.38f; bb = 0.68f;
                sr = 0.48f; sg = 0.80f; sb = 1.00f; sa = 0.95f;
                break;
        }
        if (hover) { br *= 1.15f; bg *= 1.15f; bb *= 1.15f; }
    } else if (hover) {
        if (b.style == STYLE_DANGER) {
            br = 0.38f; bg = 0.12f; bb = 0.15f;
            sr = 0.95f; sg = 0.38f; sb = 0.42f; sa = 0.90f;
        } else {
            br = 0.15f; bg = 0.21f; bb = 0.32f;
            sr = 0.40f; sg = 0.58f; sb = 0.82f; sa = 0.85f;
        }
    } else if (b.style == STYLE_LIST) {
        br = 0.07f; bg = 0.10f; bb = 0.15f; ba = 0.75f;
        sr = 0.16f; sg = 0.22f; sb = 0.32f; sa = 0.45f;
    }

    draw_rounded_fill(b.x0, b.y0, b.x1, b.y1, 5.5f, br, bg, bb, ba);
    draw_rounded_stroke(b.x0, b.y0, b.x1, b.y1, 5.5f, 1.15f, sr, sg, sb, sa);

    if (b.style == STYLE_LIST) {
        if (b.active) {
            draw_rounded_fill(b.x0 + 3.0f, b.y0 + 5.0f, b.x0 + 6.5f, b.y1 - 5.0f, 1.5f,
                              0.45f, 0.85f, 1.0f, 0.98f);
        }
        glColor4f(b.active ? 0.98f : 0.84f, b.active ? 0.99f : 0.89f, 1.0f, 0.96f);
        float ty = 0.5f * (b.y0 + b.y1) + 4.8f;
        draw_text_font(g_font_ui, b.x0 + 12.0f, ty, b.label.c_str(), app.win_w, app.win_h);
    } else {
        glColor4f(0.95f, 0.98f, 1.0f, 0.98f);
        draw_text_centered(g_font_ui, b.x0, b.y0, b.x1, b.y1, b.label.c_str(), app.win_w, app.win_h);
    }
}

static void draw_slider_widget(const StudioApp& app, const UISlider& sl)
{
    bool hover = (app.mouse_px >= sl.x0 - 6.0f && app.mouse_px <= sl.x1 + 6.0f &&
                  app.mouse_py >= sl.y0 - 8.0f && app.mouse_py <= sl.y1 + 6.0f &&
                  app.mouse_py > 40) || (app.active_slider == sl.id);

    // Title on left, live numeric readout on right
    glColor4f(0.76f, 0.83f, 0.93f, 0.94f);
    draw_text_font(g_font_ui, sl.x0, sl.y0 - 4.0f, sl.title, app.win_w, app.win_h);

    int vw = measure_text(g_font_mono, sl.val_str);
    glColor4f(0.55f, 0.88f, 1.0f, 0.96f);
    draw_text_font(g_font_mono, sl.x1 - (float)vw, sl.y0 - 4.0f, sl.val_str, app.win_w, app.win_h);

    // Track groove
    float cy = 0.5f * (sl.y0 + sl.y1);
    float th0 = cy - 3.0f, th1 = cy + 3.0f;
    draw_rounded_fill(sl.x0, th0, sl.x1, th1, 3.0f, 0.05f, 0.07f, 0.12f, 0.95f);
    draw_rounded_stroke(sl.x0, th0, sl.x1, th1, 3.0f, 1.0f, 0.20f, 0.27f, 0.38f, 0.70f);

    float t = (sl.val - sl.vmin) / fmaxf(sl.vmax - sl.vmin, 1e-5f);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float tx = sl.x0 + t * (sl.x1 - sl.x0);

    if (sl.bipolar) {
        float mid = 0.5f * (sl.x0 + sl.x1);
        if (tx >= mid + 1.0f) {
            draw_rounded_fill(mid, th0, tx, th1, 2.5f, 0.95f, 0.62f, 0.22f, 0.92f);
        } else if (tx <= mid - 1.0f) {
            draw_rounded_fill(tx, th0, mid, th1, 2.5f, 0.25f, 0.78f, 0.98f, 0.92f);
        }
        // Center tick
        glColor4f(0.75f, 0.82f, 0.92f, 0.65f);
        glBegin(GL_LINES);
        glVertex2f(mid, th0 - 2.0f); glVertex2f(mid, th1 + 2.0f);
        glEnd();
    } else if (tx > sl.x0 + 2.0f) {
        draw_rounded_fill(sl.x0, th0, tx, th1, 2.5f, 0.24f, 0.66f, 0.98f, 0.92f);
    }

    // Glowing thumb knob
    float rad = hover ? 7.2f : 6.0f;
    if (hover) draw_px_disc(tx, cy, rad + 3.0f, 18, 0.38f, 0.78f, 1.0f, 0.28f);
    draw_px_disc(tx, cy, rad, 18, 0.92f, 0.97f, 1.0f, 0.98f);
    draw_px_disc(tx, cy, rad * 0.45f, 12, 0.20f, 0.58f, 0.95f, 0.98f);
}

// Draw simulation-space overlays strictly clipped inside get_sim_viewport(app).
static void draw_sim_canvas_overlays(const StudioApp& app, const std::vector<float2>& h_arrows)
{
    ViewportRect vp = get_sim_viewport(app);
    ViewTransform vt = get_view(app);
    float aspect = (float)std::max(vp.w, 1) / (float)std::max(vp.h, 1);

    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);

    // 0. Optional world coordinate grid (G key)
    if (app.show_grid) {
        glLineWidth(1.0f);
        float step = (app.cam_scale > 3.2f) ? 1.0f : 0.5f;
        float gx0 = floorf((vt.cam_x - vt.rx) / step) * step;
        float gy0 = floorf((vt.cam_y - vt.ry) / step) * step;
        glBegin(GL_LINES);
        for (float x = gx0; x <= vt.cam_x + vt.rx; x += step) {
            bool axis = fabsf(x) < 1e-4f;
            glColor4f(0.65f, 0.78f, 0.95f, axis ? 0.30f : 0.12f);
            float nx, ny0, ny1;
            world_to_ndc(app, x, vt.cam_y - vt.ry, nx, ny0);
            world_to_ndc(app, x, vt.cam_y + vt.ry, nx, ny1);
            glVertex2f(nx, -1.0f); glVertex2f(nx, 1.0f);
        }
        for (float y = gy0; y <= vt.cam_y + vt.ry; y += step) {
            bool axis = fabsf(y) < 1e-4f;
            glColor4f(0.65f, 0.78f, 0.95f, axis ? 0.30f : 0.12f);
            float nx0, ny;
            world_to_ndc(app, vt.cam_x - vt.rx, y, nx0, ny);
            glVertex2f(-1.0f, ny); glVertex2f(1.0f, ny);
        }
        glEnd();
    }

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

    // 3. Charge +/- crosshairs, pinned rings, hover & selection highlights!
    if ((int)app.h_charges.size() <= 160) {
        for (int i = 0; i < (int)app.h_charges.size(); i++) {
            const Charge& c = app.h_charges[i];
            float nx, ny;
            world_to_ndc(app, c.x, c.y, nx, ny);
            float sy = 0.012f * (0.75f + 0.22f * fminf(fabsf(c.q), 4.0f));
            float sx = sy / aspect;
            bool pinned = (i < (int)app.h_state.size() && app.h_state[i].inv_mass <= 0.0f);

            glLineWidth(1.7f);
            glColor4f(0.06f, 0.07f, 0.11f, 0.92f);
            glBegin(GL_LINES);
            glVertex2f(nx - sx, ny); glVertex2f(nx + sx, ny);
            if (c.q >= 0.0f) {
                glVertex2f(nx, ny - sy); glVertex2f(nx, ny + sy);
            }
            glEnd();

            if (pinned) {
                glLineWidth(1.5f);
                glColor4f(1.0f, 1.0f, 1.0f, 0.85f);
                draw_ndc_circle(nx, ny, sx * 1.85f, sy * 1.85f, 20);
            }
            if (i == app.selected_charge || i == app.hover_charge) {
                bool sel = (i == app.selected_charge);
                glLineWidth(sel ? 2.2f : 1.6f);
                if (sel) glColor4f(1.0f, 0.88f, 0.36f, 0.96f);
                else     glColor4f(0.75f, 0.92f, 1.00f, 0.85f);
                draw_ndc_circle(nx, ny, sx * 2.65f, sy * 2.65f, 24);
            }
        }
    }

    // 4. Virtual Probe Antenna crosshair (with hover highlight!)
    {
        float px, py;
        world_to_ndc(app, app.probe_x, app.probe_y, px, py);
        float ry = app.hover_probe ? 0.027f : 0.022f;
        float rx = ry / aspect;
        glLineWidth(app.hover_probe ? 2.4f : 1.8f);
        glColor4f(0.35f, 1.0f, 0.68f, app.hover_probe ? 1.0f : 0.90f);
        draw_ndc_circle(px, py, rx, ry, 24);
        draw_ndc_circle(px, py, rx * 0.35f, ry * 0.35f, 14);
        glBegin(GL_LINES);
        glVertex2f(px - rx * 1.45f, py); glVertex2f(px - rx * 0.55f, py);
        glVertex2f(px + rx * 0.55f, py); glVertex2f(px + rx * 1.45f, py);
        glVertex2f(px, py - ry * 1.45f); glVertex2f(px, py - ry * 0.55f);
        glVertex2f(px, py + ry * 0.55f); glVertex2f(px, py + ry * 1.45f);
        glEnd();
    }

    // 5. Ghost placement preview when hovering empty canvas in Spawn / Pin modes
    if (app.mouse_in_vp && !app.dragging_spawn && !app.dragging_move && !app.dragging_pan &&
        !app.dragging_probe && app.hover_charge < 0 && !app.hover_probe &&
        (app.tool == TOOL_SPAWN || app.tool == TOOL_PIN)) {
        float gx, gy;
        world_to_ndc(app, app.cursor_wx, app.cursor_wy, gx, gy);
        float ry = 0.018f, rx = ry / aspect;
        glLineWidth(1.2f);
        glColor4f(1.0f, 0.82f, 0.45f, 0.38f);
        draw_ndc_circle(gx, gy, rx, ry, 20);
    }

    // 6. Slingshot preview arrow WITH proper arrowhead wings!
    if (app.dragging_spawn) {
        float x0, y0, x1, y1;
        world_to_ndc(app, app.drag_x0, app.drag_y0, x0, y0);
        world_to_ndc(app, app.drag_x1, app.drag_y1, x1, y1);
        glLineWidth(2.2f);
        if (app.drag_q >= 0.0f) glColor4f(1.0f, 0.78f, 0.35f, 0.96f);
        else                    glColor4f(0.38f, 0.95f, 1.0f, 0.96f);
        draw_ndc_circle(x0, y0, 0.023f / aspect, 0.023f, 24);

        float dx_s = (x1 - x0) * aspect;
        float dy_s = (y1 - y0);
        float len = hypotf(dx_s, dy_s);
        if (!app.drag_pinned && len > 0.025f) {
            float ux = dx_s / len, uy = dy_s / len;
            float hl = 0.030f;
            float wx1 = x1 - (ux * hl - uy * hl * 0.55f) / aspect;
            float wy1 = y1 - (uy * hl + ux * hl * 0.55f);
            float wx2 = x1 - (ux * hl + uy * hl * 0.55f) / aspect;
            float wy2 = y1 - (uy * hl - ux * hl * 0.55f);
            glBegin(GL_LINES);
            glVertex2f(x0, y0);  glVertex2f(x1, y1);
            glVertex2f(x1, y1);  glVertex2f(wx1, wy1);
            glVertex2f(x1, y1);  glVertex2f(wx2, wy2);
            glEnd();
        }
    }

    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_BLEND);
}

// Draw full-window docked Left Control Rail, Bottom Telemetry/cuFFT Strip, & Help Modal.
static void draw_workbench_ui(StudioApp& app)
{
    glViewport(0, 0, app.win_w, app.win_h);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);

    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    glOrtho(0.0, (double)app.win_w, (double)app.win_h, 0.0, -1.0, 1.0);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();

    // Slingshot live speed badge near cursor on canvas
    if (app.dragging_spawn && !app.drag_pinned) {
        float v = hypotf(app.drag_x1 - app.drag_x0, app.drag_y1 - app.drag_y0) * 1.9f;
        if (v > 0.05f * app.cam_scale) {
            char vbuf[48];
            snprintf(vbuf, sizeof(vbuf), "%+.2fq | v = %.2f", app.drag_q, v);
            float bx = (float)app.mouse_px + 14.0f, by = (float)app.mouse_py - 24.0f;
            int tw = measure_text(g_font_mono, vbuf);
            draw_rounded_fill(bx, by, bx + tw + 14.0f, by + 22.0f, 4.0f, 0.04f, 0.06f, 0.11f, 0.88f);
            glColor4f(1.0f, 0.86f, 0.45f, 0.98f);
            draw_text_font(g_font_mono, bx + 7.0f, by + 15.0f, vbuf, app.win_w, app.win_h);
        }
    }

    // Toast notification pill at top-center of simulation viewport
    if (app.toast_frames > 0 && !app.toast_msg.empty()) {
        ViewportRect vp = get_sim_viewport(app);
        int tw = measure_text(g_font_ui, app.toast_msg.c_str());
        float cx = (float)vp.x + 0.5f * (float)vp.w;
        float x0 = cx - 0.5f * tw - 16.0f, x1 = cx + 0.5f * tw + 16.0f;
        float a = fminf((float)app.toast_frames / 25.0f, 1.0f);
        draw_rounded_fill(x0, 14.0f, x1, 40.0f, 6.0f, 0.06f, 0.24f, 0.18f, 0.90f * a);
        draw_rounded_stroke(x0, 14.0f, x1, 40.0f, 6.0f, 1.2f, 0.32f, 0.95f, 0.68f, 0.85f * a);
        glColor4f(0.92f, 1.0f, 0.96f, 0.98f * a);
        draw_text_centered(g_font_ui, x0, 14.0f, x1, 40.0f, app.toast_msg.c_str(), app.win_w, app.win_h);
    }

    if (app.show_hud) {
        rebuild_workbench_ui(app);

        // ===================================================================
        // 1. DOCKED LEFT CONTROL RAIL
        // ===================================================================
        glColor4f(0.043f, 0.059f, 0.094f, 0.98f);
        glBegin(GL_QUADS);
        glVertex2f(0.0f, 0.0f); glVertex2f((float)RAIL_W, 0.0f);
        glVertex2f((float)RAIL_W, (float)app.win_h); glVertex2f(0.0f, (float)app.win_h);
        glEnd();

        // Scissor scrollable rail body below fixed 42px header
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, RAIL_W, std::max(app.win_h - 42, 1));

        auto draw_section_label = [&](float sy, const char* title) {
            glColor4f(0.45f, 0.62f, 0.84f, 0.92f);
            draw_text_font(g_font_ui, 13.0f, sy, title, app.win_w, app.win_h);
            int tw = measure_text(g_font_ui, title);
            glColor4f(0.16f, 0.22f, 0.33f, 0.85f);
            glLineWidth(1.0f);
            glBegin(GL_LINES);
            glVertex2f(18.0f + (float)tw, sy - 4.0f);
            glVertex2f((float)(RAIL_W - 12), sy - 4.0f);
            glEnd();
        };

        draw_section_label(app.sec_y_tool,    "ACTIVE TOOL");
        glColor4f(0.62f, 0.74f, 0.88f, 0.88f);
        draw_text_font(g_font_ui, 13.0f, app.sec_y_hint, tool_hint(app.tool), app.win_w, app.win_h);

        draw_section_label(app.sec_y_view,    "RENDER VIEW  [1-4]");
        draw_section_label(app.sec_y_phys,    "PHYSICS & FIELD");
        draw_section_label(app.sec_y_presets, "PRESET SCENES  [P]");

        for (const auto& b : app.buttons) {
            if (b.in_rail) draw_styled_button(app, b);
        }
        for (const auto& sl : app.sliders) {
            draw_slider_widget(app, sl);
        }

        // Scrollbar thumb when window height < rail_content_h
        if (app.rail_content_h > (float)app.win_h + 4.0f) {
            float view_h = (float)(app.win_h - 44);
            float sb_h = fmaxf(view_h * ((float)app.win_h / app.rail_content_h), 32.0f);
            float max_sc = app.rail_content_h - (float)app.win_h;
            float sb_y = 44.0f + (app.rail_scroll / max_sc) * (view_h - sb_h);
            draw_rounded_fill(RAIL_W - 5.0f, sb_y, RAIL_W - 2.0f, sb_y + sb_h, 1.5f,
                              0.32f, 0.52f, 0.78f, 0.65f);
        }

        glDisable(GL_SCISSOR_TEST);

        // Fixed top header bar on Left Rail
        glColor4f(0.035f, 0.048f, 0.078f, 0.99f);
        glBegin(GL_QUADS);
        glVertex2f(0.0f, 0.0f); glVertex2f((float)RAIL_W, 0.0f);
        glVertex2f((float)RAIL_W, 41.0f); glVertex2f(0.0f, 41.0f);
        glEnd();
        glColor4f(0.45f, 0.82f, 1.0f, 0.98f);
        draw_text_font(g_font_ui, 13.0f, 18.0f, "EM FIELD & PLASMA STUDIO", app.win_w, app.win_h);
        glColor4f(0.56f, 0.66f, 0.80f, 0.88f);
        draw_text_font(g_font_mono, 13.0f, 34.0f, app.gpu_name, app.win_w, app.win_h);

        // Rail right vertical border + header divider
        glLineWidth(1.0f);
        glColor4f(0.18f, 0.26f, 0.38f, 0.95f);
        glBegin(GL_LINES);
        glVertex2f((float)RAIL_W, 0.0f); glVertex2f((float)RAIL_W, (float)app.win_h);
        glVertex2f(0.0f, 41.0f);         glVertex2f((float)RAIL_W, 41.0f);
        glEnd();

        // ===================================================================
        // 2. DOCKED BOTTOM TELEMETRY & LIVE cuFFT STRIP
        // ===================================================================
        if (app.show_probe) {
            float by0 = (float)(app.win_h - BOTTOM_H);
            float rx0 = (float)RAIL_W;

            glColor4f(0.043f, 0.059f, 0.094f, 0.98f);
            glBegin(GL_QUADS);
            glVertex2f(rx0, by0); glVertex2f((float)app.win_w, by0);
            glVertex2f((float)app.win_w, (float)app.win_h); glVertex2f(rx0, (float)app.win_h);
            glEnd();

            glColor4f(0.18f, 0.26f, 0.38f, 0.95f);
            glBegin(GL_LINES);
            glVertex2f(rx0, by0); glVertex2f((float)app.win_w, by0);
            glEnd();

            float avail_w = (float)(app.win_w - RAIL_W);
            float card1_w = 246.0f;
            float rem_w   = fmaxf(avail_w - card1_w - 36.0f, 320.0f);
            float scope_w = floorf(rem_w * 0.48f);

            float c1_x0 = rx0 + 12.0f,        c1_x1 = c1_x0 + card1_w;
            float c2_x0 = c1_x1 + 10.0f,      c2_x1 = c2_x0 + scope_w;
            float c3_x0 = c2_x1 + 10.0f,      c3_x1 = (float)app.win_w - 12.0f;
            float cy0   = by0 + 8.0f,         cy1   = (float)app.win_h - 8.0f;

            // ---- Card 1: Telemetry & Selected Charge / Probe Inspector ----
            draw_rounded_fill(c1_x0, cy0, c1_x1, cy1, 6.0f, 0.065f, 0.090f, 0.140f, 0.95f);
            draw_rounded_stroke(c1_x0, cy0, c1_x1, cy1, 6.0f, 1.0f, 0.18f, 0.26f, 0.38f, 0.85f);

            char t1[96], t2[96], t3[96], t4[96], t5[96];
            snprintf(t1, sizeof(t1), "%.0f FPS  |  CUDA %.2f ms", app.hud_fps, app.hud_cuda_ms);
            snprintf(t2, sizeof(t2), "Charges: %-4zu  Zoom: %.2fx", app.h_charges.size(), 2.0f / app.cam_scale);

            glColor4f(0.48f, 0.86f, 1.0f, 0.98f);
            draw_text_font(g_font_ui, c1_x0 + 10.0f, cy0 + 18.0f, "LIVE TELEMETRY", app.win_w, app.win_h);
            glColor4f(0.94f, 0.97f, 1.0f, 0.96f);
            draw_text_font(g_font_mono, c1_x0 + 10.0f, cy0 + 38.0f, t1, app.win_w, app.win_h);
            glColor4f(0.74f, 0.83f, 0.94f, 0.92f);
            draw_text_font(g_font_mono, c1_x0 + 10.0f, cy0 + 56.0f, t2, app.win_w, app.win_h);

            if (app.selected_charge >= 0 && app.selected_charge < (int)app.h_charges.size()) {
                const Charge& sc = app.h_charges[app.selected_charge];
                const ChargeState& st = app.h_state[app.selected_charge];
                snprintf(t3, sizeof(t3), "Selected #%d (%s)",
                         app.selected_charge, st.inv_mass <= 0.0f ? "PINNED" : "FREE");
                snprintf(t4, sizeof(t4), "q:%+.2f  pos:(%+.2f,%+.2f)", sc.q, sc.x, sc.y);
                glColor4f(1.0f, 0.84f, 0.38f, 0.98f);
                draw_text_font(g_font_ui,   c1_x0 + 10.0f, cy0 + 82.0f, t3, app.win_w, app.win_h);
                glColor4f(0.90f, 0.94f, 1.0f, 0.95f);
                draw_text_font(g_font_mono, c1_x0 + 10.0f, cy0 + 101.0f, t4, app.win_w, app.win_h);
            } else {
                snprintf(t3, sizeof(t3), "Probe @ (%+.2f, %+.2f)", app.probe_x, app.probe_y);
                snprintf(t4, sizeof(t4), "Ex:%+6.2f   Ey:%+6.2f", app.latest_probe.x, app.latest_probe.y);
                snprintf(t5, sizeof(t5), "V :%+6.2f   |E|:%5.2f",
                         app.latest_probe.z, hypotf(app.latest_probe.x, app.latest_probe.y));
                glColor4f(0.38f, 0.98f, 0.70f, 0.96f);
                draw_text_font(g_font_ui,   c1_x0 + 10.0f, cy0 + 84.0f, t3, app.win_w, app.win_h);
                glColor4f(0.88f, 0.94f, 1.0f, 0.94f);
                draw_text_font(g_font_mono, c1_x0 + 10.0f, cy0 + 106.0f, t4, app.win_w, app.win_h);
                draw_text_font(g_font_mono, c1_x0 + 10.0f, cy0 + 125.0f, t5, app.win_w, app.win_h);
                if (app.mouse_in_vp) {
                    char cbuf[64];
                    snprintf(cbuf, sizeof(cbuf), "Cursor: (%+.2f, %+.2f)", app.cursor_wx, app.cursor_wy);
                    glColor4f(0.56f, 0.66f, 0.78f, 0.88f);
                    draw_text_font(g_font_mono, c1_x0 + 10.0f, cy0 + 152.0f, cbuf, app.win_w, app.win_h);
                }
            }

            // ---- Card 2: Dual-Channel Time-Domain Oscilloscope ----
            draw_rounded_fill(c2_x0, cy0, c2_x1, cy1, 6.0f, 0.065f, 0.090f, 0.140f, 0.95f);
            draw_rounded_stroke(c2_x0, cy0, c2_x1, cy1, 6.0f, 1.0f, 0.18f, 0.26f, 0.38f, 0.85f);

            const char* scope_hdr = "PROBE OSCILLOSCOPE";
            glColor4f(0.92f, 0.96f, 1.0f, 0.96f);
            draw_text_font(g_font_ui, c2_x0 + 10.0f, cy0 + 18.0f, scope_hdr, app.win_w, app.win_h);
            float leg_x = c2_x0 + 22.0f + (float)measure_text(g_font_ui, scope_hdr);
            glColor4f(1.0f, 0.76f, 0.30f, 0.96f);
            draw_text_font(g_font_mono, leg_x, cy0 + 18.0f, "Ex", app.win_w, app.win_h);
            glColor4f(0.32f, 0.90f, 1.0f, 0.96f);
            draw_text_font(g_font_mono, leg_x + 26.0f, cy0 + 18.0f, "Ey", app.win_w, app.win_h);

            float ox0 = c2_x0 + 10.0f, oy0 = cy0 + 28.0f, ox1 = c2_x1 - 10.0f, oy1 = cy1 - 10.0f;
            draw_rounded_fill(ox0, oy0, ox1, oy1, 4.0f, 0.035f, 0.050f, 0.082f, 0.95f);

            // Graticule grid
            glLineWidth(1.0f);
            glColor4f(0.16f, 0.23f, 0.34f, 0.55f);
            glBegin(GL_LINES);
            for (int g = 1; g <= 3; g++) {
                float gy = oy0 + (oy1 - oy0) * (0.25f * g);
                glVertex2f(ox0, gy); glVertex2f(ox1, gy);
            }
            for (int g = 1; g <= 3; g++) {
                float gx = ox0 + (ox1 - ox0) * (0.25f * g);
                glVertex2f(gx, oy0); glVertex2f(gx, oy1);
            }
            glEnd();
            draw_rounded_stroke(ox0, oy0, ox1, oy1, 4.0f, 1.0f, 0.18f, 0.26f, 0.38f, 0.75f);

            if (app.probe_hist.size() >= 2) {
                float max_e = 0.20f;
                for (const auto& p : app.probe_hist) {
                    max_e = fmaxf(max_e, fmaxf(fabsf(p.x), fabsf(p.y)));
                }
                float oym = 0.5f * (oy0 + oy1);
                int n = (int)app.probe_hist.size();
                glLineWidth(1.6f);
                glColor4f(1.0f, 0.76f, 0.30f, 0.95f);
                glBegin(GL_LINE_STRIP);
                for (int i = 0; i < n; i++) {
                    float tx = ox0 + (ox1 - ox0) * (float)i / (float)(FFT_N - 1);
                    float ty = oym - (app.probe_hist[i].x / max_e) * (0.44f * (oy1 - oy0));
                    glVertex2f(tx, ty);
                }
                glEnd();

                glColor4f(0.32f, 0.90f, 1.0f, 0.95f);
                glBegin(GL_LINE_STRIP);
                for (int i = 0; i < n; i++) {
                    float tx = ox0 + (ox1 - ox0) * (float)i / (float)(FFT_N - 1);
                    float ty = oym - (app.probe_hist[i].y / max_e) * (0.44f * (oy1 - oy0));
                    glVertex2f(tx, ty);
                }
                glEnd();

                char sbuf[32];
                snprintf(sbuf, sizeof(sbuf), "+/-%.2f", max_e);
                glColor4f(0.55f, 0.65f, 0.78f, 0.80f);
                draw_text_font(g_font_mono, ox0 + 6.0f, oy0 + 14.0f, sbuf, app.win_w, app.win_h);
            }

            // ---- Card 3: Live 512-pt GPU cuFFT Spectrum Analyser ----
            draw_rounded_fill(c3_x0, cy0, c3_x1, cy1, 6.0f, 0.065f, 0.090f, 0.140f, 0.95f);
            draw_rounded_stroke(c3_x0, cy0, c3_x1, cy1, 6.0f, 1.0f, 0.18f, 0.26f, 0.38f, 0.85f);

            char fft_title[96];
            snprintf(fft_title, sizeof(fft_title), "GPU cuFFT   k=%d (%.2f)",
                     app.peak_bin, app.peak_amp);
            glColor4f(0.38f, 0.98f, 0.72f, 0.96f);
            draw_text_font(g_font_ui, c3_x0 + 10.0f, cy0 + 18.0f, fft_title, app.win_w, app.win_h);

            float sx0 = c3_x0 + 10.0f, sy0 = cy0 + 28.0f, sx1 = c3_x1 - 10.0f, sy1 = cy1 - 10.0f;
            draw_rounded_fill(sx0, sy0, sx1, sy1, 4.0f, 0.035f, 0.050f, 0.082f, 0.95f);

            glLineWidth(1.0f);
            glColor4f(0.16f, 0.23f, 0.34f, 0.50f);
            glBegin(GL_LINES);
            for (int g = 1; g <= 2; g++) {
                float gy = sy0 + (sy1 - sy0) * (0.333f * g);
                glVertex2f(sx0, gy); glVertex2f(sx1, gy);
            }
            glEnd();

            const int SHOW_BINS = 72;
            if ((int)app.spectrum_amp.size() >= SHOW_BINS) {
                float s_max = 0.02f;
                for (int k = 1; k < SHOW_BINS; k++) s_max = fmaxf(s_max, app.spectrum_amp[k]);

                float bw = (sx1 - sx0 - 4.0f) / (float)SHOW_BINS;
                glBegin(GL_QUADS);
                for (int k = 1; k < SHOW_BINS; k++) {
                    float h_norm = fminf(app.spectrum_amp[k] / s_max, 1.0f);
                    float bx0 = sx0 + 2.0f + k * bw;
                    float bx1 = bx0 + fmaxf(bw - 1.2f, 1.0f);
                    float by = sy1 - h_norm * (sy1 - sy0 - 6.0f);
                    if (k == app.peak_bin && app.peak_amp > 1e-4f)
                        glColor4f(1.0f, 0.80f, 0.30f, 0.96f);
                    else
                        glColor4f(0.28f, 0.80f, 1.0f, 0.82f);
                    glVertex2f(bx0, by);  glVertex2f(bx1, by);
                    glVertex2f(bx1, sy1); glVertex2f(bx0, sy1);
                }
                glEnd();
            }
            draw_rounded_stroke(sx0, sy0, sx1, sy1, 4.0f, 1.0f, 0.18f, 0.26f, 0.38f, 0.75f);
        }

        // Non-rail buttons (header [?], bottom dock buttons, inspector action pills)
        for (const auto& b : app.buttons) {
            if (!b.in_rail) draw_styled_button(app, b);
        }
    }

    // ===================================================================
    // 3. MODAL QUICK-REFERENCE OVERLAY ('?' or F1)
    // ===================================================================
    if (app.show_help) {
        float mw = 540.0f, mh = 340.0f;
        float mx0 = 0.5f * ((float)app.win_w - mw), my0 = 0.5f * ((float)app.win_h - mh);
        float mx1 = mx0 + mw, my1 = my0 + mh;
        draw_rounded_fill(mx0 - 4.0f, my0 - 4.0f, mx1 + 4.0f, my1 + 4.0f, 12.0f, 0.0f, 0.0f, 0.0f, 0.55f);
        draw_rounded_fill(mx0, my0, mx1, my1, 9.0f, 0.055f, 0.078f, 0.125f, 0.97f);
        draw_rounded_stroke(mx0, my0, mx1, my1, 9.0f, 1.5f, 0.38f, 0.72f, 1.0f, 0.90f);

        glColor4f(0.50f, 0.88f, 1.0f, 0.98f);
        draw_text_font(g_font_ui, mx0 + 20.0f, my0 + 28.0f,
                       "CONTROLS & SHORTCUTS  (Press ? or F1 to close)", app.win_w, app.win_h);

        const char* lines[] = {
            "Left-Drag empty space    Slingshot +q charge with velocity arrow",
            "Right-Drag empty space   Slingshot -q charge with velocity arrow",
            "Hover Charge + L-Drag    Select & move charge directly (no Shift needed)",
            "Hover Charge + R-Click   Delete charge (or toggle Pin in Grab mode)",
            "Hover Green Probe + Drag Move live cuFFT Probe Antenna directly",
            "Middle-Drag / Wheel      Pan camera smoothly / Zoom at cursor",
            "1 / 2 / 3 / 4            Switch GPU render mode (Flux, LIC, 3D, Phase)",
            "Space / P / R / C        Play-Pause / Next Preset / Reset / Clear",
            "W / Tab / H              Hann vs Rect cuFFT window / Dock / Cinema view",
            "Del / G / 0              Delete selected charge / World Grid / Fit View"
        };
        float ly = my0 + 60.0f;
        for (int i = 0; i < 10; i++) {
            glColor4f(0.86f, 0.92f, 1.0f, 0.95f);
            draw_text_font(g_font_mono, mx0 + 20.0f, ly, lines[i], app.win_w, app.win_h);
            ly += 26.0f;
        }
    }

    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glMatrixMode(GL_MODELVIEW);

    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_BLEND);
}

// ---------------------------------------------------------------------------
// Smart Context Hover & Win32 Input Handling
static StudioApp* g_studio = nullptr;

static int find_charge_at_screen(const StudioApp& s, int mx, int my, float radius_px)
{
    int best = -1;
    float best_d2 = radius_px * radius_px;
    for (int i = 0; i < (int)s.h_charges.size(); i++) {
        float sx, sy;
        world_to_screen(s, s.h_charges[i].x, s.h_charges[i].y, sx, sy);
        float dx = sx - (float)mx, dy = sy - (float)my;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    return best;
}

static bool is_probe_at_screen(const StudioApp& s, int mx, int my, float radius_px)
{
    float sx, sy;
    world_to_screen(s, s.probe_x, s.probe_y, sx, sy);
    float dx = sx - (float)mx, dy = sy - (float)my;
    return (dx * dx + dy * dy) <= (radius_px * radius_px);
}

static void update_hover_targets(StudioApp& s, int mx, int my)
{
    s.mouse_px = mx;
    s.mouse_py = my;
    s.mouse_in_vp = point_in_sim_viewport(s, mx, my);
    if (!s.mouse_in_vp) {
        s.hover_charge = -1;
        s.hover_probe  = false;
        return;
    }
    screen_to_world(s, mx, my, s.cursor_wx, s.cursor_wy);
    s.hover_probe  = is_probe_at_screen(s, mx, my, 18.0f);
    s.hover_charge = s.hover_probe ? -1 : find_charge_at_screen(s, mx, my, 17.0f);
}

static void spawn_slingshot_charge(StudioApp& s)
{
    if ((int)s.h_charges.size() >= MAX_STUDIO_CHARGES) return;
    sync_charges_from_gpu(s);
    float vx = s.drag_pinned ? 0.0f : (s.drag_x1 - s.drag_x0) * 1.9f;
    float vy = s.drag_pinned ? 0.0f : (s.drag_y1 - s.drag_y0) * 1.9f;
    if (hypotf(vx, vy) < 0.035f * s.cam_scale) { vx = 0.0f; vy = 0.0f; }

    s.h_charges.push_back({s.drag_x0, s.drag_y0, s.drag_q});
    s.h_state.push_back({vx, vy, s.drag_pinned ? 0.0f : 1.0f});
    s.selected_charge = (int)s.h_charges.size() - 1;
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
        case WM_GETMINMAXINFO: {
            MINMAXINFO* mmi = (MINMAXINFO*)lp;
            mmi->ptMinTrackSize.x = 960;
            mmi->ptMinTrackSize.y = 640;
            return 0;
        }
        case WM_SIZE:
            if (s) {
                s->win_w = std::max((int)LOWORD(lp), 64);
                s->win_h = std::max((int)HIWORD(lp), 64);
                s->clear_glow = true;
            }
            return 0;
        case WM_SETCURSOR:
            if (s && LOWORD(lp) == HTCLIENT) {
                HCURSOR cur = LoadCursor(nullptr, IDC_ARROW);
                if (s->active_slider != 0) {
                    cur = LoadCursor(nullptr, IDC_SIZEWE);
                } else if (!s->mouse_in_vp) {
                    // Hovering a slider or button in UI
                    bool over_sld = false, over_btn = false;
                    for (const auto& sl : s->sliders) {
                        if (s->mouse_px >= sl.x0 - 6 && s->mouse_px <= sl.x1 + 6 &&
                            s->mouse_py >= sl.y0 - 8 && s->mouse_py <= sl.y1 + 6 && s->mouse_py > 40)
                            over_sld = true;
                    }
                    for (const auto& b : s->buttons) {
                        if ((!b.in_rail || s->mouse_py > 40) &&
                            s->mouse_px >= b.x0 && s->mouse_px <= b.x1 &&
                            s->mouse_py >= b.y0 && s->mouse_py <= b.y1)
                            over_btn = true;
                    }
                    if (over_sld)      cur = LoadCursor(nullptr, IDC_SIZEWE);
                    else if (over_btn) cur = LoadCursor(nullptr, IDC_HAND);
                } else {
                    if (s->dragging_pan || s->dragging_move || s->dragging_probe ||
                        s->hover_probe || s->hover_charge >= 0 || s->tool == TOOL_PAN)
                        cur = LoadCursor(nullptr, IDC_SIZEALL);
                    else
                        cur = LoadCursor(nullptr, IDC_CROSS);
                }
                SetCursor(cur);
                return TRUE;
            }
            break;
        case WM_MOUSEWHEEL:
            if (s) {
                POINT pt = { GET_X_LPARAM(lp), GET_Y_LPARAM(lp) };
                ScreenToClient(hwnd, &pt);
                int delta = GET_WHEEL_DELTA_WPARAM(wp);

                // Scroll the Left Control Rail if cursor is over it!
                if (s->show_hud && pt.x < RAIL_W) {
                    float max_sc = fmaxf(0.0f, s->rail_content_h - (float)s->win_h);
                    s->rail_scroll = fminf(fmaxf(s->rail_scroll - (delta > 0 ? 42.0f : -42.0f), 0.0f), max_sc);
                    return 0;
                }

                // Cursor-centered smooth camera zoom inside Simulation Viewport
                if (point_in_sim_viewport(*s, pt.x, pt.y)) {
                    float wx_before, wy_before;
                    screen_to_world(*s, pt.x, pt.y, wx_before, wy_before);
                    float factor = (delta > 0) ? 0.86f : (1.0f / 0.86f);
                    s->cam_scale = fminf(fmaxf(s->cam_scale * factor, 0.35f), 8.0f);
                    float wx_after, wy_after;
                    screen_to_world(*s, pt.x, pt.y, wx_after, wy_after);
                    s->cam_x += (wx_before - wx_after);
                    s->cam_y += (wy_before - wy_after);
                    s->clear_glow = true;
                }
            }
            return 0;
        case WM_LBUTTONDBLCLK:
            if (s && s->show_hud && GET_X_LPARAM(lp) < RAIL_W) {
                // Double-clicking a slider resets it to its default value!
                int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
                for (const auto& sl : s->sliders) {
                    if (mx >= sl.x0 - 6 && mx <= sl.x1 + 6 && my >= sl.y0 - 8 && my <= sl.y1 + 6) {
                        if (sl.id == SLD_Q_MAG) s->next_q_mag = sl.vdef;
                        if (sl.id == SLD_BZ)    s->Bz = sl.vdef;
                        if (sl.id == SLD_SPEED) s->sim_speed = sl.vdef;
                        if (sl.id == SLD_DAMP)  s->damping = 1.0f;
                        return 0;
                    }
                }
            }
            return 0;
        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
            if (s) {
                int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
                if (s->show_help) { s->show_help = false; return 0; }

                if (msg == WM_LBUTTONDOWN && dispatch_ui_press(*s, mx, my)) {
                    if (s->active_slider != 0) SetCapture(hwnd);
                    return 0;
                }
                // Never allow right/middle clicks on UI panels to leak onto the canvas!
                if (!point_in_sim_viewport(*s, mx, my)) return 0;

                sync_charges_from_gpu(*s);
                update_hover_targets(*s, mx, my);

                float wx, wy;
                screen_to_world(*s, mx, my, wx, wy);
                bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
                bool ctrl  = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
                bool alt   = (GetKeyState(VK_MENU) & 0x8000) != 0;

                // Middle-drag or Pan tool -> Pan camera
                if (msg == WM_MBUTTONDOWN || (msg == WM_LBUTTONDOWN && s->tool == TOOL_PAN) ||
                    (msg == WM_RBUTTONDOWN && shift)) {
                    s->dragging_pan = true;
                    s->pan_mx0 = mx; s->pan_my0 = my;
                    s->pan_cx0 = s->cam_x; s->pan_cy0 = s->cam_y;
                    SetCapture(hwnd);
                    return 0;
                }

                // Probe tool, Alt+Click, or direct grab of hovered green Probe Antenna!
                if (alt || s->tool == TOOL_PROBE || (msg == WM_LBUTTONDOWN && s->hover_probe)) {
                    s->dragging_probe = true;
                    s->probe_x = wx; s->probe_y = wy;
                    s->probe_hist.clear();
                    SetCapture(hwnd);
                    return 0;
                }

                // Grab/Edit tool
                if (s->tool == TOOL_GRAB) {
                    int near_idx = find_charge_at_screen(*s, mx, my, 28.0f);
                    if (msg == WM_LBUTTONDOWN) {
                        s->selected_charge = near_idx;
                        if (near_idx >= 0) {
                            s->dragging_move = true;
                            s->drag_idx = near_idx;
                            SetCapture(hwnd);
                        }
                    } else if (msg == WM_RBUTTONDOWN && near_idx >= 0) {
                        auto& st = s->h_state[near_idx];
                        st.inv_mass = (st.inv_mass <= 0.0f) ? 1.0f : 0.0f;
                        st.vx = st.vy = 0.0f;
                        s->selected_charge = near_idx;
                        s->dirty_upload = true;
                    }
                    return 0;
                }

                // Smart Context interaction on hovered existing charge!
                if (s->hover_charge >= 0) {
                    int idx = s->hover_charge;
                    if (msg == WM_LBUTTONDOWN && !ctrl) {
                        s->selected_charge = idx;
                        s->dragging_move = true;
                        s->drag_idx = idx;
                        SetCapture(hwnd);
                        return 0;
                    } else if (msg == WM_RBUTTONDOWN) {
                        if (s->tool == TOOL_PIN || ctrl) {
                            auto& st = s->h_state[idx];
                            st.inv_mass = (st.inv_mass <= 0.0f) ? 1.0f : 0.0f;
                            st.vx = st.vy = 0.0f;
                            s->selected_charge = idx;
                            s->dirty_upload = true;
                        } else {
                            delete_charge_at(*s, idx);
                        }
                        return 0;
                    }
                }

                // Empty canvas -> Slingshot or Pin new +q / -q charge
                s->selected_charge = -1;
                s->dragging_spawn = true;
                s->drag_q = (msg == WM_LBUTTONDOWN) ? s->next_q_mag : -s->next_q_mag;
                s->drag_pinned = (ctrl || s->tool == TOOL_PIN);
                s->drag_x0 = s->drag_x1 = wx;
                s->drag_y0 = s->drag_y1 = wy;
                SetCapture(hwnd);
            }
            return 0;
        case WM_MOUSEMOVE:
            if (s) {
                int mx = GET_X_LPARAM(lp), my = GET_Y_LPARAM(lp);
                if (s->active_slider != 0) {
                    s->mouse_px = mx; s->mouse_py = my;
                    for (const auto& sl : s->sliders) {
                        if (sl.id == s->active_slider) apply_slider_value(*s, sl, mx);
                    }
                    return 0;
                }

                if (s->dragging_pan) {
                    s->mouse_px = mx; s->mouse_py = my;
                    ViewportRect vp = get_sim_viewport(*s);
                    ViewTransform vt = get_view(*s);
                    float dx = (float)(mx - s->pan_mx0) / (float)std::max(vp.w - 1, 1) * (2.0f * vt.rx);
                    float dy = (float)(my - s->pan_my0) / (float)std::max(vp.h - 1, 1) * (2.0f * vt.ry);
                    s->cam_x = s->pan_cx0 - dx;
                    s->cam_y = s->pan_cy0 + dy;
                    s->clear_glow = true;
                    return 0;
                }

                float wx, wy;
                screen_to_world(*s, mx, my, wx, wy);
                if (s->dragging_probe) {
                    s->mouse_px = mx; s->mouse_py = my;
                    s->probe_x = wx; s->probe_y = wy;
                } else if (s->dragging_spawn) {
                    s->mouse_px = mx; s->mouse_py = my;
                    s->drag_x1 = wx; s->drag_y1 = wy;
                } else if (s->dragging_move && s->drag_idx >= 0 && s->drag_idx < (int)s->h_charges.size()) {
                    s->mouse_px = mx; s->mouse_py = my;
                    sync_charges_from_gpu(*s);
                    s->h_charges[s->drag_idx].x = wx;
                    s->h_charges[s->drag_idx].y = wy;
                    s->h_state[s->drag_idx].vx = 0.0f;
                    s->h_state[s->drag_idx].vy = 0.0f;
                    s->dirty_upload = true;
                } else {
                    update_hover_targets(*s, mx, my);
                }
            }
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_MBUTTONUP:
            if (s) {
                if (s->active_slider != 0) {
                    s->active_slider = 0;
                    ReleaseCapture();
                } else if (s->dragging_spawn) {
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
            if (wp == VK_MENU) return 0;
            break;
        case WM_KEYDOWN:
            if (!s) break;
            switch (wp) {
                case VK_ESCAPE:
                    if (s->show_help) s->show_help = false;
                    else { s->running = false; PostQuitMessage(0); }
                    break;
                case VK_F1:
                case VK_OEM_2:  s->show_help = !s->show_help; break; // '?' / '/'
                case VK_SPACE:  s->paused = !s->paused; break;
                case VK_TAB:    s->show_probe = !s->show_probe; s->clear_glow = true; break;
                case VK_DELETE:
                case VK_BACK:   delete_charge_at(*s, s->selected_charge); break;
                case '1':       s->mode = 0; break;
                case '2':       s->mode = 1; break;
                case '3':       s->mode = 2; break;
                case '4':       s->mode = 3; break;
                case 'F':       s->show_sparks = !s->show_sparks; s->clear_glow = true; break;
                case 'A':       s->show_arrows = !s->show_arrows; break;
                case 'T':       s->show_trails = !s->show_trails; if (s->show_trails) reset_trails(*s); break;
                case 'G':       s->show_grid   = !s->show_grid; break;
                case 'W':       s->hann_window = !s->hann_window; break;
                case 'H':       s->show_hud = !s->show_hud; s->clear_glow = true; break;
                case 'S':       s->request_snapshot = true; show_toast(*s, "Saved out/studio_capture.ppm"); break;
                case 'P':       load_studio_preset(*s, s->preset + 1); break;
                case 'R':       load_studio_preset(*s, s->preset); break;
                case '0':       s->cam_x = 0.0f; s->cam_y = 0.0f; s->cam_scale = 2.0f; s->clear_glow = true; break;
                case 'Q':       s->next_q_mag = fmaxf(s->next_q_mag - 0.25f, 0.25f); break;
                case 'E':       s->next_q_mag = fminf(s->next_q_mag + 0.25f, 4.0f);  break;
                case VK_OEM_MINUS: s->Bz = fmaxf(s->Bz - 0.25f, -4.0f); break;
                case VK_OEM_PLUS:  s->Bz = fminf(s->Bz + 0.25f,  4.0f); break;
                case VK_OEM_4:  s->sim_speed = fmaxf(s->sim_speed * 0.75f, 0.10f); break;
                case VK_OEM_6:  s->sim_speed = fminf(s->sim_speed * 1.33f, 3.00f); break;
                case 'C':
                    s->h_charges.clear(); s->h_state.clear(); s->trails.clear();
                    s->selected_charge = -1; s->dirty_upload = true; s->clear_glow = true;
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
    SetProcessDPIAware();

    StudioApp app;
    g_studio = &app;
    int bench_frames = 0;
    int start_preset = PRESET_BINARY_DIPOLE;
    bool ui_snap_cli = false;
    int pos_arg = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--preset") && i + 1 < argc) start_preset = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) app.mode = std::min(std::max(atoi(argv[++i]), 0), 3);
        else if (!strcmp(argv[i], "--bench-frames") && i + 1 < argc) bench_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ui-snapshot") && i + 1 < argc) {
            app.ui_snapshot_path = argv[++i];
            ui_snap_cli = true;
            if (bench_frames == 0) bench_frames = 45;
        } else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            int val = atoi(argv[i]);
            if (pos_arg == 0) { app.win_w = val; app.win_h = (val * 67) / 100; pos_arg++; }
            else              { app.win_h = val; pos_arg++; }
        }
    }

    if (bench_frames > 0) app.vsync = false;
    load_studio_preset(app, start_preset);

    // ---- Win32 + WGL setup ------------------------------------------------
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC | CS_DBLCLKS;
    wc.lpfnWndProc = StudioWndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "EmFieldStudioWorkbenchClass";
    RegisterClassA(&wc);

    DWORD style = WS_OVERLAPPEDWINDOW;
    RECT rc = {0, 0, app.win_w, app.win_h};
    AdjustWindowRect(&rc, style, FALSE);

    bool show_win = (bench_frames == 0) || ui_snap_cli;
    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, "EM Field & Plasma Studio (CUDA-OpenGL Workbench + Live cuFFT)",
        style | (show_win ? WS_VISIBLE : 0),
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
    init_studio_fonts(hdc);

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
    printf("CUDA Device : %s (%d SMs), Window: %dx%d, PBO: %dx%d, Preset: %s\n",
           prop.name, prop.multiProcessorCount, app.win_w, app.win_h,
           app.W, app.H, preset_title(app.preset));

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
        if (app.toast_frames > 0) app.toast_frames--;

        uchar4* d_rgba = nullptr;
        size_t mapped_bytes = 0;
        CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_pbo, 0));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_rgba, &mapped_bytes, cuda_pbo));

        CUDA_CHECK(cudaEventRecord(ev0));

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

        compute_field_view_kernel<<<grid, block>>>(d_field, app.W, app.H, vt, app.d_charges, nc);

        if (app.show_sparks) {
            int g_blocks = (int)((n_pix + 255) / 256);
            decay_glow_kernel<<<g_blocks, 256>>>(d_glow, (int)n_pix, app.paused ? 0.96f : 0.90f);
            if (!app.paused && nc > 0) {
                step_tracers_kernel<<<NUM_TRACERS / 256, 256>>>(
                    d_tracers, NUM_TRACERS, d_field, d_glow,
                    app.W, app.H, vt, app.d_charges, nc, app.frame_idx, true);
            }
        }

        render_studio_pbo_kernel<<<grid, block>>>(
            d_rgba, d_field, d_glow, app.W, app.H, vt, app.mode, app.anim_phase, app.show_sparks);

        if (app.show_arrows) {
            sample_arrows_studio_kernel<<<a_grid, a_block>>>(d_field, app.W, app.H, d_arrows, ARROW_GRID_X, ARROW_GRID_Y);
        }
        sample_probe_kernel<<<1, 1>>>(app.d_charges, nc, app.probe_x, app.probe_y, d_probe);

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float frame_cuda_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&frame_cuda_ms, ev0, ev1));

        // Update rolling probe history & execute live GPU cuFFT!
        {
            CUDA_CHECK(cudaMemcpy(&app.latest_probe, d_probe, sizeof(float3), cudaMemcpyDeviceToHost));
            if (!app.paused) {
                app.probe_hist.push_back(make_float2(app.latest_probe.x, app.latest_probe.y));
                if ((int)app.probe_hist.size() > FFT_N) app.probe_hist.pop_front();
            }

            int n_hist = (int)app.probe_hist.size();
            if (app.show_probe && n_hist >= 32) {
                float mean_x = 0.0f;
                for (int i = 0; i < n_hist; i++) mean_x += app.probe_hist[i].x;
                mean_x /= (float)n_hist;

                std::fill(h_fft_in.begin(), h_fft_in.end(), 0.0f);
                float win_gain = app.hann_window ? 2.0f : 1.0f;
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
                    if (k < 72 && amp > app.peak_amp) {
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
            save_ppm_bottom_up("out/studio_capture.ppm", h_img.data(), app.W, app.H);
            app.request_snapshot = false;
        }

        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_pbo, 0));

        // Sync charge positions for accurate hover picking & trails
        if (nc > 0 && nc <= 256 && !app.dragging_move) {
            CUDA_CHECK(cudaMemcpy(app.h_charges.data(), app.d_charges, nc * sizeof(Charge), cudaMemcpyDeviceToHost));
            if (app.show_trails && !app.paused) {
                int nt = std::min(nc, TRAIL_MAX_CHARGES);
                if ((int)app.trails.size() < nt) app.trails.resize(nt);
                for (int i = 0; i < nt; i++) {
                    app.trails[i].push_back(make_float2(app.h_charges[i].x, app.h_charges[i].y));
                    if ((int)app.trails[i].size() > TRAIL_LEN) app.trails[i].pop_front();
                }
            }
            if (app.mouse_in_vp && !app.dragging_spawn && !app.dragging_pan && !app.dragging_probe) {
                update_hover_targets(app, app.mouse_px, app.mouse_py);
            }
        }
        if (app.show_arrows) {
            CUDA_CHECK(cudaMemcpy(h_arrows.data(), d_arrows, h_arrows.size() * sizeof(float2), cudaMemcpyDeviceToHost));
        }

        // ---- Draw Pass A: Simulation Viewport (clipped strictly to non-UI rect!) ----
        glDisable(GL_SCISSOR_TEST);
        glClearColor(0.035f, 0.048f, 0.078f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        ViewportRect vp = get_sim_viewport(app);
        glViewport(vp.x, vp.gl_y, vp.w, vp.h);
        glEnable(GL_SCISSOR_TEST);
        glScissor(vp.x, vp.gl_y, vp.w, vp.h);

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

        draw_sim_canvas_overlays(app, h_arrows);
        glDisable(GL_SCISSOR_TEST);

        // ---- Draw Pass B: Docked Workbench UI (Left Rail + Bottom Strip + Modal) ----
        draw_workbench_ui(app);

        // Optional full-window framebuffer capture (verifies actual OpenGL UI pixels!)
        bool last_bench = (bench_frames > 0 && total_frames == bench_frames - 1);
        if (app.request_ui_snapshot || (ui_snap_cli && last_bench)) {
            glFinish();
            glReadBuffer(GL_BACK);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            std::vector<uchar4> win_px((size_t)app.win_w * app.win_h);
            glReadPixels(0, 0, app.win_w, app.win_h, GL_RGBA, GL_UNSIGNED_BYTE, win_px.data());
            save_ppm_bottom_up(app.ui_snapshot_path.c_str(), win_px.data(), app.win_w, app.win_h);
            app.request_ui_snapshot = false;
        }

        SwapBuffers(hdc);

        frames_since_hud++;
        total_frames++;

        auto now = std::chrono::high_resolution_clock::now();
        double elapsed_s = std::chrono::duration<double>(now - t_fps0).count();
        if (elapsed_s >= 0.20) {
            app.hud_fps = frames_since_hud / elapsed_s;
            app.hud_cuda_ms = cuda_ms_acc / frames_since_hud;
            char title[256];
            snprintf(title, sizeof(title),
                     "EM Field & Plasma Studio | %s | %d charges | Bz=%+.2f | %.0f FPS | CUDA %.2f ms  [? for Help]",
                     preset_title(app.preset), nc, app.Bz, app.hud_fps, app.hud_cuda_ms);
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

    if (g_font_ui.base)   glDeleteLists(g_font_ui.base, 96);
    if (g_font_mono.base) glDeleteLists(g_font_mono.base, 96);
    glDeleteTextures(1, &tex);
    p_glDeleteBuffers(1, &pbo);
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(hglrc);
    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}
