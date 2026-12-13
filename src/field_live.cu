// field_live.cu — Enhanced real-time EM field sandbox via CUDA-OpenGL PBO interop.
//
// Zero external dependencies beyond Windows SDK + CUDA Toolkit:
//   nvcc -O3 -arch=sm_75 -o field_live.exe src\field_live.cu -lopengl32 -luser32 -lgdi32
//
// Interactive controls:
//   Left click / drag    spawn +q charge (drag to slingshot with velocity)
//   Right click / drag   spawn -q charge (drag to slingshot with velocity)
//   Ctrl + Left/Right    spawn pinned (fixed) +q / -q charge
//   Shift + Left drag    grab and move nearest charge (or Middle drag)
//   Mouse wheel          adjust next charge magnitude |q| (0.25 .. 4.0)
//   1 / 2 / 3            views: 1 Potential+Contours, 2 Flowing LIC Field Lines, 3 E-Direction+LIC
//   P                    cycle presets (Orbiting Dipole, Quadrupole, Capacitor, 64 Plasma, 256 Ring)
//   A                    toggle GPU-sampled 24x24 electric field vector arrows
//   T                    toggle glowing charge motion trails
//   H                    toggle on-screen HUD
//   Space                pause / resume physics
//   [ / ]                decrease / increase simulation speed
//   S                    save current frame to out\live_capture.ppm
//   C / R                clear all charges / reset current preset
//   V                    toggle VSync
//   Esc                  quit
//
// Headless / automated verification:
//   field_live.exe [size] [--random K] [--preset 0..4] [--mode 0..2] [--bench-frames F]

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
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include "field_math.h"

// Force NVIDIA GPU on Windows Optimus laptops so OpenGL and CUDA share the Quadro T2000.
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

#define TILE_CHARGES     256
#define MAX_LIVE_CHARGES 4096
#define ARROW_GRID       24
#define TRAIL_MAX_CHARGES 64
#define TRAIL_LEN        56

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

// Per-charge dynamic state (kept separate from Charge {x,y,q} so field_math.h is reused directly).
struct ChargeDyn {
    float vx, vy;
    float ax, ay;
    float inv_mass; // 0.0f = pinned (immovable) charge, 1.0f = free charge
};

// ---------------------------------------------------------------------------
// Race-free Velocity Verlet physics kernels (double-buffered Charge arrays).
__device__ __forceinline__ float2 compute_accel(int i, const Charge* __restrict__ charges,
                                                int n_charges, float trap_k, float force_scale)
{
    Charge ci = charges[i];
    float fx = -trap_k * ci.x;
    float fy = -trap_k * ci.y;
    const float soft2 = 0.02f;

    for (int j = 0; j < n_charges; j++) {
        if (j == i) continue;
        Charge cj = charges[j];
        float dx = ci.x - cj.x;
        float dy = ci.y - cj.y;
        float r2 = dx * dx + dy * dy + soft2;
        float inv_r = rsqrtf(r2);
        float inv_r3 = inv_r * inv_r * inv_r;
        float coeff = force_scale * ci.q * cj.q * inv_r3;
        fx += coeff * dx;
        fy += coeff * dy;
    }
    return make_float2(fx, fy);
}

__global__ void init_accel_kernel(const Charge* __restrict__ charges, ChargeDyn* dyn,
                                  int n_charges, float trap_k, float force_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_charges) return;
    if (dyn[i].inv_mass <= 0.0f) {
        dyn[i].ax = 0.0f;
        dyn[i].ay = 0.0f;
        return;
    }
    float2 a = compute_accel(i, charges, n_charges, trap_k, force_scale);
    dyn[i].ax = a.x * dyn[i].inv_mass;
    dyn[i].ay = a.y * dyn[i].inv_mass;
}

// Phase 1: half-kick velocity + drift position into out_charges (zero read/write race).
__global__ void verlet_drift_kernel(const Charge* __restrict__ in_charges,
                                    Charge* __restrict__ out_charges,
                                    ChargeDyn* __restrict__ dyn,
                                    int n_charges, float dt, float L)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_charges) return;

    Charge c = in_charges[i];
    ChargeDyn d = dyn[i];
    if (d.inv_mass > 0.0f) {
        d.vx += 0.5f * d.ax * dt;
        d.vy += 0.5f * d.ay * dt;
        c.x  += d.vx * dt;
        c.y  += d.vy * dt;

        float bound = 0.95f * L;
        if (c.x < -bound) { c.x = -bound; d.vx =  fabsf(d.vx); }
        if (c.x >  bound) { c.x =  bound; d.vx = -fabsf(d.vx); }
        if (c.y < -bound) { c.y = -bound; d.vy =  fabsf(d.vy); }
        if (c.y >  bound) { c.y =  bound; d.vy = -fabsf(d.vy); }
        dyn[i] = d;
    }
    out_charges[i] = c;
}

// Phase 2: recompute acceleration at new positions + complete velocity kick + damping.
__global__ void verlet_kick_kernel(const Charge* __restrict__ charges,
                                   ChargeDyn* __restrict__ dyn,
                                   int n_charges, float dt,
                                   float trap_k, float damping, float force_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_charges) return;

    ChargeDyn d = dyn[i];
    if (d.inv_mass <= 0.0f) return;

    float2 a = compute_accel(i, charges, n_charges, trap_k, force_scale);
    d.ax = a.x * d.inv_mass;
    d.ay = a.y * d.inv_mass;
    d.vx = (d.vx + 0.5f * d.ax * dt) * damping;
    d.vy = (d.vy + 0.5f * d.ay * dt) * damping;
    dyn[i] = d;
}

// ---------------------------------------------------------------------------
// Pass 1: Shared-memory tiled EM field kernel writing float4(Ex, Ey, V, signed_min_r2).
__global__ void compute_field_kernel(float4* __restrict__ field, int W, int H, float L,
                                     const Charge* __restrict__ charges, int n_charges)
{
    __shared__ Charge s_charges[TILE_CHARGES];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    bool inside = (row < H && col < W);

    float px = inside ? grid_coord(col, W, L) : 0.0f;
    float py = inside ? grid_coord(row, H, L) : 0.0f;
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

// Tiny sampling kernel for the 24x24 vector arrow overlay (O(1) regardless of charge count).
__global__ void sample_arrows_kernel(const float4* __restrict__ field, int W, int H,
                                     float2* __restrict__ arrows, int G)
{
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= G || gy >= G) return;

    int col = (int)(((gx + 0.5f) / G) * (W - 1));
    int row = (int)(((gy + 0.5f) / G) * (H - 1));
    float4 f = field[row * W + col];
    arrows[gy * G + gx] = make_float2(f.x, f.y);
}

// ---------------------------------------------------------------------------
// Pass 2: Animated GPU LIC + anti-aliased equipotentials + direction shading into PBO.
__device__ __forceinline__ unsigned char to_u8(float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return (unsigned char)(x * 255.0f + 0.5f);
}

// Smooth 2D value noise for crisp GPU Line Integral Convolution.
__device__ __forceinline__ float hash21(int ix, int iy)
{
    unsigned int h = (unsigned int)ix * 374761393u + (unsigned int)iy * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float value_noise(float x, float y)
{
    int ix = (int)floorf(x);
    int iy = (int)floorf(y);
    float fx = x - ix;
    float fy = y - iy;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float n00 = hash21(ix,     iy);
    float n10 = hash21(ix + 1, iy);
    float n01 = hash21(ix,     iy + 1);
    float n11 = hash21(ix + 1, iy + 1);
    float nx0 = n00 + fx * (n10 - n00);
    float nx1 = n01 + fx * (n11 - n01);
    return nx0 + fy * (nx1 - nx0);
}

// Advect forward and backward along E-hat in pixel space for animated flowing LIC.
// Using cos(freq * k + anim_phase) causes pulses to stream forward along +E (from +q to -q).
__device__ float compute_animated_lic(const float4* __restrict__ field, int W, int H,
                                      int col, int row, float anim_phase)
{
    const int STEPS = 11;
    const float STEP_PX = 1.35f;
    const float NOISE_SCALE = 0.24f;
    const float WAVE_FREQ = 0.52f;

    float accum = 0.0f;
    float wsum = 0.0f;

    // Center sample (k = 0)
    {
        float n = value_noise(col * NOISE_SCALE, row * NOISE_SCALE);
        float w = 0.55f + 0.45f * cosf(anim_phase);
        accum += n * w;
        wsum += w;
    }

    // Advect both +E (dir = +1) and -E (dir = -1)
    for (int dir = -1; dir <= 1; dir += 2) {
        float x = (float)col + 0.5f;
        float y = (float)row + 0.5f;
        for (int s = 1; s <= STEPS; s++) {
            int ix = min(max((int)x, 0), W - 1);
            int iy = min(max((int)y, 0), H - 1);
            float4 f = field[iy * W + ix];
            float mag = hypotf(f.x, f.y);
            if (mag < 1e-6f) break;
            float inv_m = (float)dir * STEP_PX / mag;
            x += f.x * inv_m;
            y += f.y * inv_m;
            if (x < 0.0f || x >= (float)W || y < 0.0f || y >= (float)H) break;

            float k = (float)(dir * s);
            float hanning = 0.5f * (1.0f + cosf(3.14159265f * (float)s / (float)(STEPS + 1)));
            float pulse = 0.50f + 0.50f * cosf(WAVE_FREQ * k + anim_phase);
            float w = hanning * pulse;
            accum += value_noise(x * NOISE_SCALE, y * NOISE_SCALE) * w;
            wsum += w;
        }
    }

    float lic = (wsum > 1e-5f) ? (accum / wsum) : 0.5f;
    // Slight S-curve contrast boost so streamlines pop crisply.
    lic = fminf(fmaxf((lic - 0.5f) * 2.1f + 0.5f, 0.0f), 1.0f);
    return lic;
}

// Inferno-inspired perceptual colormap for |E| magnitude in Flowing LIC mode.
__device__ __forceinline__ float3 inferno_palette(float t)
{
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float r = fminf(fmaxf(1.45f * powf(t, 0.72f) - 0.10f * sinf(3.14159f * t), 0.0f), 1.0f);
    float g = fminf(fmaxf(1.15f * powf(t, 1.85f) + 0.04f * t, 0.0f), 1.0f);
    float b = fminf(fmaxf(0.10f + 0.58f * sinf(3.14159f * powf(t, 0.80f)) + 0.65f * powf(t, 3.8f), 0.0f), 1.0f);
    return make_float3(r, g, b);
}

__global__ void render_pbo_kernel(uchar4* __restrict__ pbo_rgba,
                                  const float4* __restrict__ field,
                                  int W, int H, float L, int mode, float anim_phase)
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

    float r = 0.0f, g = 0.0f, b = 0.0f;

    if (mode == 0) {
        // Mode 1: Diverging potential + gradient-normalized uniform-width equipotentials + subtle LIC
        float tv = tanhf(0.45f * v);
        if (tv >= 0.0f) {
            r = 0.05f + 0.90f * powf(tv, 0.72f);
            g = 0.07f + 0.42f * tv * tv;
            b = 0.11f + 0.14f * tv * (1.0f - tv);
        } else {
            float u = -tv;
            r = 0.05f + 0.10f * u * (1.0f - u);
            g = 0.07f + 0.56f * powf(u, 0.85f);
            b = 0.12f + 0.86f * powf(u, 0.70f);
        }

        // Uniform pixel-width equipotential lines using |grad V| = |E| in pixel units!
        float pixel_size = (2.0f * L) / (float)(W - 1);
        float spacing = 0.42f; // potential step between equipotentials
        float v_scaled = v / spacing;
        float dist_v = fabsf(v_scaled - roundf(v_scaled));
        float grad_px = fmaxf(emag * pixel_size / spacing, 1e-4f);
        float px_dist = dist_v / grad_px; // distance in screen pixels to nearest equipotential
        // Anti-aliased 1.25px crisp line, faded where lines pack tighter than 3px near singularities
        float density_fade = fminf(fmaxf(1.0f - grad_px * 2.2f, 0.0f), 1.0f);
        float line = (1.0f - fminf(fmaxf((px_dist - 0.35f) / 1.15f, 0.0f), 1.0f)) * density_fade;

        float lic = compute_animated_lic(field, W, H, col, row, anim_phase);
        float flow_boost = 0.86f + 0.28f * lic;
        r = r * flow_boost + 0.42f * line;
        g = g * flow_boost + 0.48f * line;
        b = b * flow_boost + 0.54f * line;
    } else if (mode == 1) {
        // Mode 2: Flowing GPU LIC streamlines colored by log(|E|) inferno + potential tint
        float lic = compute_animated_lic(field, W, H, col, row, anim_phase);
        float t_e = tanhf(0.30f * log1pf(emag * 1.4f));
        float3 col_e = inferno_palette(t_e);

        // Subtle cool/warm tint from potential sign so + and - sources read immediately
        float tv = tanhf(0.35f * v);
        float tint_r = col_e.x + 0.10f * fmaxf(tv, 0.0f);
        float tint_g = col_e.y + 0.04f * fabsf(tv);
        float tint_b = col_e.z + 0.18f * fmaxf(-tv, 0.0f);

        float shade = 0.28f + 1.08f * lic;
        r = tint_r * shade;
        g = tint_g * shade;
        b = tint_b * shade;
    } else {
        // Mode 3: Electric field direction hue wheel + animated LIC streamlines + iso-|E| contours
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

        float lic = compute_animated_lic(field, W, H, col, row, anim_phase);
        float lum = (0.16f + 0.84f * tanhf(0.32f * log1pf(emag))) * (0.62f + 0.65f * lic);
        float contour = powf(fmaxf(1.0f - fabsf(sinf(3.0f * log1pf(emag))), 0.0f), 18.0f);
        r = cr * lum + 0.24f * contour;
        g = cg * lum + 0.24f * contour;
        b = cb * lum + 0.24f * contour;
    }

    // Soft glowing halo at each charge position (crisp +/- symbols drawn in OpenGL pass)
    if (min_r2 < 0.0045f) {
        float halo = expf(-min_r2 / 0.00085f);
        float hr = (min_q >= 0.0f) ? 1.00f : 0.35f;
        float hg = (min_q >= 0.0f) ? 0.62f : 0.90f;
        float hb = (min_q >= 0.0f) ? 0.25f : 1.00f;
        r = r * (1.0f - 0.7f * halo) + hr * halo;
        g = g * (1.0f - 0.7f * halo) + hg * halo;
        b = b * (1.0f - 0.7f * halo) + hb * halo;
    }

    pbo_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
}

// ---------------------------------------------------------------------------
// Presets and interactive state
enum Preset {
    PRESET_ORBITING_DIPOLE = 0,
    PRESET_QUADRUPOLE      = 1,
    PRESET_CAPACITOR       = 2,
    PRESET_PLASMA_64       = 3,
    PRESET_RING_256        = 4,
    PRESET_COUNT           = 5
};

static const char* preset_name(int p)
{
    switch (p) {
        case PRESET_ORBITING_DIPOLE: return "Orbiting Dipole";
        case PRESET_QUADRUPOLE:      return "Quadrupole Dance";
        case PRESET_CAPACITOR:       return "Capacitor + Free Charges";
        case PRESET_PLASMA_64:       return "64-Charge Plasma";
        case PRESET_RING_256:        return "256-Charge Ring";
        default:                     return "Custom";
    }
}

static const char* mode_name(int m)
{
    switch (m) {
        case 0: return "Potential + Equipotentials";
        case 1: return "Flowing Field Lines (LIC)";
        default: return "E-Direction + LIC";
    }
}

struct AppState {
    int   W = 900, H = 900;       // GPU render texture size (square physics domain)
    int   win_w = 900, win_h = 900; // Actual window client size (supports resize)
    float L = 2.0f;
    int   mode = 1;               // Default to Flowing Field Lines (LIC)!
    int   preset = PRESET_ORBITING_DIPOLE;
    bool  paused = false;
    bool  vsync = true;
    bool  show_arrows = false;
    bool  show_trails = true;
    bool  show_hud = true;
    bool  running = true;
    bool  request_snapshot = false;

    float sim_speed = 1.0f;
    float next_q_mag = 1.0f;
    float anim_phase = 0.0f;

    std::vector<Charge>    h_charges;
    std::vector<ChargeDyn> h_dyn;
    std::vector<std::deque<float2>> trails;

    Charge*    d_charges = nullptr;
    Charge*    d_charges_next = nullptr;
    ChargeDyn* d_dyn = nullptr;
    bool       dirty_upload = true;

    float trap_k = 0.0f;
    float damping = 1.0f;
    float force_scale = 1.0f;

    // Interactive mouse drag state
    bool  dragging_spawn = false;
    bool  dragging_move  = false;
    int   drag_idx       = -1;
    float drag_q         = 1.0f;
    bool  drag_pinned    = false;
    float drag_x0 = 0.0f, drag_y0 = 0.0f;
    float drag_x1 = 0.0f, drag_y1 = 0.0f;

    // Live stats for HUD
    double hud_fps = 0.0;
    double hud_cuda_ms = 0.0;
    char   gpu_name[128] = "CUDA GPU";
};

static void reset_trails(AppState& s)
{
    s.trails.clear();
    int n = std::min((int)s.h_charges.size(), TRAIL_MAX_CHARGES);
    s.trails.resize(n);
    for (int i = 0; i < n; i++) {
        s.trails[i].push_back(make_float2(s.h_charges[i].x, s.h_charges[i].y));
    }
}

static void sync_from_gpu(AppState& s)
{
    int nc = (int)s.h_charges.size();
    if (nc > 0 && !s.dirty_upload) {
        CUDA_CHECK(cudaMemcpy(s.h_charges.data(), s.d_charges, nc * sizeof(Charge), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s.h_dyn.data(),     s.d_dyn,     nc * sizeof(ChargeDyn), cudaMemcpyDeviceToHost));
    }
}

static void load_preset(AppState& s, int preset, int random_override = 0)
{
    s.h_charges.clear();
    s.h_dyn.clear();
    s.dragging_spawn = false;
    s.dragging_move = false;
    s.drag_idx = -1;

    if (random_override > 0) {
        srand(42);
        s.trap_k = 0.9f;
        s.damping = 0.997f;
        s.force_scale = 0.04f;
        for (int i = 0; i < random_override && i < MAX_LIVE_CHARGES; i++) {
            float x = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.75f * s.L;
            float y = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.75f * s.L;
            float q = (i % 2 == 0) ? 1.0f : -1.0f;
            s.h_charges.push_back({x, y, q});
            s.h_dyn.push_back({-0.4f * y, 0.4f * x, 0.0f, 0.0f, 1.0f});
        }
        reset_trails(s);
        s.dirty_upload = true;
        return;
    }

    s.preset = ((preset % PRESET_COUNT) + PRESET_COUNT) % PRESET_COUNT;
    switch (s.preset) {
        case PRESET_ORBITING_DIPOLE: {
            s.trap_k = 0.0f;
            s.damping = 1.0f;
            s.force_scale = 1.0f;
            float r = 0.55f;
            float d2 = (2.0f * r) * (2.0f * r) + 0.02f;
            float f = (2.0f * r) / (d2 * sqrtf(d2));
            float v = sqrtf(f * r);
            s.h_charges = { {-r, 0.0f, 1.0f}, {r, 0.0f, -1.0f} };
            s.h_dyn     = { {0.0f, v, 0, 0, 1.0f}, {0.0f, -v, 0, 0, 1.0f} };
            break;
        }
        case PRESET_QUADRUPOLE: {
            s.trap_k = 0.55f;
            s.damping = 0.9995f;
            s.force_scale = 0.55f;
            s.h_charges = {
                {-0.65f, -0.65f,  1.0f},
                { 0.65f, -0.65f, -1.0f},
                { 0.65f,  0.65f,  1.0f},
                {-0.65f,  0.65f, -1.0f}
            };
            s.h_dyn = {
                { 0.52f, -0.52f, 0, 0, 1.0f},
                { 0.52f,  0.52f, 0, 0, 1.0f},
                {-0.52f,  0.52f, 0, 0, 1.0f},
                {-0.52f, -0.52f, 0, 0, 1.0f}
            };
            break;
        }
        case PRESET_CAPACITOR: {
            // Two pinned parallel plates (+ top, - bottom) + 6 oscillating free test charges
            s.trap_k = 0.15f;
            s.damping = 0.996f;
            s.force_scale = 0.14f;
            const int per_plate = 13;
            for (int i = 0; i < per_plate; i++) {
                float x = -1.2f + 2.4f * (float)i / (per_plate - 1);
                s.h_charges.push_back({x,  0.95f,  0.45f});
                s.h_dyn.push_back({0, 0, 0, 0, 0.0f}); // pinned
                s.h_charges.push_back({x, -0.95f, -0.45f});
                s.h_dyn.push_back({0, 0, 0, 0, 0.0f}); // pinned
            }
            for (int i = 0; i < 6; i++) {
                float x = -1.0f + 0.4f * i;
                float q = (i % 2 == 0) ? 0.8f : -0.8f;
                float y = (i % 2 == 0) ? 0.45f : -0.45f;
                s.h_charges.push_back({x, y, q});
                s.h_dyn.push_back({0.55f * ((i % 2 == 0) ? 1.0f : -1.0f), 0.0f, 0, 0, 1.0f});
            }
            break;
        }
        case PRESET_PLASMA_64: {
            srand(42);
            s.trap_k = 1.0f;
            s.damping = 0.997f;
            s.force_scale = 0.06f;
            for (int i = 0; i < 64; i++) {
                float x = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.7f * s.L;
                float y = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.7f * s.L;
                float q = (i % 2 == 0) ? 1.0f : -1.0f;
                s.h_charges.push_back({x, y, q});
                s.h_dyn.push_back({-0.5f * y, 0.5f * x, 0, 0, 1.0f});
            }
            break;
        }
        case PRESET_RING_256: {
            s.trap_k = 0.9f;
            s.damping = 0.997f;
            s.force_scale = 0.02f;
            const int K = 256;
            for (int i = 0; i < K; i++) {
                float a = 2.0f * 3.14159265f * i / K;
                float rad = (i % 2 == 0) ? 1.15f : 0.75f;
                float x = rad * cosf(a);
                float y = rad * sinf(a);
                float q = (i % 2 == 0) ? 1.0f : -1.0f;
                s.h_charges.push_back({x, y, q});
                s.h_dyn.push_back({-0.6f * y, 0.6f * x, 0, 0, 1.0f});
            }
            break;
        }
    }
    reset_trails(s);
    s.dirty_upload = true;
}

static void pixel_to_world(const AppState& s, int mx, int my, float& wx, float& wy)
{
    int cw = std::max(s.win_w, 1);
    int ch = std::max(s.win_h, 1);
    wx = -s.L + 2.0f * s.L * (float)mx / (float)(cw - 1);
    wy =  s.L - 2.0f * s.L * (float)my / (float)(ch - 1);
}

static int find_nearest_charge(const AppState& s, float wx, float wy, float max_dist)
{
    int best = -1;
    float best_d2 = max_dist * max_dist;
    for (int i = 0; i < (int)s.h_charges.size(); i++) {
        float dx = s.h_charges[i].x - wx;
        float dy = s.h_charges[i].y - wy;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; best = i; }
    }
    return best;
}

static void finish_spawn_charge(AppState& s)
{
    if ((int)s.h_charges.size() >= MAX_LIVE_CHARGES) return;
    sync_from_gpu(s);
    float vx = s.drag_pinned ? 0.0f : (s.drag_x1 - s.drag_x0) * 1.8f;
    float vy = s.drag_pinned ? 0.0f : (s.drag_y1 - s.drag_y0) * 1.8f;
    if (hypot(vx, vy) < 0.06f) { vx = 0.0f; vy = 0.0f; }

    s.h_charges.push_back({s.drag_x0, s.drag_y0, s.drag_q});
    s.h_dyn.push_back({vx, vy, 0.0f, 0.0f, s.drag_pinned ? 0.0f : 1.0f});
    if ((int)s.trails.size() < TRAIL_MAX_CHARGES) {
        std::deque<float2> tr;
        tr.push_back(make_float2(s.drag_x0, s.drag_y0));
        s.trails.push_back(std::move(tr));
    }
    if (s.trap_k == 0.0f && s.h_charges.size() > 2) {
        s.trap_k = 0.45f;
        s.damping = 0.9985f;
    }
    s.dirty_upload = true;
}

static void save_ppm_snapshot(const char* path, const uchar4* rgba, int W, int H)
{
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Could not write %s\n", path); return; }
    fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::vector<unsigned char> row_rgb(W * 3);
    // Flip Y because OpenGL row 0 is bottom while PPM row 0 is top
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

// ---------------------------------------------------------------------------
// OpenGL 2D overlays (trails, vectors, charge markers, slingshot preview, HUD)
static GLuint g_font_base = 0;

static void init_hud_font(HDC hdc)
{
    HFONT font = CreateFontA(
        -14, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        ANSI_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, "Consolas");
    HFONT old_font = (HFONT)SelectObject(hdc, font);
    g_font_base = glGenLists(96);
    wglUseFontBitmapsA(hdc, 32, 96, g_font_base);
    SelectObject(hdc, old_font);
    DeleteObject(font);
}

static void draw_hud_text(float x_px, float y_px, const char* text)
{
    if (!g_font_base) return;
    glRasterPos2f(x_px, y_px);
    glPushAttrib(GL_LIST_BIT);
    glListBase(g_font_base - 32);
    glCallLists((GLsizei)strlen(text), GL_UNSIGNED_BYTE, text);
    glPopAttrib();
}

static void draw_circle_outline(float cx, float cy, float rad, int segs)
{
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < segs; i++) {
        float a = 2.0f * 3.14159265f * i / segs;
        glVertex2f(cx + rad * cosf(a), cy + rad * sinf(a));
    }
    glEnd();
}

static void draw_overlays(const AppState& app, const std::vector<float2>& h_arrows)
{
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_LINE_SMOOTH);

    float invL = 1.0f / app.L;

    // 1. Optional 24x24 electric field vector arrows
    if (app.show_arrows && (int)h_arrows.size() == ARROW_GRID * ARROW_GRID) {
        glLineWidth(1.25f);
        float cell = 2.0f / ARROW_GRID;
        float max_len = cell * 0.42f;
        glBegin(GL_LINES);
        for (int gy = 0; gy < ARROW_GRID; gy++) {
            for (int gx = 0; gx < ARROW_GRID; gx++) {
                float2 e = h_arrows[gy * ARROW_GRID + gx];
                float mag = hypotf(e.x, e.y);
                if (mag < 1e-4f) continue;
                float ux = e.x / mag, uy = e.y / mag;
                float scale = max_len * (0.45f + 0.55f * tanhf(0.35f * log1pf(mag)));
                float alpha = 0.25f + 0.55f * tanhf(0.40f * log1pf(mag));
                float cx = -1.0f + (gx + 0.5f) * cell;
                float cy = -1.0f + (gy + 0.5f) * cell;
                float x0 = cx - 0.5f * ux * scale;
                float y0 = cy - 0.5f * uy * scale;
                float x1 = cx + 0.5f * ux * scale;
                float y1 = cy + 0.5f * uy * scale;

                glColor4f(0.95f, 0.97f, 1.0f, alpha);
                glVertex2f(x0, y0); glVertex2f(x1, y1);
                // Arrowhead wings
                float hlen = 0.28f * scale;
                float px = -uy * hlen * 0.55f, py = ux * hlen * 0.55f;
                glVertex2f(x1, y1); glVertex2f(x1 - ux * hlen + px, y1 - uy * hlen + py);
                glVertex2f(x1, y1); glVertex2f(x1 - ux * hlen - px, y1 - uy * hlen - py);
            }
        }
        glEnd();
    }

    // 2. Glowing charge motion trails (for up to TRAIL_MAX_CHARGES)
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
                a = a * a * 0.65f;
                if (pos) glColor4f(1.0f, 0.72f, 0.35f, a);
                else     glColor4f(0.35f, 0.92f, 1.0f, a);
                glVertex2f(tr[k].x * invL, tr[k].y * invL);
            }
            glEnd();
        }
    }

    // 3. Crisp +/- markers inside charges (plus outer ring for pinned charges)
    if ((int)app.h_charges.size() <= 128) {
        glLineWidth(1.6f);
        for (int i = 0; i < (int)app.h_charges.size(); i++) {
            const Charge& c = app.h_charges[i];
            float cx = c.x * invL, cy = c.y * invL;
            float sz = 0.011f * (0.75f + 0.25f * fminf(fabsf(c.q), 4.0f));
            bool pinned = (i < (int)app.h_dyn.size() && app.h_dyn[i].inv_mass <= 0.0f);

            glColor4f(0.08f, 0.08f, 0.12f, 0.92f);
            glBegin(GL_LINES);
            glVertex2f(cx - sz, cy); glVertex2f(cx + sz, cy);
            if (c.q >= 0.0f) {
                glVertex2f(cx, cy - sz); glVertex2f(cx, cy + sz);
            }
            glEnd();

            if (pinned) {
                glColor4f(1.0f, 1.0f, 1.0f, 0.85f);
                draw_circle_outline(cx, cy, sz * 1.9f, 18);
            }
        }
    }

    // 4. Interactive slingshot launch preview arrow
    if (app.dragging_spawn) {
        float x0 = app.drag_x0 * invL, y0 = app.drag_y0 * invL;
        float x1 = app.drag_x1 * invL, y1 = app.drag_y1 * invL;
        bool pos = app.drag_q >= 0.0f;
        glLineWidth(2.2f);
        if (pos) glColor4f(1.0f, 0.78f, 0.35f, 0.95f);
        else     glColor4f(0.40f, 0.95f, 1.0f, 0.95f);
        draw_circle_outline(x0, y0, 0.022f, 24);
        if (!app.drag_pinned && hypotf(x1 - x0, y1 - y0) > 0.02f) {
            glBegin(GL_LINES);
            glVertex2f(x0, y0); glVertex2f(x1, y1);
            float dx = x1 - x0, dy = y1 - y0;
            float len = hypotf(dx, dy);
            float ux = dx / len, uy = dy / len;
            float hl = 0.025f;
            glVertex2f(x1, y1); glVertex2f(x1 - ux * hl - uy * hl * 0.5f, y1 - uy * hl + ux * hl * 0.5f);
            glVertex2f(x1, y1); glVertex2f(x1 - ux * hl + uy * hl * 0.5f, y1 - uy * hl - ux * hl * 0.5f);
            glEnd();
        }
    }

    // 5. Translucent on-screen HUD in pixel coordinates
    if (app.show_hud) {
        glMatrixMode(GL_PROJECTION);
        glPushMatrix();
        glLoadIdentity();
        glOrtho(0.0, (double)app.win_w, (double)app.win_h, 0.0, -1.0, 1.0);
        glMatrixMode(GL_MODELVIEW);
        glPushMatrix();
        glLoadIdentity();

        // Dark glass background card
        float bx0 = 12.0f, by0 = 12.0f, bx1 = 532.0f, by1 = 114.0f;
        glColor4f(0.04f, 0.06f, 0.10f, 0.76f);
        glBegin(GL_QUADS);
        glVertex2f(bx0, by0); glVertex2f(bx1, by0);
        glVertex2f(bx1, by1); glVertex2f(bx0, by1);
        glEnd();
        glLineWidth(1.0f);
        glColor4f(0.35f, 0.65f, 0.95f, 0.45f);
        glBegin(GL_LINE_LOOP);
        glVertex2f(bx0, by0); glVertex2f(bx1, by0);
        glVertex2f(bx1, by1); glVertex2f(bx0, by1);
        glEnd();

        char l1[160], l2[160], l3[160];
        snprintf(l1, sizeof(l1), "CUDA-GL Interop | %s | %.1f FPS | CUDA %.2f ms",
                 app.gpu_name, app.hud_fps, app.hud_cuda_ms);
        snprintf(l2, sizeof(l2), "Charges: %zu | Next |q|: %.2f | Speed: %.2fx | %s%s",
                 app.h_charges.size(), app.next_q_mag, app.sim_speed,
                 mode_name(app.mode), app.paused ? " [PAUSED]" : "");
        snprintf(l3, sizeof(l3), "Preset [P]: %s | Arrows[A]:%s Trails[T]:%s",
                 preset_name(app.preset),
                 app.show_arrows ? "ON" : "OFF",
                 app.show_trails ? "ON" : "OFF");

        glColor4f(0.95f, 0.98f, 1.0f, 0.98f);
        draw_hud_text(22.0f, 30.0f, l1);
        glColor4f(0.75f, 0.92f, 1.0f, 0.95f);
        draw_hud_text(22.0f, 49.0f, l2);
        glColor4f(0.98f, 0.85f, 0.60f, 0.95f);
        draw_hud_text(22.0f, 68.0f, l3);
        glColor4f(0.70f, 0.76f, 0.85f, 0.90f);
        draw_hud_text(22.0f, 88.0f, "L/R Drag: Slingshot +q/-q | Shift+Drag: Move | Ctrl+Click: Pin | Wheel: |q|");
        draw_hud_text(22.0f, 105.0f, "1/2/3: View | Space: Pause | [/]: Speed | S: Save PPM | C/R: Clear/Reset | H: HUD");

        glPopMatrix();
        glMatrixMode(GL_PROJECTION);
        glPopMatrix();
        glMatrixMode(GL_MODELVIEW);
    }

    glDisable(GL_LINE_SMOOTH);
    glDisable(GL_BLEND);
}

// ---------------------------------------------------------------------------
// Win32 message handler
static AppState* g_app = nullptr;

static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp)
{
    AppState* s = g_app;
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
            }
            return 0;
        case WM_MOUSEWHEEL:
            if (s) {
                int delta = GET_WHEEL_DELTA_WPARAM(wp);
                if (delta > 0) s->next_q_mag = fminf(s->next_q_mag + 0.25f, 4.0f);
                else           s->next_q_mag = fmaxf(s->next_q_mag - 0.25f, 0.25f);
            }
            return 0;
        case WM_LBUTTONDOWN:
        case WM_RBUTTONDOWN:
        case WM_MBUTTONDOWN:
            if (s) {
                float wx, wy;
                pixel_to_world(*s, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), wx, wy);
                bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
                bool ctrl  = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
                if (msg == WM_MBUTTONDOWN || (msg == WM_LBUTTONDOWN && shift)) {
                    sync_from_gpu(*s);
                    int idx = find_nearest_charge(*s, wx, wy, 0.22f);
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
                float wx, wy;
                pixel_to_world(*s, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), wx, wy);
                if (s->dragging_spawn) {
                    s->drag_x1 = wx;
                    s->drag_y1 = wy;
                } else if (s->dragging_move && s->drag_idx >= 0 && s->drag_idx < (int)s->h_charges.size()) {
                    sync_from_gpu(*s);
                    s->h_charges[s->drag_idx].x = wx;
                    s->h_charges[s->drag_idx].y = wy;
                    s->h_dyn[s->drag_idx].vx = 0.0f;
                    s->h_dyn[s->drag_idx].vy = 0.0f;
                    s->dirty_upload = true;
                }
            }
            return 0;
        case WM_LBUTTONUP:
        case WM_RBUTTONUP:
        case WM_MBUTTONUP:
            if (s) {
                if (s->dragging_spawn) {
                    pixel_to_world(*s, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), s->drag_x1, s->drag_y1);
                    s->dragging_spawn = false;
                    ReleaseCapture();
                    finish_spawn_charge(*s);
                } else if (s->dragging_move) {
                    s->dragging_move = false;
                    s->drag_idx = -1;
                    ReleaseCapture();
                }
            }
            return 0;
        case WM_KEYDOWN:
            if (!s) break;
            switch (wp) {
                case VK_ESCAPE: s->running = false; PostQuitMessage(0); break;
                case VK_SPACE:  s->paused = !s->paused; break;
                case '1':       s->mode = 0; break;
                case '2':       s->mode = 1; break;
                case '3':       s->mode = 2; break;
                case 'A':       s->show_arrows = !s->show_arrows; break;
                case 'T':       s->show_trails = !s->show_trails; if (s->show_trails) reset_trails(*s); break;
                case 'H':       s->show_hud = !s->show_hud; break;
                case 'S':       s->request_snapshot = true; break;
                case 'P':       load_preset(*s, (s->preset + 1) % PRESET_COUNT); break;
                case 'R':       load_preset(*s, s->preset); break;
                case 'C':
                    s->h_charges.clear();
                    s->h_dyn.clear();
                    s->trails.clear();
                    s->dirty_upload = true;
                    break;
                case VK_OEM_4:  s->sim_speed = fmaxf(s->sim_speed * 0.75f, 0.125f); break; // '['
                case VK_OEM_6:  s->sim_speed = fminf(s->sim_speed * 1.33f, 4.0f);   break; // ']'
                case 'V':
                    s->vsync = !s->vsync;
                    if (p_wglSwapIntervalEXT) p_wglSwapIntervalEXT(s->vsync ? 1 : 0);
                    break;
            }
            return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

static bool load_gl_extensions()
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
    AppState app;
    g_app = &app;
    int random_k = 0;
    int bench_frames = 0;
    int start_preset = PRESET_ORBITING_DIPOLE;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--random") && i + 1 < argc) random_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--preset") && i + 1 < argc) start_preset = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) app.mode = std::min(std::max(atoi(argv[++i]), 0), 2);
        else if (!strcmp(argv[i], "--bench-frames") && i + 1 < argc) bench_frames = atoi(argv[++i]);
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            app.W = app.H = app.win_w = app.win_h = atoi(argv[i]);
        }
    }

    if (bench_frames > 0) app.vsync = false;
    load_preset(app, start_preset, random_k);

    // ---- Create resizable Win32 window + OpenGL context -------------------
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_CROSS);
    wc.lpszClassName = "EmFieldLiveClass";
    RegisterClassA(&wc);

    DWORD style = WS_OVERLAPPEDWINDOW;
    RECT rc = {0, 0, app.W, app.H};
    AdjustWindowRect(&rc, style, FALSE);

    HWND hwnd = CreateWindowExA(
        0, wc.lpszClassName, "EM Field Live (CUDA-OpenGL Interop)",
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
    int pf = ChoosePixelFormat(hdc, &pfd);
    SetPixelFormat(hdc, pf, &pfd);

    HGLRC hglrc = wglCreateContext(hdc);
    wglMakeCurrent(hdc, hglrc);

    if (!load_gl_extensions()) {
        fprintf(stderr, "OpenGL PBO extensions unavailable on renderer: %s\n",
                (const char*)glGetString(GL_RENDERER));
        return 1;
    }
    if (p_wglSwapIntervalEXT) p_wglSwapIntervalEXT(app.vsync ? 1 : 0);
    init_hud_font(hdc);

    printf("GL Renderer : %s (%s)\n",
           (const char*)glGetString(GL_RENDERER),
           (const char*)glGetString(GL_VENDOR));

    // ---- CUDA-OpenGL device verification + PBO registration ---------------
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
    printf("CUDA Device : %s (%d SMs), Canvas: %dx%d, Charges: %zu, Mode: %s\n",
           prop.name, prop.multiProcessorCount, app.W, app.H,
           app.h_charges.size(), mode_name(app.mode));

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

    float4* d_field = nullptr;
    float2* d_arrows = nullptr;
    CUDA_CHECK(cudaMalloc(&d_field,           (size_t)app.W * app.H * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_arrows,          ARROW_GRID * ARROW_GRID * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&app.d_charges,     MAX_LIVE_CHARGES * sizeof(Charge)));
    CUDA_CHECK(cudaMalloc(&app.d_charges_next,MAX_LIVE_CHARGES * sizeof(Charge)));
    CUDA_CHECK(cudaMalloc(&app.d_dyn,         MAX_LIVE_CHARGES * sizeof(ChargeDyn)));

    std::vector<float2> h_arrows(ARROW_GRID * ARROW_GRID);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    dim3 block(16, 16);
    dim3 grid((app.W + block.x - 1) / block.x, (app.H + block.y - 1) / block.y);
    dim3 a_block(8, 8);
    dim3 a_grid((ARROW_GRID + 7) / 8, (ARROW_GRID + 7) / 8);

    // ---- Main animation loop ----------------------------------------------
    auto t_fps0 = std::chrono::high_resolution_clock::now();
    auto t_bench0 = t_fps0;
    int frames_since_title = 0, total_frames = 0;
    double cuda_ms_acc = 0.0, total_cuda_ms = 0.0;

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
            CUDA_CHECK(cudaMemcpy(app.d_dyn,     app.h_dyn.data(),     nc * sizeof(ChargeDyn), cudaMemcpyHostToDevice));
            int p_blocks = (nc + 127) / 128;
            init_accel_kernel<<<p_blocks, 128>>>(app.d_charges, app.d_dyn, nc, app.trap_k, app.force_scale);
            CUDA_CHECK(cudaGetLastError());
            app.dirty_upload = false;
        }

        if (!app.paused) app.anim_phase += 0.16f;

        // Map OpenGL PBO into CUDA address space (zero host pixel copy).
        uchar4* d_rgba = nullptr;
        size_t mapped_bytes = 0;
        CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_pbo, 0));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_rgba, &mapped_bytes, cuda_pbo));

        CUDA_CHECK(cudaEventRecord(ev0));
        if (!app.paused && nc > 0) {
            int p_blocks = (nc + 127) / 128;
            float dt = 0.006f * app.sim_speed;
            // 2 Velocity-Verlet substeps per frame (race-free ping-pong buffers).
            for (int sub = 0; sub < 2; sub++) {
                verlet_drift_kernel<<<p_blocks, 128>>>(app.d_charges, app.d_charges_next, app.d_dyn, nc, dt, app.L);
                std::swap(app.d_charges, app.d_charges_next);
                verlet_kick_kernel<<<p_blocks, 128>>>(app.d_charges, app.d_dyn, nc, dt,
                                                      app.trap_k, app.damping, app.force_scale);
            }
        }

        compute_field_kernel<<<grid, block>>>(d_field, app.W, app.H, app.L, app.d_charges, nc);
        render_pbo_kernel<<<grid, block>>>(d_rgba, d_field, app.W, app.H, app.L, app.mode, app.anim_phase);
        if (app.show_arrows) {
            sample_arrows_kernel<<<a_grid, a_block>>>(d_field, app.W, app.H, d_arrows, ARROW_GRID);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float frame_cuda_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&frame_cuda_ms, ev0, ev1));
        cuda_ms_acc += frame_cuda_ms;
        total_cuda_ms += frame_cuda_ms;

        // Optional snapshot grab while PBO is still mapped
        if (app.request_snapshot) {
            std::vector<uchar4> h_img((size_t)app.W * app.H);
            CUDA_CHECK(cudaMemcpy(h_img.data(), d_rgba, (size_t)app.W * app.H * 4, cudaMemcpyDeviceToHost));
            save_ppm_snapshot("out/live_capture.ppm", h_img.data(), app.W, app.H);
            app.request_snapshot = false;
        }

        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_pbo, 0));

        // Tiny host readbacks for overlays only (charge markers/trails <= 1.5 KB, arrows 4.6 KB)
        if (nc > 0 && nc <= 128) {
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

        // GPU-to-GPU upload from PBO to texture, then draw fullscreen quad + overlays.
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

        draw_overlays(app, h_arrows);

        SwapBuffers(hdc);
        frames_since_title++;
        total_frames++;

        auto now = std::chrono::high_resolution_clock::now();
        double elapsed_s = std::chrono::duration<double>(now - t_fps0).count();
        if (elapsed_s >= 0.25) {
            app.hud_fps = frames_since_title / elapsed_s;
            app.hud_cuda_ms = cuda_ms_acc / frames_since_title;
            char title[256];
            snprintf(title, sizeof(title),
                     "EM Field Live (CUDA-GL Interop) | %dx%d | %d charges | %.1f FPS | CUDA %.2f ms | %s",
                     app.W, app.H, nc, app.hud_fps, app.hud_cuda_ms, mode_name(app.mode));
            SetWindowTextA(hwnd, title);
            t_fps0 = now;
            frames_since_title = 0;
            cuda_ms_acc = 0.0;
        }

        if (bench_frames > 0 && total_frames >= bench_frames) break;
    }

    if (bench_frames > 0) {
        double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - t_bench0).count();
        printf("Interop bench: %d frames in %.1f ms (%.1f FPS), mean CUDA time %.3f ms\n",
               total_frames, total_ms, 1000.0 * total_frames / total_ms,
               total_cuda_ms / total_frames);
    }

    // ---- Cleanup ----------------------------------------------------------
    CUDA_CHECK(cudaGraphicsUnregisterResource(cuda_pbo));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_field));
    CUDA_CHECK(cudaFree(d_arrows));
    CUDA_CHECK(cudaFree(app.d_charges));
    CUDA_CHECK(cudaFree(app.d_charges_next));
    CUDA_CHECK(cudaFree(app.d_dyn));

    if (g_font_base) glDeleteLists(g_font_base, 96);
    glDeleteTextures(1, &tex);
    p_glDeleteBuffers(1, &pbo);
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(hglrc);
    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}
