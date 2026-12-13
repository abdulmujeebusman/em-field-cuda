// field_live.cu — Live animated moving-charge EM field via CUDA-OpenGL PBO interop.
//
// Zero external dependencies beyond Windows SDK + CUDA Toolkit:
//   nvcc -O3 -arch=sm_75 -o field_live.exe src\field_live.cu -lopengl32 -luser32 -lgdi32
//
// Interactive controls:
//   Left click   add +1 charge at cursor
//   Right click  add -1 charge at cursor
//   Space        pause / resume physics
//   1 / 2        switch shading (1: potential + equipotentials, 2: E-field direction + |E|)
//   P            cycle presets (orbiting dipole, quadrupole, 64 plasma, 256 ring)
//   C            clear all charges
//   R            reset current preset
//   V            toggle VSync
//   Esc          quit
//
// Headless / automated verification:
//   field_live.exe [size] [--random K] [--preset 0..3] [--mode 0|1] [--bench-frames F]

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

#define TILE_CHARGES 256
#define MAX_LIVE_CHARGES 4096

// Minimal OpenGL PBO extension bindings loaded from opengl32/ICD via wglGetProcAddress.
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

// ---------------------------------------------------------------------------
// Physics step kernel: softened Coulomb interaction + gentle confining trap.
__global__ void step_charges_kernel(Charge* charges, float2* vel, int n_charges,
                                    float dt, float L, float trap_k,
                                    float damping, float force_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_charges) return;

    Charge ci = charges[i];
    float2 v = vel[i];

    float fx = -trap_k * ci.x;
    float fy = -trap_k * ci.y;

    // Softened pairwise Coulomb force: attractive for opposite signs, repulsive for same sign.
    // Note: Coulomb force on q_i by q_j is q_i * q_j * (r_i - r_j) / r^3.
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

    v.x = (v.x + fx * dt) * damping;
    v.y = (v.y + fy * dt) * damping;
    ci.x += v.x * dt;
    ci.y += v.y * dt;

    // Elastic containment inside [-0.95*L, 0.95*L].
    float bound = 0.95f * L;
    if (ci.x < -bound) { ci.x = -bound; v.x = fabsf(v.x); }
    if (ci.x >  bound) { ci.x =  bound; v.x = -fabsf(v.x); }
    if (ci.y < -bound) { ci.y = -bound; v.y = fabsf(v.y); }
    if (ci.y >  bound) { ci.y =  bound; v.y = -fabsf(v.y); }

    charges[i] = ci;
    vel[i] = v;
}

// ---------------------------------------------------------------------------
// Shared-memory tiled CUDA renderer writing uchar4 RGBA directly into OpenGL PBO.
__device__ __forceinline__ unsigned char to_u8(float x)
{
    x = fminf(fmaxf(x, 0.0f), 1.0f);
    return (unsigned char)(x * 255.0f + 0.5f);
}

__device__ __forceinline__ uchar4 shade_potential(float ex, float ey, float v,
                                                  float min_r2, float min_q)
{
    // Diverging potential map: cyan/blue (<0) -> dark slate (0) -> coral/amber (>0).
    float tv = tanhf(0.45f * v);
    float r, g, b;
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

    // Equipotential contour lines + soft |E| glow.
    float emag = hypotf(ex, ey);
    float contour = 1.0f - fabsf(sinf(5.5f * v));
    contour = powf(fmaxf(contour, 0.0f), 14.0f) * (1.0f - 0.5f * tanhf(0.05f * emag));
    float eglow = 0.16f * tanhf(0.22f * emag);
    r += 0.35f * contour + eglow;
    g += 0.40f * contour + eglow * 0.9f;
    b += 0.45f * contour + eglow;

    // Crisp glowing marker at each charge position.
    if (min_r2 < 0.0022f) {
        float glow = expf(-min_r2 / 0.00045f);
        if (min_q >= 0.0f) {
            r = r * (1.0f - glow) + 1.0f * glow;
            g = g * (1.0f - glow) + 0.88f * glow;
            b = b * (1.0f - glow) + 0.55f * glow;
        } else {
            r = r * (1.0f - glow) + 0.55f * glow;
            g = g * (1.0f - glow) + 0.95f * glow;
            b = b * (1.0f - glow) + 1.0f * glow;
        }
    }

    return make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
}

__device__ __forceinline__ uchar4 shade_field_direction(float ex, float ey,
                                                        float min_r2, float min_q)
{
    float emag = hypotf(ex, ey);
    float ang = atan2f(ey, ex);                 // [-pi, pi]
    float hue = (ang + 3.14159265f) / 1.04719755f; // [0, 6]
    int sector = (int)floorf(hue) % 6;
    float f = hue - floorf(hue);

    float cr = 0, cg = 0, cb = 0;
    switch (sector) {
        case 0: cr = 1.0f; cg = f;        cb = 0.0f;     break;
        case 1: cr = 1.0f - f; cg = 1.0f; cb = 0.0f;     break;
        case 2: cr = 0.0f; cg = 1.0f;     cb = f;        break;
        case 3: cr = 0.0f; cg = 1.0f - f; cb = 1.0f;     break;
        case 4: cr = f;    cg = 0.0f;     cb = 1.0f;     break;
        default: cr = 1.0f; cg = 0.0f;    cb = 1.0f - f; break;
    }

    float lum = 0.12f + 0.88f * tanhf(0.32f * log1pf(emag));
    float contour = powf(fmaxf(1.0f - fabsf(sinf(3.0f * log1pf(emag))), 0.0f), 16.0f);
    float r = cr * lum + 0.30f * contour;
    float g = cg * lum + 0.30f * contour;
    float b = cb * lum + 0.30f * contour;

    if (min_r2 < 0.0022f) {
        float glow = expf(-min_r2 / 0.00045f);
        float mr = (min_q >= 0.0f) ? 1.0f : 0.65f;
        float mg = (min_q >= 0.0f) ? 0.90f : 0.95f;
        float mb = (min_q >= 0.0f) ? 0.65f : 1.0f;
        r = r * (1.0f - glow) + mr * glow;
        g = g * (1.0f - glow) + mg * glow;
        b = b * (1.0f - glow) + mb * glow;
    }

    return make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
}

__global__ void render_field_kernel(uchar4* pbo_rgba, int W, int H, float L,
                                    const Charge* __restrict__ charges,
                                    int n_charges, int mode)
{
    __shared__ Charge s_charges[TILE_CHARGES];

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    bool inside = (row < H && col < W);

    float px = inside ? grid_coord(col, W, L) : 0.0f;
    float py = inside ? grid_coord(row, H, L) : 0.0f;
    float ex = 0.0f, ey = 0.0f, v = 0.0f;
    float min_r2 = 1e9f, min_q = 0.0f;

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
        int idx = row * W + col;
        pbo_rgba[idx] = (mode == 0)
            ? shade_potential(ex, ey, v, min_r2, min_q)
            : shade_field_direction(ex, ey, min_r2, min_q);
    }
}

// ---------------------------------------------------------------------------
// Presets and interactive state
enum Preset {
    PRESET_ORBITING_DIPOLE = 0,
    PRESET_QUADRUPOLE      = 1,
    PRESET_PLASMA_64       = 2,
    PRESET_RING_256        = 3,
    PRESET_COUNT           = 4
};

struct AppState {
    int   W = 900, H = 900;
    float L = 2.0f;
    int   mode = 0;
    int   preset = PRESET_ORBITING_DIPOLE;
    bool  paused = false;
    bool  vsync = true;
    bool  running = true;

    std::vector<Charge> h_charges;
    std::vector<float2> h_vel;
    Charge* d_charges = nullptr;
    float2* d_vel = nullptr;
    bool    dirty_upload = true;

    float trap_k = 0.0f;
    float damping = 1.0f;
    float force_scale = 1.0f;
};

static void load_preset(AppState& s, int preset, int random_override = 0)
{
    s.h_charges.clear();
    s.h_vel.clear();

    if (random_override > 0) {
        srand(42);
        s.trap_k = 0.9f;
        s.damping = 0.996f;
        s.force_scale = 0.04f;
        for (int i = 0; i < random_override && i < MAX_LIVE_CHARGES; i++) {
            float x = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.75f * s.L;
            float y = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.75f * s.L;
            float q = (i % 2 == 0) ? 1.0f : -1.0f;
            s.h_charges.push_back({x, y, q});
            s.h_vel.push_back(make_float2(-0.4f * y, 0.4f * x));
        }
        s.dirty_upload = true;
        return;
    }

    s.preset = preset % PRESET_COUNT;
    switch (s.preset) {
        case PRESET_ORBITING_DIPOLE: {
            // Circular two-body orbit under softened Coulomb attraction.
            s.trap_k = 0.0f;
            s.damping = 1.0f;
            s.force_scale = 1.0f;
            float r = 0.5f;
            float d2 = (2.0f * r) * (2.0f * r) + 0.02f;
            float f = (2.0f * r) / (d2 * sqrtf(d2));
            float v = sqrtf(f * r);
            s.h_charges = { {-r, 0.0f, 1.0f}, {r, 0.0f, -1.0f} };
            s.h_vel     = { make_float2(0.0f, v), make_float2(0.0f, -v) };
            break;
        }
        case PRESET_QUADRUPOLE: {
            s.trap_k = 0.6f;
            s.damping = 0.999f;
            s.force_scale = 0.55f;
            s.h_charges = {
                {-0.6f, -0.6f,  1.0f},
                { 0.6f, -0.6f, -1.0f},
                { 0.6f,  0.6f,  1.0f},
                {-0.6f,  0.6f, -1.0f}
            };
            s.h_vel = {
                make_float2( 0.55f, -0.55f),
                make_float2( 0.55f,  0.55f),
                make_float2(-0.55f,  0.55f),
                make_float2(-0.55f, -0.55f)
            };
            break;
        }
        case PRESET_PLASMA_64: {
            srand(42);
            s.trap_k = 1.0f;
            s.damping = 0.996f;
            s.force_scale = 0.06f;
            for (int i = 0; i < 64; i++) {
                float x = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.7f * s.L;
                float y = (2.0f * (float)rand() / RAND_MAX - 1.0f) * 0.7f * s.L;
                float q = (i % 2 == 0) ? 1.0f : -1.0f;
                s.h_charges.push_back({x, y, q});
                s.h_vel.push_back(make_float2(-0.5f * y, 0.5f * x));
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
                s.h_vel.push_back(make_float2(-0.6f * y, 0.6f * x));
            }
            break;
        }
    }
    s.dirty_upload = true;
}

static void add_charge_at_pixel(AppState& s, int mx, int my, float q)
{
    if ((int)s.h_charges.size() >= MAX_LIVE_CHARGES) return;
    // Sync latest GPU charge positions back before appending so dynamic charges don't snap back.
    int nc = (int)s.h_charges.size();
    if (nc > 0 && !s.dirty_upload) {
        CUDA_CHECK(cudaMemcpy(s.h_charges.data(), s.d_charges, nc * sizeof(Charge), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s.h_vel.data(), s.d_vel, nc * sizeof(float2), cudaMemcpyDeviceToHost));
    }
    // Win32 mouse Y=0 is top; OpenGL / grid row 0 is bottom (-L).
    float px = -s.L + 2.0f * s.L * (float)mx / (float)(s.W - 1);
    float py =  s.L - 2.0f * s.L * (float)my / (float)(s.H - 1);
    s.h_charges.push_back({px, py, q});
    s.h_vel.push_back(make_float2(0.0f, 0.0f));
    // Ensure containment when adding custom charges.
    if (s.trap_k == 0.0f && s.h_charges.size() > 2) {
        s.trap_k = 0.45f;
        s.damping = 0.998f;
    }
    s.dirty_upload = true;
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
        case WM_LBUTTONDOWN:
            if (s) add_charge_at_pixel(*s, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), 1.0f);
            return 0;
        case WM_RBUTTONDOWN:
            if (s) add_charge_at_pixel(*s, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), -1.0f);
            return 0;
        case WM_KEYDOWN:
            if (!s) break;
            switch (wp) {
                case VK_ESCAPE: s->running = false; PostQuitMessage(0); break;
                case VK_SPACE:  s->paused = !s->paused; break;
                case '1':       s->mode = 0; break;
                case '2':       s->mode = 1; break;
                case 'P':       load_preset(*s, (s->preset + 1) % PRESET_COUNT); break;
                case 'R':       load_preset(*s, s->preset); break;
                case 'C':
                    s->h_charges.clear();
                    s->h_vel.clear();
                    s->dirty_upload = true;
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
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) app.mode = atoi(argv[++i]) ? 1 : 0;
        else if (!strcmp(argv[i], "--bench-frames") && i + 1 < argc) bench_frames = atoi(argv[++i]);
        else if (argv[i][0] >= '0' && argv[i][0] <= '9') {
            app.W = app.H = atoi(argv[i]);
        }
    }

    if (bench_frames > 0) app.vsync = false;
    load_preset(app, start_preset, random_k);

    // ---- Create Win32 window + OpenGL context -----------------------------
    WNDCLASSA wc = {};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_CROSS);
    wc.lpszClassName = "EmFieldLiveClass";
    RegisterClassA(&wc);

    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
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
    printf("CUDA Device : %s (%d SMs), Canvas: %dx%d, Charges: %zu\n",
           prop.name, prop.multiProcessorCount, app.W, app.H, app.h_charges.size());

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

    CUDA_CHECK(cudaMalloc(&app.d_charges, MAX_LIVE_CHARGES * sizeof(Charge)));
    CUDA_CHECK(cudaMalloc(&app.d_vel,     MAX_LIVE_CHARGES * sizeof(float2)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    dim3 block(16, 16);
    dim3 grid((app.W + block.x - 1) / block.x, (app.H + block.y - 1) / block.y);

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
            CUDA_CHECK(cudaMemcpy(app.d_vel,     app.h_vel.data(),     nc * sizeof(float2), cudaMemcpyHostToDevice));
            app.dirty_upload = false;
        }

        // Map OpenGL PBO into CUDA address space (zero host copy).
        uchar4* d_rgba = nullptr;
        size_t mapped_bytes = 0;
        CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_pbo, 0));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer((void**)&d_rgba, &mapped_bytes, cuda_pbo));

        CUDA_CHECK(cudaEventRecord(ev0));
        if (!app.paused && nc > 0) {
            int p_threads = 128;
            int p_blocks = (nc + p_threads - 1) / p_threads;
            // Sub-step physics 2x per frame for smooth orbits.
            for (int sub = 0; sub < 2; sub++) {
                step_charges_kernel<<<p_blocks, p_threads>>>(
                    app.d_charges, app.d_vel, nc, 0.008f, app.L,
                    app.trap_k, app.damping, app.force_scale);
            }
        }
        render_field_kernel<<<grid, block>>>(d_rgba, app.W, app.H, app.L, app.d_charges, nc, app.mode);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float frame_cuda_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&frame_cuda_ms, ev0, ev1));
        cuda_ms_acc += frame_cuda_ms;
        total_cuda_ms += frame_cuda_ms;

        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_pbo, 0));

        // GPU-to-GPU upload from PBO to texture, then draw fullscreen quad.
        glViewport(0, 0, app.W, app.H);
        glEnable(GL_TEXTURE_2D);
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

        SwapBuffers(hdc);
        frames_since_title++;
        total_frames++;

        auto now = std::chrono::high_resolution_clock::now();
        double elapsed_s = std::chrono::duration<double>(now - t_fps0).count();
        if (elapsed_s >= 0.25) {
            double fps = frames_since_title / elapsed_s;
            double mean_cuda = cuda_ms_acc / frames_since_title;
            char title[256];
            snprintf(title, sizeof(title),
                     "EM Field Live (CUDA-GL Interop) | %dx%d | %d charges | %.1f FPS | CUDA %.2f ms | %s%s [LClick:+q RClick:-q Space:Pause 1/2:Mode P:Preset C:Clear R:Reset V:VSync]",
                     app.W, app.H, nc, fps, mean_cuda,
                     app.mode == 0 ? "Potential" : "E-Field",
                     app.paused ? " (PAUSED)" : "");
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
    CUDA_CHECK(cudaFree(app.d_charges));
    CUDA_CHECK(cudaFree(app.d_vel));

    glDeleteTextures(1, &tex);
    p_glDeleteBuffers(1, &pbo);
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(hglrc);
    ReleaseDC(hwnd, hdc);
    DestroyWindow(hwnd);
    return 0;
}
