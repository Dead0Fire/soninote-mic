// Custom C++/CUDA W4A16 (group_size=128) + Precomputed Cross-KV + CUDA Graph Decoder
// Target: Cohere-Transcribe-2.0 (8 layers, H=1024, ENC_H=1280, FFN=3072, 8Q/4KV self, 8Q/8KV cross, HD=128, V=16384)
// Tuned for NVIDIA Jetson AGX Orin (SM_87, CUDA 13.2)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#define CHECK_CUDA(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while(0)
#define CHECK_CUBLAS(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS err %s:%d: %d\n", __FILE__, __LINE__, (int)_s); exit(1); } } while(0)

#ifndef WPB_GEMV
#define WPB_GEMV 4
#endif

static constexpr int N_LAYERS = 8;
static constexpr int H = 1024;
static constexpr int ENC_H = 1280;
static constexpr int FFN = 3072;
static constexpr int N_HEADS = 8;
static constexpr int SELF_KV = 4;
static constexpr int CROSS_KV = 8;
static constexpr int HD = 128;
static constexpr int Q_DIM = N_HEADS * HD;          // 1024
static constexpr int SELF_KV_DIM = SELF_KV * HD;    // 512
static constexpr int SELF_QKV_DIM = Q_DIM + 2 * SELF_KV_DIM; // 2048
static constexpr int VOCAB = 16384;
static constexpr int MAX_DEC = 512;
static constexpr int MAX_ENC = 512;
static constexpr int EOS_ID = 3;
static constexpr float RMS_EPS = 2.44140625e-10f;   // 2^-32
static constexpr float ROPE_THETA = 10000.0f;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}
__device__ __forceinline__ int warp_reduce_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// ============================================================================
// W4A16 GEMV (group_size=128) with tunable warps/block for Orin SM_87
// Optionally fuses residual add (ADD_RES=true) to eliminate extra launches.
// ============================================================================
template <int WPB, bool ADD_RES>
__global__ void k_w4_gemv_m1(
    const half* __restrict__ X,
    const uint8_t* __restrict__ W4,
    const half* __restrict__ S,
    half* __restrict__ Y,
    int N, int K
) {
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    int n = blockIdx.x * WPB + wid;
    if (n >= N) return;

    const uint2* wrow = reinterpret_cast<const uint2*>(W4 + (size_t)n * (K >> 1));
    const half* srow = S + (size_t)n * (K >> 7);
    const float4* x4 = reinterpret_cast<const float4*>(X);
    int K16 = K >> 4;

    float acc = 0.0f;
    for (int c = lid; c < K16; c += 32) {
        uint2 pk = wrow[c];
        float sc = __half2float(srow[c >> 3]);
        float4 xv0 = x4[c * 2];
        float4 xv1 = x4[c * 2 + 1];
        const half2* xh0 = reinterpret_cast<const half2*>(&xv0);
        const half2* xh1 = reinterpret_cast<const half2*>(&xv1);

        float sum = 0.0f;
        uint32_t u0 = pk.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int lo = (int)((u0 >> (i * 8)) & 0xFu) - 8;
            int hi = (int)((u0 >> (i * 8 + 4)) & 0xFu) - 8;
            float2 xf = __half22float2(xh0[i]);
            sum = fmaf((float)lo, xf.x, sum);
            sum = fmaf((float)hi, xf.y, sum);
        }
        uint32_t u1 = pk.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int lo = (int)((u1 >> (i * 8)) & 0xFu) - 8;
            int hi = (int)((u1 >> (i * 8 + 4)) & 0xFu) - 8;
            float2 xf = __half22float2(xh1[i]);
            sum = fmaf((float)lo, xf.x, sum);
            sum = fmaf((float)hi, xf.y, sum);
        }
        acc = fmaf(sum, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lid == 0) {
        if constexpr (ADD_RES) {
            Y[n] = __float2half(__half2float(Y[n]) + acc);
        } else {
            Y[n] = __float2half(acc);
        }
    }
}

// ============================================================================
// RMSNorm (matches CohereAsrV2RMSNorm: fp32 variance, cast to fp16 * weight)
// ============================================================================
__global__ void k_rmsnorm(half* __restrict__ out, const half* __restrict__ x,
                          const half* __restrict__ w, int dim) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = __half2float(x[i]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    __shared__ float smem[32];
    int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
    if (lid == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < (blockDim.x >> 5)) ? smem[lid] : 0.0f;
        v = warp_reduce_sum(v);
        if (lid == 0) smem[0] = rsqrtf(v / (float)dim + RMS_EPS);
    }
    __syncthreads();
    float rstd = smem[0];
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        half normed = __float2half(__half2float(x[i]) * rstd);
        out[i] = __hmul(w[i], normed);
    }
}

__global__ void k_embed_m1(half* __restrict__ out, const half* __restrict__ embed,
                           const int32_t* __restrict__ d_tok) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) out[i] = embed[(size_t)(*d_tok) * H + i];
}

// ============================================================================
// Self-Attention QK-RMSNorm + RoPE + KV Cache write (16 blocks x 64 threads)
// ============================================================================
__global__ void k_self_qkv_norm_rope(
    half* __restrict__ qkv,              // [2048]: Q[1024] | K[512] | V[512]
    const half* __restrict__ q_norm,     // [128]
    const half* __restrict__ k_norm,     // [128]
    half* __restrict__ k_cache,          // [SELF_KV, MAX_DEC, HD]
    half* __restrict__ v_cache,          // [SELF_KV, MAX_DEC, HD]
    const int32_t* __restrict__ d_pos
) {
    int b = blockIdx.x; // 0..7 Q, 8..11 K, 12..15 V
    int j = threadIdx.x; // 0..63
    int pos = *d_pos;

    if (b >= 12) {
        int kvh = b - 12;
        const half* vsrc = qkv + Q_DIM + SELF_KV_DIM + kvh * HD;
        half* vdst = v_cache + ((size_t)kvh * MAX_DEC + pos) * HD;
        vdst[j] = vsrc[j];
        vdst[j + 64] = vsrc[j + 64];
        return;
    }

    bool is_q = (b < N_HEADS);
    int h = is_q ? b : (b - N_HEADS);
    half* ptr = is_q ? (qkv + h * HD) : (qkv + Q_DIM + h * HD);
    const half* nw = is_q ? q_norm : k_norm;

    float v0 = __half2float(ptr[j]);
    float v1 = __half2float(ptr[j + 64]);
    float ss = v0 * v0 + v1 * v1;
    ss = warp_reduce_sum(ss);
    __shared__ float smem[2];
    int wid = j >> 5, lid = j & 31;
    if (lid == 0) smem[wid] = ss;
    __syncthreads();
    float rstd = rsqrtf((smem[0] + smem[1]) / (float)HD + RMS_EPS);

    float x0 = __half2float(__hmul(nw[j], __float2half(v0 * rstd)));
    float x1 = __half2float(__hmul(nw[j + 64], __float2half(v1 * rstd)));

    float inv_freq = powf(ROPE_THETA, -2.0f * (float)j / (float)HD);
    float ang = (float)pos * inv_freq;
    float cs = cosf(ang), sn = sinf(ang);
    float r0 = x0 * cs - x1 * sn;
    float r1 = x1 * cs + x0 * sn;

    if (is_q) {
        ptr[j] = __float2half(r0);
        ptr[j + 64] = __float2half(r1);
    } else {
        half* kdst = k_cache + ((size_t)h * MAX_DEC + pos) * HD;
        kdst[j] = __float2half(r0);
        kdst[j + 64] = __float2half(r1);
    }
}

// ============================================================================
// Cross-Attention Q-RMSNorm (NO RoPE!) - 8 blocks x 64 threads
// ============================================================================
__global__ void k_cross_q_norm(half* __restrict__ q, const half* __restrict__ q_norm) {
    int h = blockIdx.x;
    int j = threadIdx.x; // 0..63
    half* ptr = q + h * HD;
    float v0 = __half2float(ptr[j]);
    float v1 = __half2float(ptr[j + 64]);
    float ss = v0 * v0 + v1 * v1;
    ss = warp_reduce_sum(ss);
    __shared__ float smem[2];
    int wid = j >> 5, lid = j & 31;
    if (lid == 0) smem[wid] = ss;
    __syncthreads();
    float rstd = rsqrtf((smem[0] + smem[1]) / (float)HD + RMS_EPS);
    ptr[j] = __hmul(q_norm[j], __float2half(v0 * rstd));
    ptr[j + 64] = __hmul(q_norm[j + 64], __float2half(v1 * rstd));
}

// ============================================================================
// Precompute Cross-Attention K (with per-head RMSNorm) and V -> [CROSS_KV, MAX_ENC, HD]
// Grid: (T_enc, CROSS_KV), Block: 64 threads
// ============================================================================
__global__ void k_cross_kv_norm_transpose(
    const half* __restrict__ k_raw,     // [T_enc, 1024]
    const half* __restrict__ v_raw,     // [T_enc, 1024]
    const half* __restrict__ k_norm,    // [128]
    half* __restrict__ k_cache,         // [CROSS_KV, MAX_ENC, HD]
    half* __restrict__ v_cache,         // [CROSS_KV, MAX_ENC, HD]
    int T_enc
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int j = threadIdx.x; // 0..63
    if (t >= T_enc) return;

    const half* ks = k_raw + (size_t)t * Q_DIM + h * HD;
    const half* vs = v_raw + (size_t)t * Q_DIM + h * HD;
    half* kd = k_cache + ((size_t)h * MAX_ENC + t) * HD;
    half* vd = v_cache + ((size_t)h * MAX_ENC + t) * HD;

    float v0 = __half2float(ks[j]);
    float v1 = __half2float(ks[j + 64]);
    float ss = v0 * v0 + v1 * v1;
    ss = warp_reduce_sum(ss);
    __shared__ float smem[2];
    int wid = j >> 5, lid = j & 31;
    if (lid == 0) smem[wid] = ss;
    __syncthreads();
    float rstd = rsqrtf((smem[0] + smem[1]) / (float)HD + RMS_EPS);

    kd[j] = __hmul(k_norm[j], __float2half(v0 * rstd));
    kd[j + 64] = __hmul(k_norm[j + 64], __float2half(v1 * rstd));
    vd[j] = vs[j];
    vd[j + 64] = vs[j + 64];
}

// ============================================================================
// Unified Multi-Warp Flash-Decode Attention (works for BOTH Self-Attn & Cross-Attn!)
// Grid: N_HEADS (8 blocks), Block: 256 threads (8 warps)
// ============================================================================
template <int MAX_T, int KV_GROUP, bool ADD_ONE>
__global__ void k_flash_decode_attn(
    const half* __restrict__ q,         // [N_HEADS, HD]
    const half* __restrict__ k_cache,   // [N_KV, MAX_T, HD]
    const half* __restrict__ v_cache,   // [N_KV, MAX_T, HD]
    half* __restrict__ out,             // [N_HEADS, HD]
    const int32_t* __restrict__ d_len
) {
    int h = blockIdx.x;
    int kvh = h / KV_GROUP;
    int wid = threadIdx.x >> 5;  // 0..7
    int lid = threadIdx.x & 31;  // 0..31
    int seq_len = (*d_len) + (ADD_ONE ? 1 : 0);

    const float scale = 0.08838834764831845f; // 1/sqrt(128)
    const half* qh = q + h * HD;
    float q0 = __half2float(qh[lid]) * scale;
    float q1 = __half2float(qh[lid + 32]) * scale;
    float q2 = __half2float(qh[lid + 64]) * scale;
    float q3 = __half2float(qh[lid + 96]) * scale;

    const half* kh_base = k_cache + (size_t)kvh * MAX_T * HD;
    const half* vh_base = v_cache + (size_t)kvh * MAX_T * HD;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = wid; t < seq_len; t += 8) {
        const half* kt = kh_base + (size_t)t * HD;
        float dot = q0 * __half2float(kt[lid])
                  + q1 * __half2float(kt[lid + 32])
                  + q2 * __half2float(kt[lid + 64])
                  + q3 * __half2float(kt[lid + 96]);
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffff, dot, 0);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        const half* vt = vh_base + (size_t)t * HD;
        o0 = o0 * alpha + p * __half2float(vt[lid]);
        o1 = o1 * alpha + p * __half2float(vt[lid + 32]);
        o2 = o2 * alpha + p * __half2float(vt[lid + 64]);
        o3 = o3 * alpha + p * __half2float(vt[lid + 96]);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][HD];
    if (lid == 0) { sm_m[wid] = m_w; sm_l[wid] = l_w; }
    sm_o[wid][lid] = o0;
    sm_o[wid][lid + 32] = o1;
    sm_o[wid][lid + 64] = o2;
    sm_o[wid][lid + 96] = o3;
    __syncthreads();

    if (wid == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        float lg = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float e = expf(sm_m[w] - mg);
                lg += sm_l[w] * e;
                r0 += sm_o[w][lid] * e;
                r1 += sm_o[w][lid + 32] * e;
                r2 += sm_o[w][lid + 64] * e;
                r3 += sm_o[w][lid + 96] * e;
            }
        }
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        half* oh = out + h * HD;
        oh[lid]      = __float2half(r0 * inv_l);
        oh[lid + 32] = __float2half(r1 * inv_l);
        oh[lid + 64] = __float2half(r2 * inv_l);
        oh[lid + 96] = __float2half(r3 * inv_l);
    }
}

__global__ void k_swiglu(half* __restrict__ out, const half* __restrict__ gu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= FFN) return;
    float g = __half2float(gu[i]);
    float u = __half2float(gu[FFN + i]);
    out[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

// ============================================================================
// W8 __dp4a lm_head + Argmax (V = 16384, H = 1024)
// ============================================================================
__global__ void k_quant_x_i8_m1(const half* __restrict__ X, int8_t* __restrict__ Xq, float* __restrict__ Sx) {
    float amax = 1e-8f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) amax = fmaxf(amax, fabsf(__half2float(X[i])));
    amax = warp_reduce_max(amax);
    __shared__ float smem[32];
    int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
    if (lid == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float v = (lid < (blockDim.x >> 5)) ? smem[lid] : 0.0f;
        v = warp_reduce_max(v);
        if (lid == 0) { smem[0] = 127.0f / v; *Sx = v / 127.0f; }
    }
    __syncthreads();
    float inv_sc = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        Xq[i] = (int8_t)max(-127, min(127, __float2int_rn(__half2float(X[i]) * inv_sc)));
    }
}

__global__ void k_dp4a_lmhead_m1(
    const int8_t* __restrict__ Xq, const float* __restrict__ Sx,
    const int8_t* __restrict__ Wq, const half* __restrict__ Sw,
    float* __restrict__ pv, int32_t* __restrict__ pi
) {
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    int global_w = blockIdx.x * 4 + wid;
    int total_w = gridDim.x * 4;
    const int4* x4 = reinterpret_cast<const int4*>(Xq);
    float sx = *Sx;

    float bv = -1e30f;
    int32_t bi = 0;
    for (int n = global_w; n < VOCAB; n += total_w) {
        const int4* w4 = reinterpret_cast<const int4*>(Wq + (size_t)n * H);
        int acc = 0;
        #pragma unroll
        for (int c = lid; c < (H >> 4); c += 32) {
            int4 x = x4[c], w = w4[c];
            acc = __dp4a(x.x, w.x, acc);
            acc = __dp4a(x.y, w.y, acc);
            acc = __dp4a(x.z, w.z, acc);
            acc = __dp4a(x.w, w.w, acc);
        }
        acc = warp_reduce_sum_i32(acc);
        if (lid == 0) {
            float v = (float)acc * __half2float(Sw[n]) * sx;
            if (v > bv) { bv = v; bi = n; }
        }
    }
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    if (lid == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0 && lid == 0) {
        float mbv = sv[0]; int32_t mbi = si[0];
        for (int w = 1; w < 4; ++w) if (sv[w] > mbv) { mbv = sv[w]; mbi = si[w]; }
        pv[blockIdx.x] = mbv; pi[blockIdx.x] = mbi;
    }
}

__global__ void k_argmax_final_graph(const float* __restrict__ pv, const int32_t* __restrict__ pi,
                                     int32_t* __restrict__ d_tok, int nblocks) {
    float bv = -1e30f; int32_t bi = 0;
    for (int b = 0; b < nblocks; ++b) {
        if (pv[b] > bv) { bv = pv[b]; bi = pi[b]; }
    }
    *d_tok = bi;
}

// ============================================================================
// Engine Struct + Weight Loader
// ============================================================================
struct W4Mat { uint8_t* q4; half* s; };
struct LayerW {
    half *self_norm, *self_q_norm, *self_k_norm;
    W4Mat self_qkv, self_o;
    half *cross_norm, *cross_q_norm, *cross_k_norm;
    W4Mat cross_q, cross_o;
    half *cross_k, *cross_v;
    half *ffn_norm;
    W4Mat ffn_gu, ffn_down;
};

struct CohereDecEngine {
    uint8_t* d_weights = nullptr;
    size_t weight_bytes = 0;

    half *embed, *enc_bridge, *final_norm;
    int8_t* lm_head_q; half* lm_head_s;
    LayerW L[N_LAYERS];

    half *d_enc_proj, *d_cross_k_raw, *d_cross_v_raw;
    half *d_self_k[N_LAYERS], *d_self_v[N_LAYERS];
    half *d_cross_k[N_LAYERS], *d_cross_v[N_LAYERS];
    half *d_x, *d_h, *d_qkv, *d_attn, *d_gu, *d_act;
    int8_t* d_xq; float* d_sx;
    float* d_pv; int32_t* d_pi;
    int32_t *d_tok, *d_pos, *d_enc_len;
    int32_t* h_tok_pinned;

    cudaStream_t stream;
    cublasHandle_t cublas;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    static constexpr int LM_BLOCKS = 64;

    void build_graph() {
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        k_embed_m1<<<(H + 255) / 256, 256, 0, stream>>>(d_x, embed, d_tok);
        for (int i = 0; i < N_LAYERS; ++i) {
            auto& lw = L[i];
            // 1. Self-attention
            k_rmsnorm<<<1, 256, 0, stream>>>(d_h, d_x, lw.self_norm, H);
            k_w4_gemv_m1<WPB_GEMV, false><<<(SELF_QKV_DIM + WPB_GEMV - 1) / WPB_GEMV, WPB_GEMV * 32, 0, stream>>>(
                d_h, lw.self_qkv.q4, lw.self_qkv.s, d_qkv, SELF_QKV_DIM, H);
            k_self_qkv_norm_rope<<<16, 64, 0, stream>>>(
                d_qkv, lw.self_q_norm, lw.self_k_norm, d_self_k[i], d_self_v[i], d_pos);
            k_flash_decode_attn<MAX_DEC, 2, true><<<N_HEADS, 256, 0, stream>>>(
                d_qkv, d_self_k[i], d_self_v[i], d_attn, d_pos);
            k_w4_gemv_m1<WPB_GEMV, true><<<(H + WPB_GEMV - 1) / WPB_GEMV, WPB_GEMV * 32, 0, stream>>>(
                d_attn, lw.self_o.q4, lw.self_o.s, d_x, H, H);

            // 2. Cross-attention
            k_rmsnorm<<<1, 256, 0, stream>>>(d_h, d_x, lw.cross_norm, H);
            k_w4_gemv_m1<WPB_GEMV, false><<<(Q_DIM + WPB_GEMV - 1) / WPB_GEMV, WPB_GEMV * 32, 0, stream>>>(
                d_h, lw.cross_q.q4, lw.cross_q.s, d_qkv, Q_DIM, H);
            k_cross_q_norm<<<N_HEADS, 64, 0, stream>>>(d_qkv, lw.cross_q_norm);
            k_flash_decode_attn<MAX_ENC, 1, false><<<N_HEADS, 256, 0, stream>>>(
                d_qkv, d_cross_k[i], d_cross_v[i], d_attn, d_enc_len);
            k_w4_gemv_m1<WPB_GEMV, true><<<(H + WPB_GEMV - 1) / WPB_GEMV, WPB_GEMV * 32, 0, stream>>>(
                d_attn, lw.cross_o.q4, lw.cross_o.s, d_x, H, H);

            // 3. SwiGLU FFN
            k_rmsnorm<<<1, 256, 0, stream>>>(d_h, d_x, lw.ffn_norm, H);
            k_w4_gemv_m1<WPB_GEMV, false><<<(2 * FFN + WPB_GEMV - 1) / WPB_GEMV, WPB_GEMV * 32, 0, stream>>>(
                d_h, lw.ffn_gu.q4, lw.ffn_gu.s, d_gu, 2 * FFN, H);
            k_swiglu<<<(FFN + 255) / 256, 256, 0, stream>>>(d_act, d_gu);
            k_w4_gemv_m1<WPB_GEMV, true><<<(H + WPB_GEMV - 1) / WPB_GEMV, WPB_GEMV * 32, 0, stream>>>(
                d_act, lw.ffn_down.q4, lw.ffn_down.s, d_x, H, FFN);
        }
        k_rmsnorm<<<1, 256, 0, stream>>>(d_h, d_x, final_norm, H);
        k_quant_x_i8_m1<<<1, 256, 0, stream>>>(d_h, d_xq, d_sx);
        k_dp4a_lmhead_m1<<<LM_BLOCKS, 128, 0, stream>>>(d_xq, d_sx, lm_head_q, lm_head_s, d_pv, d_pi);
        k_argmax_final_graph<<<1, 1, 0, stream>>>(d_pv, d_pi, d_tok, LM_BLOCKS);

        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    }

    int decode(const half* enc_out_fp16, int T_enc, const int32_t* prompt_ids, int prompt_len,
               int max_new_tokens, int32_t* out_ids, double* cross_ms, double* dec_ms) {
        if (T_enc > MAX_ENC) T_enc = MAX_ENC;
        auto t0 = std::chrono::high_resolution_clock::now();

        float alpha = 1.0f, beta = 0.0f;
        CHECK_CUBLAS(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            H, T_enc, ENC_H,
            &alpha, enc_bridge, CUDA_R_16F, ENC_H,
            enc_out_fp16, CUDA_R_16F, ENC_H,
            &beta, d_enc_proj, CUDA_R_16F, H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        for (int i = 0; i < N_LAYERS; ++i) {
            CHECK_CUBLAS(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Q_DIM, T_enc, H,
                &alpha, L[i].cross_k, CUDA_R_16F, H,
                d_enc_proj, CUDA_R_16F, H,
                &beta, d_cross_k_raw, CUDA_R_16F, Q_DIM,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CHECK_CUBLAS(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                Q_DIM, T_enc, H,
                &alpha, L[i].cross_v, CUDA_R_16F, H,
                d_enc_proj, CUDA_R_16F, H,
                &beta, d_cross_v_raw, CUDA_R_16F, Q_DIM,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            dim3 grid(T_enc, CROSS_KV);
            k_cross_kv_norm_transpose<<<grid, 64, 0, stream>>>(
                d_cross_k_raw, d_cross_v_raw, L[i].cross_k_norm, d_cross_k[i], d_cross_v[i], T_enc);
        }
        CHECK_CUDA(cudaMemcpyAsync(d_enc_len, &T_enc, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto t1 = std::chrono::high_resolution_clock::now();

        int pos = 0;
        for (int p = 0; p < prompt_len; ++p) {
            int32_t tok = prompt_ids[p];
            CHECK_CUDA(cudaMemcpyAsync(d_tok, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            pos++;
        }

        int n_gen = 0;
        if (max_new_tokens > MAX_DEC - prompt_len - 1) max_new_tokens = MAX_DEC - prompt_len - 1;
        while (n_gen < max_new_tokens) {
            CHECK_CUDA(cudaMemcpyAsync(h_tok_pinned, d_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            int32_t tok = *h_tok_pinned;
            if (tok == EOS_ID) break;
            out_ids[n_gen++] = tok;
            if (n_gen >= max_new_tokens) break;
            CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            pos++;
        }
        auto t2 = std::chrono::high_resolution_clock::now();
        if (cross_ms) *cross_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (dec_ms) *dec_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        return n_gen;
    }
};

static std::unordered_map<std::string, size_t> parse_offsets(const std::string& hdr) {
    std::unordered_map<std::string, size_t> m;
    size_t pos = hdr.find("\"tensors\"");
    if (pos == std::string::npos) return m;
    pos = hdr.find('{', pos + 9);
    while (pos < hdr.size()) {
        size_t q1 = hdr.find('"', pos);
        if (q1 == std::string::npos) break;
        size_t q2 = hdr.find('"', q1 + 1);
        std::string key = hdr.substr(q1 + 1, q2 - q1 - 1);
        size_t off_pos = hdr.find("\"offset\"", q2);
        if (off_pos == std::string::npos) break;
        size_t colon = hdr.find(':', off_pos);
        size_t val = std::stoull(hdr.substr(colon + 1));
        m[key] = val;
        size_t close = hdr.find('}', colon);
        if (close == std::string::npos) break;
        pos = close + 1;
        if (pos < hdr.size() && hdr[pos] == '}') break;
    }
    return m;
}

extern "C" {

void* cohere_create(const char* bin_path) {
    int fd = open(bin_path, O_RDONLY);
    if (fd < 0) { perror("open bin"); return nullptr; }
    struct stat st;
    fstat(fd, &st);
    size_t fsize = st.st_size;
    uint8_t* mapped = (uint8_t*)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED || memcmp(mapped, "FC2W", 4) != 0) {
        fprintf(stderr, "Invalid FC2W bin\n");
        return nullptr;
    }
    uint32_t hdr_len = *(uint32_t*)(mapped + 4);
    std::string hdr((char*)(mapped + 8), hdr_len);
    auto offs = parse_offsets(hdr);

    auto* e = new CohereDecEngine();
    e->weight_bytes = fsize;
    CHECK_CUDA(cudaMalloc(&e->d_weights, fsize));
    CHECK_CUDA(cudaMemcpy(e->d_weights, mapped, fsize, cudaMemcpyHostToDevice));
    munmap(mapped, fsize);

    auto ptr = [&](const std::string& k) -> uint8_t* {
        auto it = offs.find(k);
        if (it == offs.end()) { fprintf(stderr, "Missing tensor: %s\n", k.c_str()); exit(1); }
        return e->d_weights + it->second;
    };
    auto w4 = [&](const std::string& k) -> W4Mat {
        return W4Mat{ ptr(k + ".q4"), (half*)ptr(k + ".s") };
    };

    e->embed = (half*)ptr("embed");
    e->lm_head_q = (int8_t*)ptr("lm_head.q");
    e->lm_head_s = (half*)ptr("lm_head.s");
    e->enc_bridge = (half*)ptr("enc_bridge");
    e->final_norm = (half*)ptr("final_norm");

    for (int i = 0; i < N_LAYERS; ++i) {
        std::string p = "L" + std::to_string(i) + ".";
        e->L[i].self_norm = (half*)ptr(p + "self_norm");
        e->L[i].self_q_norm = (half*)ptr(p + "self_q_norm");
        e->L[i].self_k_norm = (half*)ptr(p + "self_k_norm");
        e->L[i].self_qkv = w4(p + "self_qkv");
        e->L[i].self_o = w4(p + "self_o");
        e->L[i].cross_norm = (half*)ptr(p + "cross_norm");
        e->L[i].cross_q_norm = (half*)ptr(p + "cross_q_norm");
        e->L[i].cross_k_norm = (half*)ptr(p + "cross_k_norm");
        e->L[i].cross_q = w4(p + "cross_q");
        e->L[i].cross_k = (half*)ptr(p + "cross_k");
        e->L[i].cross_v = (half*)ptr(p + "cross_v");
        e->L[i].cross_o = w4(p + "cross_o");
        e->L[i].ffn_norm = (half*)ptr(p + "ffn_norm");
        e->L[i].ffn_gu = w4(p + "ffn_gu");
        e->L[i].ffn_down = w4(p + "ffn_down");
    }

    CHECK_CUDA(cudaStreamCreate(&e->stream));
    CHECK_CUBLAS(cublasCreate(&e->cublas));
    CHECK_CUBLAS(cublasSetStream(e->cublas, e->stream));

    CHECK_CUDA(cudaMalloc(&e->d_enc_proj, (size_t)MAX_ENC * H * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_cross_k_raw, (size_t)MAX_ENC * Q_DIM * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_cross_v_raw, (size_t)MAX_ENC * Q_DIM * sizeof(half)));
    for (int i = 0; i < N_LAYERS; ++i) {
        CHECK_CUDA(cudaMalloc(&e->d_self_k[i], (size_t)SELF_KV * MAX_DEC * HD * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&e->d_self_v[i], (size_t)SELF_KV * MAX_DEC * HD * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&e->d_cross_k[i], (size_t)CROSS_KV * MAX_ENC * HD * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&e->d_cross_v[i], (size_t)CROSS_KV * MAX_ENC * HD * sizeof(half)));
    }
    CHECK_CUDA(cudaMalloc(&e->d_x, H * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_h, H * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_qkv, SELF_QKV_DIM * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_attn, Q_DIM * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_gu, 2 * FFN * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_act, FFN * sizeof(half)));
    CHECK_CUDA(cudaMalloc(&e->d_xq, H * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&e->d_sx, sizeof(float)));
    CHECK_CUDA(cudaMalloc(&e->d_pv, CohereDecEngine::LM_BLOCKS * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&e->d_pi, CohereDecEngine::LM_BLOCKS * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&e->d_tok, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&e->d_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&e->d_enc_len, sizeof(int32_t)));
    CHECK_CUDA(cudaMallocHost(&e->h_tok_pinned, sizeof(int32_t)));

    int32_t zero = 0, one = 1;
    CHECK_CUDA(cudaMemcpy(e->d_tok, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(e->d_pos, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(e->d_enc_len, &one, sizeof(int32_t), cudaMemcpyHostToDevice));

    e->build_graph();
    return e;
}

int cohere_decode(void* handle, const void* enc_out_fp16, int T_enc,
                  const int32_t* prompt_ids, int prompt_len,
                  int max_new_tokens, int32_t* out_ids,
                  double* cross_ms, double* dec_ms) {
    auto* e = static_cast<CohereDecEngine*>(handle);
    return e->decode((const half*)enc_out_fp16, T_enc, prompt_ids, prompt_len,
                     max_new_tokens, out_ids, cross_ms, dec_ms);
}

} // extern "C"
