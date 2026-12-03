#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

typedef unsigned short u16;
typedef unsigned char u8;
typedef unsigned int u32;

__device__ __forceinline__ float h2f(u16 v) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v));
    return f;
}

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int dp4a_u8s8(u32 a, int b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ u32 load_u32_unaligned2(const u8* p) {
    const u16* p16 = (const u16*)p;
    return (u32)p16[0] | ((u32)p16[1] << 16);
}

__device__ __forceinline__ int u6_to_s8x4(u32 u) {
    return (int)(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

__device__ __forceinline__ float fa_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#define QK_K 256
#pragma pack(push, 1)
struct block_q4_K {
    u16 d;
    u16 dmin;
    u8  scales[12];
    u8  qs[QK_K / 2];
};
struct block_q6_K {
    u8  ql[QK_K / 2];
    u8  qh[QK_K / 4];
    signed char scales[QK_K / 16];
    u16 d;
};
#pragma pack(pop)

__device__ __forceinline__ void get_scale_min_k4(int j, const u8* q, u8& d, u8& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// ==================== Dequant F32 Kernels ====================
__global__ void dequant_q4_k_f32_kernel(const void* __restrict__ vx, float* __restrict__ yy) {
    const size_t i = blockIdx.x;
    const block_q4_K* x = reinterpret_cast<const block_q4_K*>(vx);
    const int tid = threadIdx.x;
    const int il  = tid / 8;
    const int ir  = tid % 8;
    const int is  = 2 * il;
    const int n   = 4;

    const size_t y_base = i * QK_K + 64 * il + n * ir;
    const float dall = h2f(x[i].d);
    const float dmin = h2f(x[i].dmin);
    const u8* q = x[i].qs + 32 * il + n * ir;

    u8 sc, m;
    get_scale_min_k4(is + 0, x[i].scales, sc, m);
    const float d1 = dall * (float)sc; const float m1 = dmin * (float)m;
    get_scale_min_k4(is + 1, x[i].scales, sc, m);
    const float d2 = dall * (float)sc; const float m2 = dmin * (float)m;

    #pragma unroll
    for (int l = 0; l < n; ++l) {
        yy[y_base + l +  0] = d1 * (float)(q[l] & 0xF) - m1;
        yy[y_base + l + 32] = d2 * (float)(q[l] >>  4) - m2;
    }
}

__global__ void dequant_q6_k_f32_kernel(const void* __restrict__ vx, float* __restrict__ yy) {
    const size_t i = blockIdx.x;
    const block_q6_K* x = reinterpret_cast<const block_q6_K*>(vx);
    const int tid = threadIdx.x;
    const int ip  = tid / 32;
    const int il  = tid - 32 * ip;
    const int is  = 8 * ip + il / 16;

    const size_t y_base = i * QK_K + 128 * ip + il;
    const float d = h2f(x[i].d);
    const u8* ql = x[i].ql + 64 * ip + il;
    const u8  qh = x[i].qh[32 * ip + il];
    const signed char* sc = x[i].scales + is;

    yy[y_base +  0] = d * (float)sc[0] * (float)((signed char)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
    yy[y_base + 32] = d * (float)sc[2] * (float)((signed char)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
    yy[y_base + 64] = d * (float)sc[4] * (float)((signed char)((ql[ 0] >>  4) | (((qh >> 4) & 3) << 4)) - 32);
    yy[y_base + 96] = d * (float)sc[6] * (float)((signed char)((ql[32] >>  4) | (((qh >> 6) & 3) << 4)) - 32);
}

// ==================== Activation Q8_1 Quantizer ====================
__global__ void quantize_q8_1_f32_kernel(
    const float* __restrict__ X,
    int* __restrict__ Xq,
    float2* __restrict__ Xds,
    int total_blocks
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bidx = (blockIdx.x << 3) + warp;
    if (bidx >= total_blocks) return;

    __shared__ signed char sm_q[8][32];
    float v = X[(size_t)bidx * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));

    float d = amax * (1.0f / 127.0f);
    float inv = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv)));
    sm_q[warp][lane] = (signed char)q;

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        sum_q += __shfl_xor_sync(0xffffffff, sum_q, off);
    __syncwarp();

    if (lane < 8) {
        Xq[(size_t)bidx * 8 + lane] = ((const int*)sm_q[warp])[lane];
    }
    if (lane == 0) {
        Xds[bidx] = make_float2(d, d * (float)sum_q);
    }
}

// ==================== Q4_K x Q8_1 __dp4a GEMM (BN=64 & BN=128) ====================
__global__ void __launch_bounds__(256, 4)
gemm_q4_k_dp4a_bn64(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, const float* __restrict__ bias,
    float* __restrict__ Y, int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    __shared__ __align__(16) int sm_X[64][12];
    __shared__ __align__(16) int sm_W[64][12];
    __shared__ float sm_Xd[64];
    __shared__ float sm_Xs[64];
    __shared__ float sm_Wd[64];
    __shared__ float sm_Wm[64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    const block_q4_K* W = (const block_q4_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 2;
    const int wc4 = tid & 3;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q4_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dall = blk ? h2f(blk->d) : 0.0f;
        float dmin = blk ? h2f(blk->dmin) : 0.0f;

        for (int j = 0; j < 8; ++j) {
            int k_sub = sb * 8 + j;
            if (tid < 128) {
                int xr = tid >> 1;
                int xc4 = tid & 1;
                int gm = m0 + xr;
                *(int4*)(&sm_X[xr][xc4 * 4]) = (gm < M)
                    ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + xc4 * 4)
                    : make_int4(0, 0, 0, 0);
            } else if (tid < 192) {
                int xr = tid - 128;
                int gm = m0 + xr;
                float2 ds = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub] : make_float2(0.0f, 0.0f);
                sm_Xd[xr] = ds.x;
                sm_Xs[xr] = ds.y;
            }
            if (blk) {
                int il = j >> 1;
                int high = j & 1;
                const u32* q32 = (const u32*)(blk->qs + 32 * il + wc4 * 8);
                u32 v0 = q32[0], v1 = q32[1];
                sm_W[wr][wc4 * 2 + 0] = (int)(high ? ((v0 >> 4) & 0x0F0F0F0Fu) : (v0 & 0x0F0F0F0Fu));
                sm_W[wr][wc4 * 2 + 1] = (int)(high ? ((v1 >> 4) & 0x0F0F0F0Fu) : (v1 & 0x0F0F0F0Fu));
                if (wc4 == 0) {
                    u8 sc, m;
                    get_scale_min_k4(j, blk->scales, sc, m);
                    sm_Wd[wr] = dall * (float)sc;
                    sm_Wm[wr] = dmin * (float)m;
                }
            } else {
                sm_W[wr][wc4 * 2 + 0] = 0;
                sm_W[wr][wc4 * 2 + 1] = 0;
                if (wc4 == 0) { sm_Wd[wr] = 0.0f; sm_Wm[wr] = 0.0f; }
            }
            __syncthreads();

            int dot[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) dot[r][c] = 0;

            #pragma unroll
            for (int k4 = 0; k4 < 2; ++k4) {
                int4 xv[4], wv[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) xv[r] = *(const int4*)(&sm_X[ty + r * 16][k4 * 4]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) wv[c] = *(const int4*)(&sm_W[tx + c * 16][k4 * 4]);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dot[r][c] = dp4a_s8(wv[c].x, xv[r].x, dot[r][c]);
                        dot[r][c] = dp4a_s8(wv[c].y, xv[r].y, dot[r][c]);
                        dot[r][c] = dp4a_s8(wv[c].z, xv[r].z, dot[r][c]);
                        dot[r][c] = dp4a_s8(wv[c].w, xv[r].w, dot[r][c]);
                    }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float xd = sm_Xd[ty + r * 16];
                float xs = sm_Xs[ty + r * 16];
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] += xd * sm_Wd[tx + c * 16] * (float)dot[r][c] - sm_Wm[tx + c * 16] * xs;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) {
                    float res = acc[r][c];
                    if (bias) res += bias[gn];
                    Y[(size_t)gm * N + gn] = res;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
gemm_q4_k_dp4a_bn128(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, const float* __restrict__ bias,
    float* __restrict__ Y, int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    __shared__ int   sm_X[2][8][64 + 4];
    __shared__ u32   sm_W[2][8][128 + 4];
    __shared__ float sm_Xd[2][64], sm_Xs[2][64];
    __shared__ float sm_Wd[2][128], sm_Wm[2][128];

    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const block_q4_K* W = (const block_q4_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 1;
    const int wc2 = tid & 1;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q4_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dall = blk ? h2f(blk->d) : 0.0f;
        float dmin = blk ? h2f(blk->dmin) : 0.0f;

        for (int il = 0; il < 4; ++il) {
            uint4 q16 = blk ? *(const uint4*)(blk->qs + 32 * il + wc2 * 16) : make_uint4(0, 0, 0, 0);
            for (int h = 0; h < 2; ++h) {
                int j = il * 2 + h;
                int buf = j & 1;
                int k_sub = sb * 8 + j;

                if (tid < 128) {
                    int xr = tid >> 1;
                    int xc4 = tid & 1;
                    int gm = m0 + xr;
                    int4 xv = (gm < M)
                        ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + xc4 * 4)
                        : make_int4(0, 0, 0, 0);
                    sm_X[buf][xc4 * 4 + 0][xr] = xv.x;
                    sm_X[buf][xc4 * 4 + 1][xr] = xv.y;
                    sm_X[buf][xc4 * 4 + 2][xr] = xv.z;
                    sm_X[buf][xc4 * 4 + 3][xr] = xv.w;
                } else if (tid < 192) {
                    int xr = tid - 128;
                    int gm = m0 + xr;
                    float2 ds = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub] : make_float2(0.0f, 0.0f);
                    sm_Xd[buf][xr] = ds.x;
                    sm_Xs[buf][xr] = ds.y;
                }

                u32 mask = h ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
                sm_W[buf][wc2 * 4 + 0][wr] = q16.x & mask;
                sm_W[buf][wc2 * 4 + 1][wr] = q16.y & mask;
                sm_W[buf][wc2 * 4 + 2][wr] = q16.z & mask;
                sm_W[buf][wc2 * 4 + 3][wr] = q16.w & mask;

                if (wc2 == 0) {
                    if (blk) {
                        u8 sc, m;
                        get_scale_min_k4(j, blk->scales, sc, m);
                        sm_Wd[buf][wr] = dall * (float)sc * (h ? 0.0625f : 1.0f);
                        sm_Wm[buf][wr] = dmin * (float)m;
                    } else {
                        sm_Wd[buf][wr] = 0.0f;
                        sm_Wm[buf][wr] = 0.0f;
                    }
                }
                __syncthreads();

                int dot[4][8];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dot[r][c] = 0;

                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int xv[4];
                    u32 wv[8];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) xv[r] = sm_X[buf][kk][ty + r * 16];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) wv[c] = sm_W[buf][kk][tx + c * 16];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            dot[r][c] = dp4a_u8s8(wv[c], xv[r], dot[r][c]);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float xd = sm_Xd[buf][ty + r * 16];
                    float xs = sm_Xs[buf][ty + r * 16];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c)
                        acc[r][c] += xd * sm_Wd[buf][tx + c * 16] * (float)dot[r][c] - sm_Wm[buf][tx + c * 16] * xs;
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) {
                    float res = acc[r][c];
                    if (bias) res += bias[gn];
                    Y[(size_t)gm * N + gn] = res;
                }
            }
        }
    }
}

// ==================== Q6_K x Q8_1 __dp4a GEMM (BN=64 & BN=128) ====================
__global__ void __launch_bounds__(256, 4)
gemm_q6_k_dp4a_bn64(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, const float* __restrict__ bias,
    float* __restrict__ Y, int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    __shared__ __align__(16) int sm_X[64][12];
    __shared__ __align__(16) int sm_W[64][12];
    __shared__ float sm_Xd[64];
    __shared__ float sm_Wd0[64];
    __shared__ float sm_Wd1[64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    const block_q6_K* W = (const block_q6_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 2;
    const int wc4 = tid & 3;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q6_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dall = blk ? h2f(blk->d) : 0.0f;

        for (int j = 0; j < 8; ++j) {
            int k_sub = sb * 8 + j;
            if (tid < 128) {
                int xr = tid >> 1;
                int xc4 = tid & 1;
                int gm = m0 + xr;
                *(int4*)(&sm_X[xr][xc4 * 4]) = (gm < M)
                    ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + xc4 * 4)
                    : make_int4(0, 0, 0, 0);
            } else if (tid < 192) {
                int xr = tid - 128;
                int gm = m0 + xr;
                sm_Xd[xr] = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub].x : 0.0f;
            }

            if (blk) {
                int ip = j >> 2;
                int s4 = j & 3;
                const u8* ql = blk->ql + 64 * ip + ((s4 & 1) ? 32 : 0) + wc4 * 8;
                const u8* qh = blk->qh + 32 * ip + wc4 * 8;
                int qh_shift = s4 * 2;
                int ql_high = (s4 >= 2);
                int p0 = 0, p1 = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    u8 l0 = ql[l], h0 = qh[l];
                    int w0 = ((ql_high ? (l0 >> 4) : (l0 & 0xF)) | (((h0 >> qh_shift) & 3) << 4)) - 32;
                    p0 |= (w0 & 0xFF) << (l * 8);
                    u8 l1 = ql[4 + l], h1 = qh[4 + l];
                    int w1 = ((ql_high ? (l1 >> 4) : (l1 & 0xF)) | (((h1 >> qh_shift) & 3) << 4)) - 32;
                    p1 |= (w1 & 0xFF) << (l * 8);
                }
                sm_W[wr][wc4 * 2 + 0] = p0;
                sm_W[wr][wc4 * 2 + 1] = p1;
                if (wc4 == 0) {
                    const signed char* sc = blk->scales + 8 * ip + 2 * s4;
                    sm_Wd0[wr] = dall * (float)sc[0];
                    sm_Wd1[wr] = dall * (float)sc[1];
                }
            } else {
                sm_W[wr][wc4 * 2 + 0] = 0;
                sm_W[wr][wc4 * 2 + 1] = 0;
                if (wc4 == 0) { sm_Wd0[wr] = 0.0f; sm_Wd1[wr] = 0.0f; }
            }
            __syncthreads();

            int dot0[4][4], dot1[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) { dot0[r][c] = 0; dot1[r][c] = 0; }

            {
                int4 xv[4], wv[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) xv[r] = *(const int4*)(&sm_X[ty + r * 16][0]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) wv[c] = *(const int4*)(&sm_W[tx + c * 16][0]);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dot0[r][c] = dp4a_s8(wv[c].x, xv[r].x, dot0[r][c]);
                        dot0[r][c] = dp4a_s8(wv[c].y, xv[r].y, dot0[r][c]);
                        dot0[r][c] = dp4a_s8(wv[c].z, xv[r].z, dot0[r][c]);
                        dot0[r][c] = dp4a_s8(wv[c].w, xv[r].w, dot0[r][c]);
                    }
            }
            {
                int4 xv[4], wv[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) xv[r] = *(const int4*)(&sm_X[ty + r * 16][4]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) wv[c] = *(const int4*)(&sm_W[tx + c * 16][4]);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dot1[r][c] = dp4a_s8(wv[c].x, xv[r].x, dot1[r][c]);
                        dot1[r][c] = dp4a_s8(wv[c].y, xv[r].y, dot1[r][c]);
                        dot1[r][c] = dp4a_s8(wv[c].z, xv[r].z, dot1[r][c]);
                        dot1[r][c] = dp4a_s8(wv[c].w, xv[r].w, dot1[r][c]);
                    }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float xd = sm_Xd[ty + r * 16];
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] += xd * (sm_Wd0[tx + c * 16] * (float)dot0[r][c] + sm_Wd1[tx + c * 16] * (float)dot1[r][c]);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) {
                    float res = acc[r][c];
                    if (bias) res += bias[gn];
                    Y[(size_t)gm * N + gn] = res;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
gemm_q6_k_dp4a_bn128(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, const float* __restrict__ bias,
    float* __restrict__ Y, int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    __shared__ int   sm_X[2][4][64 + 4];
    __shared__ int   sm_W[2][4][128 + 4];
    __shared__ float sm_Xd[64];
    __shared__ float sm_Wd[2][128];

    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const block_q6_K* W = (const block_q6_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 1;
    const int wc2 = tid & 1;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q6_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dw = blk ? h2f(blk->d) : 0.0f;

        for (int ih = 0; ih < 2; ++ih) {
            u32 ql0[4] = {0, 0, 0, 0}, ql1[4] = {0, 0, 0, 0}, qh[4] = {0, 0, 0, 0};
            if (blk) {
                const u8* p_ql0 = blk->ql + 64 * ih + 16 * wc2;
                const u8* p_ql1 = p_ql0 + 32;
                const u8* p_qh  = blk->qh + 32 * ih + 16 * wc2;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    ql0[g] = load_u32_unaligned2(p_ql0 + 4 * g);
                    ql1[g] = load_u32_unaligned2(p_ql1 + 4 * g);
                    qh[g]  = load_u32_unaligned2(p_qh  + 4 * g);
                }
            }
            for (int qidx = 0; qidx < 4; ++qidx) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    u32 u = 0;
                    if      (qidx == 0) u = (ql0[g] & 0x0F0F0F0Fu) | ((qh[g] & 0x03030303u) << 4);
                    else if (qidx == 1) u = (ql1[g] & 0x0F0F0F0Fu) | ((qh[g] & 0x0C0C0C0Cu) << 2);
                    else if (qidx == 2) u = ((ql0[g] >> 4) & 0x0F0F0F0Fu) | (qh[g] & 0x30303030u);
                    else                u = ((ql1[g] >> 4) & 0x0F0F0F0Fu) | ((qh[g] & 0xC0C0C0C0u) >> 2);
                    sm_W[wc2][g][wr] = u6_to_s8x4(u);
                }
                sm_Wd[wc2][wr] = blk ? (dw * (float)blk->scales[8 * ih + 2 * qidx + wc2]) : 0.0f;

                int k_sub = sb * 8 + ih * 4 + qidx;
                if (tid < 64) {
                    int gm = m0 + tid;
                    int4 xv = (gm < M) ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + 0) : make_int4(0, 0, 0, 0);
                    sm_X[0][0][tid] = xv.x; sm_X[0][1][tid] = xv.y; sm_X[0][2][tid] = xv.z; sm_X[0][3][tid] = xv.w;
                    sm_Xd[tid] = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub].x : 0.0f;
                } else if (tid < 128) {
                    int r2 = tid - 64;
                    int gm = m0 + r2;
                    int4 xv = (gm < M) ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + 4) : make_int4(0, 0, 0, 0);
                    sm_X[1][0][r2] = xv.x; sm_X[1][1][r2] = xv.y; sm_X[1][2][r2] = xv.z; sm_X[1][3][r2] = xv.w;
                }
                __syncthreads();

                #pragma unroll
                for (int is = 0; is < 2; ++is) {
                    int dot[4][8];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) dot[r][c] = 0;
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        int xv[4], wv[8];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) xv[r] = sm_X[is][kk][ty + r * 16];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) wv[c] = sm_W[is][kk][tx + c * 16];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 8; ++c)
                                dot[r][c] = dp4a_s8(wv[c], xv[r], dot[r][c]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float xd = sm_Xd[ty + r * 16];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            acc[r][c] += xd * sm_Wd[is][tx + c * 16] * (float)dot[r][c];
                    }
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) {
                    float res = acc[r][c];
                    if (bias) res += bias[gn];
                    Y[(size_t)gm * N + gn] = res;
                }
            }
        }
    }
}

// ==================== Pascal FlashAttention DP4A d=128 ====================
__global__ void fa_k_mean_bshd(
    const float* __restrict__ K, float* __restrict__ k_mean,
    int B, int Sk, int Hkv, int D
) {
    int total = B * Hkv * D;
    __shared__ float ssum[256];
    for (int col = blockIdx.x; col < total; col += gridDim.x) {
        int bh = col / D, d = col - bh * D;
        int b = bh / Hkv, h = bh - b * Hkv;
        const float* base = K + ((size_t)b * Sk * Hkv + h) * D + d;
        size_t stride = (size_t)Hkv * D;
        float acc = 0.0f;
        for (int s = threadIdx.x; s < Sk; s += blockDim.x) acc += base[(size_t)s * stride];
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) k_mean[col] = (Sk > 0) ? (ssum[0] / (float)Sk) : 0.0f;
        __syncthreads();
    }
}

__global__ void fa_quant_qk_bshd(
    const float* __restrict__ X, const float* __restrict__ k_mean,
    signed char* __restrict__ out_i8, float* __restrict__ out_scale, float* __restrict__ out_qbias,
    int B, int S, int H, int Hkv, int D, int S_pad,
    int subtract_mean, int compute_bias, float attn_scale
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int tot = B * H * S;
    if (wg >= tot) return;
    int lane = threadIdx.x & 31;
    int s = wg % S, bh = wg / S;
    int b = bh / H, h = bh - b * H;
    int hkv = h / (H / Hkv);

    const float* xr = X + (((size_t)b * S + s) * H + h) * D;
    const float* mr = k_mean ? (k_mean + ((size_t)b * Hkv + hkv) * D) : nullptr;
    signed char* yr = out_i8 + ((size_t)bh * S_pad + s) * D;

    float v[4];
    float amax = 0.0f;
    float bias_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float x = xr[d];
        float mv = mr ? mr[d] : 0.0f;
        if (compute_bias) bias_part += x * mv;
        if (subtract_mean) x -= mv;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (compute_bias) bias_part += __shfl_xor_sync(0xffffffff, bias_part, off);
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        yr[d] = (signed char)q;
    }
    if (lane == 0) {
        out_scale[(size_t)bh * S + s] = sc;
        if (compute_bias && out_qbias) {
            out_qbias[(size_t)bh * S + s] = bias_part * attn_scale;
        }
        if (s == S - 1 && S_pad > S) {
            for (int sp = S; sp < S_pad; ++sp) {
                signed char* pr = out_i8 + ((size_t)bh * S_pad + sp) * D;
                for (int d = 0; d < D; ++d) pr[d] = 0;
            }
        }
    }
}

__global__ void fa_quant_v_tiles64(
    const float* __restrict__ V,
    signed char* __restrict__ v_i8,
    float* __restrict__ v_scale,
    int B, int Sk, int Hkv, int num_bc
) {
    int bh_bc = blockIdx.x;
    if (bh_bc >= B * Hkv * num_bc) return;
    int bc_idx = bh_bc % num_bc;
    int bh = bh_bc / num_bc;
    int b = bh / Hkv;
    int h = bh - b * Hkv;
    int d = threadIdx.x;
    int k0 = bc_idx * 64;

    const float* base = V + ((size_t)b * Sk * Hkv + h) * 128 + d;
    size_t stride = (size_t)Hkv * 128;

    float vals[64];
    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) {
        int kj = k0 + j;
        float vv = (kj < Sk) ? base[(size_t)kj * stride] : 0.0f;
        vals[j] = vv;
        amax = fmaxf(amax, fabsf(vv));
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    v_scale[(size_t)bh_bc * 128 + d] = sc;

    signed char* out = v_i8 + ((size_t)bh_bc * 128 + d) * 64;
    int* out_i = (int*)out;
    for (int j4 = 0; j4 < 16; ++j4) {
        int j = j4 * 4;
        int q0 = max(-127, min(127, __float2int_rn(vals[j + 0] * inv))) & 0xff;
        int q1 = max(-127, min(127, __float2int_rn(vals[j + 1] * inv))) & 0xff;
        int q2 = max(-127, min(127, __float2int_rn(vals[j + 2] * inv))) & 0xff;
        int q3 = max(-127, min(127, __float2int_rn(vals[j + 3] * inv))) & 0xff;
        out_i[j4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

__global__ void __launch_bounds__(256, 2)
flash_attn_dp4a_d128(
    const signed char* __restrict__ Q8,
    const float* __restrict__ Qs,
    const float* __restrict__ Qbias,
    const signed char* __restrict__ K8,
    const float* __restrict__ Ks,
    const signed char* __restrict__ V8,
    const float* __restrict__ Vs,
    float* __restrict__ O,
    int B, int Hq, int Hkv, int Sq, int Sk, int Sq_pad, int Sk_pad, int num_bc,
    float scale_log2
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ty = lane >> 4;
    const int tx = lane & 15;

    const int q_block = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / Hq;
    const int hq = bh - b * Hq;
    const int hkv = hq / (Hq / Hkv);
    const int bh_kv = b * Hkv + hkv;
    const int q_base = q_block * 64;
    if (q_base >= Sq) return;

    __shared__ __align__(16) signed char sm_Q[64 * 144];
    __shared__ __align__(16) signed char sm_K[64 * 144];
    __shared__ __align__(16) signed char sm_V[128 * 80];
    __shared__ __align__(16) signed char sm_P[64 * 80];
    __shared__ float sm_kscale[64];
    __shared__ float sm_vscale[128];
    __shared__ float sm_pscale[64];

    const float NEG_INF = __int_as_float((int)0xff800000);

    {
        const int4* Q4 = (const int4*)(Q8 + ((size_t)bh * Sq_pad + q_base) * 128);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 3;
            int c16 = idx & 7;
            *(int4*)(sm_Q + r * 144 + c16 * 16) = (q_base + r < Sq) ? Q4[r * 8 + c16] : make_int4(0, 0, 0, 0);
        }
    }

    float q_sc[4];
    float m_run[4], l_run[4];
    float o_acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base + warp * 8 + ty + r * 2;
        q_sc[r] = (qr < Sq) ? (Qs[(size_t)bh * Sq + qr] * scale_log2) : 0.0f;
        m_run[r] = NEG_INF;
        l_run[r] = 0.0f;
        #pragma unroll
        for (int di = 0; di < 8; ++di) o_acc[r][di] = 0.0f;
    }
    __syncthreads();

    for (int bc = 0; bc < num_bc; ++bc) {
        int k_base = bc * 64;
        {
            const int4* K4 = (const int4*)(K8 + ((size_t)bh_kv * Sk_pad + k_base) * 128);
            const int4* V4 = (const int4*)(V8 + ((size_t)bh_kv * num_bc + bc) * 128 * 64);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                int r = idx >> 3;
                int c16 = idx & 7;
                *(int4*)(sm_K + r * 144 + c16 * 16) = (k_base + r < Sk) ? K4[r * 8 + c16] : make_int4(0, 0, 0, 0);
                int vd = idx >> 2;
                int vk16 = idx & 3;
                *(int4*)(sm_V + vd * 80 + vk16 * 16) = V4[idx];
            }
            if (tid < 64) sm_kscale[tid] = (k_base + tid < Sk) ? Ks[(size_t)bh_kv * Sk + k_base + tid] : 0.0f;
            if (tid < 128) sm_vscale[tid] = Vs[((size_t)bh_kv * num_bc + bc) * 128 + tid];
        }
        __syncthreads();

        int s_acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) s_acc[r][c] = 0;

        #pragma unroll 8
        for (int k16 = 0; k16 < 8; ++k16) {
            int4 qv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                qv[r] = *(const int4*)(sm_Q + (warp * 8 + ty + r * 2) * 144 + k16 * 16);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int kc = tx + c * 16;
                int4 kv = *(const int4*)(sm_K + kc * 144 + k16 * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[r][c] = dp4a_s8(qv[r].x, kv.x, s_acc[r][c]);
                    s_acc[r][c] = dp4a_s8(qv[r].y, kv.y, s_acc[r][c]);
                    s_acc[r][c] = dp4a_s8(qv[r].z, kv.z, s_acc[r][c]);
                    s_acc[r][c] = dp4a_s8(qv[r].w, kv.w, s_acc[r][c]);
                }
            }
        }

        float alphas[4];
        const bool fast_unmasked = (k_base + 63 < Sk);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int sm_row = warp * 8 + ty + r * 2;
            int qr = q_base + sm_row;
            float sc_r = q_sc[r];
            float sv[4];
            float rm = NEG_INF;
            unsigned int vmask = 0u;
            bool local_any = false;
            if (fast_unmasked) {
                bool qv_ok = (qr < Sq);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float val = qv_ok ? ((float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16]) : NEG_INF;
                    sv[c] = val;
                    if (qv_ok) { vmask |= (1u << c); local_any = true; if (val > rm) rm = val; }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kc = k_base + tx + c * 16;
                    bool vis = (qr < Sq) && (kc < Sk);
                    float val = vis ? ((float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16]) : NEG_INF;
                    sv[c] = val;
                    if (vis) { vmask |= (1u << c); local_any = true; if (val > rm) rm = val; }
                }
            }
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 8));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 4));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1));
            unsigned int any_i = local_any ? 1u : 0u;
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 8);
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 4);
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 2);
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 1);
            bool had_tile = (any_i != 0u);

            float m_old = m_run[r];
            float m_new = had_tile ? ((m_old == NEG_INF || rm > m_old) ? rm : m_old) : m_old;
            float alpha = (!had_tile || m_old == NEG_INF) ? (had_tile ? 0.0f : 1.0f) : fa_ex2_approx(m_old - m_new);
            alphas[r] = alpha;
            m_run[r] = m_new;

            float p_max = had_tile ? fa_ex2_approx(rm - m_new) : 0.0f;
            float p_sc = fmaxf(p_max * (1.0f / 127.0f), 1e-30f);
            float p_inv = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
            if (tx == 0) sm_pscale[sm_row] = had_tile ? p_sc : 0.0f;

            float lp = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int kc_local = tx + c * 16;
                float pv = (vmask & (1u << c)) ? fa_ex2_approx(sv[c] - m_new) : 0.0f;
                lp += pv;
                int q = max(0, min(127, __float2int_rn(pv * p_inv)));
                sm_P[sm_row * 80 + kc_local] = (signed char)q;
            }
            lp += __shfl_xor_sync(0xffffffff, lp, 8);
            lp += __shfl_xor_sync(0xffffffff, lp, 4);
            lp += __shfl_xor_sync(0xffffffff, lp, 2);
            lp += __shfl_xor_sync(0xffffffff, lp, 1);
            l_run[r] = l_run[r] * alpha + lp;
        }
        __syncthreads();

        int pv_acc[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int di = 0; di < 8; ++di) pv_acc[r][di] = 0;

        #pragma unroll 4
        for (int k16 = 0; k16 < 4; ++k16) {
            int4 pv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                pv[r] = *(const int4*)(sm_P + (warp * 8 + ty + r * 2) * 80 + k16 * 16);
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                int d_idx = tx + di * 16;
                int4 vv = *(const int4*)(sm_V + d_idx * 80 + k16 * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv_acc[r][di] = dp4a_s8(pv[r].x, vv.x, pv_acc[r][di]);
                    pv_acc[r][di] = dp4a_s8(pv[r].y, vv.y, pv_acc[r][di]);
                    pv_acc[r][di] = dp4a_s8(pv[r].z, vv.z, pv_acc[r][di]);
                    pv_acc[r][di] = dp4a_s8(pv[r].w, vv.w, pv_acc[r][di]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int sm_row = warp * 8 + ty + r * 2;
            float psc = sm_pscale[sm_row];
            float al = alphas[r];
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                int d_idx = tx + di * 16;
                o_acc[r][di] = o_acc[r][di] * al + (float)pv_acc[r][di] * (psc * sm_vscale[d_idx]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base + warp * 8 + ty + r * 2;
        if (qr < Sq) {
            float inv_l = (l_run[r] > 1e-38f) ? (1.0f / l_run[r]) : 0.0f;
            float* orow = O + (((size_t)b * Sq + qr) * Hq + hq) * 128;
            #pragma unroll
            for (int di = 0; di < 8; ++di) orow[tx + di * 16] = o_acc[r][di] * inv_l;
        }
    }
}

extern "C" {
void launch_dequant_q4_k_f32(const void* q4k_ptr, float* out_ptr, int64_t n_blocks, cudaStream_t stream) {
    dequant_q4_k_f32_kernel<<<(unsigned int)n_blocks, 32, 0, stream>>>(q4k_ptr, out_ptr);
}
void launch_dequant_q6_k_f32(const void* q6k_ptr, float* out_ptr, int64_t n_blocks, cudaStream_t stream) {
    dequant_q6_k_f32_kernel<<<(unsigned int)n_blocks, 64, 0, stream>>>(q6k_ptr, out_ptr);
}
void launch_quantize_q8_1_f32(const float* x, int* xq, float2* xds, int total_blocks, cudaStream_t stream) {
    int grid = (total_blocks + 7) / 8;
    quantize_q8_1_f32_kernel<<<grid, 256, 0, stream>>>(x, xq, xds, total_blocks);
}
void launch_gemm_q4_k_dp4a_f32(const int* xq, const float2* xds, const void* w, const float* bias, float* y, int M, int N, int K, cudaStream_t stream) {
    if (M > 64 && N >= 2048) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        gemm_q4_k_dp4a_bn128<<<grid, 256, 0, stream>>>(xq, xds, w, bias, y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_q4_k_dp4a_bn64<<<grid, 256, 0, stream>>>(xq, xds, w, bias, y, M, N, K);
    }
}
void launch_gemm_q6_k_dp4a_f32(const int* xq, const float2* xds, const void* w, const float* bias, float* y, int M, int N, int K, cudaStream_t stream) {
    if (M > 64 && N >= 2048) {
        dim3 grid((N + 127) / 128, (M + 63) / 64);
        gemm_q6_k_dp4a_bn128<<<grid, 256, 0, stream>>>(xq, xds, w, bias, y, M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        gemm_q6_k_dp4a_bn64<<<grid, 256, 0, stream>>>(xq, xds, w, bias, y, M, N, K);
    }
}
void launch_flash_attn_dp4a_d128(
    const float* Q, const float* K, const float* V, float* O,
    signed char* work_i8, float* work_f,
    int B, int Sq, int Sk, int Hq, int Hkv, float attn_scale, cudaStream_t stream
) {
    int Sq_pad = ((Sq + 63) / 64) * 64;
    int Sk_pad = ((Sk + 63) / 64) * 64;
    int num_bc = (Sk + 63) / 64;

    signed char* Q8 = work_i8;
    signed char* K8 = Q8 + (size_t)B * Hq * Sq_pad * 128;
    signed char* V8 = K8 + (size_t)B * Hkv * Sk_pad * 128;

    float* k_mean = work_f;
    float* Qs = k_mean + (size_t)B * Hkv * 128;
    float* Ks = Qs + (size_t)B * Hq * Sq;
    float* Vs = Ks + (size_t)B * Hkv * Sk;

    int tot_km = B * Hkv * 128;
    fa_k_mean_bshd<<<tot_km, 256, 0, stream>>>(K, k_mean, B, Sk, Hkv, 128);

    int tot_q = B * Hq * Sq;
    int tot_k = B * Hkv * Sk;
    fa_quant_qk_bshd<<<(tot_q + 7) / 8, 256, 0, stream>>>(Q, k_mean, Q8, Qs, nullptr, B, Sq, Hq, Hkv, 128, Sq_pad, 0, 0, attn_scale);
    fa_quant_qk_bshd<<<(tot_k + 7) / 8, 256, 0, stream>>>(K, k_mean, K8, Ks, nullptr, B, Sk, Hkv, Hkv, 128, Sk_pad, 1, 0, attn_scale);
    fa_quant_v_tiles64<<<B * Hkv * num_bc, 128, 0, stream>>>(V, V8, Vs, B, Sk, Hkv, num_bc);

    float scale_log2 = attn_scale * 1.4426950408889634f;
    dim3 grid(Sq_pad / 64, B * Hq);
    flash_attn_dp4a_d128<<<grid, 256, 0, stream>>>(Q8, Qs, nullptr, K8, Ks, V8, Vs, O, B, Hq, Hkv, Sq, Sk, Sq_pad, Sk_pad, num_bc, scale_log2);
}
}
