#include "mmvq-pascal-q5k.cuh"
#include "mmvq-pascal.cuh"

#include <algorithm>
#include <climits>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "mmvq-pascal-impl.cuh"

// How the kernel works (2 to 4 tokens of a plain Q5_K product):
//   - The lanes and summation order are mul_mat_vec_q_pascal's for Q5_K (mmvqp_choose: C = 1, staged): L = 2^lpr_log2
//     lanes per row (the largest power of two, at most 32, dividing the row's super-blocks), lane sl of a row's group
//     taking super-blocks sl, sl + L, ... in that order, its 176-byte segment staged by the lane group into the warp's
//     shared memory with 128-bit loads, and the lanes' sums added with the same xor shuffles. So every token's result is
//     the one-token kernel's, bit for bit. A lane group owns R = 1 (default) or 2 consecutive rows; the rows of a group
//     share every load of the activations, and R changes no row's sum. At R = 1 a lane issues the k-column kernel's 96
//     shared loads of activations per super-block at 4 tokens (2 x 128 + 64 bits per sub-block and token), est. 320 of
//     the 452 load-store clocks of a warp's iteration on a P106; R = 2 halves them per row. Measured on a P106 (R75),
//     R = 1 is the faster all the same, at every token count (the output layer's four tokens 3,340.78 and 3,346.73 us
//     at R = 1, 5,423.64 and 5,429.28 at R = 2, both without the prefetch), so it is the default since C766 (C690 chose
//     R = 2).
//   - Each 32-weight sub-block of a row is decoded once into eight words of 5-bit codes and multiplied with dp4a by
//     every token's activations. The earlier multi-token kernel decodes it once per token (mul_mat_vec_q_pascal_mc).
//   - The floating-point steps are mmvqp_dot_q5_K's: per sub-block s and token, sumd = fmaf(d8, (float) (isum * sc), sumd)
//     and summ = fmaf((float) m, S, summ), with S = d8 * (float) sum(int8); per super-block acc + d * sumd - dmin * summ.
//     The integer-to-float conversions are made without the quarter-rate I2F and the integer multiply, exactly: the dp4a
//     chain starts at 0x4B400000, so its result read as a float is 12582912 + isum (|isum| <= 32 * 31 * 127 < 2^22), and
//     fmaf(12582912 + isum, sc, -12582912 * sc) is isum * sc rounded once, which is exact (|isum * sc| < 2^24); sc and m
//     (6 bits) come out of a __byte_perm into the same float. These are the values the one-token kernel's conversions
//     give, so every FP32 operation sees the same operands.
//   - Each block stages all tokens' activations once into shared memory (the int8 words and (d8, S) per sub-block and
//     token, padded so that the L lanes of a group read distinct banks; every lane group of a warp reads the same L
//     records, a broadcast) and loops over row blocks (a persistent grid of about 2 blocks per SM), so the staging and
//     its block sums serve many rows: K = 2560 at 4 tokens is 13 KB beside 34.5 KB of weight staging at R = 2 (3 warps)
//     and 33 KB at R = 1 (6 warps). The k-column kernel stages each block's activation records again for every 64
//     rows, in tiles.
//   - With GGML_CUDA_MMVQ_PASCAL_Q5K_MT_PF=1 each warp loads its next segments into registers before it computes the
//     current ones (11 128-bit loads per lane and row in flight during the 64 x 4 dp4a of a super-block). C690 made it
//     the default; on a P106 it costs time at R = 1 (four tokens 3,401.63 and 3,412.48 us with it, 3,340.78 and
//     3,346.73 without, R75), so since C766 it is off unless asked for.
//   - One token (GGML_CUDA_MMVQ_PASCAL_Q5K_1R=1, C767): NT = 1 is the same code with one column, so its lanes, order and
//     FP32 operations are the one-token kernel's and every result is that kernel's bit for bit. What differs is the
//     work around them: the activations' int8 words and (d8, S) are staged once per block of the persistent grid,
//     where the one-token kernel loads 288 bytes of block_q8_1 per lane and super-block from global memory and forms
//     their 8 block sums with 64 dp4a in every warp; and the conversions skip I2F. At the output layer's shape on a
//     P106, two tokens on this kernel took 2,575.94 and 2,574.12 us, one token on the one-token kernel 3,023.54 (R75).
//   - 5 to 8 tokens (GGML_CUDA_MMVQ_PASCAL_RO8, C729): the same code at NT = 5 to 8 and R = 1 only, so every token's
//     sums are still the one-token kernel's. At K = 2560 and 8 tokens the activations take 25.8 KB, beside 4 warps'
//     weight staging (5 at 5 and 6 tokens); K = 6144 fits only 5 tokens, at 1 warp, which is left to the k-column kernel
//     with the rest unless _Q5K_MT_NW=1 asks for one warp (C809).
//   - 2 to 4 tokens whose whole staging holds no warp (GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT=1, TODO #86 (b): Qwen3.8-27B
//     ffn_down, K = 17408): K tiles, mmvq-pascal-dmt.cu's scheme with Q5_K's step (mul_mat_vec_q5_K_pascal_mt_kt below).

#define Q5KMT_NW_MAX   6                    // warps per block at R = 1, at most (3 at R = 2)
#define Q5KMT_MAX_COLS 4                    // tokens with GGML_CUDA_MMVQ_PASCAL_Q5K_MT
#define Q5KMT_RO8_COLS 8                    // tokens with GGML_CUDA_MMVQ_PASCAL_RO8 (from 5)
#define Q5KMT_SB       176                  // bytes of a super-block (block_q5_K)
#define Q5KMT_NU       (Q5KMT_SB / 16)      // its 16-byte units
#define Q5KMT_SMEM_MAX (48 * 1024)

static_assert(sizeof(block_q5_K) == Q5KMT_SB, "block_q5_K is 176 bytes");

namespace {

struct q5kmt_args {
    const char * vx;
    const char * vy;            // block_q8_1, column j from j * col_bytes_y
    float      * dst;           // column j from j * stride_col_dst
    int          nrows;
    int          row_bytes;
    int          nsb;           // super-blocks per row
    int          lpr_log2;      // lanes per row L = 1 << lpr_log2
    int          niter;         // super-blocks per lane and row (nsb / L)
    int          nwrb;          // warp row blocks: rows / ((32 >> lpr_log2) * R), rounded up
    int          col_bytes_y;
    int          stride_col_dst;
    int          ds_off;        // words from the start of shared memory to the (d8, S) region
    int          stage_off;     // bytes from the start of shared memory to the warps' staging buffers
    int          wstage;        // bytes of a warp's staging buffer
    int          gstride;       // bytes between two lane groups' segments in it (q5kmt_gstride)
};

// Words per super-block position of the staged activations: NT tokens x 8 sub-blocks of 8 int8 words, and of (d8, S),
// each padded so that consecutive positions start an odd number of 4-word (2-word) bank groups apart.
template <int NT> constexpr __host__ __device__ int q5kmt_q_words()  { return 64 * NT + 4; }
template <int NT> constexpr __host__ __device__ int q5kmt_ds_words() { return 16 * NT + 2; }

static int q5kmt_act_bytes(const int nt, const int nsb) {
    const int q  = nsb * (64 * nt + 4) * 4;
    const int ds = (nsb * (16 * nt + 2) * 4 + 15) / 16 * 16;
    return q + ds;
}

// The super-blocks of R rows at one position (sw[i]: row i's 176 bytes in shared memory) times every token's
// activations at that position (aq: the int8 words, ads: (d8, S)), added to acc[i][j] exactly as mmvqp_dot_q5_K adds
// row i's super-block for token j alone.
template <int NT, int R>
static __device__ __forceinline__ void q5kmt_superblock(const char * const (&sw)[R], const uint32_t * aq, const float * ads,
                                                        float (&acc)[R][NT]) {
    uint32_t h[R][12]; // dm, 3 words of scales, 8 words qh
    uint32_t sc_lo[R], m_lo[R], sc_hi[R], m_hi[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        mmvqp_lds_words<48, 16>(h[i], sw[i]);
        sc_lo[i] = h[i][1] & 0x3f3f3f3f;                                         // scales of sub-blocks 0..3
        m_lo[i]  = h[i][2] & 0x3f3f3f3f;                                         // mins of sub-blocks 0..3
        sc_hi[i] = (h[i][3] & 0x0f0f0f0f) | ((h[i][1] >> 2) & 0x30303030);      // scales of 4..7
        m_hi[i]  = ((h[i][3] >> 4) & 0x0f0f0f0f) | ((h[i][2] >> 2) & 0x30303030);
    }
    float sumd[R][NT];
    float summ[R][NT];
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            sumd[i][j] = 0.0f;
            summ[i][j] = 0.0f;
        }
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t qs[R][8];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            mmvqp_lds_words<32, 16>(qs[i], sw[i] + 48 + 32*p);
        }
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int s = 2*p + hh;
            int   q[R][8];
            float scf[R];
            float mf[R];
            float cneg[R];
#pragma unroll
            for (int i = 0; i < R; ++i) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t nib = hh ? (qs[i][k] >> 4) & 0x0F0F0F0F : qs[i][k] & 0x0F0F0F0F;
                    const uint32_t hb  = s <= 4 ? (h[i][4 + k] << (4 - s)) & 0x10101010 : (h[i][4 + k] >> (s - 4)) & 0x10101010;
                    q[i][k] = (int) (nib | hb);
                }
                // (float) sc and (float) m exactly: the 6-bit byte as the low mantissa bits of 12582912 = 2^23 + 2^22
                const uint32_t sel = 0x7650 | (s & 3);
                scf[i]  = __int_as_float((int) __byte_perm(s < 4 ? sc_lo[i] : sc_hi[i], 0x4B400000u, sel)) - 12582912.0f;
                mf[i]   = __int_as_float((int) __byte_perm(s < 4 ? m_lo[i]  : m_hi[i],  0x4B400000u, sel)) - 12582912.0f;
                cneg[i] = -12582912.0f * scf[i];
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint4  u0 = *(const uint4  *) (aq + (s*NT + j)*8);
                const uint4  u1 = *(const uint4  *) (aq + (s*NT + j)*8 + 4);
                const float2 ds = *(const float2 *) (ads + (s*NT + j)*2);
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    int ia = 0x4B400000; // 12582912 as a float: the result reads as 12582912 + isum
                    ia = ggml_cuda_dp4a(q[i][0], (int) u0.x, ia);
                    ia = ggml_cuda_dp4a(q[i][1], (int) u0.y, ia);
                    ia = ggml_cuda_dp4a(q[i][2], (int) u0.z, ia);
                    ia = ggml_cuda_dp4a(q[i][3], (int) u0.w, ia);
                    ia = ggml_cuda_dp4a(q[i][4], (int) u1.x, ia);
                    ia = ggml_cuda_dp4a(q[i][5], (int) u1.y, ia);
                    ia = ggml_cuda_dp4a(q[i][6], (int) u1.z, ia);
                    ia = ggml_cuda_dp4a(q[i][7], (int) u1.w, ia);
                    const float x = fmaf(__int_as_float(ia), scf[i], cneg[i]); // (float) (isum * sc), exactly
                    sumd[i][j] = fmaf(ds.x, x, sumd[i][j]);
                    summ[i][j] = fmaf(mf[i], ds.y, summ[i][j]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const float d    = mmvqp_h2f_lo(h[i][0]);
        const float dmin = mmvqp_h2f_hi(h[i][0]);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j] = acc[i][j] + d * sumd[i][j] - dmin * summ[i][j];
        }
    }
}

// Grid: (blocks, 1, 1), each looping over warp row blocks; block (32, NW). Dynamic shared memory: the staged activations
// (int8 words, then (d8, S)), then the NW warps' staging buffers (R rows per lane group).
template <int NT, int R, bool PF>
__launch_bounds__(Q5KMT_NW_MAX*WARP_SIZE/R, 2)
static __global__ void mul_mat_vec_q5_K_pascal_mt(const q5kmt_args p) {
    constexpr int QW = q5kmt_q_words<NT>();
    constexpr int DW = q5kmt_ds_words<NT>();
    extern __shared__ uint4 q5kmt_sm[];
    uint32_t * aq  = (uint32_t *) q5kmt_sm;
    float    * ads = (float *) q5kmt_sm + p.ds_off;

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int nw   = blockDim.y;

    ggml_cuda_pdl_sync();

    // every token's activation blocks: the int8 words and (d8, S), S = d8 * the sum of the int8 values, as
    // mmvqp_load_act computes them for Q5_K
    {
        const int nab = p.nsb * 8;
        for (int e = wid * WARP_SIZE + lane; e < NT * nab; e += nw * WARP_SIZE) {
            const int j = e / nab;
            const int b = e - j * nab;
            const uint32_t * src = (const uint32_t *) (p.vy + j * p.col_bytes_y + b * (int) sizeof(block_q8_1));
            uint32_t w[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                w[k] = __ldg(src + k);
            }
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum = ggml_cuda_dp4a(0x01010101, (int) w[1 + k], sum);
            }
            const float d8 = mmvqp_h2f_lo(w[0]);
            const float S  = d8 * (float) sum;
            const int   sb = b >> 3;
            const int   s  = b & 7;
            uint4 * dq = (uint4 *) (aq + sb * QW + (s*NT + j) * 8);
            dq[0] = make_uint4(w[1], w[2], w[3], w[4]);
            dq[1] = make_uint4(w[5], w[6], w[7], w[8]);
            *(float2 *) (ads + sb * DW + (s*NT + j) * 2) = make_float2(d8, S);
        }
    }
    __syncthreads();

    const int lpr_log2 = p.lpr_log2;
    const int lpr      = 1 << lpr_log2;
    const int sl       = lane & (lpr - 1);
    const int grp      = lane >> lpr_log2;
    const int gpw      = WARP_SIZE >> lpr_log2;      // lane groups per warp
    const int seg      = Q5KMT_SB << lpr_log2;       // bytes of a row's segment per iteration
    // the lane group's R row segments in the warp's staging buffer, and this lane's super-block in each
    char * smw = (char *) q5kmt_sm + p.stage_off + wid * p.wstage + grp * p.gstride;
    const char * sws[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        sws[i] = smw + i * seg + sl * Q5KMT_SB;
    }
    const int wstride = gridDim.x * nw;

    int wrb = blockIdx.x * nw + wid;
    if (wrb >= p.nwrb) {
        return;
    }
    // the lane group's rows (clamped, so that the staging reads valid rows; their results are not written)
    const char * rw[R];
    const auto set_rows = [&](const char * (&r)[R], const int w) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            r[i] = p.vx + (int64_t) min((w * gpw + grp) * R + i, p.nrows - 1) * p.row_bytes;
        }
    };
    set_rows(rw, wrb);
    int it = 0;

    [[maybe_unused]] uint4 v[R][Q5KMT_NU];
    if constexpr (PF) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int k = 0; k < Q5KMT_NU; ++k) {
                v[i][k] = __ldg((const uint4 *) rw[i] + sl + (k << lpr_log2));
            }
        }
    }

    float acc[R][NT];
#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    while (true) {
        // the current segments into the warp's staging buffer
#pragma unroll
        for (int i = 0; i < R; ++i) {
            uint4 * dsm = (uint4 *) (smw + i * seg);
            if constexpr (PF) {
#pragma unroll
                for (int k = 0; k < Q5KMT_NU; ++k) {
                    dsm[sl + (k << lpr_log2)] = v[i][k];
                }
            } else {
                const uint4 * src = (const uint4 *) (rw[i] + it * seg);
#pragma unroll
                for (int k = 0; k < Q5KMT_NU; ++k) {
                    dsm[sl + (k << lpr_log2)] = __ldg(src + sl + (k << lpr_log2));
                }
            }
        }
        __syncwarp();

        // the next step: the next iteration of this row block, or the warp's next row block
        int nit  = it + 1;
        int nwrb = wrb;
        const char * nrw[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            nrw[i] = rw[i];
        }
        if (nit == p.niter) {
            nit  = 0;
            nwrb = wrb + wstride;
            if (nwrb < p.nwrb) {
                set_rows(nrw, nwrb);
            }
        }
        const bool more = nwrb < p.nwrb;
        if constexpr (PF) {
            if (more) {
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const uint4 * src = (const uint4 *) (nrw[i] + nit * seg);
#pragma unroll
                    for (int k = 0; k < Q5KMT_NU; ++k) {
                        v[i][k] = __ldg(src + sl + (k << lpr_log2));
                    }
                }
            }
        }

        const int sb = (it << lpr_log2) + sl;
        q5kmt_superblock<NT, R>(sws, aq + sb * QW, ads + sb * DW, acc);

        if (it == p.niter - 1) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
#pragma unroll
                    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                        if (off < lpr) {
                            acc[i][j] += __shfl_xor_sync(0xFFFFFFFF, acc[i][j], off, WARP_SIZE);
                        }
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const int row = (wrb * gpw + grp) * R + i;
                if ((i & (lpr - 1)) == sl && row < p.nrows) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        p.dst[j * p.stride_col_dst + row] = acc[i][j];
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[i][j] = 0.0f;
                }
            }
        }
        __syncwarp();
        if (!more) {
            break;
        }
        it  = nit;
        wrb = nwrb;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            rw[i] = nrw[i];
        }
    }
}

static int q5kmt_env(const char * name, const int dflt) {
    const char * env = getenv(name);
    return env ? atoi(env) : dflt;
}

static int q5kmt_mode() {
    static const int mode = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_MT", 0);
    return mode;
}

// GGML_CUDA_MMVQ_PASCAL_RO8: 5 to 8 tokens (C729), 1 with the prefetch where _Q5K_MT_PF=1 asks for it, 2 without it
static int q5kmt_ro8() {
    static const int mode = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_RO8", 0);
    return mode;
}

// GGML_CUDA_MMVQ_PASCAL_RO8_FAULT=1: every token of the 5-8-token products takes the first token's activations (a check
// that must fail)
static bool q5kmt_ro8_fault() {
    static const bool fault = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_RO8_FAULT", 0) == 1;
    return fault;
}

// GGML_CUDA_MMVQ_PASCAL_Q5K_MT_R: rows per lane group, 1 (default since C766) or 2; 5 to 8 tokens run at 1 only
static int q5kmt_r(const int nt) {
    static const int r = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_MT_R", 1) == 2 ? 2 : 1;
    return nt > Q5KMT_MAX_COLS ? 1 : r;
}

// GGML_CUDA_MMVQ_PASCAL_Q5K_MT_PF=1: the register prefetch of each warp's next segments (off by default since C766);
// GGML_CUDA_MMVQ_PASCAL_Q5K_MT=2 keeps it off, as it did when the prefetch was the default, and at 5 to 8 tokens
// GGML_CUDA_MMVQ_PASCAL_RO8=2
static bool q5kmt_pf(const int nt) {
    static const bool pf = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_MT_PF", 0) == 1;
    return pf && (nt > Q5KMT_MAX_COLS ? q5kmt_ro8() : q5kmt_mode()) != 2;
}

// GGML_CUDA_MMVQ_PASCAL_Q5K_1R=1: one-token products too (C767), those of at least GGML_CUDA_MMVQ_PASCAL_Q5K_1R_ROWS
// rows (default 0, every one)
static bool q5kmt_one_row(const int64_t nrows) {
    static const bool    on   = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_1R", 0) == 1;
    static const int64_t rows = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_1R_ROWS", 0);
    return on && nrows >= rows;
}

// GGML_CUDA_MMVQ_PASCAL_Q5K_1R_FAULT=1: each lane group leaves its row's last iteration out of the one-token products
// (a check that must fail)
static bool q5kmt_one_row_fault() {
    static const bool fault = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_1R_FAULT", 0) == 1;
    return fault;
}

// log2 of the lanes per row: the largest power of two, at most 32, that divides the row's super-blocks (as
// ggml_cuda_mmvq_pascal chooses it for Q5_K)
static int q5kmt_lpr_log2(const int nsb) {
    int lpr_log2 = 0;
    while (lpr_log2 < 5 && nsb % (2 << lpr_log2) == 0) {
        lpr_log2++;
    }
    return lpr_log2;
}

// Bytes between two lane groups' row segments in a warp's staging buffer: R segments of 176 L bytes, at R = 2 with
// 16 ((5 L) mod 8) bytes of padding, so that the 8 lanes of a quarter warp start in distinct 4-bank groups for every L
// (at R = 1 the segments alone do that, as in the one-token kernel; unpadded, R = 2 puts lane groups g and g + 2 of
// L = 2 on the same banks).
static int q5kmt_gstride(const int r, const int lpr_log2) {
    return r * (Q5KMT_SB << lpr_log2) + (r == 2 ? 16 * ((5 << lpr_log2) & 7) : 0);
}

static int q5kmt_wstage(const int r, const int lpr_log2) {
    return (WARP_SIZE >> lpr_log2) * q5kmt_gstride(r, lpr_log2);
}

static int q5kmt_nw_env() {
    static const int nw_env = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_MT_NW", Q5KMT_NW_MAX);
    return nw_env;
}

// The warps per block for nt tokens and nsb super-blocks per row: GGML_CUDA_MMVQ_PASCAL_Q5K_MT_NW (default and at most
// 6 at R = 1, 3 at R = 2), fewer where the shared memory would pass 48 KB; 0 if not even one warp fits.
static int q5kmt_nw(const int nt, const int nsb) {
    const int r   = q5kmt_r(nt);
    int       nw  = std::min(std::max(q5kmt_nw_env(), 1), Q5KMT_NW_MAX / r);
    const int act = q5kmt_act_bytes(nt, nsb);
    const int ws  = q5kmt_wstage(r, q5kmt_lpr_log2(nsb));
    while (nw > 0 && act + nw * ws > Q5KMT_SMEM_MAX) {
        nw--;
    }
    return nw;
}

template <int NT, int R>
static void q5kmt_launch(const q5kmt_args & p, const dim3 grid, const dim3 block, const int smem, const bool pf,
                         cudaStream_t stream) {
    if (pf) {
        mul_mat_vec_q5_K_pascal_mt<NT, R, true><<<grid, block, smem, stream>>>(p);
    } else {
        mul_mat_vec_q5_K_pascal_mt<NT, R, false><<<grid, block, smem, stream>>>(p);
    }
}

// K tiles (GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT, TODO #86 (b)): mmvq-pascal-dmt.cu's K-tile kernel (DMT_KT, C728) with Q5_K's
// step, for the 2 to 4 tokens whose whole staging holds no warp of the kernel above. Qwen3.8-27B's ffn_down has K = 17408
// (68 super-blocks, L = 4 lanes per row, 17 iterations): whole staging takes 45,152 B at 2 tokens, 0 warps beside it
// (one warp's staging is 5,632 B), while one token keeps 4 warps (23,392 B). There the k-column kernel ran the 22 Q5_K
// tensors at 4 tokens in 15.86 group-ms against 6.66 at one (NOTES "rig-ab", K5).
//   - The block stages one iteration's activations at a time (a K tile: L super-block positions of every token), and
//     its warps step through the tiles together: warp w takes Q5KMT_KT_M warp row blocks, (c NW + w) M + m in the
//     block's round c; for each tile t the block stages tile t, then each warp adds iteration t of its M row blocks;
//     after the last tile the warps add their lanes' sums and write their rows.
//   - Each lane adds its super-blocks t L + sl in the order t = 0, 1, ... with q5kmt_superblock<NT, 1>, the activations
//     in the layout and with the values the kernel above stages ((d8, S) per sub-block and token, the int8 words as they
//     come), and the lanes' sums are added with the same xor shuffles, the row written by lane 0 of its group: so each
//     token's sums are the one-token kernel's, bit for bit, as above at R = 1.
//   - The tile comes in with coalesced 128-bit loads into a raw buffer (each token's block_q8_1 run), then is converted
//     into the tile; the next tile's loads are issued into registers before the current tile's products. Two barriers a
//     tile. No register prefetch of the weights (_Q5K_MT_PF does not apply: 11 128-bit units a lane and row, and the
//     one-token-sum kernel above is faster without it on a P106, R75).
//   - Shared memory at 4 tokens, L = 4, 6 warps: tile 4 x 260 x 4 = 4,160 B of int8 words plus 4 x 66 x 4 = 1,056 B of
//     (d8, S) = 5,216 B, raw tile 4 x 288 x 4 = 4,608 B, weight staging 6 x 8 x 704 = 33,792 B: 43,616 B, under 48 KB,
//     so 2 blocks of 6 warps a SM. A thread loads at most Q5KMT_KT_EU units of the raw tile ahead: 4 x 72 = 288 units
//     against 4 x 192 = 768.
//   - Only R = 1 (the default) and only where q5kmt_nw is 0, so nothing the kernel above runs moves.

#define Q5KMT_KT_NW_MAX 6 // warps per block, at most
#define Q5KMT_KT_EU     4 // 16-byte units of the raw tile a thread loads ahead, at most
#define Q5KMT_KT_M      2 // warp row blocks per warp and round (DMT_KT_M's default, C808)

template <int NT>
__launch_bounds__(Q5KMT_KT_NW_MAX*WARP_SIZE, 2)
static __global__ void mul_mat_vec_q5_K_pascal_mt_kt(const q5kmt_args p, const int ngrp, const int raw_off,
                                                     const int fault) {
    constexpr int M  = Q5KMT_KT_M;
    constexpr int QW = q5kmt_q_words<NT>();
    constexpr int DW = q5kmt_ds_words<NT>();
    constexpr int EU = Q5KMT_KT_EU;
    extern __shared__ uint4 q5kmt_sm[];
    uint32_t * aq  = (uint32_t *) q5kmt_sm;           // the tile: L positions of int8 words, then their (d8, S)
    float    * ads = (float *) q5kmt_sm + p.ds_off;
    char     * raw = (char *) q5kmt_sm + raw_off;     // the tile's block_q8_1 run of each token

    const int lane = threadIdx.x;
    const int wid  = threadIdx.y;
    const int nw   = blockDim.y;
    const int tid  = wid * WARP_SIZE + lane;
    const int nth  = nw * WARP_SIZE;

    const int lpr_log2 = p.lpr_log2;
    const int lpr      = 1 << lpr_log2;
    const int sl       = lane & (lpr - 1);
    const int grp      = lane >> lpr_log2;
    const int gpw      = WARP_SIZE >> lpr_log2;
    const int seg      = Q5KMT_SB << lpr_log2;
    const int tbytes   = 288 << lpr_log2;             // bytes of a token's raw tile: L x 8 blocks of 36 bytes
    const int tunits   = 18 << lpr_log2;              // its 16-byte units
    const int nru      = NT * tunits;
    const int nel      = NT << (lpr_log2 + 3);        // activation blocks of a tile
    char * smw = (char *) q5kmt_sm + p.stage_off + wid * p.wstage + grp * p.gstride;
    const char * const sws[1] = { smw + sl * Q5KMT_SB };

    // the raw tile t of every token into registers (with GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT_FAULT=1 the next tile, a fault
    // for the checks), and from there into shared memory
    uint4 ru[EU];
    const auto load_raw = [&](const int t) {
        const int ts = fault ? (t + 1 == p.niter ? 0 : t + 1) : t;
#pragma unroll
        for (int k = 0; k < EU; ++k) {
            const int u = tid + k * nth;
            if (u < nru) {
                int j = 0; // the token: u / tunits
#pragma unroll
                for (int jj = 1; jj < NT; ++jj) {
                    j += u >= jj * tunits;
                }
                ru[k] = __ldg((const uint4 *) (p.vy + j * p.col_bytes_y + ts * tbytes) + (u - j * tunits));
            }
        }
    };
    const auto store_raw = [&]() {
#pragma unroll
        for (int k = 0; k < EU; ++k) {
            const int u = tid + k * nth;
            if (u < nru) {
                ((uint4 *) raw)[u] = ru[k];
            }
        }
    };
    // the raw tile into the tile, as the kernel above stages each block (position sbl, sub-block s, token j)
    const auto convert = [&]() {
        for (int e = tid; e < nel; e += nth) {
            const int sbl = e & (lpr - 1);
            const int s   = (e >> lpr_log2) & 7;
            const int j   = e >> (lpr_log2 + 3);
            const uint32_t * src = (const uint32_t *) (raw + j * tbytes + ((sbl << 3) + s) * (int) sizeof(block_q8_1));
            uint32_t w[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                w[k] = src[k];
            }
            int sum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum = ggml_cuda_dp4a(0x01010101, (int) w[1 + k], sum);
            }
            const float d8 = mmvqp_h2f_lo(w[0]);
            const float S  = d8 * (float) sum;
            uint4 * dq = (uint4 *) (aq + sbl * QW + (s*NT + j) * 8);
            dq[0] = make_uint4(w[1], w[2], w[3], w[4]);
            dq[1] = make_uint4(w[5], w[6], w[7], w[8]);
            *(float2 *) (ads + sbl * DW + (s*NT + j) * 2) = make_float2(d8, S);
        }
    };

    // the lane group's row in row block m of round c (clamped, so that the staging reads valid rows; their results are
    // not written)
    const auto row_ptr = [&](const int c, const int m) {
        return p.vx + (int64_t) min(((c * nw + wid) * M + m) * gpw + grp, p.nrows - 1) * p.row_bytes;
    };

    ggml_cuda_pdl_sync();

    int c = blockIdx.x;
    load_raw(0);

    float acc[M][NT];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            acc[m][j] = 0.0f;
        }
    }

    while (true) {
        for (int t = 0; t < p.niter; ++t) {
            // tile t: every warp is done with tile t - 1 when it stores its part of the raw tile
            store_raw();
            __syncthreads();
            convert();
            __syncthreads();
            if (t + 1 < p.niter) {
                load_raw(t + 1);
            } else if (c + (int) gridDim.x < ngrp) {
                load_raw(0);
            }

#pragma unroll 1
            for (int m = 0; m < M; ++m) {
                // the segment of row block m at iteration t into the warp's staging buffer (11 L units: every lane has
                // all Q5KMT_NU of its units)
                uint4 * dsm = (uint4 *) smw;
                const uint4 * src = (const uint4 *) (row_ptr(c, m) + t * seg);
#pragma unroll
                for (int k = 0; k < Q5KMT_NU; ++k) {
                    dsm[sl + (k << lpr_log2)] = __ldg(src + sl + (k << lpr_log2));
                }
                __syncwarp();

                // row block m's sums are acc[0]; after the step they go last, so that acc is in order after M steps
                float a[1][NT];
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    a[0][j] = acc[0][j];
                }
                q5kmt_superblock<NT, 1>(sws, aq + sl * QW, ads + sl * DW, a);
#pragma unroll
                for (int i = 0; i < M - 1; ++i) {
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        acc[i][j] = acc[i + 1][j];
                    }
                }
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    acc[M - 1][j] = a[0][j];
                }
                __syncwarp();
            }
        }

        // the round's rows: the lanes' sums added as above, written by the group's first lane
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
                    if (off < lpr) {
                        acc[m][j] += __shfl_xor_sync(0xFFFFFFFF, acc[m][j], off, WARP_SIZE);
                    }
                }
            }
            const int row = ((c * nw + wid) * M + m) * gpw + grp;
            if (sl == 0 && row < p.nrows) {
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    p.dst[j * p.stride_col_dst + row] = acc[m][j];
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                acc[m][j] = 0.0f;
            }
        }
        c += gridDim.x;
        if (c >= ngrp) {
            break;
        }
    }
}

// GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT=1 (TODO #86 (b)): the K tiles above for the 2 to 4 tokens whose whole staging holds no
// warp of the kernel above (Qwen3.8-27B ffn_down, K = 17408), at R = 1; 0 (default) off, those go to the k-column kernel
// as before. Only with GGML_CUDA_MMVQ_PASCAL_Q5K_MT on.
static int q5kmt_kt_mode() {
    static const int mode = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT", 0);
    return mode;
}

// GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT_FAULT=1: the K tiles stage tile t + 1 (wrapping) where they add iteration t, a check
// that must fail every product they take
static int q5kmt_kt_fault() {
    static const int fault = q5kmt_env("GGML_CUDA_MMVQ_PASCAL_Q5K_MT_KT_FAULT", 0) == 1 ? 1 : 0;
    return fault;
}

// The warps per block of the K tiles for nt tokens and nsb super-blocks per row where they take the product, else 0:
// only with _Q5K_MT_KT=1, at 2 to 4 tokens, at R = 1, where q5kmt_nw is 0; at most Q5KMT_KT_NW_MAX, fewer where the
// block's shared memory (tile, raw tile, warps' staging) would pass 48 KB, none where the threads can't load a raw tile
// ahead in Q5KMT_KT_EU units each.
static int q5kmt_kt_nw(const int nt, const int nsb) {
    if (q5kmt_kt_mode() != 1 || nt < 2 || nt > Q5KMT_MAX_COLS || q5kmt_r(nt) != 1 || q5kmt_nw(nt, nsb) != 0) {
        return 0;
    }
    const int lpr_log2 = q5kmt_lpr_log2(nsb);
    const int tile     = q5kmt_act_bytes(nt, 1 << lpr_log2);
    const int raw      = nt * (288 << lpr_log2);
    const int ws       = q5kmt_wstage(1, lpr_log2);
    int nw = Q5KMT_KT_NW_MAX;
    while (nw > 0 && tile + raw + nw * ws > Q5KMT_SMEM_MAX) {
        nw--;
    }
    if (nw == 0 || nt * (18 << lpr_log2) > Q5KMT_KT_EU * nw * WARP_SIZE) {
        return 0;
    }
    return nw;
}

template <int NT>
static int q5kmt_kt_blocks_regs(const int nw) {
    // resident blocks per SM that the kernel's registers allow, per block size, queried once
    static int cache[Q5KMT_KT_NW_MAX + 1] = {};
    if (cache[nw] == 0) {
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, mul_mat_vec_q5_K_pascal_mt_kt<NT>, nw * WARP_SIZE, 0) !=
                cudaSuccess) {
            (void) cudaGetLastError();
            n = 1;
        }
        cache[nw] = std::max(n, 1);
    }
    return cache[nw];
}

template <int NT>
static void q5kmt_kt_launch(const q5kmt_args & p, const int ngrp, const int raw_off, const int fault, const int nw,
                            const int smem, cudaStream_t stream) {
    // a persistent grid, as many blocks as the SMs hold at once by registers and shared memory, at most one per round
    const int nsm  = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int bps  = std::max(1, std::min(q5kmt_kt_blocks_regs<NT>(nw), 96 * 1024 / smem));
    const int nblk = std::min(ngrp, nsm * bps);
    mul_mat_vec_q5_K_pascal_mt_kt<NT><<<dim3(nblk, 1, 1), dim3(WARP_SIZE, nw, 1), smem, stream>>>(
        p, ngrp, raw_off, fault);
}

// Launches the K tiles where q5kmt_kt_nw takes the product; false (nothing launched) otherwise, and where the raw tiles'
// 16-byte loads would be misaligned
static bool q5kmt_kt(const void * vx, const void * vy, float * dst, const int nt, const int nsb, const int64_t nrows,
                     const int64_t row_bytes, const int64_t col_bytes_y, const int64_t stride_col_dst,
                     cudaStream_t stream) {
    const int nw = q5kmt_kt_nw(nt, nsb);
    if (nw == 0 || (uintptr_t) vy % 16 != 0 || col_bytes_y % 16 != 0) {
        return false;
    }

    q5kmt_args p;
    p.vx             = (const char *) vx;
    p.vy             = (const char *) vy;
    p.dst            = dst;
    p.nrows          = (int) nrows;
    p.row_bytes      = (int) row_bytes;
    p.nsb            = nsb;
    p.lpr_log2       = q5kmt_lpr_log2(nsb);
    p.niter          = nsb >> p.lpr_log2;
    const int gpw    = WARP_SIZE >> p.lpr_log2; // rows per warp row block
    p.nwrb           = (int) ((nrows + gpw - 1) / gpw);
    p.col_bytes_y    = (int) col_bytes_y;
    p.stride_col_dst = (int) stride_col_dst;
    p.ds_off         = (1 << p.lpr_log2) * (64 * nt + 4);
    const int tile    = q5kmt_act_bytes(nt, 1 << p.lpr_log2);
    const int raw     = nt * (288 << p.lpr_log2);
    const int raw_off = tile;
    p.stage_off      = tile + raw;
    p.wstage         = q5kmt_wstage(1, p.lpr_log2);
    p.gstride        = q5kmt_gstride(1, p.lpr_log2);
    const int smem   = p.stage_off + nw * p.wstage;
    const int ngrp   = (p.nwrb + nw * Q5KMT_KT_M - 1) / (nw * Q5KMT_KT_M);
    const int fault  = q5kmt_kt_fault();

    switch (nt) {
        case 2:  q5kmt_kt_launch<2>(p, ngrp, raw_off, fault, nw, smem, stream); break;
        case 3:  q5kmt_kt_launch<3>(p, ngrp, raw_off, fault, nw, smem, stream); break;
        default: q5kmt_kt_launch<4>(p, ngrp, raw_off, fault, nw, smem, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace

bool ggml_cuda_mmvq_pascal_q5k_mt_takes(const int64_t K, const int64_t nrows, const int64_t ncols, const int64_t row_bytes,
                                        const void * x) {
    if (ncols < 1 || ncols > Q5KMT_RO8_COLS ||
            (ncols == 1 ? !q5kmt_one_row(nrows) : (ncols <= Q5KMT_MAX_COLS ? q5kmt_mode() : q5kmt_ro8()) == 0)) {
        return false;
    }
    if (!ggml_cuda_mmvq_pascal_active(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) ||
            ggml_cuda_mmvq_pascal_skips(GGML_TYPE_Q5_K)) {
        return false;
    }
    if (K < QK_K || K % QK_K != 0 || K > INT_MAX || nrows < 1 || nrows > INT_MAX || row_bytes > INT_MAX ||
            row_bytes < (K / QK_K) * Q5KMT_SB || row_bytes % 16 != 0 || (uintptr_t) x % 16 != 0) {
        return false;
    }
    const int nw = q5kmt_nw((int) ncols, (int) (K / QK_K));
    // _Q5K_MT_KT=1 (TODO #86 (b)): 2 to 4 tokens that whole staging cannot hold even one warp of go to the K tiles (R = 1)
    if (ncols >= 2 && ncols <= Q5KMT_MAX_COLS && nw == 0 && q5kmt_kt_nw((int) ncols, (int) (K / QK_K)) > 0) {
        return true;
    }
    // 5 to 8 tokens: a block of one warp only where _Q5K_MT_NW=1 asks for it (C809, Q1415: on a P106 2560 x 6144 at 5
    // tokens took 520.89 and 519.46 us at one warp a block, 309.21 and 308.22 where this kernel left it, R120b), until
    // C794's K tiles take them
    return ncols > Q5KMT_MAX_COLS && q5kmt_nw_env() != 1 ? nw >= 2 : nw > 0;
}

bool ggml_cuda_mmvq_pascal_q5k_mt(const void * vx, const void * vy, float * dst, const int64_t K, const int64_t nrows,
                                  const int64_t ncols, const int64_t row_bytes, const int64_t stride_col_y,
                                  const int64_t stride_col_dst, cudaStream_t stream) {
    if (!ggml_cuda_mmvq_pascal_q5k_mt_takes(K, nrows, ncols, row_bytes, vx)) {
        return false;
    }
    const int64_t col_bytes_y = stride_col_y * (int64_t) sizeof(block_q8_1);
    if ((uintptr_t) vy % 4 != 0 || (ncols - 1) * col_bytes_y + (K / QK8_1) * (int64_t) sizeof(block_q8_1) > INT_MAX ||
            (ncols - 1) * stride_col_dst + nrows > INT_MAX) {
        return false;
    }

    const int nt  = (int) ncols;
    const int nsb = (int) (K / QK_K);
    const int r   = q5kmt_r(nt);
    const int nw  = q5kmt_nw(nt, nsb);
    // nw == 0: _takes took this product for the K tiles (_Q5K_MT_KT=1); where they decline (activations not 16-byte
    // aligned) the kernel below has no warp to run it with (2048 / (nw * WARP_SIZE) would divide by zero), so the next
    // kernel gets it
    if (nw == 0) {
        return q5kmt_kt(vx, vy, dst, nt, nsb, nrows, row_bytes, col_bytes_y, stride_col_dst, stream);
    }

    q5kmt_args p;
    p.vx             = (const char *) vx;
    p.vy             = (const char *) vy;
    p.dst            = dst;
    p.nrows          = (int) nrows;
    p.row_bytes      = (int) row_bytes;
    p.nsb            = nsb;
    p.lpr_log2       = q5kmt_lpr_log2(nsb);
    p.niter          = nsb >> p.lpr_log2;
    const int rpw    = (WARP_SIZE >> p.lpr_log2) * r; // rows per warp row block
    p.nwrb           = (int) ((nrows + rpw - 1) / rpw);
    if (nt == 1 && p.niter > 1 && q5kmt_one_row_fault()) {
        p.niter--; // the fault: every row's last L super-blocks left out
    }
    p.col_bytes_y    = (int) col_bytes_y;
    if (nt > Q5KMT_MAX_COLS && q5kmt_ro8_fault()) {
        p.col_bytes_y = 0; // the fault: every token stages the first token's activations
    }
    p.stride_col_dst = (int) stride_col_dst;
    p.ds_off         = nsb * (64 * nt + 4);
    const int act    = q5kmt_act_bytes(nt, nsb);
    p.stage_off      = act;
    p.wstage         = q5kmt_wstage(r, p.lpr_log2);
    p.gstride        = q5kmt_gstride(r, p.lpr_log2);
    const int smem   = act + nw * p.wstage;

    // a persistent grid: as many blocks as the SMs hold at once by shared memory and threads (the launch bounds keep the
    // registers for 2 blocks of the most warps), at most one per nw warp row blocks
    const int nsm  = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int bps  = std::max(1, std::min(96 * 1024 / smem, 2048 / (nw * WARP_SIZE)));
    const int nblk = (int) std::min<int64_t>((p.nwrb + nw - 1) / nw, (int64_t) nsm * bps);
    const dim3 grid(nblk, 1, 1);
    const dim3 block(WARP_SIZE, nw, 1);
    const bool pf = q5kmt_pf(nt);

    switch (nt * 4 + r) {
        case 1*4 + 1: q5kmt_launch<1, 1>(p, grid, block, smem, pf, stream); break;
        case 1*4 + 2: q5kmt_launch<1, 2>(p, grid, block, smem, pf, stream); break;
        case 2*4 + 1: q5kmt_launch<2, 1>(p, grid, block, smem, pf, stream); break;
        case 3*4 + 1: q5kmt_launch<3, 1>(p, grid, block, smem, pf, stream); break;
        case 4*4 + 1: q5kmt_launch<4, 1>(p, grid, block, smem, pf, stream); break;
        case 2*4 + 2: q5kmt_launch<2, 2>(p, grid, block, smem, pf, stream); break;
        case 3*4 + 2: q5kmt_launch<3, 2>(p, grid, block, smem, pf, stream); break;
        case 5*4 + 1: q5kmt_launch<5, 1>(p, grid, block, smem, pf, stream); break;
        case 6*4 + 1: q5kmt_launch<6, 1>(p, grid, block, smem, pf, stream); break;
        case 7*4 + 1: q5kmt_launch<7, 1>(p, grid, block, smem, pf, stream); break;
        case 8*4 + 1: q5kmt_launch<8, 1>(p, grid, block, smem, pf, stream); break;
        default:      q5kmt_launch<4, 2>(p, grid, block, smem, pf, stream); break;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_mmvq_pascal_q5k_mt_takes(const int64_t K, const int64_t nrows, const int64_t ncols, const int64_t row_bytes,
                                        const void * x) {
    GGML_UNUSED_VARS(K, nrows, ncols, row_bytes, x);
    return false;
}

bool ggml_cuda_mmvq_pascal_q5k_mt(const void * vx, const void * vy, float * dst, const int64_t K, const int64_t nrows,
                                  const int64_t ncols, const int64_t row_bytes, const int64_t stride_col_y,
                                  const int64_t stride_col_dst, cudaStream_t stream) {
    GGML_UNUSED_VARS(vx, vy, dst, K, nrows, ncols, row_bytes, stride_col_y, stride_col_dst, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
