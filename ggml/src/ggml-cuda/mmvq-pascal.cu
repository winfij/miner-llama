#include "mmvq-pascal.cuh"
#include "mmvq-pascal-impl.cuh"
#include "unary.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "mmvq-pascal-shape.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static int mmvqp_mode() {
    static const int mode = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL");
        return env ? atoi(env) : 1;
    }();
    return mode;
}

// GGML_CUDA_MMVQ_PASCAL_MC=0: 2 to MMVQP_MAX_COLS tokens go to llama.cpp's kernels, as before the multi-token kernels;
// one token keeps the Pascal kernels
static bool mmvqp_multi_col() {
    static const bool mc = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL_MC");
        return env == nullptr || atoi(env) != 0;
    }();
    return mc;
}

// GGML_CUDA_MMVQ_PASCAL_STAGE_ACT=1: the multi-token kernels stage each token's activations through shared memory
static bool mmvqp_stage_act() {
    static const bool stage = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL_STAGE_ACT");
        return env && atoi(env) != 0;
    }();
    return stage;
}

// GGML_CUDA_MMVQ_PASCAL_Q2_0=G,P,T: Q2_0's launch shape, so that one binary measures the alternatives on a P106: G and P
// rows per lane group (1 or 2) with and without a fused gate, and T where rows go whose segments can't be staged 16 bytes
// at a time (K = 640): 0 direct loads, 1 tile staging (default), 2 tile staging wherever it fits. 0 or a missing field
// keeps the default (mmvqp_choose's value; with a fused gate, R = 1 for one token where R = 2 leaves fewer than 4 blocks
// per SM).
struct mmvqp_q2_0_cfg {
    int r_gate  = 0;
    int r_plain = 0;
    int tile    = 1;
};

static const mmvqp_q2_0_cfg & mmvqp_q2_0_config() {
    static const mmvqp_q2_0_cfg cfg = [] {
        mmvqp_q2_0_cfg c;
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL_Q2_0");
        int v[3] = { 0, 0, 1 };
        const int n = env ? sscanf(env, "%d,%d,%d", &v[0], &v[1], &v[2]) : 0;
        c.r_gate  = n >= 1 && (v[0] == 1 || v[0] == 2) ? v[0] : 0;
        c.r_plain = n >= 2 && (v[1] == 1 || v[1] == 2) ? v[1] : 0;
        c.tile    = n >= 3 && v[2] >= 0 && v[2] <= 2 ? v[2] : 1;
        return c;
    }();
    return cfg;
}

// GGML_CUDA_MMVQ_PASCAL_NSM=n: the SM count Q2_0's gate/up launch shape is chosen for (0: the device's), e.g. 5 to run
// the P106-090's shapes on another GPU
static int mmvqp_nsm() {
    static const int nsm = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL_NSM");
        return env ? atoi(env) : 0;
    }();
    return nsm > 0 ? nsm : ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
}

// GGML_CUDA_MMVQ_PASCAL_SKIP=q4_K,q6_K: weight types (ggml type names, comma-separated) left to mul_mat_vec_q, so that
// one binary measures each type's kernel on and off while the other types keep theirs
static bool mmvqp_skip_type(const ggml_type type) {
    static const std::vector<ggml_type> skip = [] {
        std::vector<ggml_type> types;
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL_SKIP");
        const std::string list = env ? env : "";
        size_t a = 0;
        while (a < list.size()) {
            size_t b = list.find(',', a);
            if (b == std::string::npos) {
                b = list.size();
            }
            const std::string name = list.substr(a, b - a);
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                const char * tn = ggml_type_name((ggml_type) t);
                if (tn && name == tn) {
                    types.push_back((ggml_type) t);
                }
            }
            a = b + 1;
        }
        return types;
    }();
    return std::find(skip.begin(), skip.end(), type) != skip.end();
}

static bool mmvqp_aligned(const void * ptr, const int64_t al) {
    return ptr == nullptr || (uintptr_t) ptr % al == 0;
}

} // namespace

// 1 (default): compute capability 6.1 only; 2: any NVIDIA GPU (testing)
bool ggml_cuda_mmvq_pascal_active(const int cc) {
    const int mode = mmvqp_mode();
    return GGML_CUDA_CC_IS_NVIDIA(cc) && (mode == 2 || (mode == 1 && cc == GGML_CUDA_CC_DP4A));
}

bool ggml_cuda_mmvq_pascal_skips(const ggml_type type) {
    return mmvqp_skip_type(type);
}

bool ggml_cuda_mmvq_pascal(
        const void * vx, ggml_type type, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, int64_t ncols_x, int64_t nrows_x, int64_t ncols_dst, int64_t stride_row_x, int64_t stride_col_y,
        int64_t stride_col_dst, int64_t nchannels_x, int64_t nchannels_y, int64_t nchannels_dst, int64_t stride_channel_x,
        int64_t stride_channel_y, int64_t stride_channel_dst, int64_t nsamples_x, int64_t nsamples_dst, int64_t stride_sample_x,
        int64_t stride_sample_y, int64_t stride_sample_dst, int64_t ids_stride, cudaStream_t stream) {
    if (ncols_dst < 1 || ncols_dst > MMVQP_MAX_COLS || (ncols_dst > 1 && !mmvqp_multi_col()) ||
            !ggml_cuda_mmvq_pascal_active(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
    if (type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q4_1 && type != GGML_TYPE_Q5_0 && type != GGML_TYPE_Q8_0 &&
            type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_Q6_K &&
            type != GGML_TYPE_Q2_0 && !mmvqp_grid_type_of(type) && type != GGML_TYPE_N2P && type != GGML_TYPE_N3P &&
            type != GGML_TYPE_N2P_128 && type != GGML_TYPE_N3P_128) {
        return false;
    }
    if (mmvqp_skip_type(type)) {
        return false;
    }
    if (fusion.x_scale || fusion.gate_scale) {
        return false;
    }
    // llama.cpp fuses several tokens' products only for MUL_MAT_ID
    if (ncols_dst > 1 && !ids && (fusion.gate || fusion.x_bias)) {
        return false;
    }

    const bool gate = fusion.gate != nullptr;
    mmvqp_shape s = mmvqp_choose(type, gate);
    if (type == GGML_TYPE_Q2_0) {
        const int r = gate ? mmvqp_q2_0_config().r_gate : mmvqp_q2_0_config().r_plain;
        s.R = r > 0 ? r : s.R;
    }

    const int64_t bs     = ggml_type_size(type);
    const int64_t blocks = ncols_x / ggml_blck_size(type);
    if (blocks % s.C != 0) {
        return false;
    }
    const int64_t chunks = blocks / s.C;
    int lpr_log2 = 0;
    while (lpr_log2 < 5 && chunks % (2 << lpr_log2) == 0) {
        lpr_log2++;
    }
    // Q2_0 with a fused gate, one token: R = 1 where R = 2 leaves fewer than 4 blocks per SM (Q612; the shared expert's
    // 2560 -> 640 gate/up in its own launch, 10 blocks on a P106: 7.78 against 10.98 us in R16)
    if (type == GGML_TYPE_Q2_0 && gate && ncols_dst == 1 && s.R == 2 && mmvqp_q2_0_config().r_gate == 0) {
        const int64_t rows_per_block = MMVQ_PASCAL_NWARPS * (WARP_SIZE >> lpr_log2) * 2;
        const int64_t nblocks = (nrows_x + rows_per_block - 1) / rows_per_block * (nchannels_dst + (fusion.shared_up ? 1 : 0)) *
            nsamples_dst;
        if (nblocks < 4 * mmvqp_nsm()) {
            s.R = 1;
        }
    }

    // every chunk load must be aligned as the kernel assumes: staged segments to 16 bytes, direct chunks to their size
    const int64_t row_bytes = stride_row_x * bs;
    const auto x_aligned = [&](const int64_t al) {
        return mmvqp_aligned(vx, al) && mmvqp_aligned(fusion.gate, al) && mmvqp_aligned(fusion.shared_up, al) &&
            mmvqp_aligned(fusion.shared_gate, al) && row_bytes % al == 0 && (stride_channel_x * bs) % al == 0 &&
            (stride_sample_x * bs) % al == 0;
    };
    int su   = 16;
    int smem = 0; // tile staging: the block's warp tiles
    // tile staging (shapes that allow it, no fused gate): the warp's rows must be contiguous, whole 16-byte units and fit,
    // and every matrix must end at a 16-byte boundary so that the last tile reads nothing past it
    const auto tile_smem = [&]() -> int {
        const int64_t wbytes = (int64_t) (WARP_SIZE >> lpr_log2) * s.R * row_bytes;
        if (stride_row_x == blocks && wbytes % 16 == 0 && (nrows_x * row_bytes) % 16 == 0 && mmvqp_aligned(vx, 16) &&
                (stride_channel_x * bs) % 16 == 0 && (stride_sample_x * bs) % 16 == 0 &&
                MMVQ_PASCAL_NWARPS * wbytes <= MMVQP_TILE_MAX_BYTES) {
            return (int) (MMVQ_PASCAL_NWARPS * wbytes);
        }
        return 0;
    };
    if (mmvqp_halfword_type(type)) {
        // staged only (2-byte-aligned blocks), with the widest loads the rows and the segment allow
        su = 0;
        for (const int u : { 16, 8, 4 }) {
            if (((s.C * bs) << lpr_log2) % u == 0 && x_aligned(u)) {
                su = u;
                break;
            }
        }
        // rows of an odd number of half-word segments (N3P-128 at K = 640: 270-byte rows) as warp tiles
        if (su == 0 && s.staged && s.tile && !gate) {
            smem = tile_smem();
        }
        s.tile = smem > 0;
        if ((su == 0 && !s.tile) || row_bytes > INT_MAX) {
            return false;
        }
    } else {
        const bool seg_ok = ((s.C * bs) << lpr_log2) % 16 == 0 && x_aligned(16);
        const int tile_mode = type == GGML_TYPE_Q2_0 ? mmvqp_q2_0_config().tile : type == GGML_TYPE_N2P_128 ? 1 : 0;
        if (s.staged && s.tile && !gate && (tile_mode == 2 || (tile_mode == 1 && !seg_ok))) {
            smem = tile_smem();
        }
        s.tile = smem > 0;
        if (s.staged && !s.tile && !seg_ok) {
            s.staged = false;
        }
        if (row_bytes > INT_MAX || (!s.staged && !x_aligned(mmvqp_gcd((int) (s.C * bs), 16)))) {
            return false;
        }
    }
    const int64_t aly = mmvqp_gcd((int) (s.C * (ggml_blck_size(type) / QK8_1) * sizeof(block_q8_1)), 16);
    if (!mmvqp_aligned(vy, aly) || (stride_channel_y * (int64_t) sizeof(block_q8_1)) % aly != 0 ||
            (stride_sample_y * (int64_t) sizeof(block_q8_1)) % aly != 0 ||
            (ncols_dst > 1 && (stride_col_y * (int64_t) sizeof(block_q8_1)) % aly != 0)) {
        return false;
    }

    // the multi-token kernel keeps the offsets of each token's activations and outputs in an int
    if (ncols_dst > 1) {
        const int64_t y_extent = (nsamples_dst - 1) * stride_sample_y + (std::max(nchannels_y, nchannels_dst) - 1) *
            stride_channel_y + (ncols_dst - 1) * stride_col_y + blocks * (ggml_blck_size(type) / QK8_1);
        const int64_t d_extent = (nsamples_dst - 1) * stride_sample_dst + (nchannels_dst - 1) * stride_channel_dst +
            (ncols_dst - 1) * std::max(stride_col_dst, (int64_t) fusion.shared_stride_col_dst) + nrows_x;
        if (y_extent * (int64_t) sizeof(block_q8_1) > INT_MAX || d_extent > INT_MAX) {
            return false;
        }
    }

    mmvqp_args_mc p;
    p.vx                 = (const char *) vx;
    p.vy                 = (const char *) vy;
    p.ids                = ids;
    p.dst                = dst;
    p.nrows              = (int) nrows_x;
    p.row_bytes          = (int) row_bytes;
    p.lpr_log2           = lpr_log2;
    p.niter              = (int) (chunks >> lpr_log2);
    p.nchannels_y        = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    p.channel_ratio      = ids ? make_uint3(0, 0, 0) : init_fastdiv_values(nchannels_dst / nchannels_x);
    p.sample_ratio       = init_fastdiv_values(nsamples_dst / nsamples_x);
    p.channel_bytes_x    = stride_channel_x * bs;
    p.sample_bytes_x     = stride_sample_x * bs;
    p.channel_bytes_y    = stride_channel_y * (int64_t) sizeof(block_q8_1);
    p.sample_bytes_y     = stride_sample_y * (int64_t) sizeof(block_q8_1);
    p.stride_channel_dst = stride_channel_dst;
    p.stride_sample_dst  = stride_sample_dst;
    p.col_bytes_y        = stride_col_y * (int64_t) sizeof(block_q8_1);
    p.stride_col_dst     = stride_col_dst;
    p.ncols              = (int) ncols_dst;
    p.nslots             = (int) nchannels_dst;
    p.ids_stride         = (int) ids_stride;
    // staged activation segments start at 16-byte boundaries
    const int64_t yb_seg = (s.C * (ggml_blck_size(type) / QK8_1) * (int64_t) sizeof(block_q8_1)) << lpr_log2;
    p.stage_act          = ncols_dst > 1 && mmvqp_stage_act() && yb_seg % 16 == 0 && mmvqp_aligned(vy, 16) &&
        (stride_col_y * (int64_t) sizeof(block_q8_1)) % 16 == 0 &&
        (stride_channel_y * (int64_t) sizeof(block_q8_1)) % 16 == 0 &&
        (stride_sample_y * (int64_t) sizeof(block_q8_1)) % 16 == 0;
    // the staged activations' static shared memory comes on top of a tile's
    if (s.tile && p.stage_act && smem + MMVQ_PASCAL_NWARPS * WARP_SIZE * (yb_seg >> lpr_log2) > MMVQP_TILE_MAX_BYTES) {
        p.stage_act = false;
    }
    p.mt                 = ncols_dst > 1 && mmvqp_mt_enabled() &&
        (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_N2P || type == GGML_TYPE_N3P ||
         type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0) &&
        (!ids || nchannels_dst * ncols_dst <= MMVQP_MT_MAX_ENTRIES);

    // several tokens with ids: one block per (token, slot) entry (mul_mat_vec_q_pascal_mt: at most one per group)
    const int64_t nblocks_y = ids && ncols_dst > 1 ? nchannels_dst * ncols_dst : nchannels_dst;

    const int  fk             = gate ? MMVQP_GATE : (fusion.x_bias ? MMVQP_BIAS : MMVQP_PLAIN);
    const int  rows_per_block = MMVQ_PASCAL_NWARPS * (WARP_SIZE >> lpr_log2) * s.R;
    dim3 grid((unsigned) ((nrows_x + rows_per_block - 1) / rows_per_block),
              (unsigned) (nblocks_y + (fusion.shared_up ? 1 : 0)), (unsigned) nsamples_dst);
    p.nrowblocks = (int) grid.x;
    if (MMVQP_IQ_PERSIST > 0 && ncols_dst == 1 && mmvqp_grid_type_of(type)) {
        // MMVQP_IQ_PERSIST blocks per SM in all, over the experts (grid.y) and samples (grid.z)
        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        const int per = (int) (grid.y * grid.z);
        grid.x = std::min(grid.x, (unsigned) std::max(1, (MMVQP_IQ_PERSIST * nsm + per - 1) / per));
    }

    switch (type) {
        case GGML_TYPE_Q4_0: ggml_cuda_mmvqp_launch_shape_q4_0(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q4_1: ggml_cuda_mmvqp_launch_shape_q4_1(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q5_0: ggml_cuda_mmvqp_launch_shape_q5_0(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q4_K: ggml_cuda_mmvqp_launch_shape_q4_K(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q5_K: ggml_cuda_mmvqp_launch_shape_q5_K(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_IQ4_XS: ggml_cuda_mmvqp_launch_shape_iq4_xs(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q8_0: ggml_cuda_mmvqp_launch_shape_q8_0(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q6_K: ggml_cuda_mmvqp_launch_shape_q6_K(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_Q2_0: ggml_cuda_mmvqp_launch_shape_q2_0(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_IQ2_S: ggml_cuda_mmvqp_launch_shape_iq2_s(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_IQ3_XXS: ggml_cuda_mmvqp_launch_shape_iq3_xxs(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_IQ2_XXS: ggml_cuda_mmvqp_launch_shape_iq2_xxs(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_IQ2_XS:  ggml_cuda_mmvqp_launch_shape_iq2_xs(s, p, fusion, fk, grid, stream, su, smem);  break;
        case GGML_TYPE_IQ3_S:   ggml_cuda_mmvqp_launch_shape_iq3_s(s, p, fusion, fk, grid, stream, su, smem);   break;
        case GGML_TYPE_N2P:  ggml_cuda_mmvqp_launch_shape_n2p(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_N3P:  ggml_cuda_mmvqp_launch_shape_n3p(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_N2P_128: ggml_cuda_mmvqp_launch_shape_n2p_128(s, p, fusion, fk, grid, stream, su, smem); break;
        case GGML_TYPE_N3P_128: ggml_cuda_mmvqp_launch_shape_n3p_128(s, p, fusion, fk, grid, stream, su, smem); break;
        default:             GGML_ABORT("fatal error");
    }
    return true;
}

// One token, a plain product of a contiguous matrix: the arguments mul_mat_vec_q_pascal runs with in
// ggml_cuda_mmvq_pascal, if that is a staged shape (as in that function, with no channels, samples or fusion)
static bool mmvqp_prepare_plain_staged(const void * vx, const ggml_type type, const void * vy, float * dst,
                                       const int64_t ncols_x, const int64_t nrows_x, mmvqp_args & p, int & nblocks) {
    if (type != GGML_TYPE_Q4_0 && type != GGML_TYPE_Q4_1 && type != GGML_TYPE_Q5_0 && type != GGML_TYPE_Q8_0 &&
            type != GGML_TYPE_Q5_K && type != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if (mmvqp_skip_type(type)) {
        return false;
    }
    const mmvqp_shape s = mmvqp_choose(type, false);

    const int64_t bs     = ggml_type_size(type);
    const int64_t blocks = ncols_x / ggml_blck_size(type);
    if (!s.staged || ncols_x % ggml_blck_size(type) != 0 || blocks % s.C != 0) {
        return false;
    }
    const int64_t chunks = blocks / s.C;
    int lpr_log2 = 0;
    while (lpr_log2 < 5 && chunks % (2 << lpr_log2) == 0) {
        lpr_log2++;
    }
    const int64_t row_bytes = blocks * bs;
    if (((s.C * bs) << lpr_log2) % 16 != 0 || !mmvqp_aligned(vx, 16) || row_bytes % 16 != 0 || row_bytes > INT_MAX) {
        return false;
    }
    const int64_t aly = mmvqp_gcd((int) (s.C * (ggml_blck_size(type) / QK8_1) * sizeof(block_q8_1)), 16);
    if (!mmvqp_aligned(vy, aly)) {
        return false;
    }

    p                    = {};
    p.vx                 = (const char *) vx;
    p.vy                 = (const char *) vy;
    p.ids                = nullptr;
    p.dst                = dst;
    p.nrows              = (int) nrows_x;
    p.row_bytes          = (int) row_bytes;
    p.lpr_log2           = lpr_log2;
    p.niter              = (int) (chunks >> lpr_log2);
    p.nchannels_y        = make_uint3(0, 0, 0);
    p.channel_ratio      = init_fastdiv_values(1);
    p.sample_ratio       = init_fastdiv_values(1);
    p.channel_bytes_x    = row_bytes * nrows_x;
    p.sample_bytes_x     = row_bytes * nrows_x;

    const int64_t rows_per_block = MMVQ_PASCAL_NWARPS * (WARP_SIZE >> lpr_log2) * s.R;
    nblocks = (int) ((nrows_x + rows_per_block - 1) / rows_per_block);
    return true;
}

bool ggml_cuda_mmvq_pascal_qkv(const ggml_cuda_mmvq_pascal_qkv_args & a, cudaStream_t stream) {
    if (!ggml_cuda_mmvq_pascal_active(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) || a.type[1] != a.type[2]) {
        return false;
    }
    mmvqp_args p[3];
    int        nb[3];
    for (int j = 0; j < 3; ++j) {
        if (!mmvqp_prepare_plain_staged(a.vx[j], a.type[j], a.vy, a.dst[j], a.ncols, a.nrows[j], p[j], nb[j])) {
            return false;
        }
    }
    const dim3 grid(nb[0] + nb[1] + nb[2], 1, 1);
    const dim3 block(WARP_SIZE, MMVQ_PASCAL_NWARPS, 1);

#define MMVQP_QKV_CASE(TQ, TKV)                                                                                        \
    if (a.type[0] == TQ && a.type[1] == TKV) {                                                                        \
        [[maybe_unused]] constexpr mmvqp_shape sq  = mmvqp_choose(TQ,  false);                                        \
        [[maybe_unused]] constexpr mmvqp_shape skv = mmvqp_choose(TKV, false);                                        \
        static_assert(mmvqp_fits<TQ, sq.R, sq.C, true, false>() && mmvqp_fits<TKV, skv.R, skv.C, true, false>(), "");  \
        mul_mat_vec_q_pascal_qkv<TQ, sq.R, sq.C, TKV, skv.R, skv.C><<<grid, block, 0, stream>>>(p[0], p[1], p[2],      \
                                                                                               nb[0], nb[1]);         \
        return true;                                                                                                  \
    }
    // the attention types of the Flint files this fork targets (K2h-r16, G3: Q5_0/Q8_0 mixes; UD-Q4_K_XL: Q8_0, Q5_K)
    MMVQP_QKV_CASE(GGML_TYPE_Q5_0, GGML_TYPE_Q8_0)
    MMVQP_QKV_CASE(GGML_TYPE_Q8_0, GGML_TYPE_Q5_0)
    MMVQP_QKV_CASE(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    MMVQP_QKV_CASE(GGML_TYPE_Q5_0, GGML_TYPE_Q5_0)
    MMVQP_QKV_CASE(GGML_TYPE_Q5_K, GGML_TYPE_Q5_K)
#undef MMVQP_QKV_CASE
    return false;
}

// One token of an F16 matrix with FP32 activations, as mul_mat_vec_f computes it (FP32 accumulation on compute 6.1).
// The stock kernel gives each row a block of up to 256 threads that read 4 bytes each per iteration (~50 GB/s for a
// 2048-wide MoE router on a P106); here a lane group sized to the row owns R rows, and per iteration each lane reads 16
// bytes of each row and the 32 bytes of activations they need, which the R rows share; all loads are coalesced 128-bit
// loads. Partial sums are reduced with shuffles.
template <int R>
__launch_bounds__(MMVQ_PASCAL_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_vec_f16_pascal(const char * x, const float * y, float * dst, const int nrows, const int row_bytes,
                                              const int lpr_log2, const int niter) {
    constexpr int NW = MMVQ_PASCAL_NWARPS;
    const int lane = threadIdx.x;
    const int lpr  = 1 << lpr_log2;
    const int sl   = lane & (lpr - 1);
    const int row0 = (((blockIdx.x * NW + threadIdx.y) << (5 - lpr_log2)) + (lane >> lpr_log2)) * R;

    ggml_cuda_pdl_sync();
    const uint4 * xr[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        xr[i] = (const uint4 *) (x + (int64_t) min(row0 + i, nrows - 1) * row_bytes) + sl;
    }
    const float4 * yp = (const float4 *) y + 2 * sl;

    float acc[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        acc[i] = 0.0f;
    }
    for (int it = 0; it < niter; ++it) {
        uint4 w[R];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            w[i] = __ldg(xr[i]);
            xr[i] += lpr;
        }
        const float4 y0 = __ldg(yp);
        const float4 y1 = __ldg(yp + 1);
        yp += 2 * lpr;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            acc[i] = mmvqp_f16_dot8(w[i], y0, y1, acc[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < R; ++i) {
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
            if (off < lpr) {
                acc[i] += __shfl_xor_sync(0xFFFFFFFF, acc[i], off, WARP_SIZE);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if ((i & (lpr - 1)) == sl && row0 + i < nrows) {
            dst[row0 + i] = acc[i];
        }
    }
}

// GGML_CUDA_MMVQ_PASCAL_F16=1 turns the Pascal F16 product on (off by default: mul_mat_vec_f, and the persistent MoE
// kernel's router rows in mul_mat_vec_f's order)
static bool mmvqp_f16_on() {
    static const bool on = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_PASCAL_F16");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

bool ggml_cuda_mmvf_pascal_f16_applies(const void * x, const int64_t ncols, const int64_t stride_row) {
    const int64_t row_bytes = stride_row * (int64_t) sizeof(half);
    return mmvqp_f16_on() && ggml_cuda_mmvq_pascal_active(ggml_cuda_info().devices[ggml_cuda_get_device()].cc) &&
        !mmvqp_skip_type(GGML_TYPE_F16) && ncols % 8 == 0 && row_bytes % 16 == 0 && row_bytes <= INT_MAX &&
        mmvqp_aligned(x, 16);
}

bool ggml_cuda_mmvf_pascal_f16(const void * x, const float * y, float * dst, const int64_t ncols, const int64_t nrows,
                               const int64_t stride_row, cudaStream_t stream) {
    if (!ggml_cuda_mmvf_pascal_f16_applies(x, ncols, stride_row) || nrows > INT_MAX || !mmvqp_aligned(y, 16)) {
        return false;
    }
    const int64_t row_bytes = stride_row * (int64_t) sizeof(half);
    constexpr int R = 2;
    const int64_t chunks = ncols / 8;
    int lpr_log2 = 0;
    while (lpr_log2 < 5 && chunks % (2 << lpr_log2) == 0) {
        lpr_log2++;
    }
    const int  niter          = (int) (chunks >> lpr_log2);
    const int  rows_per_block = MMVQ_PASCAL_NWARPS * (WARP_SIZE >> lpr_log2) * R;
    const dim3 grid((unsigned) ((nrows + rows_per_block - 1) / rows_per_block), 1, 1);
    const dim3 block(WARP_SIZE, MMVQ_PASCAL_NWARPS, 1);
    mul_mat_vec_f16_pascal<R><<<grid, block, 0, stream>>>((const char *) x, y, dst, (int) nrows, (int) row_bytes, lpr_log2,
                                                          niter);
    return true;
}

#else

bool ggml_cuda_mmvq_pascal_active(const int cc) {
    GGML_UNUSED(cc);
    return false;
}

bool ggml_cuda_mmvq_pascal_skips(const ggml_type type) {
    GGML_UNUSED(type);
    return false;
}

bool ggml_cuda_mmvq_pascal(
        const void * vx, ggml_type type, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion,
        float * dst, int64_t ncols_x, int64_t nrows_x, int64_t ncols_dst, int64_t stride_row_x, int64_t stride_col_y,
        int64_t stride_col_dst, int64_t nchannels_x, int64_t nchannels_y, int64_t nchannels_dst, int64_t stride_channel_x,
        int64_t stride_channel_y, int64_t stride_channel_dst, int64_t nsamples_x, int64_t nsamples_dst, int64_t stride_sample_x,
        int64_t stride_sample_y, int64_t stride_sample_dst, int64_t ids_stride, cudaStream_t stream) {
    GGML_UNUSED_VARS(vx, type, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                     nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                     nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
    return false;
}

bool ggml_cuda_mmvq_pascal_qkv(const ggml_cuda_mmvq_pascal_qkv_args & args, cudaStream_t stream) {
    GGML_UNUSED_VARS(args, stream);
    return false;
}

bool ggml_cuda_mmvf_pascal_f16_applies(const void * x, const int64_t ncols, const int64_t stride_row) {
    GGML_UNUSED_VARS(x, ncols, stride_row);
    return false;
}

bool ggml_cuda_mmvf_pascal_f16(const void * x, const float * y, float * dst, const int64_t ncols, const int64_t nrows,
                               const int64_t stride_row, cudaStream_t stream) {
    GGML_UNUSED_VARS(x, y, dst, ncols, nrows, stride_row, stream);
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
