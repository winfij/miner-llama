#pragma once

#include "mmvq-pascal-shape-impl.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// One entry point per quantisation type, each in its own translation unit (mmvq-pascal-shape-<type>.cu), so that
// a kernel edit rebuilds one type. The bodies call mmvqp_launch_shape<type> from mmvq-pascal-shape-impl.cuh.

void ggml_cuda_mmvqp_launch_shape_q4_0(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q4_1(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q5_0(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q4_K(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q5_K(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_iq4_xs(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q8_0(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q6_K(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_q2_0(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_iq2_s(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_iq3_xxs(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_iq2_xxs(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_iq2_xs(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_iq3_s(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_n2p(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_n3p(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_n2p_128(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

void ggml_cuda_mmvqp_launch_shape_n3p_128(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem);

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
