#include "mmvq-pascal-shape.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_mmvqp_launch_shape_iq2_xxs(mmvqp_shape s, const mmvqp_args_mc & p,
    const ggml_cuda_mm_fusion_args_device & fusion, int fk, dim3 grid, cudaStream_t stream, int su, int smem) {
    mmvqp_launch_shape<GGML_TYPE_IQ2_XXS>(s, p, fusion, fk, grid, stream, su, smem);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
