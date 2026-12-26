#include "gemm_w4a4_launch_impl.cuh"

namespace nunchaku::kernels {
template class GEMM_W4A4_Launch<GEMMConfig_W4A4_BF16, true>;
#if defined(NUNCHAKU_MOSS_ONLY)
template class GEMM_W4A4_Launch<GEMMConfig_W4A4_BF16_M128, true>;
template class GEMM_W4A4_Launch<GEMMConfig_W4A4_BF16_M64, true>;
#endif
};
