#if !defined(USE_ROCM)

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../util.h"
#include "../util.cuh"
#include "exl3_gemm.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemm_inner.cuh"

extern "C" __device__ float __nv_tanhf(float);

namespace {

constexpr int smem_bytes = exl3_gemm_smem_bytes_for_shape(5, 4, false, true);
constexpr int block_threads = 512;
constexpr int rows = 32;
constexpr int columns = 128;
constexpr int words_per_col = (columns / 16) * (16 * 4);

template<int K>
__global__ void expert_hadamard(const half* input, half* rotated, const half* const* scales,
                               const int64_t* ids, int tiles) {
    const int warp = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    constexpr int warps_per_tile = rows * K / 128;
    int tile = warp / warps_per_tile;
    if (tile >= tiles) return;
    int expert = static_cast<int>(ids[tile]);
    if (expert < 0) return;
    had_hf_r_128_inner<true, false>(
        input + warp * 128, rotated + warp * 128, scales[expert] + (warp * 128) % K,
        0.088388347648f);
}

template<int K, int N>
__global__ __launch_bounds__(block_threads) void expert_projection(
    const half* rotated, const uint16_t* const* weights, const half* const* scales,
    const int64_t* ids, half* result) {
    constexpr int slices = N / columns;
    const int tile = blockIdx.x / slices;
    const int offset = blockIdx.x % slices;
    const int expert = static_cast<int>(ids[tile]);
    if (expert < 0) return;
    exl3_gemm_kernel_inner<4, false, false, 2, EXL3_GEMM_SHAPE_5, true, true>(
        rotated + tile * rows * K, weights[expert] + offset * words_per_col,
        result + tile * rows * N + offset * columns, rows, K, columns,
        nullptr, scales[expert] + offset * columns, N);
}

constexpr int inter = 1152;
constexpr int side_elements = rows * columns;
constexpr int fused_smem = smem_bytes + 2 * side_elements * sizeof(half);

__global__ __launch_bounds__(block_threads)
void fused_gate_up(const half* rotated, const uint16_t* const* weights, const half* const* svh,
                   const half* const* down_suh, const int64_t* ids, half* down_input) {
    constexpr int input_width = 2304;
    constexpr int slices = inter / columns;
    int tile = blockIdx.x / slices;
    int offset = blockIdx.x % slices;
    int expert = static_cast<int>(ids[tile]);
    if (expert < 0) return;
    extern __shared__ half shared[];
    half* gate = shared + smem_bytes / sizeof(half);
    half* up = gate + side_elements;
    const half* x = rotated + tile * rows * input_width;
    const uint16_t* b = weights[expert] + offset * words_per_col;
    const half* out_scale = svh[expert] + offset * columns;
    exl3_gemm_kernel_inner<4, false, false, 2, EXL3_GEMM_SHAPE_5, true, true, true>(
        x, b, gate, rows, input_width, columns, nullptr, out_scale, 2 * inter);
    __syncthreads();
    exl3_gemm_kernel_inner<4, false, false, 2, EXL3_GEMM_SHAPE_5, true, true, true>(
        x, b + slices * words_per_col, up, rows, input_width, columns, nullptr, out_scale + inter, 2 * inter);
    __syncthreads();

    for (int row = threadIdx.x / 32; row < rows; row += block_threads / 32) {
        int lane = threadIdx.x % 32;
        half4* g_vec = reinterpret_cast<half4*>(gate + row * columns);
        half4* u_vec = reinterpret_cast<half4*>(up + row * columns);
        half4 g = g_vec[lane], u = u_vec[lane];
        auto activate = [](half a, half b) {
            float g = __half2float(a), u = __half2float(b);
            // Preserve the divisions and rounding used by the Triton activation.
            float gate_recip, up_recip, exponent, sigmoid;
            asm("div.approx.f32 %0, %1, %2;" : "=f"(gate_recip) : "f"(1.0f), "f"(4.0f));
            asm("div.approx.f32 %0, %1, %2;" : "=f"(up_recip) : "f"(1.0f), "f"(25.0f));
            float gate_scaled = __fmul_rn(g, gate_recip);
            float up_scaled = __fmul_rn(u, up_recip);
            float log2_exp = __fmul_rn(g, -1.4426950408889634f);
            asm("ex2.approx.f32 %0, %1;" : "=f"(exponent) : "f"(log2_exp));
            float denominator = __fadd_rn(1.0f, exponent);
            asm("div.full.f32 %0, %1, %2;" : "=f"(sigmoid) : "f"(1.0f), "f"(denominator));
            return __float2half_rn((4.0f * __nv_tanhf(gate_scaled) * sigmoid) *
                                   (25.0f * __nv_tanhf(up_scaled)));
        };
        g_vec[lane] = half4(activate(__low2half(g.x), __low2half(u.x)),
                           activate(__high2half(g.x), __high2half(u.x)),
                           activate(__low2half(g.y), __low2half(u.y)),
                           activate(__high2half(g.y), __high2half(u.y)));
        __syncwarp();
        had_hf_r_128_inner<true, false>(gate + row * columns,
            down_input + (tile * rows + row) * inter + offset * columns,
            down_suh[expert] + offset * columns, 0.088388347648f);
    }
}

}  // namespace

// Inkling 2 Mini's 4-bit mul1 W13 and W2. Each block computes a complete
// 128-column slice, so neither projection needs inter-block synchronization.
at::Tensor exl3_inkling2_prefill
(
    const at::Tensor& input,
    const at::Tensor& tile_ids,
    const at::Tensor& gate_weights,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& down_weights,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh
)
{
    constexpr int hidden = 2304;
    constexpr int had_threads = 256;
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == at::kHalf &&
                input.dim() == 3 && input.size(1) == rows && input.size(2) == hidden,
                "exl3_inkling2_prefill: expected contiguous FP16 expert tiles of shape [tiles, 32, 2304]");
    TORCH_CHECK(tile_ids.numel() > 0 && tile_ids.numel() <= 1024 && tile_ids.numel() == input.size(0),
                "exl3_inkling2_prefill: incompatible tile count");
    for (const auto* table : {&tile_ids, &gate_weights, &gate_suh, &gate_svh, &down_weights, &down_suh, &down_svh})
        TORCH_CHECK(table->device() == input.device() && table->is_contiguous() && table->scalar_type() == at::kLong,
                    "exl3_inkling2_prefill: expected contiguous int64 index and pointer tables on the input device");
    TORCH_CHECK(gate_weights.numel() == gate_suh.numel() && gate_weights.numel() == gate_svh.numel() &&
                gate_weights.numel() == down_weights.numel() && gate_weights.numel() == down_suh.numel() &&
                gate_weights.numel() == down_svh.numel(),
                "exl3_inkling2_prefill: mismatched expert pointer tables");

    const c10::cuda::CUDAGuard guard(input.device());
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(properties->major == 8 && properties->minor == 9, "exl3_inkling2_prefill needs an Ada GPU");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int tiles = input.size(0);
    const auto* ids = reinterpret_cast<const int64_t*>(tile_ids.data_ptr());
    auto gate_had = at::empty_like(input);
    auto down_had = at::empty({tiles, rows, inter}, input.options());
    auto result = at::empty_like(input);

    expert_hadamard<hidden><<<CEIL_DIVIDE(tiles * rows * hidden / 4, had_threads), had_threads, 0, stream>>>(
        reinterpret_cast<const half*>(input.data_ptr()), reinterpret_cast<half*>(gate_had.data_ptr()),
        reinterpret_cast<const half* const*>(gate_suh.data_ptr()), ids, tiles);
    cuda_check(cudaPeekAtLastError());

    fused_gate_up<<<tiles * (inter / columns), block_threads, fused_smem, stream>>>(
        reinterpret_cast<const half*>(gate_had.data_ptr()),
        reinterpret_cast<const uint16_t* const*>(gate_weights.data_ptr()),
        reinterpret_cast<const half* const*>(gate_svh.data_ptr()),
        reinterpret_cast<const half* const*>(down_suh.data_ptr()), ids,
        reinterpret_cast<half*>(down_had.data_ptr()));
    cuda_check(cudaPeekAtLastError());

    expert_projection<inter, hidden><<<tiles * (hidden / columns), block_threads, smem_bytes, stream>>>(
        reinterpret_cast<const half*>(down_had.data_ptr()),
        reinterpret_cast<const uint16_t* const*>(down_weights.data_ptr()),
        reinterpret_cast<const half* const*>(down_svh.data_ptr()), ids,
        reinterpret_cast<half*>(result.data_ptr()));
    cuda_check(cudaPeekAtLastError());
    return result;
}

#endif

