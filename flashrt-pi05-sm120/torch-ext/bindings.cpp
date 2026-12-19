// SPDX-License-Identifier: Apache-2.0
#define ENABLE_CUTLASS_SM120_NVFP4_W4A16 1
#define ENABLE_NVFP4 1
#define ENABLE_PI05_NVFP4 1
#define FLASHRT_HAVE_NVFP4_SWIZZLE 1
#define FLASHRT_NVFP4_SKINNY_SM120 1
#define FLASHRT_PERIODIC_STYLE_NORMS 1
#define FLASHRT_PI05_DECODER_FP4_SM120 1
#define FLASHRT_PI05_DECODER_FUSED_BF16 1
#define FLASHRT_PI05_DECODER_SKINNY_SM120 1
#define FLASHRT_PI05_DECODER_SKINNY_WIDE_SM120 1
#include "pipeline_abi.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include "kernels/kernels.h"
#include "kernels/fusion.cuh"
#include "context.h"
#include "gemm/gemm_runner.h"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_fp4out_sm120.cuh"
#include "kernels/pi05/pi05_decoder_skinny_fp8_sm120.cuh"
#include "kernels/pi05/pi05_decoder_skinny_fp4_sm120.cuh"
#include "kernels/pi05/pi05_decoder_fused_bf16.cuh"
#include "kernels/pi05/pi05_iso_batch.cuh"
#include "kernels/ada_norm_periodic_style.cuh"
#include "kernels/pi05/pi05_decoder_skinny_wide_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_glu_fp4out_sm120.cuh"
#include "kernels/fused_qkv_attention.cuh"
#include "kernels/fp4_swiglu_compact_sm120.cuh"
namespace py = pipeline_abi;
template<> inline const char* pipeline_abi::capsule_name<FvkContext>() {return "flashrt.FvkContext";}
template<> inline const char* pipeline_abi::capsule_name<GemmRunner>() {return "flashrt.GemmRunner";}

static void* to_ptr(uintptr_t addr) { return reinterpret_cast<void*>(addr); }
template<typename T> static T* typed_ptr(uintptr_t addr) { return reinterpret_cast<T*>(addr); }
static cudaStream_t to_stream(uintptr_t s) { return reinterpret_cast<cudaStream_t>(s); }

static std::string kernel_shape(
    std::initializer_list<std::pair<const char*, long long>> dims) {
    std::ostringstream out;
    bool first = true;
    for (const auto& [name, value] : dims) {
        out << (first ? "" : ", ") << name << '=' << value;
        first = false;
    }
    return out.str();
}

static void require_kernel(bool condition, const char* kernel,
                           const std::string& reason,
                           const std::string& shape) {
    if (!condition) {
        throw py::value_error(std::string(kernel) + ": " + reason +
                              " (" + shape + ")");
    }
}

static void require_kernel_ptrs(
    const char* kernel,
    std::initializer_list<std::pair<const char*, uintptr_t>> ptrs,
    const std::string& shape) {
    for (const auto& [name, value] : ptrs) {
        require_kernel(value != 0, kernel,
                       std::string(name) + " pointer must be non-null", shape);
    }
}

void bind_flash_rt_kernels(py::module& m) {

    m.def("qkv_split", [](uintptr_t qkv, uintptr_t Q, uintptr_t K, uintptr_t V,
                           int seq, int q_dim, int k_dim, int v_dim, uintptr_t stream) {
        qkv_split(typed_ptr<__nv_bfloat16>(qkv),
                   typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                   typed_ptr<__nv_bfloat16>(V), seq, q_dim, k_dim, v_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"), py::arg("stream") = 0);

    m.def("qkv_split_rope", [](uintptr_t qkv, uintptr_t rope_weights,
                                 uintptr_t Q, uintptr_t K, uintptr_t V,
                                 int seq, int q_dim, int k_dim, int v_dim,
                                 int head_dim, uintptr_t stream) {
        qkv_split_rope(typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(rope_weights),
                        typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                        typed_ptr<__nv_bfloat16>(V),
                        seq, q_dim, k_dim, v_dim, head_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope_weights"),
       py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"),
       py::arg("head_dim"), py::arg("stream") = 0);

    m.def("qkv_split_rope_devpos", [](uintptr_t qkv, uintptr_t rope_weights,
                                       uintptr_t Q, uintptr_t K, uintptr_t V,
                                       uintptr_t devpos,
                                       int seq, int q_dim, int k_dim, int v_dim,
                                       int head_dim, uintptr_t stream) {
        qkv_split_rope_devpos(typed_ptr<__nv_bfloat16>(qkv),
                              typed_ptr<__nv_bfloat16>(rope_weights),
                              typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                              typed_ptr<__nv_bfloat16>(V),
                              typed_ptr<int>(devpos),
                              seq, q_dim, k_dim, v_dim, head_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope_weights"),
       py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("devpos"),
       py::arg("seq"), py::arg("q_dim"), py::arg("k_dim"), py::arg("v_dim"),
       py::arg("head_dim"), py::arg("stream") = 0);

    m.def("gate_residual_ada_norm_fp8", [](uintptr_t residual, uintptr_t x,
                                            uintptr_t gate, uintptr_t weight,
                                            uintptr_t style,
                                            uintptr_t out, uintptr_t gate_out,
                                            int seq_len, int dim, float eps,
                                            uintptr_t d_scale, uintptr_t stream) {
        gate_residual_ada_norm_fp8(typed_ptr<__nv_bfloat16>(residual),
                                    typed_ptr<__nv_bfloat16>(x),
                                    typed_ptr<__nv_bfloat16>(gate),
                                    typed_ptr<__nv_bfloat16>(weight),
                                    typed_ptr<__nv_bfloat16>(style),
                                    typed_ptr<__nv_fp8_e4m3>(out),
                                    typed_ptr<__nv_bfloat16>(gate_out),
                                    seq_len, dim, eps,
                                    reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("weight"),
       py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("patch_im2col", [](uintptr_t input, uintptr_t output, int nv, uintptr_t stream) {
        patch_im2col(reinterpret_cast<const half*>(input),
                     reinterpret_cast<half*>(output), nv, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("nv"), py::arg("stream") = 0);

    m.def("pi05_dec_skinny_available", []() {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major == 12;
    });

    m.def("pi05_dec_skinny_config_count", []() { return flash_rt::pi05_dec_skinny::config_count(); });
    m.def("pi05_dec_skinny_config_k_chunk", [](int cfg) { return flash_rt::pi05_dec_skinny::config_k_chunk(cfg); },
          py::arg("cfg"));
    m.def("pi05_dec_skinny_config_supports", [](int cfg, int N, int K) {
        return flash_rt::pi05_dec_skinny::config_supports(cfg, N, K);
    }, py::arg("cfg"), py::arg("N"), py::arg("K"));

    m.def("pi05_dec_skinny_gemm", [](uintptr_t A, uintptr_t W, uintptr_t partials,
                                int M, int N, int K, int cfg, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::gemm(to_ptr(A), to_ptr(W), typed_ptr<float>(partials),
                                          M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_gemm_bf16_act", [](uintptr_t A, uintptr_t a_scale, uintptr_t W, uintptr_t partials,
                                         int M, int N, int K, int cfg, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::gemm_bf16_act(typed_ptr<__nv_bfloat16>(A), typed_ptr<float>(a_scale),
                                                   to_ptr(W), typed_ptr<float>(partials),
                                                   M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("a_scale"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"),
       py::arg("K"), py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_sum_rope", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                    uintptr_t rope, uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t devpos,
                                    int rows, int q_dim, int k_dim, int v_dim, int head_dim,
                                    int sample_rows, long long kv_sample_stride, bool pdl,
                                    uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::sum_rope(typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale),
                                              typed_ptr<float>(w_scale), typed_ptr<__nv_bfloat16>(rope),
                                              typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K),
                                              typed_ptr<__nv_bfloat16>(V), typed_ptr<int>(devpos),
                                              rows, q_dim, k_dim, v_dim, head_dim, sample_rows,
                                              kv_sample_stride, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("rope"),
       py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("devpos"), py::arg("rows"), py::arg("q_dim"),
       py::arg("k_dim"), py::arg("v_dim"), py::arg("head_dim"), py::arg("sample_rows") = 0,
       py::arg("kv_sample_stride") = 0, py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_residual_ada_norm", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                             uintptr_t residual, uintptr_t gate, uintptr_t weight, uintptr_t style,
                                             uintptr_t out_fp8, uintptr_t out_bf16, uintptr_t out_scale,
                                             uintptr_t gate_out, int rows, int dim, float eps, bool pdl,
                                             uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::residual_ada_norm(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale), typed_ptr<float>(w_scale),
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(style), typed_ptr<__nv_fp8_e4m3>(out_fp8), typed_ptr<__nv_bfloat16>(out_bf16),
            typed_ptr<float>(out_scale), typed_ptr<__nv_bfloat16>(gate_out), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("residual"),
       py::arg("gate"), py::arg("weight"), py::arg("style"), py::arg("out_fp8") = 0, py::arg("out_bf16") = 0,
       py::arg("out_scale") = 0, py::arg("gate_out") = 0, py::arg("rows") = 0, py::arg("dim") = 1024,
       py::arg("eps") = 1e-6f, py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_gate_gelu_fp8", [](uintptr_t partials, int splits, uintptr_t a_scale, uintptr_t w_scale,
                                         uintptr_t out, int rows, int half, uintptr_t out_scale, bool pdl,
                                         uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::gate_gelu_fp8(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_scale), typed_ptr<float>(w_scale),
            typed_ptr<__nv_fp8_e4m3>(out), rows, half, typed_ptr<float>(out_scale), pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_scale"), py::arg("w_scale"), py::arg("out"),
       py::arg("rows"), py::arg("half"), py::arg("out_scale"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_attn_splits", [](int kv_len) { return flash_rt::pi05_dec_skinny::attn_splits(kv_len); },
          py::arg("kv_len"));

    m.def("pi05_dec_skinny_attn_scratch_floats", [](int splits, int samples, int heads) {
        return flash_rt::pi05_dec_skinny::attn_scratch_floats(splits, samples, heads);
    }, py::arg("splits"), py::arg("samples"), py::arg("heads"));

    m.def("pi05_dec_skinny_attn", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O, int rows_per_sample,
                                int samples, int heads, int q_row_stride, int kv_len, uintptr_t seqused,
                                long long kv_sample_stride, float scale, uintptr_t scratch, uintptr_t counters,
                                bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::attn(
            typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V),
            typed_ptr<__nv_bfloat16>(O), rows_per_sample, samples, heads, q_row_stride, kv_len,
            typed_ptr<int>(seqused), kv_sample_stride, scale, typed_ptr<float>(scratch),
            typed_ptr<int>(counters), pdl, to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("rows_per_sample"), py::arg("samples"),
       py::arg("heads"), py::arg("q_row_stride"), py::arg("kv_len"), py::arg("seqused"), py::arg("kv_sample_stride"),
       py::arg("scale"), py::arg("scratch"), py::arg("counters"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_action_in_norm", [](uintptr_t noise, uintptr_t w_in, uintptr_t b_in, uintptr_t x,
                                          uintptr_t weight, uintptr_t style, uintptr_t out, uintptr_t gate_out,
                                          uintptr_t out_scale, int rows, float eps, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::action_in_norm(
            typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(w_in), typed_ptr<__nv_bfloat16>(b_in),
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<__nv_bfloat16>(gate_out), typed_ptr<float>(out_scale),
            rows, eps, pdl, to_stream(stream));
    }, py::arg("noise"), py::arg("w_in"), py::arg("b_in"), py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"), py::arg("out_scale"), py::arg("rows"), py::arg("eps") = 1e-6f,
       py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_action_out_residual", [](uintptr_t x, uintptr_t w_out, uintptr_t b_out, uintptr_t action,
                                               uintptr_t noise, uintptr_t trace_x, uintptr_t trace_delta, int rows,
                                               bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny::action_out_residual(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(w_out), typed_ptr<__nv_bfloat16>(b_out),
            typed_ptr<__nv_bfloat16>(action), typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(trace_x),
            typed_ptr<__nv_bfloat16>(trace_delta), rows, pdl, to_stream(stream));
    }, py::arg("x"), py::arg("w_out"), py::arg("b_out"), py::arg("action"), py::arg("noise"),
       py::arg("trace_x") = 0, py::arg("trace_delta") = 0, py::arg("rows") = 0, py::arg("pdl") = true,
       py::arg("stream") = 0);

    m.def("pi05_iso_qkv_split_rope_slab", [](uintptr_t qkv, uintptr_t rope, uintptr_t Q, uintptr_t K,
                                             uintptr_t V, uintptr_t offsets, int samples, int rows_per_sample,
                                             int slab, int heads, int head_dim, uintptr_t stream) {
        return flash_rt::pi05_iso_batch::qkv_split_rope_slab(
            typed_ptr<__nv_bfloat16>(qkv), typed_ptr<__nv_bfloat16>(rope), typed_ptr<__nv_bfloat16>(Q),
            typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V), typed_ptr<int>(offsets), samples,
            rows_per_sample, slab, heads, head_dim, to_stream(stream));
    }, py::arg("qkv"), py::arg("rope"), py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("offsets"),
       py::arg("samples"), py::arg("rows_per_sample"), py::arg("slab"), py::arg("heads"), py::arg("head_dim"),
       py::arg("stream") = 0);

    m.def("pi05_dec_skinny_wide_gemm", [](uintptr_t A, uintptr_t W, uintptr_t partials, int M, int N, int K, int cfg,
                                          int tiles_per_cta, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_wide::gemm(to_ptr(A), to_ptr(W), typed_ptr<float>(partials), M, N, K, cfg,
                                                    tiles_per_cta, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("cfg"),
       py::arg("tiles_per_cta"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_wide_gemm_bf16_act", [](uintptr_t A, uintptr_t a_scale, uintptr_t W, uintptr_t partials,
                                                   int M, int N, int K, int cfg, int tiles_per_cta, bool pdl,
                                                   uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_wide::gemm_bf16_act(typed_ptr<__nv_bfloat16>(A), typed_ptr<float>(a_scale),
                                                             to_ptr(W), typed_ptr<float>(partials), M, N, K, cfg,
                                                             tiles_per_cta, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("a_scale"), py::arg("W"), py::arg("partials"), py::arg("M"), py::arg("N"), py::arg("K"),
       py::arg("cfg"), py::arg("tiles_per_cta"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("pi05_dec_skinny_wide_attn_splits", [](int kv_len) {
        return flash_rt::pi05_dec_skinny_wide::attn_splits(kv_len);
    }, py::arg("kv_len"));

    m.def("pi05_dec_skinny_wide_attn_scratch_floats", [](int splits, int samples, int heads) {
        return flash_rt::pi05_dec_skinny_wide::attn_scratch_floats(splits, samples, heads);
    }, py::arg("splits"), py::arg("samples"), py::arg("heads"));

    m.def("pi05_dec_skinny_wide_attn", [](uintptr_t Q, uintptr_t K, uintptr_t V, uintptr_t O, int rows_per_sample,
                                          int samples, int heads, int q_row_stride, int kv_len, uintptr_t seqused,
                                          long long kv_sample_stride, float scale, uintptr_t scratch,
                                          int tiles_per_cta, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_wide::attn(
            typed_ptr<__nv_bfloat16>(Q), typed_ptr<__nv_bfloat16>(K), typed_ptr<__nv_bfloat16>(V),
            typed_ptr<__nv_bfloat16>(O), rows_per_sample, samples, heads, q_row_stride, kv_len,
            typed_ptr<int>(seqused), kv_sample_stride, scale, typed_ptr<float>(scratch), tiles_per_cta, pdl,
            to_stream(stream));
    }, py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("O"), py::arg("rows_per_sample"), py::arg("samples"),
       py::arg("heads"), py::arg("q_row_stride"), py::arg("kv_len"), py::arg("seqused"), py::arg("kv_sample_stride"),
       py::arg("scale"), py::arg("scratch"), py::arg("tiles_per_cta"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("ada_rms_norm_style_periodic", [](uintptr_t x, uintptr_t weight, uintptr_t style, uintptr_t out,
                                            uintptr_t gate_out, int seq_len, int dim, int style_rows, float eps,
                                            uintptr_t stream) {
        return flash_rt::periodic_style::ada_rms_norm_style(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, style_rows, eps,
            to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("style_rows"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("ada_rms_norm_style_fp8_periodic", [](uintptr_t x, uintptr_t weight, uintptr_t style, uintptr_t out,
                                                uintptr_t gate_out, int seq_len, int dim, int style_rows, float eps,
                                                uintptr_t d_scale, uintptr_t stream) {
        return flash_rt::periodic_style::ada_rms_norm_style_fp8(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, style_rows, eps,
            reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"), py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("style_rows"), py::arg("eps"), py::arg("d_scale"),
       py::arg("stream") = 0);

    m.def("gate_residual_ada_norm_fp8_periodic", [](uintptr_t residual, uintptr_t x, uintptr_t gate,
                                                    uintptr_t weight, uintptr_t style, uintptr_t out,
                                                    uintptr_t gate_out, int seq_len, int dim, int style_rows,
                                                    float eps, uintptr_t d_scale, uintptr_t stream) {
        return flash_rt::periodic_style::gate_residual_ada_norm_fp8(
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(gate),
            typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style), typed_ptr<__nv_fp8_e4m3>(out),
            typed_ptr<__nv_bfloat16>(gate_out), seq_len, dim, style_rows, eps,
            reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("weight"), py::arg("style"), py::arg("out"),
       py::arg("gate_out"), py::arg("seq_len"), py::arg("dim"), py::arg("style_rows"), py::arg("eps"),
       py::arg("d_scale"), py::arg("stream") = 0);

    m.def("nvfp4_gemm_bias_gelu_fp4out", [](uintptr_t A, uintptr_t B, uintptr_t SFA, uintptr_t SFB, uintptr_t bias,
                                           uintptr_t D, uintptr_t SFD, int M, int N, int K, uintptr_t alpha,
                                           uintptr_t norm_constant, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_bias_gelu_fp4out_sm120(to_ptr(A), to_ptr(B), to_ptr(SFA), to_ptr(SFB),
                                                                to_ptr(bias), to_ptr(D), to_ptr(SFD), M, N, K,
                                                                typed_ptr<float>(alpha), typed_ptr<float>(norm_constant),
                                                                to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("SFA"), py::arg("SFB"), py::arg("bias"), py::arg("D"), py::arg("SFD"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("norm_constant"), py::arg("stream") = 0);

    m.def("nvfp4_gemm_geglu_fold_fp4out", [](uintptr_t A, uintptr_t B_il, uintptr_t SFA, uintptr_t SFB_il,
                                            uintptr_t D, uintptr_t SFD, int M, int N_il, int K, uintptr_t alpha_gate,
                                            uintptr_t alpha_up, uintptr_t norm_constant, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_geglu_fold_fp4out_sm120(to_ptr(A), to_ptr(B_il), to_ptr(SFA),
                                                                 to_ptr(SFB_il), to_ptr(D), to_ptr(SFD), M, N_il, K,
                                                                 typed_ptr<float>(alpha_gate),
                                                                 typed_ptr<float>(alpha_up),
                                                                 typed_ptr<float>(norm_constant), to_stream(stream));
    }, py::arg("A"), py::arg("B_il"), py::arg("SFA"), py::arg("SFB_il"), py::arg("D"), py::arg("SFD"), py::arg("M"),
       py::arg("N_il"), py::arg("K"), py::arg("alpha_gate"), py::arg("alpha_up"), py::arg("norm_constant"),
       py::arg("stream") = 0);

    m.def("fused_qkv_attention", [](int dtype, uintptr_t q, uintptr_t k, uintptr_t v, int ld, uintptr_t q_bias,
                                   uintptr_t k_bias, uintptr_t v_bias, uintptr_t cos, uintptr_t sin, uintptr_t out,
                                   int out_ld, int batches, int S, int heads, int hd, float scale, uintptr_t stream) {
        return flash_rt::prefill_attention::fused_qkv_attention(
            dtype, reinterpret_cast<const void*>(q), reinterpret_cast<const void*>(k),
            reinterpret_cast<const void*>(v), ld, reinterpret_cast<const void*>(q_bias),
            reinterpret_cast<const void*>(k_bias), reinterpret_cast<const void*>(v_bias),
            reinterpret_cast<const void*>(cos), reinterpret_cast<const void*>(sin), reinterpret_cast<void*>(out),
            out_ld, batches, S, heads, hd, scale, to_stream(stream));
    }, py::arg("dtype"), py::arg("q"), py::arg("k"), py::arg("v"), py::arg("ld"), py::arg("q_bias"),
       py::arg("k_bias"), py::arg("v_bias"), py::arg("cos"), py::arg("sin"), py::arg("out"), py::arg("out_ld"),
       py::arg("batches"), py::arg("S"), py::arg("heads"), py::arg("hd"), py::arg("scale"), py::arg("stream") = 0);

    m.def("pi05_dec_fp4_residual_ada_norm", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                              uintptr_t residual, uintptr_t gate, uintptr_t weight, uintptr_t style,
                                              uintptr_t out, uintptr_t out_sf, uintptr_t out_gs, uintptr_t gate_out,
                                              int rows, int dim, float eps, bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_fp4::residual_ada_norm(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(weight),
            typed_ptr<__nv_bfloat16>(style), typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
            typed_ptr<float>(out_gs), typed_ptr<__nv_bfloat16>(gate_out), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("residual"),
       py::arg("gate"), py::arg("weight"), py::arg("style"), py::arg("out"), py::arg("out_sf"), py::arg("out_gs"),
       py::arg("gate_out"), py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("pdl") = true,
       py::arg("stream") = 0);

    m.def("pi05_dec_fp4_gate_gelu", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                      uintptr_t out, uintptr_t out_sf, int rows, int half, uintptr_t out_gs,
                                      bool pdl, uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_fp4::gate_gelu(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf), rows, half, typed_ptr<float>(out_gs), pdl,
            to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("out"),
       py::arg("out_sf"), py::arg("rows"), py::arg("half"), py::arg("out_gs"), py::arg("pdl") = true,
       py::arg("stream") = 0);

    m.def("pi05_dec_fp4_action_in_norm", [](uintptr_t noise, uintptr_t w_in, uintptr_t b_in, uintptr_t x,
                                           uintptr_t weight, uintptr_t style, uintptr_t out, uintptr_t out_sf,
                                           uintptr_t gate_out, uintptr_t out_gs, int rows, float eps, bool pdl,
                                           uintptr_t stream) {
        return flash_rt::pi05_dec_skinny_fp4::action_in_norm(
            typed_ptr<__nv_bfloat16>(noise), typed_ptr<__nv_bfloat16>(w_in), typed_ptr<__nv_bfloat16>(b_in),
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(style),
            typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf), typed_ptr<__nv_bfloat16>(gate_out),
            typed_ptr<float>(out_gs), rows, eps, pdl, to_stream(stream));
    }, py::arg("noise"), py::arg("w_in"), py::arg("b_in"), py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("out_sf"), py::arg("gate_out"), py::arg("out_gs"), py::arg("rows"),
       py::arg("eps"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("fp4_swiglu_even_col_compact_v2",
        [](uintptr_t in_packed, uintptr_t out_packed, int M, int inter,
           uintptr_t stream) {
            flash_rt::kernels::fp4_swiglu_even_col_compact_v2(
                to_ptr(in_packed), to_ptr(out_packed), M, inter, to_stream(stream));
        },
        py::arg("in_packed"), py::arg("out_packed"),
        py::arg("M"), py::arg("inter"), py::arg("stream") = 0);

    m.def("pi05_strict_visual_available", []() {
#ifdef FLASHRT_PI05_STRICT_VISUAL_SM87
        return true;
#else
        return false;
#endif
    }, "Whether this build owns the optional SM87 Pi0.5 strict visual kernels.");
}
