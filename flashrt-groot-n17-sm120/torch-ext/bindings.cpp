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
#include "quantize/ada_layer_norm_fp8.cuh"
#include "kernels/kernels.h"
#include "kernels/fusion.cuh"
#include "context.h"
#include "gemm/gemm_runner.h"
#include "gemm/fp4/nvfp4_skinny_consumers_sm120.cuh"
#include "gemm/fp4/nvfp4_skinny_attention_sm120.cuh"
#include "gemm/fp4/nvfp4_skinny_attention_batched_sm120.cuh"
#include "kernels/vla_preprocess.cuh"
#include "kernels/fp8_prefill_fp16.cuh"
#include "kernels/embedding_lookup_bf16.cuh"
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

    m.def("add_bias_fp16", [](uintptr_t x, uintptr_t b, int S, int D, uintptr_t stream) {
        add_bias_fp16(reinterpret_cast<__half*>(x), reinterpret_cast<const __half*>(b),
                       S, D, to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("S"), py::arg("D"), py::arg("stream") = 0);

    m.def("rope_rotate_half_fp16", [](uintptr_t x, uintptr_t cos_table, uintptr_t sin_table,
                                       int S, int NH, int HD, uintptr_t stream) {
        extern void rope_rotate_half_fp16(__half*, const __half*, const __half*, int, int, int, cudaStream_t);
        rope_rotate_half_fp16(reinterpret_cast<__half*>(x),
                               reinterpret_cast<const __half*>(cos_table),
                               reinterpret_cast<const __half*>(sin_table),
                               S, NH, HD, to_stream(stream));
    }, py::arg("x"), py::arg("cos_table"), py::arg("sin_table"),
       py::arg("S"), py::arg("NH"), py::arg("HD"), py::arg("stream") = 0);

    m.def("ada_layer_norm_fp8",
        [](uintptr_t x_bf16, uintptr_t scale_bf16, uintptr_t shift_bf16,
           uintptr_t out_fp8, uintptr_t act_scale,
           int seq_len, int dim, float eps, uintptr_t stream) {
            flash_rt::quantize::ada_layer_norm_fp8(
                to_ptr(x_bf16), to_ptr(scale_bf16), to_ptr(shift_bf16),
                to_ptr(out_fp8),
                reinterpret_cast<const float*>(act_scale),
                seq_len, dim, eps, to_stream(stream));
        },
        py::arg("x_bf16"), py::arg("scale_bf16"), py::arg("shift_bf16"),
        py::arg("out_fp8"), py::arg("act_scale"),
        py::arg("seq_len"), py::arg("dim"),
        py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("embedding_lookup_bf16",
        [](uintptr_t token_ids, uintptr_t embed, uintptr_t out,
           int rows, int hidden, uintptr_t stream) {
            flash_rt::kernels::embedding_lookup_bf16(
                reinterpret_cast<const int64_t*>(token_ids),
                reinterpret_cast<const __nv_bfloat16*>(embed),
                reinterpret_cast<__nv_bfloat16*>(out),
                rows, hidden, to_stream(stream));
        },
        py::arg("token_ids"), py::arg("embed"), py::arg("out"),
        py::arg("rows"), py::arg("hidden"), py::arg("stream") = 0);

    m.def("nvfp4_skinny_layer_norm", [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
                                       uintptr_t out_sf, uintptr_t out_gs, uintptr_t out_bf16, int rows, int dim,
                                       float eps, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::layer_norm_fp4(
            typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(scale), typed_ptr<__nv_bfloat16>(shift),
            typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf), typed_ptr<float>(out_gs),
            typed_ptr<__nv_bfloat16>(out_bf16), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"), py::arg("out_sf"), py::arg("out_gs"),
       py::arg("out_bf16"), py::arg("rows"), py::arg("dim"), py::arg("eps"), py::arg("pdl") = true,
       py::arg("stream") = 0);

    m.def("nvfp4_skinny_partials_attention", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                               uintptr_t bias, int n_proj, uintptr_t k_ext, uintptr_t v_ext,
                                               int kv_ld, int kv_seq, bool kv_static, uintptr_t out, int rows,
                                               int heads, int hd, float scale, bool pdl, uintptr_t stream,
                                               uintptr_t out4, uintptr_t out_sf) {
        return flash_rt::nvfp4_skinny::partials_attention(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), n_proj, typed_ptr<__nv_bfloat16>(k_ext), typed_ptr<__nv_bfloat16>(v_ext),
            kv_ld, kv_seq, kv_static, typed_ptr<__nv_bfloat16>(out), rows, heads, hd, scale, pdl, to_stream(stream),
            typed_ptr<uint8_t>(out4), typed_ptr<uint8_t>(out_sf));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"), py::arg("n_proj"),
       py::arg("k_ext"), py::arg("v_ext"), py::arg("kv_ld"), py::arg("kv_seq"), py::arg("kv_static"), py::arg("out"),
       py::arg("rows"), py::arg("heads"), py::arg("hd"), py::arg("scale"), py::arg("pdl") = true,
       py::arg("stream") = 0, py::arg("out4") = 0, py::arg("out_sf") = 0);

    m.def("nvfp4_skinny_partials_attention_batched",
          [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs, uintptr_t bias, int n_proj,
             uintptr_t k_ext, uintptr_t v_ext, int kv_ld, int kv_rows, uintptr_t kv_used, bool kv_static,
             uintptr_t out, int batch, int rows, int heads, int hd, float scale, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::partials_attention_batched(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), n_proj, typed_ptr<__nv_bfloat16>(k_ext), typed_ptr<__nv_bfloat16>(v_ext),
            kv_ld, kv_rows, typed_ptr<int>(kv_used), kv_static, typed_ptr<__nv_bfloat16>(out), batch, rows, heads,
            hd, scale, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"), py::arg("n_proj"),
       py::arg("k_ext"), py::arg("v_ext"), py::arg("kv_ld"), py::arg("kv_rows"), py::arg("kv_used"),
       py::arg("kv_static"), py::arg("out"), py::arg("batch"), py::arg("rows"), py::arg("heads"), py::arg("hd"),
       py::arg("scale"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("nvfp4_skinny_sum_bias_residual_norm", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                                   uintptr_t bias, uintptr_t residual, uintptr_t scale,
                                                   uintptr_t shift, uintptr_t out, uintptr_t out_sf,
                                                   uintptr_t out_gs, uintptr_t out_bf16, int rows, int dim,
                                                   float eps, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::sum_bias_residual_norm(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(residual), typed_ptr<__nv_bfloat16>(scale),
            typed_ptr<__nv_bfloat16>(shift), typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
            typed_ptr<float>(out_gs), typed_ptr<__nv_bfloat16>(out_bf16), rows, dim, eps, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"),
       py::arg("residual"), py::arg("scale"), py::arg("shift"), py::arg("out"), py::arg("out_sf"),
       py::arg("out_gs"), py::arg("out_bf16"), py::arg("rows"), py::arg("dim"), py::arg("eps"),
       py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("nvfp4_skinny_sum_bias_gelu", [](uintptr_t partials, int splits, uintptr_t a_gs, uintptr_t w_gs,
                                          uintptr_t bias, uintptr_t out, uintptr_t out_sf, uintptr_t out_gs,
                                          int rows, int n, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::sum_bias_gelu_fp4(
            typed_ptr<float>(partials), splits, typed_ptr<float>(a_gs), typed_ptr<float>(w_gs),
            typed_ptr<__nv_bfloat16>(bias), typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
            typed_ptr<float>(out_gs), rows, n, pdl, to_stream(stream));
    }, py::arg("partials"), py::arg("splits"), py::arg("a_gs"), py::arg("w_gs"), py::arg("bias"), py::arg("out"),
       py::arg("out_sf"), py::arg("out_gs"), py::arg("rows"), py::arg("n"), py::arg("pdl") = true,
       py::arg("stream") = 0);

    m.def("fp8_residual_norm_quant", [](uintptr_t x, uintptr_t delta, uintptr_t delta_bias, uintptr_t delta2,
                                       uintptr_t x_copy, uintptr_t weight, uintptr_t bias, int mode, float eps,
                                       uintptr_t out_fp8, uintptr_t scale, uintptr_t out_f16, int rows, int dim,
                                       uintptr_t stream) {
        return flash_rt::fp8_prefill::residual_norm_quant(
            typed_ptr<__half>(x), typed_ptr<__half>(delta), typed_ptr<__half>(delta_bias), typed_ptr<__half>(delta2),
            typed_ptr<__half>(x_copy), typed_ptr<__half>(weight), typed_ptr<__half>(bias), mode, eps,
            typed_ptr<__nv_fp8_e4m3>(out_fp8), typed_ptr<float>(scale), typed_ptr<__half>(out_f16), rows, dim,
            to_stream(stream));
    }, py::arg("x"), py::arg("delta"), py::arg("delta_bias"), py::arg("delta2"), py::arg("x_copy"),
       py::arg("weight"), py::arg("bias"), py::arg("mode"), py::arg("eps"), py::arg("out_fp8"), py::arg("scale"),
       py::arg("out_f16"), py::arg("rows"), py::arg("dim"), py::arg("stream") = 0);

    m.def("fp8_bias_gelu_quant", [](uintptr_t x, int ld, uintptr_t bias, uintptr_t out, uintptr_t scale, int rows,
                                   int n, uintptr_t stream) {
        return flash_rt::fp8_prefill::bias_gelu_quant(typed_ptr<__half>(x), ld, typed_ptr<__half>(bias),
                                                      typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<float>(scale), rows,
                                                      n, to_stream(stream));
    }, py::arg("x"), py::arg("ld"), py::arg("bias"), py::arg("out"), py::arg("scale"), py::arg("rows"),
       py::arg("n"), py::arg("stream") = 0);

    m.def("fp8_qkv_split", [](uintptr_t q_in, uintptr_t k_in, uintptr_t v_in, int ld, uintptr_t q_bias,
                             uintptr_t k_bias, uintptr_t v_bias, float k_mul, float v_mul, uintptr_t q_norm,
                             uintptr_t k_norm, float eps, uintptr_t cos, uintptr_t sin, uintptr_t q_out,
                             uintptr_t k_out, uintptr_t v_out, bool out_bf16, int S, int n_q, int n_k, int hd,
                             uintptr_t stream) {
        return flash_rt::fp8_prefill::qkv_split(
            typed_ptr<__half>(q_in), typed_ptr<__half>(k_in), typed_ptr<__half>(v_in), ld, typed_ptr<__half>(q_bias),
            typed_ptr<__half>(k_bias), typed_ptr<__half>(v_bias), k_mul, v_mul, typed_ptr<__half>(q_norm),
            typed_ptr<__half>(k_norm), eps, typed_ptr<__half>(cos), typed_ptr<__half>(sin),
            reinterpret_cast<void*>(q_out), reinterpret_cast<void*>(k_out), reinterpret_cast<void*>(v_out), out_bf16,
            S, n_q, n_k, hd, to_stream(stream));
    }, py::arg("q_in"), py::arg("k_in"), py::arg("v_in"), py::arg("ld"), py::arg("q_bias"), py::arg("k_bias"),
       py::arg("v_bias"), py::arg("k_mul"), py::arg("v_mul"), py::arg("q_norm"), py::arg("k_norm"), py::arg("eps"),
       py::arg("cos"), py::arg("sin"), py::arg("q_out"), py::arg("k_out"), py::arg("v_out"), py::arg("out_bf16"),
       py::arg("S"), py::arg("n_q"), py::arg("n_k"), py::arg("hd"), py::arg("stream") = 0);
}
