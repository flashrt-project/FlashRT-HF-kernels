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
#include "kernels/embedding_lookup_bf16.cuh"
#include "kernels/kernels.h"
#include "kernels/fusion.cuh"
#include "context.h"
#include "gemm/gemm_runner.h"
#include "gemm/fp4/nvfp4_skinny_gemm_sm120.cuh"
#include "gemm/fp4/cutlass_nvfp4_gemm_bias_res_sm120.cuh"
#include "kernels/nvfp4_prefill_sm120.cuh"
#include "quantize/nvfp4_sf_reshape_sm120.cuh"
#include "kernels/act_bf16.cuh"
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
    py::class_<FvkContext>(m, "FvkContext")
        .def(py::init<>())
        .def_property_readonly("handle_ptr", [](const FvkContext& ctx) {
            return reinterpret_cast<uintptr_t>(ctx.cublas_handle);
        });

    // ── GemmRunner ──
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

    m.def("embedding_lookup_merge_bf16",
        [](uintptr_t token_ids, uintptr_t img_index, uintptr_t embed, uintptr_t img,
           uintptr_t out, int rows, int hidden, float scale, uintptr_t stream) {
            flash_rt::kernels::embedding_lookup_merge_bf16(
                reinterpret_cast<const int64_t*>(token_ids),
                reinterpret_cast<const int*>(img_index),
                reinterpret_cast<const __nv_bfloat16*>(embed),
                reinterpret_cast<const __nv_bfloat16*>(img),
                reinterpret_cast<__nv_bfloat16*>(out),
                rows, hidden, scale, to_stream(stream));
        },
        py::arg("token_ids"), py::arg("img_index"), py::arg("embed"), py::arg("img"),
        py::arg("out"), py::arg("rows"), py::arg("hidden"), py::arg("scale"),
        py::arg("stream") = 0,
        "Prefix embedding with a multimodal merge. Row r takes img[img_index[r]] when "
        "img_index[r] >= 0 (a host-computed -1 marks a text row) and "
        "bf16(embed[token_ids[r]] * scale) otherwise.");

    m.def("fp8_kn_available", &GemmRunner::fp8_kn_available);

    py::class_<GemmRunner>(m, "GemmRunner")
        .def(py::init<>())
        .def("bf16_gemm", [](GemmRunner& self,
                              uintptr_t A, uintptr_t B, uintptr_t D,
                              int M, int N, int K,
                              float alpha, float beta,
                              int warmup, int iters) {
            return self.bf16_gemm(to_ptr(A), to_ptr(B), to_ptr(D),
                                  M, N, K, alpha, beta, warmup, iters);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f,
           py::arg("warmup") = 3, py::arg("iters") = 100)
        .def("fp8_gemm", [](GemmRunner& self,
                             uintptr_t A, uintptr_t B, uintptr_t D,
                             int M, int N, int K,
                             float scale_a, float scale_b,
                             int warmup, int iters) {
            return self.fp8_gemm(to_ptr(A), to_ptr(B), to_ptr(D),
                                 M, N, K, scale_a, scale_b, warmup, iters);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("scale_a") = 1.0f, py::arg("scale_b") = 1.0f,
           py::arg("warmup") = 3, py::arg("iters") = 100)
#ifdef ENABLE_NVFP4
        .def("fp4_gemm", [](GemmRunner& self,
                             uintptr_t A, uintptr_t SFA,
                             uintptr_t B, uintptr_t SFB,
                             uintptr_t D,
                             int M, int N, int K,
                             int warmup, int iters) {
            return self.fp4_gemm(to_ptr(A), to_ptr(SFA),
                                 to_ptr(B), to_ptr(SFB),
                                 to_ptr(D), M, N, K, warmup, iters);
        }, py::arg("A"), py::arg("SFA"),
           py::arg("B"), py::arg("SFB"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("warmup") = 3, py::arg("iters") = 100)
#endif
        // Inference methods (stream-based, CUDA Graph compatible)
        .def("fp16_nn", [](GemmRunner& self,
                            uintptr_t A, uintptr_t B, uintptr_t D,
                            int M, int N, int K, uintptr_t stream) {
            self.fp16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("fp16_nn_bias", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                 int M, int N, int K, uintptr_t stream) {
            self.fp16_nn_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn", [](GemmRunner& self,
                            uintptr_t A, uintptr_t B, uintptr_t D,
                            int M, int N, int K, uintptr_t stream) {
            self.bf16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_unsplit", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_unsplit(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_selected", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, int ldb, int ldd, int select_rows,
                                     uintptr_t stream) {
            self.bf16_nn_selected(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, ldb, ldd, select_rows,
                                  to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("bf16_nn_matched", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K, int ldb, int ldd, int select_rows,
                                    uintptr_t stream) {
            self.bf16_nn_matched(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, ldb, ldd, select_rows,
                                 to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("bf16_nn_match", [](GemmRunner& self, int M, int N, int K, int ldb, int ldd, int select_rows) {
            const GemmRunner::MatchReport r = self.bf16_nn_match(M, N, K, ldb, ldd, select_rows);
            auto config = [](const GemmRunner::AlgoConfig& c) {
                py::dict d;
                d["id"] = c.id; d["tile"] = c.tile; d["stages"] = c.stages; d["split_k"] = c.split_k;
                d["reduction"] = c.reduction; d["swizzle"] = c.swizzle; d["custom"] = c.custom;
                return d;
            };
            py::dict report;
            report["candidates"] = r.candidates;
            report["equal"] = r.equal;
            report["selected_us"] = r.selected_us;
            report["matched_us"] = r.matched_us;
            report["selected"] = config(r.selected);
            report["matched"] = config(r.matched);
            return report;
        }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"))
        .def("bf16_nn_selected_config", [](GemmRunner& self, int M, int N, int K, int ldb, int ldd,
                                            int select_rows) {
            const GemmRunner::AlgoConfig c = self.bf16_nn_selected_config(M, N, K, ldb, ldd, select_rows);
            py::dict config;
            config["id"] = c.id;
            config["tile"] = c.tile;
            config["stages"] = c.stages;
            config["split_k"] = c.split_k;
            config["reduction"] = c.reduction;
            config["swizzle"] = c.swizzle;
            config["custom"] = c.custom;
            config["cluster"] = c.cluster;
            return config;
        }, py::arg("M"), py::arg("N"), py::arg("K"), py::arg("ldb"), py::arg("ldd"), py::arg("select_rows"))
        .def("bf16_nn_unsplit_config", [](GemmRunner& self, int M, int N, int K) {
            const GemmRunner::AlgoConfig c = self.bf16_nn_unsplit_config(M, N, K);
            py::dict config;
            config["id"] = c.id;
            config["tile"] = c.tile;
            config["stages"] = c.stages;
            config["split_k"] = c.split_k;
            config["reduction"] = c.reduction;
            config["swizzle"] = c.swizzle;
            config["custom"] = c.custom;
            config["cluster"] = c.cluster;
            return config;
        }, py::arg("M"), py::arg("N"), py::arg("K"))
        // The cached products on M rows with the algorithm the plain entry
        // runs for select_rows rows (gemm_runner.h).
        .def("fp16_nn_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                              int M, int N, int K, int select_rows, uintptr_t stream) {
            self.fp16_nn_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("select_rows"), py::arg("stream") = 0)
        .def("bf16_nn_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                              int M, int N, int K, int select_rows, uintptr_t stream) {
            self.bf16_nn_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_nt_dev_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                 int select_rows, uintptr_t stream) {
            self.fp8_nt_dev_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                               reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                               select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_descale_fp16_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                       int M, int N, int K, uintptr_t act_descale, uintptr_t w_descale,
                                       int select_rows, uintptr_t stream) {
            self.fp8_descale_fp16_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                     reinterpret_cast<float*>(act_descale), reinterpret_cast<float*>(w_descale),
                                     select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("act_descale"), py::arg("w_descale"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_nn_dev_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                 int select_rows, uintptr_t stream) {
            self.fp8_nn_dev_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                               reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                               select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("fp8_nt_dev_fp16_at", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                      int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                      int select_rows, uintptr_t stream) {
            self.fp8_nt_dev_fp16_at(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                    reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                                    select_rows, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("select_rows"), py::arg("stream") = 0)
        .def("at_config", [](GemmRunner& self, const std::string& kind, int M, int N, int K, int select_rows) {
            static const std::map<std::string, int> kinds{
                {"fp16_nn", GemmRunner::AT_FP16_NN}, {"bf16_nn", GemmRunner::AT_BF16_NN},
                {"fp8_nt_dev", GemmRunner::AT_FP8_NT_DEV}, {"fp8_descale_fp16", GemmRunner::AT_FP8_DESCALE_FP16},
                {"fp8_nt_dev_fp16", GemmRunner::AT_FP8_NT_DEV_FP16},
                {"fp8_nn_dev", GemmRunner::AT_FP8_NN_DEV}};
            const auto k = kinds.find(kind);
            if (k == kinds.end()) throw std::invalid_argument("at_config: unknown kind " + kind);
            const GemmRunner::AlgoConfig c = self.at_config(k->second, M, N, K, select_rows);
            py::dict config;
            config["id"] = c.id;
            config["tile"] = c.tile;
            config["stages"] = c.stages;
            config["split_k"] = c.split_k;
            config["reduction"] = c.reduction;
            config["swizzle"] = c.swizzle;
            config["custom"] = c.custom;
            config["cluster"] = c.cluster;
            return config;
        }, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("select_rows"))
        .def("at_runs", [](GemmRunner& self, const std::string& kind, int M, int N, int K, int select_rows) {
            static const std::map<std::string, int> kinds{
                {"fp16_nn", GemmRunner::AT_FP16_NN}, {"bf16_nn", GemmRunner::AT_BF16_NN},
                {"fp8_nt_dev", GemmRunner::AT_FP8_NT_DEV}, {"fp8_descale_fp16", GemmRunner::AT_FP8_DESCALE_FP16},
                {"fp8_nt_dev_fp16", GemmRunner::AT_FP8_NT_DEV_FP16},
                {"fp8_nn_dev", GemmRunner::AT_FP8_NN_DEV}};
            const auto k = kinds.find(kind);
            if (k == kinds.end()) throw std::invalid_argument("at_runs: unknown kind " + kind);
            return self.at_runs(k->second, M, N, K, select_rows);
        }, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("select_rows"))
        .def("at_match", [](GemmRunner& self, const std::string& kind, int M, int N, int K, int select_rows) {
            static const std::map<std::string, int> kinds{
                {"fp16_nn", GemmRunner::AT_FP16_NN}, {"bf16_nn", GemmRunner::AT_BF16_NN},
                {"fp8_nt_dev", GemmRunner::AT_FP8_NT_DEV}, {"fp8_descale_fp16", GemmRunner::AT_FP8_DESCALE_FP16},
                {"fp8_nt_dev_fp16", GemmRunner::AT_FP8_NT_DEV_FP16},
                {"fp8_nn_dev", GemmRunner::AT_FP8_NN_DEV}};
            const auto k = kinds.find(kind);
            if (k == kinds.end()) throw std::invalid_argument("at_match: unknown kind " + kind);
            const GemmRunner::MatchReport r = self.at_match(k->second, M, N, K, select_rows);
            auto config = [](const GemmRunner::AlgoConfig& c) {
                py::dict d;
                d["id"] = c.id; d["tile"] = c.tile; d["stages"] = c.stages; d["split_k"] = c.split_k;
                d["reduction"] = c.reduction; d["swizzle"] = c.swizzle; d["custom"] = c.custom;
                return d;
            };
            py::dict report;
            report["candidates"] = r.candidates;
            report["equal"] = r.equal;
            report["selected_us"] = r.selected_us;
            report["matched_us"] = r.matched_us;
            report["selected"] = config(r.selected);
            report["matched"] = config(r.matched);
            return report;
        }, py::arg("kind"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("select_rows"))
        .def("bf16_nn_bias_f32", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     uintptr_t bias, int M, int N, int K,
                                     uintptr_t stream) {
            self.bf16_nn_bias_f32(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                  M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_fp32", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_fp32(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_res", [](GemmRunner& self,
                                uintptr_t A, uintptr_t B, uintptr_t D,
                                int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_res(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_bias", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                               M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_run", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_run(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
           "D = A(M,K) @ B(N,K)^T, no bias epilogue. Same B layout as bf16_nt_bias.")
        .def("bf16_nt_bias", [](GemmRunner& self,
                                 uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                 int M, int N, int K, uintptr_t stream) {
            self.bf16_nt_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                               M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0,
           "D(M,N) = A(M,K) @ B(N,K)^T + bias(N), B being an nn.Linear weight as "
           "stored. Same B layout as bf16_run, with the bias fused into the epilogue.")
        .def("bf16_nn_bias_gelu", [](GemmRunner& self,
                                      uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                      int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_bias_gelu(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                    M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("bf16_nn_bias_res", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                     int M, int N, int K, uintptr_t stream) {
            self.bf16_nn_bias_res(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                   M, N, K, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("fp8_run_dev", [](GemmRunner& self,
                                uintptr_t A, uintptr_t B, uintptr_t D,
                                int M, int N, int K,
                                uintptr_t d_scale_a, uintptr_t d_scale_b,
                                uintptr_t stream) {
            self.fp8_run_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                              reinterpret_cast<float*>(d_scale_a),
                              reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        .def("fp8_nn_dev", [](GemmRunner& self,
                               uintptr_t A, uintptr_t B, uintptr_t D,
                               int M, int N, int K,
                               uintptr_t d_scale_a, uintptr_t d_scale_b,
                               uintptr_t stream) {
            self.fp8_nn_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                             reinterpret_cast<float*>(d_scale_a),
                             reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        .def("fp8_nt_dev", [](GemmRunner& self,
                               uintptr_t A, uintptr_t B, uintptr_t D,
                               int M, int N, int K,
                               uintptr_t d_scale_a, uintptr_t d_scale_b,
                               uintptr_t stream) {
            self.fp8_nt_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                             reinterpret_cast<float*>(d_scale_a),
                             reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        // FP8 no-transpose with FP16 output (row-major, device scale ptrs)
        .def("fp8_nn_dev_fp16", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D,
                                    int M, int N, int K,
                                    uintptr_t d_scale_a, uintptr_t d_scale_b,
                                    uintptr_t stream) {
            self.fp8_nn_dev_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                 reinterpret_cast<float*>(d_scale_a),
                                 reinterpret_cast<float*>(d_scale_b), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        // FP8 with device descale → FP16 (GemmRunner handle, matching pi05)
        .def("fp8_nt_dev_fp16", [](GemmRunner& self, uintptr_t A, uintptr_t B, uintptr_t D,
                                   int M, int N, int K, uintptr_t d_scale_a, uintptr_t d_scale_b,
                                   uintptr_t stream) {
            self.fp8_nt_dev_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                 reinterpret_cast<float*>(d_scale_a), reinterpret_cast<float*>(d_scale_b),
                                 to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("stream") = 0)
        .def("fp8_descale_fp16", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K,
                                     uintptr_t act_descale, uintptr_t w_descale, uintptr_t stream) {
            self.fp8_descale_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                   reinterpret_cast<float*>(act_descale),
                                   reinterpret_cast<float*>(w_descale), to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("act_descale"), py::arg("w_descale"), py::arg("stream") = 0)
        // FP8 GEMM with epilogues (matches pi05 cublaslt_fp8.cuh)
        .def("fp8_nn_bias", [](GemmRunner& self,
                                uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                              M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        .def("fp8_nn_bias_bf16", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                     int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_bias_bf16(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                   M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        .def("fp8_nn_bias_res", [](GemmRunner& self,
                                    uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                    int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_bias_res(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                  M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        .def("fp8_nn_gelu_bias", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D, uintptr_t bias,
                                     int M, int N, int K, float alpha, uintptr_t stream) {
            self.fp8_nn_gelu_bias(to_ptr(A), to_ptr(B), to_ptr(D), to_ptr(bias),
                                   M, N, K, alpha, to_stream(stream));
        }, py::arg("A"), py::arg("B"), py::arg("D"), py::arg("bias"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha") = 1.0f, py::arg("stream") = 0)
        // Autotune
        .def("autotune_bf16_nn", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, int num_algos) {
            self.autotune_bf16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_algos") = 16)
        .def("autotune_fp16_nn", [](GemmRunner& self,
                                     uintptr_t A, uintptr_t B, uintptr_t D,
                                     int M, int N, int K, int num_algos) {
            self.autotune_fp16_nn(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K, num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_algos") = 16)
        .def("autotune_fp8_nn_dev", [](GemmRunner& self,
                                        uintptr_t A, uintptr_t B, uintptr_t D,
                                        int M, int N, int K,
                                        uintptr_t d_scale_a, uintptr_t d_scale_b,
                                        int num_algos) {
            self.autotune_fp8_nn_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                      reinterpret_cast<float*>(d_scale_a),
                                      reinterpret_cast<float*>(d_scale_b), num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("num_algos") = 16)
        .def("autotune_fp8_nt_dev", [](GemmRunner& self,
                                        uintptr_t A, uintptr_t B, uintptr_t D,
                                        int M, int N, int K,
                                        uintptr_t d_scale_a, uintptr_t d_scale_b,
                                        int num_algos) {
            self.autotune_fp8_nt_dev(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                      reinterpret_cast<float*>(d_scale_a),
                                      reinterpret_cast<float*>(d_scale_b), num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("num_algos") = 16)
        .def("autotune_fp8_nn_dev_fp16", [](GemmRunner& self,
                                             uintptr_t A, uintptr_t B, uintptr_t D,
                                             int M, int N, int K,
                                             uintptr_t d_scale_a, uintptr_t d_scale_b,
                                             int num_algos) {
            self.autotune_fp8_nn_dev_fp16(to_ptr(A), to_ptr(B), to_ptr(D), M, N, K,
                                           reinterpret_cast<float*>(d_scale_a),
                                           reinterpret_cast<float*>(d_scale_b), num_algos);
        }, py::arg("A"), py::arg("B"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"),
           py::arg("d_scale_a"), py::arg("d_scale_b"), py::arg("num_algos") = 16)
#ifdef ENABLE_NVFP4
        .def("fp4_nn_dev", [](GemmRunner& self,
                               uintptr_t A_fp4, uintptr_t SFA,
                               uintptr_t B_fp4, uintptr_t SFB,
                               uintptr_t D,
                               int M, int N, int K, uintptr_t stream) {
            self.fp4_nn_dev(to_ptr(A_fp4), to_ptr(SFA),
                             to_ptr(B_fp4), to_ptr(SFB),
                             to_ptr(D), M, N, K, to_stream(stream));
        }, py::arg("A_fp4"), py::arg("SFA"),
           py::arg("B_fp4"), py::arg("SFB"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("stream") = 0)
        .def("autotune_fp4_nn_dev", [](GemmRunner& self,
                                        uintptr_t A_fp4, uintptr_t SFA,
                                        uintptr_t B_fp4, uintptr_t SFB,
                                        uintptr_t D,
                                        int M, int N, int K, int num_algos) {
            self.autotune_fp4_nn_dev(to_ptr(A_fp4), to_ptr(SFA),
                                      to_ptr(B_fp4), to_ptr(SFB),
                                      to_ptr(D), M, N, K, num_algos);
        }, py::arg("A_fp4"), py::arg("SFA"),
           py::arg("B_fp4"), py::arg("SFB"), py::arg("D"),
           py::arg("M"), py::arg("N"), py::arg("K"), py::arg("num_algos") = 16)
#endif
    ;

    m.def("rms_norm", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                          int seq_len, int dim, float eps, uintptr_t stream) {
        rms_norm(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                 typed_ptr<__nv_bfloat16>(out), seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("layer_norm", [](uintptr_t x, uintptr_t weight, uintptr_t bias,
                            uintptr_t out, int seq_len, int dim, float eps, uintptr_t stream) {
        layer_norm(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                   typed_ptr<__nv_bfloat16>(bias), typed_ptr<__nv_bfloat16>(out),
                   seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("ada_rms_norm_style", [](uintptr_t x, uintptr_t weight, uintptr_t style,
                                    uintptr_t out, uintptr_t gate_out,
                                    int seq_len, int dim, float eps, uintptr_t stream) {
        ada_rms_norm_style(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                           typed_ptr<__nv_bfloat16>(style),
                           typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(gate_out),
                           seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("rms_norm_fp8", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                              int seq_len, int dim, float eps,
                              uintptr_t d_scale, uintptr_t stream) {
        rms_norm_fp8(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                     typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, eps,
                     reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("residual_add_rms_norm_fp8", [](uintptr_t residual, uintptr_t x,
                                           uintptr_t weight, uintptr_t out,
                                           int seq_len, int dim, float eps,
                                           uintptr_t d_scale, uintptr_t stream) {
        residual_add_rms_norm_fp8(typed_ptr<__nv_bfloat16>(residual),
                                   typed_ptr<__nv_bfloat16>(x),
                                   typed_ptr<__nv_bfloat16>(weight),
                                   typed_ptr<__nv_fp8_e4m3>(out),
                                   seq_len, dim, eps,
                                   reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("gate_geglu", [](uintptr_t gate, uintptr_t up, uintptr_t out, int n, uintptr_t stream) {
        gate_geglu(typed_ptr<__nv_bfloat16>(gate), typed_ptr<__nv_bfloat16>(up),
                      typed_ptr<__nv_bfloat16>(out), n, to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("gelu_inplace", [](uintptr_t x, int n, uintptr_t stream) {
        gelu_inplace(typed_ptr<__nv_bfloat16>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("gate_geglu_merged", [](uintptr_t merged, uintptr_t out,
                                   int seq, int half_dim, uintptr_t stream) {
        gate_geglu_merged(typed_ptr<__nv_bfloat16>(merged),
                              typed_ptr<__nv_bfloat16>(out), seq, half_dim, to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("seq"), py::arg("half_dim"), py::arg("stream") = 0);

    m.def("gate_geglu_merged_fp8", [](uintptr_t merged, uintptr_t out,
                                       int seq, int half_dim,
                                       uintptr_t d_scale, uintptr_t stream) {
        gate_geglu_merged_fp8(typed_ptr<__nv_bfloat16>(merged),
                                  typed_ptr<__nv_fp8_e4m3>(out), seq, half_dim,
                                  reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("merged"), py::arg("out"), py::arg("seq"), py::arg("half_dim"),
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("gate_mul_residual", [](uintptr_t residual, uintptr_t x, uintptr_t gate, int n, uintptr_t stream) {
        gate_mul_residual(typed_ptr<__nv_bfloat16>(residual),
                          typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(gate), n, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("gate"), py::arg("n"), py::arg("stream") = 0);

    m.def("bias_residual", [](uintptr_t residual, uintptr_t x, uintptr_t bias,
                               int seq_len, int dim, uintptr_t stream) {
        bias_residual(typed_ptr<__nv_bfloat16>(residual),
                      typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(bias),
                      seq_len, dim, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("bias"),
       py::arg("seq_len"), py::arg("dim"), py::arg("stream") = 0);

    m.def("residual_add", [](uintptr_t residual, uintptr_t x, int n,
                             uintptr_t stream, bool include_tail) {
        residual_add(typed_ptr<__nv_bfloat16>(residual),
                     typed_ptr<__nv_bfloat16>(x), n, to_stream(stream),
                     include_tail);
    }, py::arg("residual"), py::arg("x"), py::arg("n"), py::arg("stream") = 0,
       py::arg("include_tail") = false);

    m.def("quantize_fp8_static", [](uintptr_t input, uintptr_t output,
                                     uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_static(typed_ptr<__nv_bfloat16>(input),
                            typed_ptr<__nv_fp8_e4m3>(output),
                            reinterpret_cast<const float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("quantize_fp8_device", [](uintptr_t input, uintptr_t output,
                                     uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_device(typed_ptr<__nv_bfloat16>(input),
                            typed_ptr<__nv_fp8_e4m3>(output),
                            reinterpret_cast<float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("fp8_accumulate_scale_max", [](uintptr_t src_scale,
                                         uintptr_t dst_scale,
                                         uintptr_t stream) {
        fp8_accumulate_scale_max(reinterpret_cast<const float*>(src_scale),
                                 reinterpret_cast<float*>(dst_scale),
                                 to_stream(stream));
    }, py::arg("src_scale"), py::arg("dst_scale"), py::arg("stream") = 0);

    m.def("layer_norm_fp16", [](uintptr_t x, uintptr_t weight, uintptr_t bias,
                                 uintptr_t out, int seq_len, int dim, float eps, uintptr_t stream) {
        layer_norm_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
                         reinterpret_cast<const __half*>(bias), reinterpret_cast<__half*>(out),
                         seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("residual_add_fp16", [](uintptr_t residual, uintptr_t x, int n, uintptr_t stream) {
        residual_add_fp16(reinterpret_cast<__half*>(residual), reinterpret_cast<const __half*>(x),
                           n, to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("gelu_inplace_fp16", [](uintptr_t x, int n, uintptr_t stream) {
        gelu_inplace_fp16(reinterpret_cast<__half*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("silu_mul_split_fp8_fp16", [](uintptr_t gate, uintptr_t up, uintptr_t out,
                                         int n, uintptr_t d_scale, uintptr_t stream) {
        silu_mul_split_fp8_fp16(reinterpret_cast<const __half*>(gate),
                                 reinterpret_cast<const __half*>(up),
                                 typed_ptr<__nv_fp8_e4m3>(out), n,
                                 reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("gate"), py::arg("up"), py::arg("out"),
       py::arg("n"), py::arg("d_scale"), py::arg("stream") = 0);

    m.def("quantize_fp8_static_fp16", [](uintptr_t input, uintptr_t output,
                                          uintptr_t d_scale, int n, uintptr_t stream) {
        quantize_fp8_static_fp16(reinterpret_cast<const __half*>(input),
                                  typed_ptr<__nv_fp8_e4m3>(output),
                                  reinterpret_cast<const float*>(d_scale), n, to_stream(stream));
    }, py::arg("input"), py::arg("output"), py::arg("d_scale"), py::arg("n"), py::arg("stream") = 0);

    m.def("gpu_copy", [](uintptr_t dst, uintptr_t src, int nbytes, uintptr_t stream) {
        extern void gpu_copy_async(void*, const void*, size_t, cudaStream_t);
        gpu_copy_async(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src),
                        nbytes, to_stream(stream));
    }, py::arg("dst"), py::arg("src"), py::arg("nbytes"), py::arg("stream") = 0);

    m.def("concat2_bf16", [](uintptr_t a, uintptr_t b, uintptr_t out,
                             int rows, int cols_a, int cols_b,
                             uintptr_t stream) {
        concat2_bf16(
            reinterpret_cast<const __nv_bfloat16*>(a),
            reinterpret_cast<const __nv_bfloat16*>(b),
            reinterpret_cast<__nv_bfloat16*>(out),
            rows, cols_a, cols_b, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("out"),
       py::arg("rows"), py::arg("cols_a"), py::arg("cols_b"),
       py::arg("stream") = 0);

    m.def("gpu_fill_neginf_fp16", [](uintptr_t dst, int n, uintptr_t stream) {
        extern void gpu_fill_neginf_fp16(__half*, int, cudaStream_t);
        gpu_fill_neginf_fp16(reinterpret_cast<__half*>(dst), n, to_stream(stream));
    }, py::arg("dst"), py::arg("n"), py::arg("stream") = 0);

    m.def("gpu_strided_copy_fp16", [](uintptr_t src, uintptr_t dst,
                                       int rows, int dst_cols, int src_stride, int col_offset,
                                       uintptr_t stream) {
        extern void gpu_strided_copy_fp16(const __half*, __half*, int, int, int, int, cudaStream_t);
        gpu_strided_copy_fp16(reinterpret_cast<const __half*>(src), reinterpret_cast<__half*>(dst),
                               rows, dst_cols, src_stride, col_offset, to_stream(stream));
    }, py::arg("src"), py::arg("dst"),
       py::arg("rows"), py::arg("dst_cols"), py::arg("src_stride"), py::arg("col_offset"),
       py::arg("stream") = 0);

    m.def("silu_inplace_fp16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void silu_inplace_fp16(__half*, int, cudaStream_t);
        silu_inplace_fp16(reinterpret_cast<__half*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("relu_inplace_bf16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void relu_inplace_bf16(__nv_bfloat16*, int, cudaStream_t);
        relu_inplace_bf16(reinterpret_cast<__nv_bfloat16*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("attention_mha_causal_fp16",
          [](FvkContext& ctx, uintptr_t Q, uintptr_t K, uintptr_t V,
             uintptr_t logits, uintptr_t out,
             int S_q, int S_kv, int NH, int HD,
             float attn_scale, uintptr_t stream) {
        extern void attention_mha_causal_fp16(
            cublasHandle_t, const __half*, const __half*, const __half*,
            __half*, __half*, int, int, int, int, float, cudaStream_t);
        attention_mha_causal_fp16(ctx.cublas_handle,
                                   reinterpret_cast<const __half*>(Q),
                                   reinterpret_cast<const __half*>(K),
                                   reinterpret_cast<const __half*>(V),
                                   reinterpret_cast<__half*>(logits),
                                   reinterpret_cast<__half*>(out),
                                   S_q, S_kv, NH, HD, attn_scale,
                                   to_stream(stream));
    }, py::arg("ctx"), py::arg("Q"), py::arg("K"), py::arg("V"),
       py::arg("logits"), py::arg("out"),
       py::arg("S_q"), py::arg("S_kv"), py::arg("NH"), py::arg("HD"),
       py::arg("attn_scale") = 1.0f, py::arg("stream") = 0);

    m.def("layer_norm_no_affine_bf16",
          [](uintptr_t x, uintptr_t out, int seq_len, int dim, float eps,
             uintptr_t stream) {
        extern void layer_norm_no_affine_bf16(
            const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t);
        layer_norm_no_affine_bf16(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(out),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("out"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("ada_layer_norm_bf16",
          [](uintptr_t x, uintptr_t scale, uintptr_t shift, uintptr_t out,
             int seq_len, int dim, float eps, uintptr_t stream) {
        extern void ada_layer_norm_bf16(
            const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
            __nv_bfloat16*, int, int, float, cudaStream_t);
        ada_layer_norm_bf16(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(scale),
            reinterpret_cast<const __nv_bfloat16*>(shift),
            reinterpret_cast<__nv_bfloat16*>(out),
            seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("scale"), py::arg("shift"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("add_bias_bf16",
          [](uintptr_t x, uintptr_t b, int S, int D, uintptr_t stream) {
        extern void add_bias_bf16(
            __nv_bfloat16*, const __nv_bfloat16*, int, int, cudaStream_t);
        add_bias_bf16(reinterpret_cast<__nv_bfloat16*>(x),
                       reinterpret_cast<const __nv_bfloat16*>(b),
                       S, D, to_stream(stream));
    }, py::arg("x"), py::arg("b"), py::arg("S"), py::arg("D"),
       py::arg("stream") = 0);

    m.def("cast_fp16_to_bf16",
          [](uintptr_t in, uintptr_t out, int n, uintptr_t stream) {
        extern void cast_fp16_to_bf16(
            const __half*, __nv_bfloat16*, int, cudaStream_t);
        cast_fp16_to_bf16(reinterpret_cast<const __half*>(in),
                           reinterpret_cast<__nv_bfloat16*>(out),
                           n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("cast_bf16_to_fp16",
          [](uintptr_t in, uintptr_t out, int n, uintptr_t stream) {
        extern void cast_bf16_to_fp16(
            const __nv_bfloat16*, __half*, int, cudaStream_t);
        cast_bf16_to_fp16(reinterpret_cast<const __nv_bfloat16*>(in),
                           reinterpret_cast<__half*>(out),
                           n, to_stream(stream));
    }, py::arg("in"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);

    m.def("euler_step_bf16_out",
        [](uintptr_t latent, uintptr_t velocity, uintptr_t out,
           float dt, int n, uintptr_t stream) {
            euler_step_bf16_out(typed_ptr<__nv_bfloat16>(latent),
                                typed_ptr<__nv_bfloat16>(velocity),
                                typed_ptr<__nv_bfloat16>(out),
                                dt, n, to_stream(stream));
        },
        py::arg("latent"), py::arg("velocity"), py::arg("out"),
        py::arg("dt"), py::arg("n"), py::arg("stream") = 0);

    m.def("nvfp4_skinny_config_count", []() { return flash_rt::nvfp4_skinny::config_count(); });

    m.def("nvfp4_skinny_config_k_chunk", [](int cfg) { return flash_rt::nvfp4_skinny::config_k_chunk(cfg); },
          py::arg("cfg"));

    m.def("nvfp4_skinny_config_supports", [](int cfg, int N, int K) {
        return flash_rt::nvfp4_skinny::config_supports(cfg, N, K);
    }, py::arg("cfg"), py::arg("N"), py::arg("K"));

    m.def("nvfp4_skinny_gemm", [](uintptr_t A, uintptr_t SFA, uintptr_t W, uintptr_t SFB, uintptr_t partials,
                                 int M, int N, int K, int cfg, bool pdl, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::gemm(to_ptr(A), to_ptr(SFA), to_ptr(W), to_ptr(SFB),
                                            typed_ptr<float>(partials), M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("SFA"), py::arg("W"), py::arg("SFB"), py::arg("partials"), py::arg("M"),
       py::arg("N"), py::arg("K"), py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("nvfp4_skinny_gemm_bf16_act", [](uintptr_t A, uintptr_t a_gs, uintptr_t W, uintptr_t SFB,
                                          uintptr_t partials, int M, int N, int K, int cfg, bool pdl,
                                          uintptr_t stream) {
        return flash_rt::nvfp4_skinny::gemm_bf16_act(typed_ptr<__nv_bfloat16>(A), typed_ptr<float>(a_gs),
                                                     to_ptr(W), to_ptr(SFB), typed_ptr<float>(partials),
                                                     M, N, K, cfg, pdl, to_stream(stream));
    }, py::arg("A"), py::arg("a_gs"), py::arg("W"), py::arg("SFB"), py::arg("partials"), py::arg("M"),
       py::arg("N"), py::arg("K"), py::arg("cfg"), py::arg("pdl") = true, py::arg("stream") = 0);

    m.def("nvfp4_skinny_pack_weight", [](uintptr_t w, uintptr_t sf, uintptr_t w_packed, uintptr_t sf_packed,
                                        int N, int K, uintptr_t stream) {
        return flash_rt::nvfp4_skinny::pack_weight(typed_ptr<uint8_t>(w), typed_ptr<uint8_t>(sf),
                                                  typed_ptr<uint8_t>(w_packed), typed_ptr<uint8_t>(sf_packed),
                                                  N, K, to_stream(stream));
    }, py::arg("w"), py::arg("sf"), py::arg("w_packed"), py::arg("sf_packed"), py::arg("N"), py::arg("K"),
       py::arg("stream") = 0);

    m.def("nvfp4_skinny_quantize_weight", [](uintptr_t w, uintptr_t gs, uintptr_t out, uintptr_t out_sf,
                                            int N, int K, uintptr_t stream, int mse_steps) {
        return flash_rt::nvfp4_skinny::quantize_weight(typed_ptr<__nv_bfloat16>(w), typed_ptr<float>(gs),
                                                      typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
                                                      N, K, mse_steps, to_stream(stream));
    }, py::arg("w"), py::arg("gs"), py::arg("out"), py::arg("out_sf"), py::arg("N"), py::arg("K"),
       py::arg("stream") = 0, py::arg("mse_steps") = 0);

    m.def("nvfp4_gemm_bias_res_bf16out", [](uintptr_t A, uintptr_t B, uintptr_t SFA, uintptr_t SFB, uintptr_t bias,
                                           uintptr_t C, uintptr_t D, int M, int N, int K, uintptr_t alpha,
                                           float beta, int schedule, uintptr_t stream) {
        return flash_rt::gemm::nvfp4_gemm_bias_res_bf16out_sm120(to_ptr(A), to_ptr(B), to_ptr(SFA), to_ptr(SFB),
                                                                to_ptr(bias), to_ptr(C), to_ptr(D), M, N, K,
                                                                typed_ptr<float>(alpha), beta, schedule,
                                                                to_stream(stream));
    }, py::arg("A"), py::arg("B"), py::arg("SFA"), py::arg("SFB"), py::arg("bias"), py::arg("C"), py::arg("D"),
       py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha"), py::arg("beta"), py::arg("schedule") = 0,
       py::arg("stream") = 0);

    m.def("nvfp4_sf_bytes", [](int rows, int cols) { return flash_rt::nvfp4_prefill::sf_bytes(rows, cols); },
          py::arg("rows"), py::arg("cols"));

    m.def("nvfp4_norm_quant", [](uintptr_t x, uintptr_t weight, uintptr_t bias, int mode, float eps, uintptr_t out,
                                uintptr_t out_sf, uintptr_t gs, int rows, int dim, uintptr_t stream,
                                uintptr_t residual, uintptr_t residual_bias) {
        return flash_rt::nvfp4_prefill::norm_quant(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(residual),
                                                   typed_ptr<__nv_bfloat16>(weight), typed_ptr<__nv_bfloat16>(bias),
                                                   mode, eps, typed_ptr<uint8_t>(out), typed_ptr<uint8_t>(out_sf),
                                                   typed_ptr<float>(gs), rows, dim, to_stream(stream),
                                                   typed_ptr<__nv_bfloat16>(residual_bias));
    }, py::arg("x"), py::arg("weight"), py::arg("bias"), py::arg("mode"), py::arg("eps"), py::arg("out"),
       py::arg("out_sf"), py::arg("gs"), py::arg("rows"), py::arg("dim"), py::arg("stream") = 0,
       py::arg("residual") = 0, py::arg("residual_bias") = 0);

    m.def("nvfp4_quant", [](uintptr_t x, int ld, uintptr_t out, uintptr_t out_sf, uintptr_t gs, int rows, int cols,
                           uintptr_t stream) {
        return flash_rt::nvfp4_prefill::quant(typed_ptr<__nv_bfloat16>(x), ld, typed_ptr<uint8_t>(out),
                                              typed_ptr<uint8_t>(out_sf), typed_ptr<float>(gs), rows, cols,
                                              to_stream(stream));
    }, py::arg("x"), py::arg("ld"), py::arg("out"), py::arg("out_sf"), py::arg("gs"), py::arg("rows"),
       py::arg("cols"), py::arg("stream") = 0);

    m.def("nvfp4_sf_linear_to_swizzled",
        [](uintptr_t src_linear, uintptr_t dst_swz,
           int rows, int D, bool is_sfb, uintptr_t stream) {
            return flash_rt::fp4::nvfp4_sf_linear_to_swizzled(
                to_ptr(src_linear), to_ptr(dst_swz),
                rows, D, is_sfb, to_stream(stream));
        },
        py::arg("src_linear"), py::arg("dst_swz"),
        py::arg("rows"), py::arg("D"),
        py::arg("is_sfb") = false, py::arg("stream") = 0);

    m.def("nvfp4_sf_swizzled_bytes",
        &flash_rt::fp4::nvfp4_sf_swizzled_bytes,
        py::arg("rows"), py::arg("D"));

    m.def("ada_rms_norm_style_fp8", [](uintptr_t x, uintptr_t weight, uintptr_t style,
                                        uintptr_t out, uintptr_t gate_out,
                                        int seq_len, int dim, float eps,
                                        uintptr_t d_scale, uintptr_t stream) {
        ada_rms_norm_style_fp8(typed_ptr<__nv_bfloat16>(x), typed_ptr<__nv_bfloat16>(weight),
                               typed_ptr<__nv_bfloat16>(style),
                               typed_ptr<__nv_fp8_e4m3>(out), typed_ptr<__nv_bfloat16>(gate_out),
                               seq_len, dim, eps,
                               reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("style"),
       py::arg("out"), py::arg("gate_out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("rms_norm_fp16", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                               int seq_len, int dim, float eps, uintptr_t stream) {
        rms_norm_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
                       reinterpret_cast<__half*>(out), seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f, py::arg("stream") = 0);

    m.def("relu_inplace_fp16", [](uintptr_t x, int n, uintptr_t stream) {
        extern void relu_inplace_fp16(__half*, int, cudaStream_t);
        relu_inplace_fp16(reinterpret_cast<__half*>(x), n, to_stream(stream));
    }, py::arg("x"), py::arg("n"), py::arg("stream") = 0);

    m.def("rms_norm_fp8_fp16", [](uintptr_t x, uintptr_t weight, uintptr_t out,
                                    int seq_len, int dim, float eps,
                                    uintptr_t d_scale, uintptr_t stream) {
        rms_norm_fp8_fp16(reinterpret_cast<const __half*>(x), reinterpret_cast<const __half*>(weight),
                           typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, eps,
                           reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("ada_layer_norm_fp16", [](uintptr_t x, uintptr_t scale, uintptr_t shift,
                                     uintptr_t out, int seq_len, int dim, float eps, uintptr_t stream) {
        extern void ada_layer_norm_fp16(const __half*, const __half*, const __half*,
                                         __half*, int, int, float, cudaStream_t);
        ada_layer_norm_fp16(reinterpret_cast<const __half*>(x),
                             reinterpret_cast<const __half*>(scale),
                             reinterpret_cast<const __half*>(shift),
                             reinterpret_cast<__half*>(out),
                             seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("scale"), py::arg("shift"),
       py::arg("out"), py::arg("seq_len"), py::arg("dim"),
       py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("layer_norm_no_affine_fp16", [](uintptr_t x, uintptr_t out,
                                           int seq_len, int dim, float eps, uintptr_t stream) {
        extern void layer_norm_no_affine_fp16(const __half*, __half*, int, int, float, cudaStream_t);
        layer_norm_no_affine_fp16(reinterpret_cast<const __half*>(x),
                                   reinterpret_cast<__half*>(out),
                                   seq_len, dim, eps, to_stream(stream));
    }, py::arg("x"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-5f, py::arg("stream") = 0);

    m.def("gpu_repeat_interleave_heads", [](uintptr_t src, uintptr_t dst,
                                             int S, int NH_src, int HD, int repeat, uintptr_t stream) {
        extern void gpu_repeat_interleave_heads(const __half*, __half*, int, int, int, int, cudaStream_t);
        gpu_repeat_interleave_heads(reinterpret_cast<const __half*>(src),
                                     reinterpret_cast<__half*>(dst),
                                     S, NH_src, HD, repeat, to_stream(stream));
    }, py::arg("src"), py::arg("dst"),
       py::arg("S"), py::arg("NH_src"), py::arg("HD"), py::arg("repeat"),
       py::arg("stream") = 0);

    m.def("residual_add_rms_norm_fp8_fp16", [](uintptr_t residual, uintptr_t x,
                                                 uintptr_t weight, uintptr_t out,
                                                 int seq_len, int dim, float eps,
                                                 uintptr_t d_scale, uintptr_t stream) {
        residual_add_rms_norm_fp8_fp16(reinterpret_cast<__half*>(residual),
                                        reinterpret_cast<const __half*>(x),
                                        reinterpret_cast<const __half*>(weight),
                                        typed_ptr<__nv_fp8_e4m3>(out), seq_len, dim, eps,
                                        reinterpret_cast<const float*>(d_scale), to_stream(stream));
    }, py::arg("residual"), py::arg("x"), py::arg("weight"), py::arg("out"),
       py::arg("seq_len"), py::arg("dim"), py::arg("eps") = 1e-6f,
       py::arg("d_scale") = 0, py::arg("stream") = 0);

    m.def("mul_fp16", [](uintptr_t a, uintptr_t b, uintptr_t out,
                         int n, uintptr_t stream) {
        mul_fp16(reinterpret_cast<const __half*>(a),
                 reinterpret_cast<const __half*>(b),
                 reinterpret_cast<__half*>(out), n, to_stream(stream));
    }, py::arg("a"), py::arg("b"), py::arg("out"), py::arg("n"), py::arg("stream") = 0);
}
