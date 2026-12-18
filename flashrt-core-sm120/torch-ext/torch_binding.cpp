// SPDX-License-Identifier: Apache-2.0
#include "pipeline_abi.h"
#include "registration.h"
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "kernels/quantize.cuh"

void bind_flash_rt_kernels(pipeline_abi::module&);


namespace {
at::Tensor meta_quantize(const at::Tensor& x, const at::Tensor& scale) {
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
                x.sym_numel() > 0 && x.sym_numel() <= INT_MAX && x.sym_numel() % 16 == 0,
                "Expected a contiguous BF16 input with a multiple of 16 elements");
    TORCH_CHECK(scale.device() == x.device() && scale.scalar_type() == at::kFloat &&
                scale.sym_numel() == 1, "Expected a single FP32 scale on the input device");
    return at::empty_like(x, x.options().dtype(at::kFloat8_e4m3fn));
}

at::Tensor quantize(const at::Tensor& x, const at::Tensor& scale) {
    c10::cuda::CUDAGuard guard(x.device());
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 12 && props->minor == 0, "Expected SM120");
    auto y = meta_quantize(x, scale);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "Expected aligned BF16 input");
    quantize_fp8_static(static_cast<const __nv_bfloat16*>(x.data_ptr()),
                        static_cast<__nv_fp8_e4m3*>(y.data_ptr()), scale.data_ptr<float>(),
                        static_cast<int>(x.numel()), at::cuda::getCurrentCUDAStream());
    return y;
}

PyObject* native_component(PyObject*, PyObject*) {
    using namespace pipeline_abi;
    try {
        owned part(PyModule_New("flashrt_core_sm120"));
        module target{part.p};
        bind_flash_rt_kernels(target);
        Py_INCREF(part.p);
        return part.p;
    } catch (python_error&) { return nullptr; }
      catch (const std::exception& e) { PyErr_SetString(PyExc_ImportError,e.what()); }
    return nullptr;
}
} // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
    ops.def("quantize_fp8(Tensor input, Tensor scale) -> Tensor");
    ops.impl("quantize_fp8", c10::DispatchKey::CUDA, &quantize);
    ops.impl("quantize_fp8", c10::DispatchKey::Meta, &meta_quantize);
}

// The stock REGISTER_EXTENSION initializer has no method table. Keep its
// builder-selected module name and add one private stable-ABI constructor.
PyMODINIT_FUNC CONCAT(PyInit_, TORCH_EXTENSION_NAME)() {
    static PyMethodDef methods[] = {
        {"_native_component", native_component, METH_NOARGS, nullptr}, {nullptr}
    };
    static PyModuleDef def = {PyModuleDef_HEAD_INIT, STRINGIFY(TORCH_EXTENSION_NAME),
                              nullptr, 0, methods};
    return PyModule_Create(&def);
}
