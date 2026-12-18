// SPDX-License-Identifier: Apache-2.0
#include "pipeline_abi.h"
#include "registration.h"
#include <torch/library.h>
void bind_flash_rt_kernels(pipeline_abi::module&);
namespace {
PyObject* native_component(PyObject*, PyObject*) {
    using namespace pipeline_abi;
    try {
        owned part(PyModule_New("flashrt_groot_n17_sm120"));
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
