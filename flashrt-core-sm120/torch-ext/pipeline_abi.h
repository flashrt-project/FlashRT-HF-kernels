// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x03090000
#endif
#include <Python.h>
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <stdexcept>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace pipeline_abi {
struct python_error {};
struct signature_error : std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct value_error : std::invalid_argument { using std::invalid_argument::invalid_argument; };
inline PyObject* checked(PyObject* x) {
    if (!x) throw python_error{};
    return x;
}
inline PyObject* retain(PyObject* x) { Py_INCREF(x); return x; }

struct owned {
    PyObject* p;
    explicit owned(PyObject* value):p(checked(value)) {}
    owned(const owned& other):p(retain(other.p)) {}
    ~owned() { Py_DECREF(p); }
    owned& operator=(const owned&) = delete;
};
struct tuple {
    PyObject* p;
    PyObject* operator[](int i) const { return checked(PyTuple_GetItem(p, i)); }
};
inline PyObject* box(bool v) { return checked(PyBool_FromLong(v)); }
inline PyObject* box(const owned& v) { return retain(v.p); }
template<class V> PyObject* box(V v) {
    if constexpr (std::is_base_of_v<owned,V>) return retain(v.p);
    else if constexpr (std::is_floating_point_v<V>) return checked(PyFloat_FromDouble(v));
    else if constexpr (std::is_unsigned_v<V>) return checked(PyLong_FromUnsignedLongLong(v));
    else {
        static_assert(std::is_integral_v<V> || std::is_enum_v<V>);
        return checked(PyLong_FromLongLong(v));
    }
}
struct dict : owned {
    dict():owned(PyDict_New()) {}
    struct item {
        PyObject* d;
        const char* name;
        template<class T> void operator=(const T& v) const {
            owned x(box(v));
            if (PyDict_SetItemString(d,name,x.p)<0) throw python_error{};
        }
    };
    item operator[](const char* name) const { return {p,name}; }
};
template<class... V> owned make_tuple(V... values) {
    owned result(PyTuple_New(sizeof...(V)));
    int i=0;
    (PyTuple_SetItem(result.p,i++,box(values)), ...);
    return result;
}
template<class T> const char* capsule_name();
template<class T> void destroy(PyObject* cap) {
    delete static_cast<T*>(PyCapsule_GetPointer(cap,capsule_name<T>()));
}
template<class T> PyObject* create() {
    auto ptr=std::make_unique<T>();
    auto* result=checked(PyCapsule_New(ptr.get(),capsule_name<T>(),destroy<T>));
    ptr.release();
    return result;
}
inline char* checked_bytes(PyObject* x) { auto* p=PyBytes_AsString(x); if (!p) throw python_error{}; return p; }
// A descriptor may return a temporary capsule. Keep it alive until the
// native function returns, even when another argument runs Python code.
template<class T> struct context_ref {
    owned cap;
    T* ptr;
    explicit context_ref(PyObject* x)
        : cap(PyObject_GetAttrString(x, "_native_handle")),
          ptr(static_cast<T*>(PyCapsule_GetPointer(cap.p, capsule_name<T>()))) {
        if (!ptr) throw python_error{};
    }
    operator T&() const { return *ptr; }
};
template<class T> decltype(auto) cast(PyObject* x) {
    using V=std::decay_t<T>;
    if constexpr (std::is_same_v<V,tuple>) {
        if (!PyTuple_Check(x)) throw value_error("expected a tuple");
        return tuple{x};
    } else if constexpr (std::is_same_v<V,std::string>) {
        owned bytes(PyUnicode_AsUTF8String(x));
        return std::string(checked_bytes(bytes.p),static_cast<size_t>(PyBytes_Size(bytes.p)));
    } else if constexpr (std::is_same_v<V,bool>) {
        int v=PyObject_IsTrue(x);
        if (v<0) throw python_error{};
        return v!=0;
    } else if constexpr (std::is_floating_point_v<V>) {
        double v=PyFloat_AsDouble(x);
        if (PyErr_Occurred()) throw python_error{};
        return static_cast<V>(v);
    } else if constexpr (std::is_integral_v<V>) {
        owned integer(PyNumber_Index(x));
        if constexpr (std::is_unsigned_v<V>) {
            auto v=PyLong_AsUnsignedLongLong(integer.p);
            if (PyErr_Occurred()) throw python_error{};
            if (v>std::numeric_limits<V>::max()) throw value_error("unsigned argument out of range");
            return static_cast<V>(v);
        } else {
            auto v=PyLong_AsLongLong(integer.p);
            if (PyErr_Occurred()) throw python_error{};
            if (v<std::numeric_limits<V>::min() || v>std::numeric_limits<V>::max())
                throw value_error("signed argument out of range");
            return static_cast<V>(v);
        }
    } else {
        static_assert(std::is_reference_v<T>);
        return context_ref<V>(x);
    }
}

struct arg {
    std::string name;
    std::shared_ptr<owned> fallback;
    explicit arg(const char* n):name(n){}
    template<class V> arg operator=(V v) const {
        arg a(*this);
        a.fallback=std::make_shared<owned>(box(v));
        return a;
    }
};

template<class T> struct signature : signature<decltype(&T::operator())> {};
template<class R,class... A> struct signature<R(*)(A...)> {
    static constexpr size_t count=sizeof...(A);
    template<class F,size_t... I>
    static PyObject* invoke(F& f, PyObject** x, std::index_sequence<I...>) {
        if constexpr (std::is_void_v<R>) {
            f(cast<A>(x[I])...);
            return retain(Py_None);
        } else if constexpr (std::is_same_v<R,PyObject*>) {
            return f(cast<A>(x[I])...);
        } else {
            auto result=f(cast<A>(x[I])...);
            if constexpr (std::is_base_of_v<owned,R>) return retain(result.p);
            else return box(result);
        }
    }
};
template<class C,class R,class... A>
struct signature<R(C::*)(A...) const>:signature<R(*)(A...)> {};

struct entry {
    std::string name, doc;
    std::vector<arg> params;
    std::function<PyObject*(PyObject**)> call;
    PyMethodDef method{};
    void add(const arg& a) { params.push_back(a); }
    void add(const char* text) { doc=text; }
    static constexpr const char* tag="flashrt.pipeline.entry";
    static void release(PyObject* c) { delete static_cast<entry*>(PyCapsule_GetPointer(c,tag)); }
    static PyObject* invoke(PyObject* cap,PyObject* args,PyObject* kwargs) {
        auto* e=static_cast<entry*>(PyCapsule_GetPointer(cap,tag));
        if (!e) return nullptr;
        try {
            std::array<PyObject*,128> values{};
            auto n=static_cast<size_t>(PyTuple_Size(args));
            if (n>e->params.size()) throw signature_error("too many arguments");
            for (size_t i=0;i<n;i++) values[i]=checked(PyTuple_GetItem(args,i));
            Py_ssize_t remaining=kwargs?PyDict_Size(kwargs):0;
            for (size_t i=n;i<e->params.size();i++) {
                auto& a=e->params[i];
                if (remaining && !a.name.empty())
                    values[i]=PyDict_GetItemString(kwargs,a.name.c_str());
                if (values[i]) --remaining;
                else if (a.fallback) values[i]=a.fallback->p;
                else throw signature_error("missing argument: "+a.name);
            }
            if (remaining) throw signature_error("unknown or duplicate keyword");
            return e->call(values.data());
        } catch (python_error&) { return nullptr; }
          catch (const signature_error& ex) { PyErr_SetString(PyExc_TypeError,ex.what()); }
          catch (const std::invalid_argument& ex) { PyErr_SetString(PyExc_ValueError,ex.what()); }
          catch (const std::exception& ex) { PyErr_SetString(PyExc_RuntimeError,ex.what()); }
          catch (...) { PyErr_SetString(PyExc_RuntimeError,"native pipeline failure"); }
        return nullptr;
    }
};

struct module {
    PyObject* target;
    const char* description=nullptr;
    const char*& doc() { return description; }
    template<class F,class... Extra>
    void def(const char* name,F fn,const Extra&... extra) {
        using S=signature<F>;
        static_assert(S::count<=128);
        auto e=std::make_unique<entry>();
        e->name=name;
        (e->add(extra),...);
        if (e->params.empty()) {
            while (e->params.size()<S::count) e->params.emplace_back("");
        }
        if (e->params.size()!=S::count) throw std::runtime_error("argument count: "+e->name);
        std::string usage=e->name+"(";
        size_t index=0;
        for (const auto& a:e->params) {
            if (index) usage+=", ";
            usage+=a.name.empty() ? "arg"+std::to_string(index) : a.name;
            if (a.fallback) {
                owned value(PyObject_Repr(a.fallback->p));
                owned bytes(PyUnicode_AsUTF8String(value.p));
                usage+="=";
                usage+=checked_bytes(bytes.p);
            }
            ++index;
        }
        e->doc=usage+")\n"+e->doc;
        e->call=[fn](PyObject** v){return S::invoke(fn,v,std::make_index_sequence<S::count>{});};
        e->method={e->name.c_str(),reinterpret_cast<PyCFunction>(entry::invoke),
                   METH_VARARGS|METH_KEYWORDS,e->doc.c_str()};
        owned cap(PyCapsule_New(e.get(),entry::tag,entry::release));
        auto* raw=e.release();
        owned f(PyCFunction_NewEx(&raw->method,cap.p,nullptr));
        if (PyObject_SetAttrString(target,name,f.p)<0) throw python_error{};
    }
};
template<class...> struct init {};
template<class T> struct class_ {
    module& m;
    std::string prefix;
    class_(module& mod,const char* n):m(mod),prefix(std::string("_")+n+"_"){}
    class_& def(init<>) {
        m.def((prefix+"new").c_str(),&create<T>);
        return *this;
    }
    template<class F,class... Extra>
    class_& def(const char* name,F fn,const Extra&... extra) {
        m.def((prefix+name).c_str(),fn,arg("self"),extra...);
        return *this;
    }
    template<class F>
    class_& def_property_readonly(const char* n,F f) { return def(n,f); }
};
} // namespace pipeline_abi
