# SPDX-License-Identifier: Apache-2.0
import importlib
import sys
from types import ModuleType

import pytest
import torch

import vla_pipeline_runtime as runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.fixture
def host(monkeypatch):
    # Isolate the provider tests from the optional FlashRT distribution.
    pkg = ModuleType("flash_rt")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "flash_rt", pkg)
    # The builder compatibility module copies globals from the real module.
    monkeypatch.setitem(runtime.install.__globals__, "_installed", None)
    names = ("flash_rt.flash_rt_kernels", "flash_rt.flash_rt_fa2")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield pkg
    finally:
        for name in names:
            sys.modules.pop(name, None)


def test_atomic_install(host):
    runtime.install()
    runtime.install()
    assert host.flash_rt_kernels is importlib.import_module("flash_rt.flash_rt_kernels")
    assert host.flash_rt_fa2 is importlib.import_module("flash_rt.flash_rt_fa2")
    assert host.flash_rt_kernels.__file__ == host.flash_rt_fa2.__file__
    assert host.flash_rt_kernels.FvkContext().handle_ptr
    assert callable(host.flash_rt_kernels.GemmRunner().bf16_nn)
    assert len(host.flash_rt_kernels.get_kernel_fast_paths()) == 2
    with pytest.raises(TypeError):
        host.flash_rt_kernels.quantize_fp8_static(1, 2)
    with pytest.raises(TypeError):
        host.flash_rt_kernels.quantize_fp8_static(1, 2, 3, 4, n=4)


@pytest.mark.parametrize("existing", ["flash_rt_kernels", "flash_rt_fa2"])
def test_reject_mixed_pair(host, existing):
    setattr(host, existing, object())
    with pytest.raises(ImportError):
        runtime.install()
    assert runtime.install.__globals__["_installed"] is None


@pytest.mark.parametrize("shape", [(16,), (10, 1024), (50, 1024), (256, 1536), (512, 2048)])
def test_quantize(shape):
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    scale = torch.full((1,), 0.5, device="cuda")
    expected = (x.float() * 2).to(torch.float8_e4m3fn)
    actual = runtime.quantize_fp8(x, scale)
    assert torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))


def test_contract():
    x = torch.randn(32, 32, dtype=torch.bfloat16, device="cuda")
    scale = torch.ones(1, device="cuda")
    for bad in (x.t(), x.float(), x[:0], x.flatten()[:17], x.flatten()[1:17], x.cpu()):
        with pytest.raises((RuntimeError, NotImplementedError)):
            runtime.quantize_fp8(bad, scale)
    for bad in (scale.half(), scale.cpu(), scale.expand(2)):
        with pytest.raises(RuntimeError):
            runtime.quantize_fp8(x, bad)


def test_graph_on_nondefault_stream(host):
    runtime.install()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16)
        q, k, v = [torch.randn(1, 64, 4, 64, device="cuda", dtype=x.dtype) for _ in range(3)]
        out = torch.empty_like(q)
        lse = torch.empty(1, 4, 64, device="cuda")
        scale = torch.ones(1, device="cuda")
        data = torch.empty_like(x, dtype=torch.float8_e4m3fn)

        def run():
            host.flash_rt_kernels.quantize_fp8_static(
                x.data_ptr(), data.data_ptr(), scale.data_ptr(), n=x.numel(), stream=stream.cuda_stream)
            host.flash_rt_fa2.fwd_bf16(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr(),
                0, 0, 1, 64, 64, 4, 4, 64, *[t.stride()[:3] for t in (q, k, v, out)],
                softmax_scale=0.125, stream=stream.cuda_stream)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        x.neg_()
        v.neg_()
        graph.replay()
        expected = torch.nn.functional.scaled_dot_product_attention(
            *[t.transpose(1, 2).float() for t in (q, k, v)]).transpose(1, 2)
        torch.testing.assert_close(out.float(), expected, rtol=0.01, atol=0.01)
        assert torch.equal(x.to(data.dtype).view(torch.uint8), data.view(torch.uint8))


def test_fullgraph():
    x = torch.randn(50, 1024, dtype=torch.bfloat16, device="cuda")
    scale = torch.ones(1, device="cuda")
    compiled = torch.compile(runtime.quantize_fp8, fullgraph=True)
    assert torch.equal(compiled(x, scale).view(torch.uint8), x.to(torch.float8_e4m3fn).view(torch.uint8))
    for rows in (10, 256):
        x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
        actual = compiled(x, scale)
        assert torch.equal(actual.view(torch.uint8), x.to(actual.dtype).view(torch.uint8))
