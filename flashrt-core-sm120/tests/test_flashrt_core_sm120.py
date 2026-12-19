# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flashrt_core_sm120 as runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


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


def test_fullgraph():
    x = torch.randn(50, 1024, dtype=torch.bfloat16, device="cuda")
    scale = torch.ones(1, device="cuda")
    compiled = torch.compile(runtime.quantize_fp8, fullgraph=True)
    assert torch.equal(compiled(x, scale).view(torch.uint8), x.to(torch.float8_e4m3fn).view(torch.uint8))
    for rows in (10, 256):
        x = torch.randn(rows, 1024, dtype=torch.bfloat16, device="cuda")
        actual = compiled(x, scale)
        assert torch.equal(actual.view(torch.uint8), x.to(actual.dtype).view(torch.uint8))


def test_classes_and_signature():
    core = runtime._load_component()
    assert core.FvkContext().handle_ptr
    assert callable(core.GemmRunner().bf16_nn)
    with pytest.raises(TypeError):
        core.quantize_fp8_static(1, 2)
    with pytest.raises(TypeError):
        core.quantize_fp8_static(1, 2, 3, 4, n=4)


def test_decoder_fallbacks():
    core = runtime._load_component()
    assert callable(core.ada_rms_norm_style_fp8)
    assert callable(core.rms_norm_fp16)
    assert callable(core.gpu_repeat_interleave_heads)

@pytest.mark.parametrize("cfg", [16, 17, 18])
@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_skinny_large_tile_replay(cfg, pdl, bf16):
    """Compare the 48-row CTA with small static-storage launches on the same rows."""
    core = runtime._load_component()
    op = core.nvfp4_skinny_gemm_bf16_act if bf16 else core.nvfp4_skinny_gemm
    m, n, k = 49, 128, 2048
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Packed E2M1 ones and E4M3 unit scales are invariant under weight packing.
        w = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
        sw = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device="cuda")
        if bf16:
            a = torch.rand((m, k), dtype=torch.bfloat16, device="cuda")
            sa = torch.ones(1, dtype=torch.float32, device="cuda")
        else:
            a = torch.randint(1, 8, (m, k // 2), dtype=torch.uint8, device="cuda")
            sa = torch.full((m, k // 16), 0x38, dtype=torch.uint8, device="cuda")
        out = torch.empty((m, n), dtype=torch.float32, device="cuda")
        ref = torch.empty_like(out)

        def run(dst, start, stop):
            scale = sa if bf16 else sa[start:]
            assert op(a[start:].data_ptr(), scale.data_ptr(), w.data_ptr(), sw.data_ptr(),
                      dst[start:].data_ptr(), stop - start, n, k, cfg, pdl, stream.cuda_stream) == 0

        run(out, 0, m)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(out, 0, m)
        out.fill_(float("nan"))
        graph.replay()
        run(ref, 0, 32)
        run(ref, 32, m)
        assert torch.isfinite(out).all() and torch.count_nonzero(out)
        assert torch.equal(out, ref)


def test_gemm_kind_shape_and_signature_errors():
    runner = runtime._load_component().GemmRunner()
    for query in (runner.at_config, runner.at_runs, runner.at_match):
        with pytest.raises(ValueError, match="unknown kind"):
            query("int8_nn", 16, 16, 16, 16)
        with pytest.raises(TypeError):
            query("bf16_nn", 16)
    with pytest.raises(ValueError, match="positive"):
        runner.at_runs("bf16_nn", 0, 16, 16, 16)
