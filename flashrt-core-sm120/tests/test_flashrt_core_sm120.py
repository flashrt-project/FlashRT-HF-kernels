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
