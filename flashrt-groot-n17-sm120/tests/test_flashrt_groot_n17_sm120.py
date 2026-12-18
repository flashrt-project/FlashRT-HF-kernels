# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flashrt_groot_n17_sm120 as runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.mark.parametrize("rows", [1, 40, 80])
def test_bias(rows):
    part = runtime._load_component()
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(rows, 1024, device="cuda", dtype=torch.float16)
        bias = torch.randn(1024, device=x.device, dtype=x.dtype)
        expected = x + bias
        part.add_bias_fp16(x.data_ptr(), bias.data_ptr(), rows, 1024,
                           stream=torch.cuda.current_stream().cuda_stream)
        assert torch.equal(x, expected)
