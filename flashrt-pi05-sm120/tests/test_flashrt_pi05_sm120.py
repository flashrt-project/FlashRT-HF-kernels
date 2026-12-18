# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flashrt_pi05_sm120 as runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


@pytest.mark.parametrize("rows", [10, 50, 256])
def test_split(rows):
    part = runtime._load_component()
    assert part.pi05_dec_skinny_available()
    assert not part.pi05_strict_visual_available()
    with torch.cuda.stream(torch.cuda.Stream()):
        dims = (2048, 256, 256)
        x = torch.randn(rows, sum(dims), device="cuda", dtype=torch.bfloat16)
        outputs = [torch.empty_like(t).contiguous() for t in x.split(dims, dim=1)]
        part.qkv_split(x.data_ptr(), *(y.data_ptr() for y in outputs), rows, *dims,
                       stream=torch.cuda.current_stream().cuda_stream)
        assert torch.equal(torch.cat(outputs, dim=1), x)
