# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flashrt_fa2_sm120 as runtime

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)


def test_graph_on_nondefault_stream():
    fa = runtime._load_component()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q, k, v = [torch.randn(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        out = torch.empty_like(q)
        lse = torch.empty(1, 4, 64, device="cuda")

        def run():
            fa.fwd_bf16(
                q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), lse.data_ptr(),
                0, 0, 1, 64, 64, 4, 4, 64, *[t.stride()[:3] for t in (q, k, v, out)],
                softmax_scale=0.125, stream=stream.cuda_stream)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        v.neg_()
        graph.replay()
        expected = torch.nn.functional.scaled_dot_product_attention(
            *[t.transpose(1, 2).float() for t in (q, k, v)]).transpose(1, 2)
        torch.testing.assert_close(out.float(), expected, rtol=0.01, atol=0.01)
