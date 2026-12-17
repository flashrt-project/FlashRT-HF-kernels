"""CUDA Graph replay timings. Run each provider in a fresh process."""
import argparse
import json
import statistics

import torch


def measure(op, x, scale):
    expected = x.to(torch.float8_e4m3fn).view(torch.uint8)
    for _ in range(20):
        y = op(x, scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(64):
            y = op(x, scale)
    x.neg_()
    graph.replay()
    assert torch.equal(y.view(torch.uint8), x.to(y.dtype).view(torch.uint8))
    assert not torch.equal(y.view(torch.uint8), expected)
    for _ in range(100):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(102)]
    for ev in events:
        ev.record()
        graph.replay()
    torch.cuda.synchronize()
    times = sorted(a.elapsed_time(b) * 1000 / 64 for a, b in zip(events, events[1:]))
    return dict(median=statistics.median(times), p95=times[95], maximum=times[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hub", action="store_true")
    args = parser.parse_args()
    if args.hub:
        from kernels import get_kernel
        provider = get_kernel("flashrt/vla-pipeline-runtime", version=1, trust_remote_code=True)
    else:
        import vla_pipeline_runtime as provider
    torch.manual_seed(1234)
    op = provider.quantize_fp8
    compiled = torch.compile(op, fullgraph=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        scale = torch.ones(1, device="cuda")
        for rows, width in [(256, 1536), (10, 1024), (50, 1024), (512, 2048)]:
            x = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
            for name, fn in [("eager", op), ("compiled", compiled)]:
                print(json.dumps(dict(shape=[rows, width], mode=name, us=measure(fn, x, scale))))


if __name__ == "__main__":
    main()
