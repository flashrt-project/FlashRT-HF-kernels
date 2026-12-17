# Validation

Use an isolated Python process on SM120 for each provider. Run
`python -m pytest -q tests` with the installed package on the import path.
Check exact FP8 bytes, invalid tensor contracts, non-default stream graph
replay, BF16 attention against FP32 SDPA (atol and rtol 0.01), full-graph
compilation, both context types and rejection of incomplete installations.

Run `python benchmarks/bench_pipeline.py` locally and add `--hub` for the
versioned download. Inspect ABI, module origin, strong initialization symbol
and device images separately. The host integration gate compares cold and
reloaded policies with identical observations and fixed noise at B=1 and
B=2. It records the actual execution path and action deltas for every row
in the support table. Package tests alone do not qualify a host revision.
