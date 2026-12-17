# BF16 to FP8 conversion

The benchmark records microseconds per call over 101 CUDA event intervals.
Each graph contains 64 conversions. Eager and full-graph paths must both
match the reference bytes after changing the input. This measures device
replay only. Policy latency includes additional host and model work.

## Source measurements

RTX 5090, Torch 2.11.0, CUDA 13.0, BF16 input, unit scale, exact FP8 bytes.

| Shape | Mode | Median (µs) | p95 (µs) |
| --- | --- | ---: | ---: |
| 256 × 1536 | eager | 0.8960 | 0.9125 |
| 256 × 1536 | compiled | 0.8960 | 0.9190 |
| 10 × 1024 | eager | 0.7680 | 0.7765 |
| 10 × 1024 | compiled | 0.7680 | 0.7765 |
| 50 × 1024 | eager | 0.7680 | 0.7775 |
| 50 × 1024 | compiled | 0.7680 | 0.7775 |
| 512 × 2048 | eager | 1.5365 | 1.5685 |
| 512 × 2048 | compiled | 1.5680 | 1.5680 |
