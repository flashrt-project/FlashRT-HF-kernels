# Local pipeline measurements

RTX 5090 with Torch 2.11 and CUDA 13.0. Times are synchronized median
milliseconds for three warmed predictions after calibration reload,
with fixed noise. Each row measures the complete host pipeline including
this component. These are descriptive samples, not isolated kernel times.

| Pipeline | Batch | Native ms | Components ms |
|---|---:|---:|---:|
| groot-fp8-40-auto | 1 | 14.172 | 14.074 |
| groot-fp8-40-auto | 2 | 17.393 | 17.269 |
| groot-fp8-40-rows | 1 | 14.740 | 14.718 |
| groot-fp8-40-rows | 2 | 29.362 | 29.362 |
| groot-nvfp4-40-auto | 1 | 9.100 | 9.098 |
| groot-nvfp4-40-auto | 2 | 12.303 | 12.333 |
| groot-nvfp4-40-rows | 1 | 9.487 | 9.480 |
| groot-nvfp4-40-rows | 2 | 18.870 | 18.879 |
| pi05-bf16-10-auto | 1 | 30.330 | 30.751 |
| pi05-bf16-10-auto | 2 | 60.466 | 61.439 |
| pi05-bf16-50-auto | 1 | 30.626 | 30.574 |
| pi05-bf16-50-auto | 2 | 61.043 | 61.042 |
| pi05-fp8-10-auto | 1 | 14.232 | 14.254 |
| pi05-fp8-10-auto | 2 | 24.338 | 24.331 |
| pi05-fp8-10-rows | 1 | 14.291 | 14.251 |
| pi05-fp8-10-rows | 2 | 28.406 | 28.373 |
| pi05-fp8-50-auto | 1 | 16.457 | 16.477 |
| pi05-fp8-50-auto | 2 | 25.672 | 25.713 |
| pi05-fp8-50-rows | 1 | 16.488 | 16.496 |
| pi05-fp8-50-rows | 2 | 32.798 | 32.787 |
| pi05-nvfp4-10-auto | 1 | 9.282 | 9.297 |
| pi05-nvfp4-10-auto | 2 | 18.436 | 18.428 |
| pi05-nvfp4-50-auto | 1 | 12.487 | 12.380 |
| pi05-nvfp4-50-auto | 2 | 24.663 | 24.733 |

The BF16 to FP8 CUDA Graph replay comparison against the previous local
provider used eager and fullgraph modes at 256×1536, 10×1024, 50×1024
and 512×2048. The ABBA latency ratios were 1.00 median and 1.00 p95.
