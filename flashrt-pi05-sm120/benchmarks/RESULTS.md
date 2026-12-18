# Local pipeline measurements

RTX 5090 with Torch 2.11 and CUDA 13.0. Times are synchronized median
milliseconds for three warmed predictions after calibration reload,
with fixed noise. Each row measures the complete host pipeline including
this component. These are descriptive samples, not isolated kernel times.

| Pipeline | Batch | Native ms | Components ms |
|---|---:|---:|---:|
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
