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
