---
tags: [kernel, cuda, inference, robotics, cuda-graphs]
library_name: kernels
license: apache-2.0
---

# VLA pipeline runtime

SM120 native provider for the FlashRT host. One extension supplies both the
core runtime and FlashAttention-2 to keep their build and ABI in sync.
The host owns model weights, calibration, precision selection, batching
and graph capture. Use a compatible pure Python FlashRT installation.

```python
from kernels import get_kernel

provider = get_kernel("flashrt/vla-pipeline-runtime", version=1, trust_remote_code=True)
provider.install()
```

Select the CUDA device first. Call once before graph capture and before
importing native submodules. Installation refuses a partial local build.
The target is Linux x86-64 with Torch 2.11 (CXX11 ABI), CUDA 13.0 and SM120.
The validation environment uses CPython 3.13.

The tensor API `quantize_fp8(input, scale)` returns E4M3FN with the input
shape on the current stream. Pass a 16-byte aligned, contiguous CUDA BF16
tensor with a positive multiple of 16 elements and one positive FP32 scale
on the same device. The caller supplies a finite, nonzero scale.

## Host coverage

| FlashRT frontend | Precision | Chunk or noise horizon | Batch routing |
| --- | --- | --- | --- |
| π0.5 | FP8 | 10, 50 | single, native batch, rows |
| π0.5 | BF16, NVFP4 | 10, 50 | single, rows |
| GR00T N1.7 | FP8, NVFP4 | 40 | native batch, rows |

The two frontends share the same native targets. There is no independent
precision-specific download. See [SYNC.md](SYNC.md) for source provenance
and [VALIDATION.md](VALIDATION.md) for the checks.
