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
