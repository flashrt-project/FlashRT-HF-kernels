---
tags: [kernel, cuda, inference, robotics, cuda-graphs]
library_name: kernels
license: apache-2.0
---

# flashrt-core-sm120

SM120 core component for the native FlashRT LeRobot pipelines.
Use with FlashRT on Linux x86_64 and a matching Torch CXX11 CUDA build.
The source targets SM120 with CUDA 12.8 or newer. Actual availability
depends on the variants published under the v4 build directory.
FlashRT loads Core and FA2 once and requests only the selected model extension.
The private compatibility interface is versioned together with the other components.
Do not call the internal pointer bindings directly.

The CUDA sources are based on FlashRT revision `c09c7dd5a8a39d22fa7b9fa8626343aa5c5f8a35`.
Large NVFP4 tiles use opt-in dynamic shared memory on all supported CUDA versions.
See `sources.json` for SHA-256 checksums and `build.toml` for the 12 translation units.

## Loading

For inference, let the FlashRT host select the packages through the LeRobot
binding before CUDA graph capture. The host owns calibration, batching and
precision selection. To check this component separately, use the following
on an SM120 machine with access to the repository.

```python
"""Resolve the versioned FlashRT component before graph capture."""
from kernels import get_kernel

component = get_kernel("flashrt/flashrt-core-sm120", version=4, trust_remote_code=True)
print(component.__name__)
```
