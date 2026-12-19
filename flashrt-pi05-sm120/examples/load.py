"""Resolve the versioned FlashRT component before graph capture."""
from kernels import get_kernel

component = get_kernel("flashrt/flashrt-pi05-sm120", version=2, trust_remote_code=True)
print(component.__name__)
