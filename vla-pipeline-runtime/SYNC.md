# Native pipeline source

FlashRT upstream revision be016d480e25bf228d43f50a2729ecabf28c055f.
The SM120 release profile consumes the complete flash_rt_kernels and
flash_rt_fa2 CMake link closures. Reproduce the source manifest from the
Release Ninja build graph and dependency database. The two module entry
points use a limited-API adapter. CUDA kernels and native call bodies stay
unchanged. Internal pointers are consumed only by the FlashRT host.

The manifest contains SHA-256 digests of all 387 upstream inputs. Compare
the 120 CUDA translation units and 265 headers byte-for-byte. The other two
entries are the source bindings before adaptation. Preserve the CMake
feature definitions at the top of both binding files. The adapter replaces
the pybind11 registration layer with the CPython limited API and keeps
the original native function bodies and argument declarations. The two
context classes own typed capsules. The private pybind11 interop method
is outside this ABI.

Group CUDA objects by their target, include paths, dependency and compiler
options. The core uses SM120a. FA2 retains its original multi-arch objects.
The complete runtime is restricted to SM120. Use CUTLASS 4.4 from the
pinned builder for core GEMMs and the bundled headers for FA2.
