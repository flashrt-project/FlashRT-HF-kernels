# Local source validation

Tested the installed layout on RTX 5090, CPython 3.13, Linux x86-64,
Torch 2.11 CXX11 and CUDA 13.0. Package source `f0a719dd5c74bab394c12d0ffaf1382216f6218c`.
The extension contains 12 CUDA images and no PTX.
The local builder ABI check, strong symbol and architecture checks passed.

Across the four components, 16 package tests, 8 loader tests and 118
integration tests passed. The host matched 169 signatures including the
107-entry regression set. Cold and reloaded fixed-noise comparisons
matched the native routes and calibration for all 48 cases. FP8 and
NVFP4 matched bit for bit. BF16 matched in 2 of 8 cases and stayed
within the native cold/reload delta in this run (maximum 0.0078125).
An earlier run exceeded the native delta in one case. Limiting GEMM
selection to a single candidate eliminated the differences in diagnostic
runs. Production autotuning is unchanged.

These results cover local builds. Hub artifact acceptance is pending.

## CUDA 12.8 source compatibility

Local builder-generated CMake install with Torch 2.11.0+cu128, CPython 3.13,
NVCC 12.8.93 and CUTLASS 4.4.2 passed compilation, linking, import with
CUDA devices hidden, the limited ABI checks and binary preflight. The
only CUDA images are SM120a. No PTX was emitted.
This is a local compile check. CUDA 12.8 GPU correctness, graph replay,
performance and published artifact validation remain pending.

CUDA 12.8 initially rejected the 56,256-byte static allocation for
KC=2048 and MT=3. Those 12 specializations now opt into dynamic storage
on CUDA 12. The modified translation unit rebuilt with CUDA 13.0 matched
the previous 315 GPU function encodings. The large-tile replay test
covers both activation formats, all three tile widths and both PDL modes.
