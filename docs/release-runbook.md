# Release Runbook

This runbook is for the v1 batch release window. It intentionally separates
cheap prebuild checks from full `kernel-builder` builds.

## Prebuild Checks

Run these during normal development:

```bash
python scripts/accuracy_sweep.py --backend source --mode full --package all
python scripts/correctness_audit.py
python scripts/prebuild_check.py --check-config
python -m py_compile scripts/prebuild_check.py
git diff --check
```

Expected result:

- source accuracy sweep passes for every v1 package;
- `correctness_audit.py` has no static blockers;
- no tracked files under `internal-docs/` or `internal-tests/`;
- no `result`, `build`, or `dist` artifacts in package directories;
- every v1 package has `build.toml`, `flake.nix`, `flake.lock`, tests,
  benchmarks, examples, and `benchmarks/RESULTS.md`;
- `kernel-builder-docker check-config` passes for every v1 package.

`scripts/prebuild_check.py` discovers every package from `*/build.toml`.
Do not maintain a separate handwritten release list for this gate; otherwise a
new package can accidentally skip config, docs, artifact, or cache checks.

## Full Build Window

Run this only after source, tests, benchmark scripts, and docs have settled:

```bash
python scripts/accuracy_sweep.py --backend source --mode full --package all
python scripts/correctness_audit.py
python scripts/prebuild_check.py --check-config
```

Then build and copy the selected release-candidate variant for all promoted v1
packages:

```bash
python scripts/release_build_plan.py
python scripts/release_build_plan.py --execute
```

This plan uses `kernel-builder build --variant` and then copies the selected
variant out of the Docker container Nix store with
`scripts/copy_docker_variant_artifacts.py`. It is the fast release-candidate
path, not the full HF variant matrix.

Do not change source while this build window is running unless the build fails.
Record failures in the corresponding `VALIDATION.md` before making fixes.

For full HF packaging, run `kernel-builder build-and-copy` from each package.
That command does not accept a single `--variant`; it builds every applicable
variant declared by `build.toml`.

## LeRobot SM120 components

Use the four component directories on Linux x86_64. Run the read-only
planner at the repository root with Python 3.11+, huggingface_hub and Nix.

```bash
python scripts/check_sm120_release.py --output /tmp/sm120-plan.json
```

The planner resolves each flake lock, checks sources and architecture,
requires matching builder matrices and reads public kernel v2 metadata.
A locally built CLI from the locked fork can be supplied with
`--local-builder /absolute/path/to/kernel-builder`. The planner has no
submission or upload step. Review the source, local correctness and
performance gates before dispatch.

| Torch CXX11 | CUDA versions in the current pinned x86_64 Linux matrix |
| --- | --- |
| 2.11 | 12.8, 13.0 |
| 2.12 | 13.0, 13.2 |
| 2.13 | 13.0, 13.2 |

### Local GPU gate for v2

Use the pinned builder to compile all four packages from a clean package
commit. Put each variant under `$components/<package>/build/<variant>`.
Build the reference pair from FlashRT 9584e6de for SM120 with the same
toolkit. Enable `FLASHRT_ENABLE_PERIODIC_STYLE_NORMS` and
`FLASHRT_ENABLE_PI05_FUSED_BF16` alongside PI05 skinny and NVFP4.
Without the periodic norms, pi05 FP8 auto silently uses rows. The
preflight checks both providers against the pipeline's own batch entry
list. Use the matching Torch CXX11 wheel and CUDA libraries. Run the
following once per requested CUDA family, changing the output filename
for each environment.

```bash
python scripts/sm120_gpu_preflight.py "$components" --native-root "$flashrt" --output cu128.json
jq -cs . cu128.json cu130.json
```

Supply the resulting JSON array as the manual dispatch input
`sm120_gpu_reports`. No files are uploaded by the preflight.
The reports are operator-provided test records, not signed attestations.
They cover the library-selected FP8 path and fallback, autotuning,
selected-row GEMMs, CUDA graph replay, both skinny families and fused
NVFP4 GEMMs. The checks run on the local artifacts and record their
digests. The free planning step and submission retry both reject missing
or stale reports. A cu130 report cannot unlock cu132. Each CUDA family
requires one report, which does not certify every Torch minor version.
Run the full LeRobot comparison separately before promotion.

Only an explicit manual selection of `lerobot-sm120` or one of its four
packages in `build-kernels-hf-jobs.yml` can submit these builds. Leave
`variants` empty for all applicable missing variants or pass exact
comma-separated IDs from the report for a targeted repair. The workflow
groups missing pairs by CUDA family to share dependencies and serializes
the groups. Existing compatible artifacts are retained. A stale rerun
must start from the plan step. Review mismatched, retired or incomplete
artifacts separately before changing existing v2 content.

After the build, dispatch the same selection with `mirror_only=true` to
sync the legacy model v2 and main aliases and audit coverage without
starting HF Jobs. Use the full bundle and blank variants for the final
coverage check. Validate each published build on its matching runtime.

## Built-Artifact Validation

After each package builds:

- run package tests against the built artifact;
- for Docker-based testshell validation, make the driver library visible:
  `LD_LIBRARY_PATH=/usr/lib64:${LD_LIBRARY_PATH:-}`;
- run the package benchmark script through the HF benchmark runner;
- run the package example;
- update `benchmarks/RESULTS.md`;
- update `VALIDATION.md` with build variants, hardware, PyTorch/CUDA versions,
  and failures.

## Benchmark Order

1. `flashrt-gemm-epilogues`: FP8 quant epilogue benchmarks first; BF16 GEMM
   epilogue claims stay shape-specific.
2. `flashrt-vla-video`: `qkv_split_norm_rope_bf16` is the strongest showcase
   path and should get the first model-block note.
3. `flashrt-nvfp4`: layout helper first; fused NVFP4 GEMM epilogue only after
   a fair CUTLASS/cuBLASLt or unfused CUDA-chain baseline is ready.
4. `flashrt-smallm-gemm`: run decode grid and record SM120-only scope.
5. `flashrt-fused-quant`: run split and merged SwiGLU quant grids and report
   effective memory bandwidth.

## Failure Policy

- Config failure: fix `build.toml`, `flake`, or missing source first.
- Compile failure: reproduce with local source-extension when possible before
  rerunning full builder.
- Benchmark failure: keep the package built, fix benchmark/test logic, and do
  not rerun full build unless source changed.
- Weak speedup: keep the API as compatibility coverage, but do not promote the
  shape as a headline.

## Final Push Before Upload

Before upload or sharing with Hugging Face:

```bash
python scripts/accuracy_sweep.py --backend source --mode full --package all
python scripts/prebuild_check.py --check-config
git status --short --ignored
```

Only ignored `internal-docs/` and `internal-tests/` should remain.
