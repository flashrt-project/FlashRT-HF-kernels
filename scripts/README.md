# Scripts

Repository-level helper scripts for the v1 batch.

Current scripts:

- `correctness_audit.py`: blocks release builds while known accuracy gaps are
  still documented.
- `accuracy_sweep.py`: runs source or installed-package accuracy sweeps over
  the v1 shape grids. It records max error, mean error, p99 error, relative
  error, cosine similarity, dtype, and tolerance per check. Use
  `--backend source --mode full` before the release build window and
  `--backend installed --mode full` after artifacts are installed or copied.
- `prebuild_check.py`: checks v1 package structure, `build.toml` source lists,
  tracked internal directories, stale build artifacts, and optionally
  `kernel-builder-docker check-config`.
- `resolve_kernel_builder_ref.py`: resolves the exact builder CLI from a
  package's `flake.lock`, preserving fork-specific dependency schemas; the HF
  Jobs workflow uses it for an early `check-config` and the subsequent build.
- `native_artifact_preflight.py`: checks that an exact local build has strong
  native symbols and the required device images before a paid HF Job starts.
- `release_build_plan.py`: prints the release-candidate build-window command
  sequence; it only executes when called with `--execute`.
- `mirror_kernel_legacy_model.py`: mirrors canonical Kernel Hub `vN` artifacts
  to the same-name legacy model repo used by `kernels<0.13`. Every mirror
  operation verifies variant paths, sizes, generated Python files, metadata,
  and builder-recorded shared-object digests. Use `--verify-only` to audit
  without uploading.
- `promote_kernel_main_alias.py`: copies the latest canonical Kernel Hub `vN`
  artifact tree to the legacy model `main` alias used by unversioned old-client
  calls. Compiled packages are always refreshed from `vN`; only an existing
  `torch-universal` main build is preserved as its own source.
- `run_built_artifact_benchmarks.py`: local release-candidate runner for the
  public `kernels.benchmark.Benchmark` scripts against either local source
  extensions or copied built artifacts. Add `--compile-baseline` to time
  `torch.compile` versions of benchmark reference functions when they are
  available and verified equivalent to the eager reference. The runner fails
  fast on verification or execution failures by default. Only use
  `--allow-diagnostic-failures` for internal triage runs that intentionally
  record failed rows as `nan`.
- `torch_compile_smoke.py`: downloads the published FlashRT Hub kernels and
  verifies representative wrappers under `torch.compile(fullgraph=True)`.

`torch.compile` baselines are not automatically fair just because compilation
succeeds. For quantized references, especially FP8/FP4 fake-quant chains, the
compiled reference must first match the eager reference. If Inductor changes
rounding behavior at a quantization boundary, mark that compiled baseline as
unsupported and report eager correctness plus other valid baselines instead.

Example:

```bash
python scripts/prebuild_check.py --check-config
python scripts/accuracy_sweep.py \
  --backend source \
  --mode full \
  --package all \
  --output-json internal-tests/correctness/source-full.json \
  --output-md internal-tests/correctness/source-full.md
python scripts/correctness_audit.py
python scripts/release_build_plan.py
python scripts/run_built_artifact_benchmarks.py --backend source --package all --compile-baseline
python scripts/run_built_artifact_benchmarks.py --backend artifact --package all --compile-baseline
python scripts/torch_compile_smoke.py --version 1
```

See `docs/release-runbook.md` for the full build-window procedure.

### Pipeline ELF verification

Run this additional check on the unmodified Linux x86-64 binary files before
upload and again on the files downloaded from each supported Hub client.
Use the kernel-builder checkout that contains the package's pinned commit.

```bash
python3 scripts/check_pipeline_abi.py --package "$package" \
  --builder "$builder_checkout" --revision "$builder_commit" \
  "$core_extension" "$attention_extension"
```

The check reads the dynamic import table of each ELF, including stripped
libraries. It compares imports against the builder's manylinux_2_28 x86-64
symbol versions and Python 3.9 stable ABI tables. Exit 1 indicates violations.
Exit 2 indicates incomplete verification. Both block release. Retain the
JSON results with the artifact hashes. Use Python 3.11+ and GNU readelf.

This complements the pinned builder's check-abi and native_artifact_preflight.py.
It does not certify build provenance, module layout, GPU coverage or runtime
correctness. Use the package gates for those checks.
