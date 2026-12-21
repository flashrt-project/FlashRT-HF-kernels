"""Exercise SM120 v4 components before billing. Run once per CUDA family."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from resolve_kernel_builder_ref import resolve

SOURCE = "c09c7dd5a8a39d22fa7b9fa8626343aa5c5f8a35"
ROLES = ("core", "pi05", "groot_n17", "fa2")
PACKAGES = tuple("flashrt-" + role.replace("_", "-") + "-sm120" for role in ROLES)
VERSION = 4
EMBEDDINGS = ("embedding_lookup_bf16", "embedding_lookup_merge_bf16")
ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    files = [Path(__file__).resolve(), ROOT / "scripts/sm120-triton.nix"]
    for pkg in PACKAGES:
        base = ROOT / pkg
        files.extend(base / f for f in ("build.toml", "sources.json", "flake.lock", "flake.nix"))
        for sub in ("torch-ext", "csrc"):
            files.extend(p for p in (base / sub).rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts)
    hashes = {str(f.relative_to(ROOT)): digest(f) for f in files}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def kinds(kn):
    names = ["fp16_nn", "bf16_nn", "fp8_nt_dev", "fp8_nt_dev_fp16"]
    if kn:
        names += ["fp8_nn_dev", "fp8_nn_dev_fp16", "fp8_descale_fp16"]
    return names


def checks(kn):
    tuning = ["autotune_" + n for n in kinds(kn) if n not in ("fp8_nt_dev_fp16", "fp8_descale_fp16")]
    return (kinds(kn) + tuning + [n + "_at" for n in kinds(kn) if n != "fp8_nn_dev_fp16"]
            + ["nvfp4_skinny_gemm", "nvfp4_skinny_gemm_bf16_act",
               "pi05_dec_skinny_gemm", "pi05_dec_skinny_gemm_bf16_act",
               "pi05_dec_skinny_wide_gemm", "pi05_dec_skinny_wide_gemm_bf16_act",
               "nvfp4_gemm_bias_res_bf16out", "nvfp4_gemm_bias_gelu_fp4out", "nvfp4_gemm_geglu_fold_fp4out"]
            + list(EMBEDDINGS))


def verify(report, cuda):
    kn = report.get("kn")
    require(type(kn) is bool and report.get("checks") == checks(kn), "Incomplete GPU checks")
    require(report.get("cuda") == cuda and report.get("sm") == 120
            and report.get("source") == SOURCE and report.get("version") == VERSION
            and report.get("inputs") == fingerprint(), f"Stale GPU preflight for {cuda}")
    require(report.get("builder") == resolve(ROOT / PACKAGES[0], None).split("/")[-1].split("#")[0],
            "Unexpected builder")
    require(report.get("torch", "").endswith("+" + cuda), "Wrong PyTorch CUDA build")
    artifacts = report.get("sha256", {})
    require(set(artifacts) == set(PACKAGES) and all(re.fullmatch("[0-9a-f]{64}", h)
            for h in artifacts.values()), "Invalid component hashes")


def gate(cudas):
    reports = json.loads(os.environ.get("SM120_GPU_REPORTS") or "[]")
    require(isinstance(reports, list), "Expected a JSON array of GPU reports")
    for cuda in sorted(set(cudas)):
        matches = [r for r in reports if r["cuda"] == cuda]
        require(len(matches) == 1, f"Expected one SM120 GPU preflight for {cuda}")
        verify(matches[0], cuda)


def gemms(torch, core, kn, stream):
    runner = core.GemmRunner()
    completed = []
    scales = torch.tensor([0.5, 0.25], device="cuda")
    for kind in kinds(kn):
        fp8 = kind.startswith("fp8")
        dtype = torch.float16 if "fp16" in kind else torch.bfloat16
        itype = torch.float8_e4m3fn if fp8 else dtype
        m, n, k = (41, 6144, 1536) if fp8 else (128, 2048, 4096)
        a = torch.randint(-1, 2, (m, k), device="cuda").to(itype)
        b = torch.randint(-1, 2, (k, n), device="cuda").to(itype)
        ref = (a.float() @ b.float() * (0.125 if fp8 else 1)).to(dtype)
        w = b.T.contiguous() if kind.startswith("fp8_nt") else b
        out = torch.empty_like(ref)
        args = (a.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k)
        if fp8:
            args += (scales.data_ptr(), scales[1:].data_ptr())
        tune = "autotune_" + kind
        if tune in checks(kn):
            stream.synchronize()
            getattr(runner, tune)(*args, 2)
            torch.cuda.synchronize()
            completed.append(tune)
        for at in (False, True):
            if at and kind == "fp8_nn_dev_fp16":
                continue
            name = kind + ("_at" if at else "")
            if at:
                require(runner.at_runs(kind, m, n, k, m), name)
                runner.at_config(kind, m, n, k, m)
                runner.at_match(kind, m, n, k, m)
            fn = getattr(runner, name)
            call = args + ((m,) if at else ()) + (stream.cuda_stream,)
            fn(*call)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn(*call)
            out.fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            torch.testing.assert_close(out, ref, rtol=0, atol=0, msg=name)
            completed.append(name)
    return sorted(completed, key=checks(kn).index)


def skinny(torch, core, stream):
    n, k = 1024, 2048
    configs = [i for i in range(core.nvfp4_skinny_config_count())
               if core.nvfp4_skinny_config_k_chunk(i) == k
               and core.nvfp4_skinny_config_supports(i, n, k)]
    require(configs, "No dynamic shared memory configuration")
    w = torch.full((n, k // 2), 0x22, dtype=torch.uint8, device="cuda")
    sf = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device="cuda")
    a = torch.ones((48, k), dtype=torch.bfloat16, device="cuda")
    gs = torch.ones(1, device="cuda")
    names = []
    for name, x, scale in [("nvfp4_skinny_gemm", w, sf), ("nvfp4_skinny_gemm_bf16_act", a, gs)]:
        for cfg in configs:
            results = []
            for m in (32, 48):
                out = torch.full((m, n), float("nan"), device="cuda")
                rc = getattr(core, name)(x.data_ptr(), scale.data_ptr(), w.data_ptr(), sf.data_ptr(),
                                         out.data_ptr(), m, n, k, cfg, False, stream.cuda_stream)
                stream.synchronize()
                require(rc == 0 and torch.isfinite(out).all() and out.abs().min() > 0, name)
                results.append(out)
            require(torch.equal(results[0], results[1][:32]), f"{name}: dynamic tile drift")
        names.append(name)
    return names


def decoder(torch, pi, stream):
    names = []
    n, k = 2560, 1024
    cfg = next(i for i in range(pi.pi05_dec_skinny_config_count())
               if pi.pi05_dec_skinny_config_supports(i, n, k))
    chunk = pi.pi05_dec_skinny_config_k_chunk(cfg)
    w = torch.ones((n, k), device="cuda").to(torch.float8_e4m3fn)
    scale = torch.ones(1, device="cuda")
    for m, tiles in ((10, ()), (50, (4,))):
        prefix = "pi05_dec_skinny_" + ("wide_" if tiles else "") + "gemm"
        for bf16 in (False, True):
            name = prefix + ("_bf16_act" if bf16 else "")
            a = torch.ones((m, k), device="cuda").to(torch.bfloat16 if bf16 else w.dtype)
            out = torch.full((k // chunk, m, n), float("nan"), device="cuda")
            args = (a.data_ptr(), scale.data_ptr()) if bf16 else (a.data_ptr(),)
            rc = getattr(pi, name)(*args, w.data_ptr(), out.data_ptr(), m, n, k, cfg,
                                   *tiles, False, stream.cuda_stream)
            stream.synchronize()
            require(rc == 0 and (out == chunk).all(), name)
            names.append(name)
    return names


def fused(torch, core, pi, stream):
    # Packed E2M1 1.0 and E4M3 unit scales, constant across all swizzles.
    m, n, k = 128, 1024, 1024
    def packed(rows, cols, value, divisor):
        return torch.full((rows, cols // divisor), value, dtype=torch.uint8, device="cuda")

    a, b = (packed(rows, k, 0x22, 2) for rows in (m, n))
    sa, sb = (packed(rows, k, 0x38, 16) for rows in (m, n))
    args = (a.data_ptr(), b.data_ptr(), sa.data_ptr(), sb.data_ptr())
    bias = torch.ones(n, device="cuda", dtype=torch.bfloat16)
    res = torch.ones((m, n), device="cuda", dtype=torch.bfloat16)
    alpha = torch.tensor([1 / k], device="cuda")
    norm = torch.tensor([448.], device="cuda")
    handle = stream.cuda_stream
    for schedule in (0, 1):
        out = torch.full_like(res, float("nan"))
        rc = core.nvfp4_gemm_bias_res_bf16out(*args, bias.data_ptr(), res.data_ptr(), out.data_ptr(),
                                              m, n, k, alpha.data_ptr(), 1., schedule, handle)
        stream.synchronize()
        require(rc == 0 and (out == 3).all(), f"bias residual schedule {schedule}")
    for fold in (False, True):
        cols = n // 2 if fold else n
        d, sd = packed(m, cols, 0, 2), packed(m, cols, 0, 16)
        tail = (d.data_ptr(), sd.data_ptr(), m, n, k, alpha.data_ptr())
        if fold:
            rc = pi.nvfp4_gemm_geglu_fold_fp4out(*args, *tail, alpha.data_ptr(), norm.data_ptr(), handle)
        else:
            rc = pi.nvfp4_gemm_bias_gelu_fp4out(*args, bias.data_ptr(), *tail, norm.data_ptr(), handle)
        stream.synchronize()
        require(rc == 0 and (d != 0).all() and (sd != 0).all(), f"FP4 output fold={fold}")
    return ["nvfp4_gemm_bias_res_bf16out", "nvfp4_gemm_bias_gelu_fp4out", "nvfp4_gemm_geglu_fold_fp4out"]



def check_embedding_owners(parts):
    for name in EMBEDDINGS:
        owners = [role for role, part in parts.items() if hasattr(part, name)]
        require(owners == ["core"] and callable(getattr(parts["core"], name)),
                f"{name} must be exported only by core, found {owners}")


def embeddings(torch, core, stream):
    # The captured graph must read the new token IDs on every replay.
    rows, width = 4, 2048
    ids = torch.tensor([0, 2, 1, 3], device="cuda", dtype=torch.int64)
    index = torch.tensor([-1, 1, 0, -1], device="cuda", dtype=torch.int32)
    table = torch.randn(4, width, device="cuda", dtype=torch.bfloat16)
    image = torch.randn(2, width, device="cuda", dtype=torch.bfloat16)
    plain, merged = torch.empty_like(table), torch.empty_like(table)

    def lookup():
        core.embedding_lookup_bf16(ids.data_ptr(), table.data_ptr(), plain.data_ptr(),
                                   rows, width, stream.cuda_stream)
        core.embedding_lookup_merge_bf16(ids.data_ptr(), index.data_ptr(), table.data_ptr(),
                                         image.data_ptr(), merged.data_ptr(), rows, width, 1.5,
                                         stream.cuda_stream)

    lookup()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        lookup()
    for _ in range(2):
        ids.copy_(ids.roll(1))
        graph.replay()
        expected = table.index_select(0, ids)
        torch.testing.assert_close(plain, expected, rtol=0, atol=0)
        mixed = expected * 1.5
        mixed[1:3].copy_(image.flip(0))
        torch.testing.assert_close(merged, mixed, rtol=0, atol=0)
    return list(EMBEDDINGS)


def check_batch_api(native_root, parts, kn):
    # Use the pipeline's own requirements. An incomplete native build otherwise
    # silently takes the row path, making a provider comparison meaningless.
    sys.path.insert(0, str(native_root))
    from flash_rt import flash_rt_fa2 as fa2, flash_rt_kernels as core
    from flash_rt.hosts.lerobot._pi05_batch import missing_entries

    for mod in (core, fa2):
        require(Path(mod.__file__).resolve().parent == native_root / "flash_rt", "Wrong native baseline")
    missing = missing_entries(core, fa2)
    require(not missing, f"Native pi05 batch entries missing: {missing}. Check PERIODIC_STYLE_NORMS and PI05_FUSED_BF16")
    require(bool(core.fp8_kn_available()) == kn, "Native and packaged cuBLASLt probes disagree")
    from types import SimpleNamespace
    view = SimpleNamespace(**(vars(parts["core"]) | vars(parts["pi05"])))
    missing = missing_entries(view, parts["fa2"])
    require(not missing, f"Packaged pi05 batch entries missing: {missing}")
    for role, entry in (("groot_n17", "nvfp4_skinny_partials_attention_batched"), ("fa2", "fwd_fp16_seqused")):
        require(callable(getattr(parts[role], entry, None)), f"Missing {role}.{entry}")
        require(callable(getattr(fa2 if role == "fa2" else core, entry, None)), f"Missing native {entry}")


def run(root, native_root):
    import torch
    import kernels

    require(torch.cuda.get_device_capability() == (12, 0), "Expected SM120")
    cuda = "cu" + torch.version.cuda.replace(".", "")
    require(torch.compiled_with_cxx11_abi(), "Expected Torch CXX11")
    variant = "torch" + "".join(torch.__version__.split(".")[:2]) + f"-cxx11-{cuda}-x86_64-linux"
    artifacts = {}
    builder = resolve(ROOT / PACKAGES[0], None).split("/")[-1].split("#")[0]
    parts = {}
    for role, pkg in zip(ROLES, PACKAGES):
        path = root / pkg
        directory = (path / "build" / variant).resolve()
        metadata = json.loads((directory / "metadata.json").read_text())
        build = metadata["provenance"]
        source = build["kernel"]
        revision = source["sha"]
        require(metadata["name"] == pkg and metadata["version"] == VERSION and
                not source["dirty"] and re.fullmatch("[0-9a-f]{40}", revision) and
                build["kernel-builder"]["sha"] == builder and not build["kernel-builder"]["dirty"],
                f"Unverified build: {pkg}")
        subprocess.run(["git", "diff", "--quiet", revision, "--", "scripts/sm120-triton.nix",
                        *(f"{pkg}/{p}" for p in ("torch-ext", "flake.lock", "flake.nix",
                                                "csrc", "sources.json", "build.toml"))], cwd=ROOT, check=True)
        package = kernels.get_local_kernel(path, trust_remote_code=True)
        require(package._COMPONENT == (SOURCE, VERSION, role), pkg)
        part = parts[role] = package._load_component()
        artifact = Path(part.__file__).resolve()
        require(artifact == directory / (metadata["id"] + ".abi3.so"), str(artifact))
        artifacts[pkg] = digest(artifact)
    core = parts["core"]
    kn = bool(core.fp8_kn_available())
    check_embedding_owners(parts)
    check_batch_api(native_root, parts, kn)
    torch.manual_seed(120)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        passed = gemms(torch, core, kn, stream) + skinny(torch, core, stream)
        passed += decoder(torch, parts["pi05"], stream)
        passed += fused(torch, core, parts["pi05"], stream)
        passed += embeddings(torch, core, stream)
    report = dict(builder=builder, source=SOURCE, version=VERSION, inputs=fingerprint(), cuda=cuda,
                  torch=str(torch.__version__), sm=120, sha256=artifacts, kn=kn, checks=passed)
    verify(report, cuda)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", type=Path)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.components.resolve(), args.native_root.resolve())
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result)
