"""Read-only SM120 coverage plan. The CLI never submits builds or uploads files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RevisionNotFoundError
from huggingface_hub.utils import build_hf_headers, get_session

from audit_hub_variant_matrix import build_variants
from resolve_kernel_builder_ref import resolve

from sm120_gpu_preflight import PACKAGES, VERSION, gate

REVISION = f"v{VERSION}"
BUNDLE = "lerobot-sm120"
VARIANT = re.compile(r"torch\d+-cxx11-(cu\d+)-x86_64-linux")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def matrix(local_builder):
    variants = None
    owners = set()
    builder = resolve(Path(PACKAGES[0]), None)
    for pkg in PACKAGES:
        root = Path(pkg)
        cfg = tomllib.loads((root / "build.toml").read_text())
        general = cfg["general"]
        require(general["hub"]["repo-id"] == "flashrt/" + pkg and general["version"] == VERSION,
                f"Unexpected v4 destination for {pkg}")
        arch = "12.0" if pkg == "flashrt-fa2-sm120" else "12.0a"
        require(general["cuda"] == {"minver": "12.8"}, f"Unexpected CUDA bounds: {pkg}")
        manifest = json.loads((root / "sources.json").read_text())
        for source, checksum in manifest.items():
            require(hashlib.sha256((root / source).read_bytes()).hexdigest() == checksum,
                    f"Stale source manifest: {pkg}/{source}")
        for target in cfg["kernel"].values():
            require(target["cuda-capabilities"] == [arch] and target["cuda-minver"] == "12.8"
                    and "cuda-maxver" not in target, f"Unexpected CUDA target: {pkg}")
            require(not any(re.search(r"gencode|gpu-architecture|gpu-code|^-arch", flag)
                            for flag in target.get("cuda-flags", [])), f"Architecture override: {pkg}")
            for src in target["src"]:
                require(src in manifest and src not in owners, f"Untracked or repeated source: {src}")
                owners.add(src)
        require(set(manifest) == {str(path.relative_to(root)) for path in (root / "csrc").rglob("*")
                                  if path.is_file()}, f"Source manifest coverage mismatch: {pkg}")
        require(resolve(root, None) == builder, f"Builder pin mismatch: {pkg}")
        cmd = [local_builder] if local_builder else ["nix", "run", builder, "--"]
        subprocess.run(cmd + ["check-config", "."], cwd=root, check=True)
        available = set(subprocess.check_output(cmd + ["list-variants"], text=True, cwd=root).split())
        require(available and all(VARIANT.fullmatch(v) for v in available), f"Unexpected Linux matrix: {available}")
        require(all(resolve(root, v) == builder for v in available), "Variant-specific builder mismatch")
        require(variants is None or variants == available, f"Matrix mismatch: {pkg} {available ^ (variants or set())}")
        variants = available
    return builder, sorted(variants)


def compatible_source(pkg, sha):
    """Only allow changes outside the build inputs since this artifact."""
    return subprocess.run(["git", "diff", "--quiet", sha, "--", "scripts/sm120-triton.nix",
                           *(f"{pkg}/{p}" for p in ("torch-ext", "flake.lock", "flake.nix",
                                                    "csrc", "sources.json", "build.toml"))]).returncode == 0


def revision_info(api, repo):
    try:
        return api.repo_info(repo, revision=REVISION, repo_type="kernel")
    except RevisionNotFoundError:
        # Only a missing version on an accessible public repository is a new release.
        require(not api.repo_info(repo, repo_type="kernel").private, f"Expected public kernel: {repo}")
        return None


def inventory(api, pkg, builder, variants):
    repo = "flashrt/" + pkg
    info = revision_info(api, repo)
    if info is None:
        return {"revision": None, "existing": {}}
    require(not info.private, f"Expected public kernel: {repo}")
    files = set(api.list_repo_files(repo, revision=info.sha, repo_type="kernel"))
    present = build_variants(files)
    directories = {f.split("/")[1] for f in files if f.startswith("build/") and f.count("/") >= 2}
    require(directories == present, f"Incomplete build directories: {repo} {directories ^ present}")
    require(not present.difference(variants), f"Review retired variants: {repo} {present.difference(variants)}")
    sources = {}
    for variant in sorted(present):
        folder = f"build/{variant}/"
        name = folder + "metadata.json"
        require(name in files, f"Incomplete artifact: {repo}/{variant}")
        path = hf_hub_download(repo, name, repo_type="kernel", revision=info.sha, token=api.token)
        md = json.loads(Path(path).read_text())
        provenance = md["provenance"]
        source = provenance["kernel"]
        tool = provenance["kernel-builder"]
        arch = "12.0" if pkg == "flashrt-fa2-sm120" else "12.0a"
        require(md["name"] == pkg and md["version"] == VERSION
                and md["backend"] == {"type": "cuda", "archs": [arch]}
                and not source["dirty"] and not tool["dirty"]
                and tool["sha"] == builder.split("/")[-1].split("#")[0]
                and re.fullmatch("[0-9a-f]{40}", source["sha"]),
                f"Review incompatible metadata: {repo}/{variant}")
        entries = {f[len(folder):] for f in files if f.startswith(folder)}
        require(md["digest"]["algorithm"] == "sha256"
                and set(md["digest"]["files"]).issubset(entries)
                and {f for f in entries if f.endswith(".so")} == {md["id"] + ".abi3.so"}
                and md["id"] + ".abi3.so" in md["digest"]["files"],
                f"Review incomplete variant: {repo}/{variant}")
        require(compatible_source(pkg, source["sha"]), f"Review source drift: {repo}/{variant}")
        sources[variant] = source["sha"]
    return {"revision": info.sha, "existing": sources}


def plan(variants, snapshots, package, requested):
    selected = set(variants)
    if requested.strip():
        selected = {v.strip() for v in requested.split(",")}
        require(selected.issubset(variants), f"Unsupported variants: {selected.difference(variants)}")
    groups = {}
    missing = {}
    for pkg in PACKAGES:
        existing = snapshots[pkg]["existing"]
        missing[pkg] = [v for v in variants if v not in existing]
    for variant in variants:
        if variant not in selected:
            continue
        for pkg in PACKAGES:
            if package in (BUNDLE, pkg) and variant in missing[pkg]:
                cuda = VARIANT.fullmatch(variant).group(1)
                groups.setdefault(cuda, []).append(f"{pkg}:{variant}")
    batches = [{"cuda": cuda, "pairs": " ".join(pairs)} for cuda, pairs in groups.items()]
    return missing, sorted(selected), batches


def check_access(api, packages, billing):
    account = api.whoami()
    require(account["name"] == "liangsu9988" and any(
        o["name"] == "flashrt" and o.get("roleInOrg") in ("admin", "write")
        for o in account["orgs"]
    ), "Check HF Jobs identity and flashrt write access")
    if billing:
        require(not any(j.status.stage.lower() in ("pending", "running", "starting", "scheduling")
                        and j.flavor == "cpu-xl" for j in api.list_jobs(namespace=account["name"])),
                "Check existing cpu-xl jobs before submitting")
    for pkg in packages:
        for kind in ("kernel", "model"):
            repo = "flashrt/" + pkg
            require(not api.repo_info(repo, repo_type=kind).private, f"Expected public {kind}: {repo}")
            get_session().get(f"{api.endpoint}/api/{kind}s/{repo}/auth-check/write",
                              headers=build_hf_headers(token=api.token)).raise_for_status()


def check_batch(api, pairs):
    """A rerun of just the paid step can reuse an old Actions plan."""
    packages = {}
    for pair in pairs.split():
        pkg, variant = pair.split(":")
        require(pkg in PACKAGES and VARIANT.fullmatch(variant), f"Invalid pair: {pair}")
        packages.setdefault(pkg, set()).add(variant)
    require(packages, "Empty build request")
    check_access(api, packages, True)
    for pkg, variants in packages.items():
        info = revision_info(api, "flashrt/" + pkg)
        if info is None:
            continue
        files = api.list_repo_files("flashrt/" + pkg, revision=info.sha, repo_type="kernel")
        present = {f.split("/")[1] for f in files if f.startswith("build/") and f.count("/") >= 2}
        require(not present.intersection(variants), f"Stale plan for {pkg}. Recompute missing variants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default=BUNDLE, choices=(BUNDLE, *PACKAGES))
    parser.add_argument("--variants", default="")
    parser.add_argument("--local-builder", help="Absolute path to the pinned CLI for local planning")
    parser.add_argument("--check-batch", help="Reject stale Actions batches before submission")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("plan", "build", "mirror"), default="plan")
    args = parser.parse_args()
    if args.check_batch is not None:
        gate(VARIANT.fullmatch(p.split(":")[1]).group(1) for p in args.check_batch.split())
        check_batch(HfApi(token=os.environ["HF_TOKEN"]), args.check_batch)
        return
    require(not args.local_builder or args.mode == "plan", "CI must resolve the locked builder")
    builder, variants = matrix(args.local_builder)
    api = HfApi(token=False if args.mode == "plan" else os.environ["HF_TOKEN"])
    snapshots = {p: inventory(api, p, builder, variants) for p in PACKAGES}
    missing, selected, batches = plan(variants, snapshots, args.package, args.variants)
    packages = PACKAGES if args.package == BUNDLE else (args.package,)
    report = dict(builder=builder, variants=variants, packages=snapshots, missing=missing, batches=batches)
    for p in PACKAGES:
        print(p, "present", sorted(snapshots[p]["existing"]), "missing", missing[p])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.mode == "plan":
        return
    if args.mode == "mirror":
        require(not batches, "Cannot mirror missing variants")
    if args.mode == "build" and batches:
        gate(batch["cuda"] for batch in batches)
    check_access(api, packages, args.mode == "build" and bool(batches))
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print("builder=" + builder, file=out)
        print("batches=" + json.dumps(batches), file=out)
        print("packages=" + " ".join(packages), file=out)
        print("variants=" + " ".join(selected), file=out)


if __name__ == "__main__":
    main()
