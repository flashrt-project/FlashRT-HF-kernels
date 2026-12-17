"""Cross-check Linux x86-64 pipeline binaries against kernel-builder's ABI tables.

Run alongside kernel-builder check-abi. Read the dynamic table even when
the linker stripped the static symbol table. Never execute the candidate.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib


def read_policy(builder: Path, revision: str):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a full kernel-builder commit")

    def read(name):
        return subprocess.check_output(
            ["git", "-C", str(builder), "show",
             f"{revision}:kernel-abi-check/src/{name}"], text=True
        )

    tables = json.loads(read("manylinux/manylinux-policy.json"))
    policy = next(p for p in tables if p["name"] == "manylinux_2_28")
    abi = tomllib.loads(read("python_abi/stable_abi.toml"))
    symbols = {k: tuple(map(int, v["added"].split(".")))
               for kind in ("function", "data") for k, v in abi[kind].items()}
    return policy["symbol_versions"]["x86_64"], symbols


def violations(names, versions, symbols):
    errors = set()
    for name in names:
        symbol, _, tag = name.partition("@")
        library, _, version = tag.partition("_")
        if library in versions and version not in versions[library]:
            errors.add(f"manylinux_2_28: {name}")
        if symbol.startswith(("Py", "_Py")):
            if symbol not in symbols:
                errors.add(f"non-abi3: {symbol}")
            elif symbols[symbol] > (3, 9):
                errors.add(f"newer than Python 3.9: {symbol}")
    return sorted(errors)


def inspect_elf(path, versions, symbols):
    with path.open("rb") as f:
        header = f.read(20)
        if (header[:6] != b"\x7fELF\x02\x01" or header[16:20] != b"\x03\x00\x3e\x00"):
            raise ValueError(f"expected a Linux x86-64 shared library: {path}")
        f.seek(0)
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    output = subprocess.check_output(
        ["readelf", "--dyn-syms", "--wide", str(path.resolve())], text=True
    )
    names = re.findall(r"^\s*\d+:\s+\S+\s+\d+\s+\S+\s+\S+\s+\S+\s+UND[ \t]+(\S+)", output, re.M)
    if not names:
        raise ValueError(f"no dynamic imports found: {path}")
    return {"file": path.name, "sha256": digest, "imports": len(names),
            "violations": violations(names, versions, symbols)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builder", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Full builder commit from flake.lock")
    parser.add_argument("--package", type=Path, help="Also require a matching kernel-builder pin")
    parser.add_argument("libraries", nargs="+", type=Path)
    args = parser.parse_args()
    if args.package:
        lock = json.loads((args.package / "flake.lock").read_text())
        pinned = lock["nodes"]["kernel-builder"]["locked"]["rev"]
        if args.revision != pinned:
            parser.error(f"kernel-builder revision differs from flake.lock ({pinned})")
    versions, symbols = read_policy(args.builder, args.revision)
    results = [inspect_elf(path, versions, symbols) for path in args.libraries]
    print(json.dumps({"builder": args.revision, "libraries": results}, indent=2))
    return int(any(row["violations"] for row in results))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f"Unable to verify ABI: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
