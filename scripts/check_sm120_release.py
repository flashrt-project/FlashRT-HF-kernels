"""Validate one private SM120 release before any billed work."""
import os
import sys

from huggingface_hub import HfApi
from huggingface_hub.utils import build_hf_headers, get_session


def main(packages):
    api = HfApi(token=os.environ["HF_TOKEN"])
    account = api.whoami()
    if account["name"] != "liangsu9988" or not any(
        o["name"] == "flashrt" and o.get("roleInOrg") in ("admin", "write")
        for o in account["orgs"]
    ):
        raise SystemExit("Check HF Jobs identity and flashrt write access")
    mirror = os.environ["MIRROR_ONLY"] == "true"
    if not mirror and any(
        j.status.stage.lower() in ("pending", "running", "starting") and j.flavor == "cpu-xl"
        for j in api.list_jobs(namespace=account["name"])
    ):
        raise SystemExit("Check existing CPU jobs before submitting")
    for package in packages:
        repo = "flashrt/" + package
        for kind in ("kernel", "model"):
            get_session().get(
                f"{api.endpoint}/api/{kind}s/{repo}/auth-check/write",
                headers=build_hf_headers(token=os.environ["HF_TOKEN"]),
            ).raise_for_status()
            if not api.repo_info(repo, repo_type=kind).private:
                raise SystemExit(f"Expected a private {kind} repository for {repo}")
            branches = api.list_repo_refs(repo, repo_type=kind).branches
            if any(b.name == "v1" for b in branches):
                if not mirror:
                    raise SystemExit(f"{repo} already has a {kind} candidate")
            elif mirror and kind == "kernel":
                raise SystemExit(f"Missing kernel v1 for {repo}")
        print(f"Checked {repo}")


if __name__ == "__main__":
    main(sys.argv[1:])
