"""Offline tests for the public SM120 build planner."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_sm120_release as release
from audit_hub_variant_matrix import DEFAULT_VARIANTS


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.old = "torch211-cxx11-cu130-x86_64-linux"
        self.snapshots = {p: {"existing": {self.old: "old"}} for p in release.PACKAGES}

    def batches(self, variants="", package=release.BUNDLE):
        return release.plan(DEFAULT_VARIANTS, self.snapshots, package, variants)[2]

    def test_complete_matrix_minus_existing(self):
        groups = self.batches()
        self.assertEqual({g["cuda"]: len(g["pairs"].split()) for g in groups},
                         {"cu128": 4, "cu130": 8, "cu132": 8})
        pairs = [pair for group in groups for pair in group["pairs"].split()]
        self.assertEqual(len(set(pairs)), 20)
        self.assertFalse(any(self.old in pair for pair in pairs))

    def test_recovery_after_partial_build(self):
        variant = DEFAULT_VARIANTS[0]
        pkg = release.PACKAGES[0]
        self.snapshots[pkg]["existing"][variant] = "new"
        self.assertEqual(self.batches(variant, pkg), [])
        self.assertEqual(len(self.batches(variant)[0]["pairs"].split()), 3)

    def test_no_repeat(self):
        self.assertEqual(self.batches(self.old), [])
        v = DEFAULT_VARIANTS[-1]
        self.assertEqual(self.batches(v), self.batches(f"{v}, {v}"))

    def test_invalid_selection(self):
        for value in ("torch211-cxx11-cu126-x86_64-linux", "cu128", "bogus", self.old + ","):
            with self.assertRaises(SystemExit):
                self.batches(value)

    def test_broken_artifact_does_not_trigger_rebuild(self):
        api = Mock()
        api.repo_info.return_value.private = False
        api.list_repo_files.return_value = [f"build/{self.old}/unexpected.so"]
        with self.assertRaisesRegex(SystemExit, "Incomplete build directories"):
            release.inventory(api, release.PACKAGES[0], "unused", DEFAULT_VARIANTS)

    def test_rerun_fails_before_submission(self):
        api = Mock()
        api.whoami.return_value = {"name": "liangsu9988", "orgs": [{"name": "flashrt", "roleInOrg": "admin"}]}
        api.list_jobs.return_value = []
        api.list_repo_files.return_value = [f"build/{self.old}/metadata.json"]
        with unittest.mock.patch.object(release, "check_access"):
            with self.assertRaisesRegex(SystemExit, "Stale plan"):
                release.check_batch(api, f"{release.PACKAGES[0]}:{self.old}")
            release.check_batch(api, f"{release.PACKAGES[0]}:{DEFAULT_VARIANTS[-1]}")

    def test_billing_guard(self):
        api = Mock()
        api.whoami.return_value = {"name": "liangsu9988", "orgs": [{"name": "flashrt", "roleInOrg": "write"}]}
        for stage in ("PENDING", "SCHEDULING", "STARTING", "RUNNING"):
            api.list_jobs.return_value = [Mock(flavor="cpu-xl", status=Mock(stage=stage))]
            with self.assertRaisesRegex(SystemExit, "existing cpu-xl"):
                release.check_access(api, (), True)


if __name__ == "__main__":
    unittest.main()
