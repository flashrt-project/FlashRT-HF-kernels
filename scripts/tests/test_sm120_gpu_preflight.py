"""Offline checks for the pre-billing gate. No credentials or GPU needed."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_sm120_release as release
import sm120_gpu_preflight as gpu


class PreflightTest(unittest.TestCase):
    def setUp(self):
        self.report = dict(sm=120, version=4, source=gpu.SOURCE, inputs=gpu.fingerprint(),
                           builder=gpu.resolve(gpu.ROOT / gpu.PACKAGES[0], None).split("/")[-1].split("#")[0],
                           torch="2.11.0+cu128", cuda="cu128", kn=False, checks=gpu.checks(False),
                           sha256={pkg: "a" * 64 for pkg in gpu.PACKAGES})

    def test_one_report_per_requested_family(self):
        with patch.dict(os.environ, SM120_GPU_REPORTS=json.dumps([self.report])):
            gpu.gate(["cu128", "cu128"])
            with self.assertRaisesRegex(SystemExit, "cu132"):
                gpu.gate(["cu128", "cu132"])

    def test_reject_stale_or_incomplete(self):
        for key, value in dict(sm=121, version=1, source="old", inputs="stale",
                               kn=True, checks=gpu.checks(False)[:-1], sha256={}).items():
            with self.subTest(key=key), self.assertRaises(SystemExit):
                gpu.verify(dict(self.report, **{key: value}), "cu128")

    def test_embeddings_are_available_without_loading_either_model(self):
        from types import SimpleNamespace

        parts = {role: SimpleNamespace() for role in gpu.ROLES}
        for name in gpu.EMBEDDINGS:
            setattr(parts["core"], name, Mock())
        gpu.check_embedding_owners(parts)
        for name in gpu.EMBEDDINGS:
            with self.subTest(name=name):
                delattr(parts["core"], name)
                with self.assertRaisesRegex(SystemExit, name):
                    gpu.check_embedding_owners(parts)
                setattr(parts["core"], name, Mock())
                setattr(parts["groot_n17"], name, Mock())
                with self.assertRaisesRegex(SystemExit, name):
                    gpu.check_embedding_owners(parts)
                delattr(parts["groot_n17"], name)

    def test_missing_v4_on_public_repo(self):
        api = Mock()
        api.repo_info.side_effect = [release.RevisionNotFoundError("missing", response=Mock()), Mock(private=False)]
        result = release.inventory(api, gpu.PACKAGES[0], "unused", [])
        self.assertEqual(result["existing"], {})
        self.assertEqual(api.repo_info.call_args_list[0].kwargs["revision"], "v4")
        api.list_repo_files.assert_not_called()

    def test_network_errors_do_not_plan_a_rebuild(self):
        api = Mock()
        api.repo_info.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            release.revision_info(api, "flashrt/" + gpu.PACKAGES[0])
