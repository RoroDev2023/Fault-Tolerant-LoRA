"""Step 15c-fix: pinned hub kernel checks on a fake kernels cache (no download, no GPU)."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import huggingface_hub  # noqa: F401
    import transformers.integrations.hub_kernels  # noqa: F401
    import kernels  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False

EINOPS_VERSION = 1


def _metadata(name, depends=()):
    return {"id": f"_{name.replace('-', '_')}_test", "name": name, "version": 1, "license": "MIT", "python-depends": [],
            "backend": {"type": "cuda"}, "kernel-depends": list(depends)}


def make_fake_kernel_cache(root, revisions=None, refs=None, einops_dep=None):
    """A kernels cache laid out like the Hub cache: refs/vN files and snapshots/<rev>/build/<variant>/{metadata.json,...}."""
    from fault_lora.evaluation import inkling2_kernels as K

    revisions = dict(K.PINNED_KERNELS, **(revisions or {}))
    refs = refs if refs is not None else {"kernels-community/activation": {"v2": revisions["kernels-community/activation"]},
                                          "kernels-community/mamba-ssm": {"v7": revisions["kernels-community/mamba-ssm"]},
                                          "kernels-community/einops": {f"v{EINOPS_VERSION}": revisions["kernels-community/einops"]}}
    einops_dep = einops_dep or {"repo-id": "kernels-community/einops", "version": EINOPS_VERSION}
    for repo, revision in revisions.items():
        if revision is None:
            continue
        directory = K.repo_dir(root, repo)
        variant = directory / "snapshots" / revision / "build" / K.BUILD_VARIANT
        variant.mkdir(parents=True)
        name = repo.split("/")[1]
        depends = [einops_dep] if name == "mamba-ssm" else []
        (variant / "metadata.json").write_text(json.dumps(_metadata(name, depends)))
        (variant / "__init__.py").write_text(f"# {name}\n")
        for ref, commit in refs.get(repo, {}).items():
            (directory / "refs").mkdir(parents=True, exist_ok=True)
            (directory / "refs" / ref).write_text(commit)
    return Path(root)


@unittest.skipUnless(HAVE, "needs transformers >= 5.24, huggingface_hub and kernels (.venv-inkling)")
class KernelProvenanceTests(unittest.TestCase):
    def setUp(self):
        from fault_lora.evaluation import inkling2_kernels as K

        self.K = K
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.versions = dict(K.EXPECTED_REQUESTED_VERSIONS)

    def test_installed_transformers_requests_the_expected_versions(self):
        versions, error = self.K.requested_versions()
        self.assertIsNone(error)
        self.assertEqual(versions, self.K.EXPECTED_REQUESTED_VERSIONS)

    def test_complete_cache_passes_and_records_revisions(self):
        cache = make_fake_kernel_cache(self.tmp)
        record = self.K.require_kernels(cache, self.versions)
        self.assertTrue(record["ok"])
        for repo, revision in self.K.PINNED_KERNELS.items():
            entry = record["kernels"][repo]
            self.assertEqual(entry["revision"], revision)
            self.assertEqual(entry["files"], 2)
            self.assertRegex(entry["files_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(record["kernels"]["kernels-community/mamba-ssm"]["kernel_depends"],
                         [["kernels-community/einops", "version", EINOPS_VERSION]])
        short = self.K.short_record(record)
        self.assertEqual({r: k["revision"] for r, k in short["kernels"].items()}, self.K.PINNED_KERNELS)

    def test_missing_kernel_fails_with_clear_message(self):
        cache = make_fake_kernel_cache(self.tmp, revisions={"kernels-community/einops": None},
                                       refs={"kernels-community/activation": {"v2": self.K.PINNED_KERNELS["kernels-community/activation"]},
                                             "kernels-community/mamba-ssm": {"v7": self.K.PINNED_KERNELS["kernels-community/mamba-ssm"]}})
        with self.assertRaises(self.K.KernelProvenanceError) as caught:
            self.K.require_kernels(cache, self.versions)
        message = str(caught.exception)
        self.assertIn("kernels-community/einops: missing", message)
        self.assertIn("00b_prefetch_kernels", message)

    def test_other_revision_fails(self):
        other = "0" * 40
        cache = make_fake_kernel_cache(self.tmp, refs={
            "kernels-community/activation": {"v2": other},
            "kernels-community/mamba-ssm": {"v7": self.K.PINNED_KERNELS["kernels-community/mamba-ssm"]},
            "kernels-community/einops": {"v1": self.K.PINNED_KERNELS["kernels-community/einops"]}})
        with self.assertRaisesRegex(self.K.KernelProvenanceError, f"refs/v2 -> {other}, pinned"):
            self.K.require_kernels(cache, self.versions)

    def test_only_other_snapshot_present_fails(self):
        other = "1" * 40
        cache = make_fake_kernel_cache(self.tmp, revisions={"kernels-community/mamba-ssm": other},
                                       refs={"kernels-community/mamba-ssm": {"v7": other}})
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "mamba-ssm: missing"):
            self.K.require_kernels(cache, self.versions)

    def test_dependency_pinned_by_other_revision_fails(self):
        cache = make_fake_kernel_cache(self.tmp, einops_dep={"repo-id": "kernels-community/einops", "revision": "f" * 40})
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "dependency of kernels-community/mamba-ssm"):
            self.K.require_kernels(cache, self.versions)

    def test_unpinned_kernel_requested_fails(self):
        cache = make_fake_kernel_cache(self.tmp)
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "no pinned revision"):
            self.K.require_kernels(cache, dict(self.versions, **{"kernels-community/other": 1}))

    def test_write_ref(self):
        cache = make_fake_kernel_cache(self.tmp)
        repo = "kernels-community/activation"
        self.assertEqual(self.K.write_ref(cache, repo, "v2", "a" * 40), self.K.PINNED_KERNELS[repo])
        self.assertEqual((self.K.repo_dir(cache, repo) / "refs" / "v2").read_text(), "a" * 40)
        self.assertEqual(self.K.write_ref(cache, repo, "v3", "b" * 40), None)

    def test_variant_path_revision(self):
        path = self.K.repo_dir(self.tmp, "kernels-community/einops") / "snapshots" / "abc" / "build" / self.K.BUILD_VARIANT
        self.assertEqual(self.K.revision_of_variant_path(path), ("kernels--kernels-community--einops", "abc"))
        with self.assertRaises(self.K.KernelProvenanceError):
            self.K.revision_of_variant_path(self.tmp / "local" / "build")

    def test_run_record_fails_for_jobs_and_records_for_setup(self):
        from fault_lora.evaluation import inkling2_hpc as H

        with mock.patch.dict(os.environ, {"KERNELS_CACHE": str(self.tmp)}):
            record = H.run_record("setup")
            self.assertFalse(record["kernels"]["ok"])
            with self.assertRaises(self.K.KernelProvenanceError):
                H.run_record("load_check")
            make_fake_kernel_cache(self.tmp)
            record = H.run_record("load_check")
        self.assertTrue(record["kernels"]["ok"])
        self.assertEqual(record["kernels"]["kernels"]["kernels-community/einops"]["revision"],
                         self.K.PINNED_KERNELS["kernels-community/einops"])


if __name__ == "__main__":
    unittest.main()
