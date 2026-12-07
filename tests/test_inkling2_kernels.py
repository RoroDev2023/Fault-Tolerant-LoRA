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


def make_fake_kernel_cache(root, revisions=None, refs=None, einops_dep=None, builds=None):
    """A kernels cache laid out like the Hub cache: refs/vN files and snapshots/<rev>/build/<build>/{metadata.json,...},
    each kernel in its own pinned build folder unless ``builds`` says otherwise."""
    from fault_lora.evaluation import inkling2_kernels as K

    revisions = dict(K.PINNED_KERNELS, **(revisions or {}))
    builds = dict(K.PINNED_BUILDS, **(builds or {}))
    refs = refs if refs is not None else {"kernels-community/activation": {"v2": revisions["kernels-community/activation"]},
                                          "kernels-community/mamba-ssm": {"v7": revisions["kernels-community/mamba-ssm"]},
                                          "kernels-community/einops": {f"v{EINOPS_VERSION}": revisions["kernels-community/einops"]}}
    einops_dep = einops_dep or {"repo-id": "kernels-community/einops", "version": EINOPS_VERSION}
    for repo, revision in revisions.items():
        if revision is None:
            continue
        directory = K.repo_dir(root, repo)
        variant = directory / "snapshots" / revision / "build" / builds[repo]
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
        # the kernels package's selection needs a CUDA node; here it is replaced by "selects the pinned build"
        self.pinned_selector = lambda snapshot: (K.PINNED_BUILDS[self._repo_of(snapshot)], ["fake: pinned build accepted"])
        self.check = dict(selector=self.pinned_selector, enforce_selection=True, package_version=K.KERNELS_PACKAGE_VERSION)

    def _repo_of(self, snapshot):
        folder = Path(snapshot).parents[1].name
        return next(r for r in self.K.PINNED_KERNELS if self.K.repo_dir(self.tmp, r).name == folder)

    def test_installed_transformers_requests_the_expected_versions(self):
        versions, error = self.K.requested_versions()
        self.assertIsNone(error)
        self.assertEqual(versions, self.K.EXPECTED_REQUESTED_VERSIONS)

    def test_complete_cache_passes_and_records_revisions(self):
        cache = make_fake_kernel_cache(self.tmp)
        record = self.K.require_kernels(cache, self.versions, **self.check)
        self.assertTrue(record["ok"])
        for repo, revision in self.K.PINNED_KERNELS.items():
            entry = record["kernels"][repo]
            self.assertEqual(entry["revision"], revision)
            self.assertEqual(entry["build"], self.K.PINNED_BUILDS[repo])
            self.assertEqual(entry["selected_build"], self.K.PINNED_BUILDS[repo])
            self.assertEqual(entry["builds_in_snapshot"], [self.K.PINNED_BUILDS[repo]])
            self.assertEqual(entry["files"], 2)
            self.assertRegex(entry["files_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(record["kernels"]["kernels-community/mamba-ssm"]["kernel_depends"],
                         [["kernels-community/einops", "version", EINOPS_VERSION]])
        short = self.K.short_record(record)
        self.assertEqual({r: k["revision"] for r, k in short["kernels"].items()}, self.K.PINNED_KERNELS)
        self.assertEqual({r: k["build"] for r, k in short["kernels"].items()}, self.K.PINNED_BUILDS)
        self.assertEqual(short["kernels_package"], {"installed": "0.19.1", "pinned": "0.19.1"})

    def test_pinned_builds_measured_on_the_cluster(self):
        self.assertEqual(self.K.PINNED_BUILDS, {"kernels-community/activation": "torch-stable-abi210-cu130-x86_64-linux",
                                                "kernels-community/einops": "torch-cuda",
                                                "kernels-community/mamba-ssm": "torch214-cu130-x86_64-linux"})
        self.assertEqual(len(set(self.K.PINNED_BUILDS.values())), 3)

    def test_each_kernel_in_its_own_build_folder(self):
        """One case per kernel: its pinned build folder is found, and the old global torch214 folder is not assumed."""
        cache = make_fake_kernel_cache(self.tmp)
        record = self.K.require_kernels(cache, self.versions, **self.check)
        for repo, build in self.K.PINNED_BUILDS.items():
            with self.subTest(repo=repo):
                entry = record["kernels"][repo]
                self.assertTrue(entry["variant_dir"].endswith(f"/snapshots/{self.K.PINNED_KERNELS[repo]}/build/{build}"))
                self.assertTrue(Path(entry["variant_dir"]).is_dir())

    def test_wrong_build_folder_fails(self):
        """One case per kernel: the right revision but another build folder fails, naming the folder found."""
        wrong = {"kernels-community/activation": "torch214-cu130-x86_64-linux", "kernels-community/einops": "torch214-cu130-x86_64-linux",
                 "kernels-community/mamba-ssm": "torch-stable-abi210-cu130-x86_64-linux"}
        for repo, build in wrong.items():
            with self.subTest(repo=repo):
                root = self.tmp / repo.split("/")[1]
                cache = make_fake_kernel_cache(root, builds={repo: build})
                with self.assertRaises(self.K.KernelProvenanceError) as caught:
                    self.K.require_kernels(cache, self.versions, **dict(self.check, enforce_selection=False))
                message = str(caught.exception)
                self.assertIn(f"{repo}: missing", message)
                self.assertIn(f"pinned build {self.K.PINNED_BUILDS[repo]}; the snapshot has ['{build}']", message)

    def test_runtime_selection_must_equal_the_pinned_build(self):
        cache = make_fake_kernel_cache(self.tmp)
        other = lambda snapshot: ("torch-cpu", ["torch-stable-abi210-cu130-x86_64-linux: rejected (fake)", "torch-cpu: accepted"])
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "selects build torch-cpu on this node, pinned"):
            self.K.require_kernels(cache, self.versions, **dict(self.check, selector=other))
        record = self.K.require_kernels(cache, self.versions, **dict(self.check, selector=other, enforce_selection=False))
        self.assertEqual(record["kernels"]["kernels-community/einops"]["selected_build"], "torch-cpu")   # recorded only
        self.assertFalse(record["kernels"]["kernels-community/einops"]["selection_enforced"])

    def test_selection_asks_the_kernels_package(self):
        """selected_build returns what kernels' resolve_variant picks from the snapshot's build folders on this machine."""
        from kernels._internals.variants import get_variants_local, resolve_variant

        cache = make_fake_kernel_cache(self.tmp)
        for repo, revision in self.K.PINNED_KERNELS.items():
            snapshot = self.K.repo_dir(cache, repo) / "snapshots" / revision
            chosen, trace = self.K.selected_build(snapshot)
            expected, _ = resolve_variant(get_variants_local(snapshot / "build"))
            self.assertEqual(chosen, expected.variant_str if expected else None)
            self.assertEqual(len(trace), 1)

    def test_kernels_package_version_is_pinned(self):
        cache = make_fake_kernel_cache(self.tmp)
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "kernels package 0.20.0, pinned 0.19.1"):
            self.K.require_kernels(cache, self.versions, **dict(self.check, package_version="0.20.0"))
        self.assertEqual(self.K.kernels_package_version(), self.K.KERNELS_PACKAGE_VERSION)
        self.assertIn(f"kernels=={self.K.KERNELS_PACKAGE_VERSION}", (ROOT / "requirements-inkling.txt").read_text().splitlines())

    def test_missing_kernel_fails_with_clear_message(self):
        cache = make_fake_kernel_cache(self.tmp, revisions={"kernels-community/einops": None},
                                       refs={"kernels-community/activation": {"v2": self.K.PINNED_KERNELS["kernels-community/activation"]},
                                             "kernels-community/mamba-ssm": {"v7": self.K.PINNED_KERNELS["kernels-community/mamba-ssm"]}})
        with self.assertRaises(self.K.KernelProvenanceError) as caught:
            self.K.require_kernels(cache, self.versions, **self.check)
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
            self.K.require_kernels(cache, self.versions, **self.check)

    def test_only_other_snapshot_present_fails(self):
        other = "1" * 40
        cache = make_fake_kernel_cache(self.tmp, revisions={"kernels-community/mamba-ssm": other},
                                       refs={"kernels-community/mamba-ssm": {"v7": other}})
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "mamba-ssm: missing"):
            self.K.require_kernels(cache, self.versions, **self.check)

    def test_dependency_pinned_by_other_revision_fails(self):
        cache = make_fake_kernel_cache(self.tmp, einops_dep={"repo-id": "kernels-community/einops", "revision": "f" * 40})
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "dependency of kernels-community/mamba-ssm"):
            self.K.require_kernels(cache, self.versions, **self.check)

    def test_unpinned_kernel_requested_fails(self):
        cache = make_fake_kernel_cache(self.tmp)
        with self.assertRaisesRegex(self.K.KernelProvenanceError, "no pinned revision"):
            self.K.require_kernels(cache, dict(self.versions, **{"kernels-community/other": 1}), **self.check)

    def test_write_ref(self):
        cache = make_fake_kernel_cache(self.tmp)
        repo = "kernels-community/activation"
        self.assertEqual(self.K.write_ref(cache, repo, "v2", "a" * 40), self.K.PINNED_KERNELS[repo])
        self.assertEqual((self.K.repo_dir(cache, repo) / "refs" / "v2").read_text(), "a" * 40)
        self.assertEqual(self.K.write_ref(cache, repo, "v3", "b" * 40), None)

    def test_variant_path_revision(self):
        path = self.K.repo_dir(self.tmp, "kernels-community/einops") / "snapshots" / "abc" / "build" / "torch-cuda"
        self.assertEqual(self.K.revision_of_variant_path(path), ("kernels--kernels-community--einops", "abc", "torch-cuda"))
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
        for repo, revision in self.K.PINNED_KERNELS.items():            # repo, revision and build folder per kernel
            entry = record["kernels"]["kernels"][repo]
            self.assertEqual((entry["repo"], entry["revision"], entry["build"]), (repo, revision, self.K.PINNED_BUILDS[repo]))
            self.assertIn("selected_build", entry)


if __name__ == "__main__":
    unittest.main()
