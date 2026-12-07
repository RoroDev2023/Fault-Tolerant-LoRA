"""Step 15c-fix: pinned Hugging Face hub kernels for the offline Inkling 2 Mini jobs (provenance and checks).

``from_pretrained`` of Inkling2Loop on CUDA pulls hub kernels through the ``kernels`` package. In transformers
5.26.0 (``integrations/hub_kernels.py``, ``_build_kernel_mapping``) the model's layers ask for
``kernels-community/activation`` by version 2 (SiLU) and ``kernels-community/mamba-ssm`` by version 7
(``causal_conv1d_fn`` / ``causal_conv1d_update``); mamba-ssm's build metadata lists ``kernels-community/einops`` as
a kernel dependency. Offline, ``kernels`` resolves "version N" through the cache file ``refs/vN`` of the repo
(``kernels/_internals/_versions.py``, ``_get_available_versions_from_cache``) and loads
``snapshots/<commit>/build/<variant>/``.

Pins (repo, revision, build folder): the ones in the cluster's cache that job 01 (25883601) loaded from, measured
with ``ls`` on the cluster. The build folder differs per kernel: activation ships a stable-ABI build, einops a
noarch ``torch-cuda`` build, mamba-ssm a torch 2.14 build. ``hpc/00b_prefetch_kernels.sbatch`` downloads exactly
these and points the ``refs/vN`` files at them. ``require_kernels`` (called by every job) fails unless

- the installed ``kernels`` package is the pinned version;
- each kernel is in the cache at its revision, with its pinned build folder present;
- every version ref / dependency used offline resolves to the pinned revision;
- on a node with a visible GPU: the build folder the ``kernels`` package itself selects from that snapshot
  (``get_variants_local`` + ``resolve_variant``, the same calls as its offline resolver
  ``resolve_hub_cache_kernel``) is the pinned one. On CPU-only nodes (03a) the selection is recorded, not enforced:
  those jobs never load a kernel, and the selection depends on the CUDA runtime the node has.
"""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

PINNED_KERNELS = {
    "kernels-community/activation": "4f0a0db9ca95992e611290b1c22809ff9e261117",
    "kernels-community/einops": "6e7a7a8cef4c5838c0048ed1e6d68159ffc21f62",
    "kernels-community/mamba-ssm": "e0af59c9cc2e04cf9510f9a99246c7ed2d7a0256",
}
PINNED_BUILDS = {
    "kernels-community/activation": "torch-stable-abi210-cu130-x86_64-linux",
    "kernels-community/einops": "torch-cuda",
    "kernels-community/mamba-ssm": "torch214-cu130-x86_64-linux",
}
KERNELS_PACKAGE_VERSION = "0.19.1"         # pip show kernels in .venv-inkling; also pinned in requirements-inkling.txt
# repo -> version transformers 5.26.0 requests (checked against the installed transformers by requested_versions()).
EXPECTED_REQUESTED_VERSIONS = {"kernels-community/activation": 2, "kernels-community/mamba-ssm": 7}
MAPPING_ENTRIES = ("SiLU", "causal_conv1d_fn", "causal_conv1d_update")
NO_CHECK_STAGES = ("setup", "prefetch_kernels")      # run before the kernels can exist; they record, never fail


class KernelProvenanceError(RuntimeError):
    pass


def cache_dir():
    """Where ``kernels`` looks: $KERNELS_CACHE, else the Hub cache ($HF_HOME/hub)."""
    from huggingface_hub import constants

    return Path(os.environ.get("KERNELS_CACHE") or constants.HF_HUB_CACHE)


def repo_dir(cache, repo_id):
    from huggingface_hub.file_download import repo_folder_name

    return Path(cache) / repo_folder_name(repo_id=repo_id, repo_type="kernel")


def requested_versions():
    """{repo: version} that the installed transformers asks for (from its own kernel mapping); None if unreadable."""
    try:
        from transformers.integrations.hub_kernels import get_kernel_mapping_transformers

        mapping = get_kernel_mapping_transformers()
    except Exception as error:          # noqa: BLE001 - recorded, then the expected table is used
        return None, f"{type(error).__name__}: {error}"
    found = {}
    for entry in MAPPING_ENTRIES:
        repo = mapping.get(entry, {}).get("cuda")
        repo = next(iter(repo.values())) if isinstance(repo, dict) else repo
        if repo is None:
            return None, f"no cuda entry for {entry}"
        found[repo._repo_id] = repo._version if repo._version is not None else repo._revision
    return found, None


def _files_digest(root):
    """SHA-256 over 'relative path NUL file SHA-256' lines of every file under root (symlinks to blobs followed)."""
    lines, count = [], 0
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        with open(path, "rb") as handle:
            lines.append(f"{path.relative_to(root).as_posix()}\0{hashlib.sha256(handle.read()).hexdigest()}\n")
        count += 1
    return hashlib.sha256("".join(lines).encode()).hexdigest(), count


def _read_refs(directory):
    refs_root = Path(directory) / "refs"
    if not refs_root.is_dir():
        return {}
    return {p.relative_to(refs_root).as_posix(): p.read_text().strip() for p in sorted(refs_root.rglob("*")) if p.is_file()}


def selected_build(snapshot_dir):
    """The build folder the installed ``kernels`` package selects from ``<snapshot>/build`` on this node, and its
    accept / reject trace (``kernels/_internals/resolver.py`` ``resolve_hub_cache_kernel`` makes the same two calls)."""
    from kernels._internals.variants import VariantAccepted, get_variants_local, resolve_variant

    variant, trace = resolve_variant(get_variants_local(Path(snapshot_dir) / "build"))
    decisions = [f"{d.variant.variant_str}: " + ("accepted" if isinstance(d, VariantAccepted) else f"rejected ({d.reason})")
                 for d in trace]
    return (variant.variant_str if variant is not None else None), decisions


def gpu_visible():
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def kernels_package_version():
    try:
        return importlib.metadata.version("kernels")
    except importlib.metadata.PackageNotFoundError:
        return None


def kernel_dependencies(variant_dir):
    """[(repo_id, 'version'|'revision', value)] from the build variant's metadata.json."""
    metadata = Path(variant_dir) / "metadata.json"
    try:
        from kernels._rust import Metadata

        deps = []
        for dep in Metadata.read_from_file(metadata).kernel_depends:
            version = dep.version
            if getattr(version, "version", None) is not None:
                deps.append((dep.repo_id, "version", int(version.version)))
            else:
                deps.append((dep.repo_id, "revision", str(version.revision)))
        return deps
    except ImportError:
        pass
    data = json.loads(metadata.read_text())
    deps = []
    for dep in data.get("kernel_depends", data.get("kernel-depends", [])):
        kind = "version" if "version" in dep else "revision"
        deps.append((dep["repo_id"] if "repo_id" in dep else dep["repo-id"], kind, dep[kind]))
    return deps


def kernel_provenance(cache=None, versions=None, *, selector=None, enforce_selection=None, package_version=None):
    """Inspect the cache (files only, no download, no kernel import). Returns the record; ``problems`` is empty when good.

    ``selector(snapshot_dir) -> (build folder or None, trace)`` defaults to ``selected_build`` (the kernels package's
    own choice); ``enforce_selection`` defaults to "a GPU is visible"; ``package_version`` to the installed one.
    """
    cache = Path(cache) if cache is not None else cache_dir()
    selector = selected_build if selector is None else selector
    enforce_selection = gpu_visible() if enforce_selection is None else enforce_selection
    package_version = kernels_package_version() if package_version is None else package_version
    problems, kernels = [], {}
    if package_version != KERNELS_PACKAGE_VERSION:
        problems.append(f"kernels package {package_version or 'not installed'}, pinned {KERNELS_PACKAGE_VERSION} "
                        "(requirements-inkling.txt)")
    if versions is None:
        versions, error = requested_versions()
        if versions is None:
            problems.append(f"cannot read transformers' kernel mapping ({error})")
            versions = dict(EXPECTED_REQUESTED_VERSIONS)
    for repo, wanted in versions.items():
        if repo not in PINNED_KERNELS:
            problems.append(f"transformers requests {repo} ({wanted}), which has no pinned revision")
    for repo, revision in PINNED_KERNELS.items():
        build = PINNED_BUILDS[repo]
        directory = repo_dir(cache, repo)
        snapshot = directory / "snapshots" / revision
        variant = snapshot / "build" / build
        entry = {"repo": repo, "revision": revision, "build": build, "variant_dir": str(variant),
                 "requested_by_transformers": versions.get(repo), "refs": _read_refs(directory),
                 "builds_in_snapshot": sorted(p.name for p in (snapshot / "build").iterdir() if p.is_dir())
                 if (snapshot / "build").is_dir() else [],
                 "other_snapshots": sorted(p.name for p in (directory / "snapshots").glob("*") if p.name != revision)
                 if (directory / "snapshots").is_dir() else []}
        if not variant.is_dir():
            found = f"; the snapshot has {entry['builds_in_snapshot']}" if entry["builds_in_snapshot"] else ""
            problems.append(f"{repo}: missing {variant} (revision {revision}, pinned build {build}{found})")
        elif not (variant / "metadata.json").is_file():
            problems.append(f"{repo}: {variant} has no metadata.json (incomplete download)")
        else:
            entry["files_sha256"], entry["files"] = _files_digest(variant)
            if entry["files"] < 2:
                problems.append(f"{repo}: {variant} holds only {entry['files']} file(s) (incomplete download)")
            try:
                entry["kernel_depends"] = [list(d) for d in kernel_dependencies(variant)]
            except Exception as error:      # noqa: BLE001
                problems.append(f"{repo}: cannot read {variant / 'metadata.json'}: {type(error).__name__}: {error}")
                entry["kernel_depends"] = None
            try:
                entry["selected_build"], entry["selection_trace"] = selector(snapshot)
            except Exception as error:      # noqa: BLE001
                entry["selected_build"], entry["selection_trace"] = None, [f"selection failed: {type(error).__name__}: {error}"]
            entry["selection_enforced"] = bool(enforce_selection)
            if enforce_selection and entry["selected_build"] != build:
                problems.append(f"{repo}: the kernels package selects build {entry['selected_build']} on this node, pinned "
                                f"{build} ({'; '.join(entry['selection_trace'])})")
        kernels[repo] = entry
    # every way the offline loader can reach a kernel must land on the pinned revision
    wanted = [(repo, "version", v, "transformers") if isinstance(v, int) else (repo, "revision", v, "transformers")
              for repo, v in versions.items() if repo in PINNED_KERNELS]
    for repo, entry in kernels.items():
        for dep_repo, kind, value in entry.get("kernel_depends") or []:
            if dep_repo not in PINNED_KERNELS:
                problems.append(f"{repo} depends on {dep_repo} ({kind} {value}), which has no pinned revision")
            else:
                wanted.append((dep_repo, kind, value, f"dependency of {repo}"))
    for repo, kind, value, why in wanted:
        pinned = PINNED_KERNELS[repo]
        if kind == "version":
            ref = kernels[repo]["refs"].get(f"v{value}")
            if ref is None:
                problems.append(f"{repo}: refs/v{value} missing ({why} asks for version {value}; offline it resolves "
                                f"through this ref)")
            elif ref != pinned:
                problems.append(f"{repo}: refs/v{value} -> {ref}, pinned {pinned} ({why})")
        else:
            resolved = kernels[repo]["refs"].get(value, value)
            if resolved != pinned:
                problems.append(f"{repo}: {why} asks for revision {value} -> {resolved}, pinned {pinned}")
    return {"cache_dir": str(cache), "kernels_package": {"installed": package_version, "pinned": KERNELS_PACKAGE_VERSION},
            "pinned": {repo: {"revision": rev, "build": PINNED_BUILDS[repo]} for repo, rev in PINNED_KERNELS.items()},
            "gpu_visible": bool(enforce_selection), "requested_versions": versions, "kernels": kernels,
            "problems": problems, "ok": not problems}


def require_kernels(cache=None, versions=None, **kwargs):
    record = kernel_provenance(cache, versions, **kwargs)
    if record["problems"]:
        raise KernelProvenanceError(
            "Hub kernels missing, or not at the pinned version / revision / build (cache " + record["cache_dir"] + "):\n  - "
            + "\n  - ".join(record["problems"])
            + "\nRun hpc/00b_prefetch_kernels.sbatch (GPU node with internet) and resubmit.")
    return record


def short_record(record):
    """Per kernel: repo, revision, pinned and selected build folder, file digest, refs, dependencies."""
    return {"ok": record["ok"], "cache_dir": record["cache_dir"], "kernels_package": record["kernels_package"],
            "requested_versions": record["requested_versions"], "problems": record["problems"],
            "kernels": {repo: {"repo": repo, "revision": k["revision"], "build": k["build"],
                               "selected_build": k.get("selected_build"), "selection_enforced": k.get("selection_enforced"),
                               "files_sha256": k.get("files_sha256"), "files": k.get("files"), "refs": k["refs"],
                               "kernel_depends": k.get("kernel_depends")} for repo, k in record["kernels"].items()}}


def write_ref(cache, repo, name, commit):
    """Point refs/<name> at commit, as kernels' _record_ref_in_cache does. Returns the previous value (or None)."""
    refs = repo_dir(cache, repo) / "refs"
    path = refs / name
    previous = path.read_text().strip() if path.is_file() else None
    if previous != commit:
        refs.mkdir(parents=True, exist_ok=True)
        path.write_text(commit)
    return previous


SMOKE = """
import json, sys
from kernels import get_kernel
from kernels._internals import importer
repo, version = sys.argv[1], int(sys.argv[2])
get_kernel(repo, version=version)
print(json.dumps({"repo": repo, "version": version, "loaded_variant_paths": sorted(str(p) for p in importer._loaded_kernels)}))
"""


def revision_of_variant_path(path):
    """(repo folder, revision, build folder) of .../<repo folder>/snapshots/<revision>/build/<build>."""
    parts = Path(path).parts
    if "snapshots" not in parts or len(parts) < parts.index("snapshots") + 4 or parts[parts.index("snapshots") + 2] != "build":
        raise KernelProvenanceError(f"loaded kernel {path} is not a build folder in a Hub cache snapshot (local override?)")
    i = parts.index("snapshots")
    return parts[i - 1], parts[i + 1], parts[i + 3]


def prefetch(cache=None):
    """Online: download each pinned revision's pinned build folder, point the version refs at it, verify (with the
    kernels package's own build selection enforced), then import each kernel transformers requests in an offline
    subprocess and check every loaded build (dependencies included) is a pinned (revision, build folder)."""
    from huggingface_hub import HfApi

    cache = Path(cache) if cache is not None else cache_dir()
    api = HfApi()
    log = {"downloads": {}, "hub_version_branches": {}, "refs_written": {}, "offline_imports": {}}
    for repo, revision in PINNED_KERNELS.items():
        path = api.snapshot_download(repo, repo_type="kernel", revision=revision, cache_dir=str(cache),
                                     allow_patterns=[f"build/{PINNED_BUILDS[repo]}/*"])
        log["downloads"][repo] = path
        try:
            refs = api.list_repo_refs(repo, repo_type="kernel")
            log["hub_version_branches"][repo] = {b.name: b.target_commit for b in refs.branches if b.name.startswith("v")}
        except Exception as error:          # noqa: BLE001 - informational only
            log["hub_version_branches"][repo] = f"unavailable: {type(error).__name__}: {error}"
    versions, error = requested_versions()
    if versions is None:
        raise KernelProvenanceError(f"cannot read transformers' kernel mapping: {error}")
    wanted = [(repo, v) for repo, v in versions.items() if isinstance(v, int)]
    for repo in PINNED_KERNELS:
        variant = repo_dir(cache, repo) / "snapshots" / PINNED_KERNELS[repo] / "build" / PINNED_BUILDS[repo]
        if (variant / "metadata.json").is_file():
            wanted += [(dep, value) for dep, kind, value in kernel_dependencies(variant) if kind == "version"]
    for repo, version in wanted:
        if repo in PINNED_KERNELS:
            log["refs_written"][f"{repo}:v{version}"] = {"previous": write_ref(cache, repo, f"v{version}", PINNED_KERNELS[repo]),
                                                         "now": PINNED_KERNELS[repo]}
    record = require_kernels(cache, versions, enforce_selection=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    for repo, version in versions.items():
        if not isinstance(version, int):
            continue
        done = subprocess.run([sys.executable, "-c", SMOKE, repo, str(version)], capture_output=True, text=True, env=env)
        if done.returncode:
            raise KernelProvenanceError(f"offline import of {repo} v{version} failed:\n{done.stderr[-4000:]}")
        loaded = json.loads(done.stdout.strip().splitlines()[-1])
        pinned_by_folder = {repo_dir(cache, r).name: (rev, PINNED_BUILDS[r]) for r, rev in PINNED_KERNELS.items()}
        loaded["loaded"] = []
        for path in loaded["loaded_variant_paths"]:
            folder, revision, build = revision_of_variant_path(path)
            if pinned_by_folder.get(folder) != (revision, build):
                raise KernelProvenanceError(f"offline import of {repo} v{version} loaded {path} (revision {revision}, build "
                                            f"{build}); pinned (revision, build) for {folder} is {pinned_by_folder.get(folder)}")
            loaded["loaded"].append({"repo_folder": folder, "revision": revision, "build": build})
        loaded["all_loaded_from_pinned_revisions_and_builds"] = True
        log["offline_imports"][repo] = loaded
    return record, log
