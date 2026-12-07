"""Step 15c-fix: pinned Hugging Face hub kernels for the offline Inkling 2 Mini jobs (provenance and checks).

``from_pretrained`` of Inkling2Loop on CUDA pulls hub kernels through the ``kernels`` package. In transformers
5.26.0 (``integrations/hub_kernels.py``, ``_build_kernel_mapping``) the model's layers ask for
``kernels-community/activation`` by version 2 (SiLU) and ``kernels-community/mamba-ssm`` by version 7
(``causal_conv1d_fn`` / ``causal_conv1d_update``); mamba-ssm's build metadata lists ``kernels-community/einops`` as
a kernel dependency. Offline, ``kernels`` resolves "version N" through the cache file ``refs/vN`` of the repo
(``kernels/_internals/_versions.py``, ``_get_available_versions_from_cache``) and loads
``snapshots/<commit>/build/<variant>/``.

The revisions below are the ones fetched by hand on the cluster (build torch214-cu130-x86_64-linux).
``hpc/00b_prefetch_kernels.sbatch`` downloads exactly these and points the ``refs/vN`` files at them;
``require_kernels`` (called by every job) fails unless each one is in the cache at that revision, with the build
variant present, and every version ref / dependency used offline resolves to the pinned revision.
"""

import hashlib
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
BUILD_VARIANT = "torch214-cu130-x86_64-linux"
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


def kernel_provenance(cache=None, versions=None):
    """Inspect the cache (files only, no download, no import). Returns the record; ``problems`` is empty when good."""
    cache = Path(cache) if cache is not None else cache_dir()
    problems, kernels = [], {}
    if versions is None:
        versions, error = requested_versions()
        if versions is None:
            problems.append(f"cannot read transformers' kernel mapping ({error})")
            versions = dict(EXPECTED_REQUESTED_VERSIONS)
    for repo, wanted in versions.items():
        if repo not in PINNED_KERNELS:
            problems.append(f"transformers requests {repo} ({wanted}), which has no pinned revision")
    for repo, revision in PINNED_KERNELS.items():
        directory = repo_dir(cache, repo)
        variant = directory / "snapshots" / revision / "build" / BUILD_VARIANT
        entry = {"repo": repo, "revision": revision, "build_variant": BUILD_VARIANT, "variant_dir": str(variant),
                 "requested_by_transformers": versions.get(repo), "refs": _read_refs(directory),
                 "other_snapshots": sorted(p.name for p in (directory / "snapshots").glob("*") if p.name != revision)
                 if (directory / "snapshots").is_dir() else []}
        if not variant.is_dir():
            problems.append(f"{repo}: missing {variant} (revision {revision}, build {BUILD_VARIANT})")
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
    return {"cache_dir": str(cache), "build_variant": BUILD_VARIANT, "pinned": dict(PINNED_KERNELS),
            "requested_versions": versions, "kernels": kernels, "problems": problems, "ok": not problems}


def require_kernels(cache=None, versions=None):
    record = kernel_provenance(cache, versions)
    if record["problems"]:
        raise KernelProvenanceError(
            "Hub kernels missing or not at the pinned revision (cache " + record["cache_dir"] + "):\n  - "
            + "\n  - ".join(record["problems"])
            + "\nRun hpc/00b_prefetch_kernels.sbatch (GPU node with internet) and resubmit.")
    return record


def short_record(record):
    """repo -> revision (+ digest) for run records."""
    return {"ok": record["ok"], "build_variant": record["build_variant"], "cache_dir": record["cache_dir"],
            "requested_versions": record["requested_versions"], "problems": record["problems"],
            "kernels": {repo: {"revision": k["revision"], "files_sha256": k.get("files_sha256"), "files": k.get("files"),
                               "refs": k["refs"], "kernel_depends": k.get("kernel_depends")} for repo, k in record["kernels"].items()}}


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
    """(repo folder, revision) of .../<repo folder>/snapshots/<revision>/build/<variant>."""
    parts = Path(path).parts
    if "snapshots" not in parts:
        raise KernelProvenanceError(f"loaded kernel {path} is not in a Hub cache snapshot (local override?)")
    i = parts.index("snapshots")
    return parts[i - 1], parts[i + 1]


def prefetch(cache=None):
    """Online: download each pinned revision's build variant, point the version refs at it, verify, then import each
    kernel transformers requests in an offline subprocess and check it came from the pinned snapshot."""
    from huggingface_hub import HfApi

    cache = Path(cache) if cache is not None else cache_dir()
    api = HfApi()
    log = {"downloads": {}, "hub_version_branches": {}, "refs_written": {}, "offline_imports": {}}
    for repo, revision in PINNED_KERNELS.items():
        path = api.snapshot_download(repo, repo_type="kernel", revision=revision, cache_dir=str(cache),
                                     allow_patterns=[f"build/{BUILD_VARIANT}/*"])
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
        variant = repo_dir(cache, repo) / "snapshots" / PINNED_KERNELS[repo] / "build" / BUILD_VARIANT
        if (variant / "metadata.json").is_file():
            wanted += [(dep, value) for dep, kind, value in kernel_dependencies(variant) if kind == "version"]
    for repo, version in wanted:
        if repo in PINNED_KERNELS:
            log["refs_written"][f"{repo}:v{version}"] = {"previous": write_ref(cache, repo, f"v{version}", PINNED_KERNELS[repo]),
                                                         "now": PINNED_KERNELS[repo]}
    record = require_kernels(cache, versions)
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    for repo, version in versions.items():
        if not isinstance(version, int):
            continue
        done = subprocess.run([sys.executable, "-c", SMOKE, repo, str(version)], capture_output=True, text=True, env=env)
        if done.returncode:
            raise KernelProvenanceError(f"offline import of {repo} v{version} failed:\n{done.stderr[-4000:]}")
        loaded = json.loads(done.stdout.strip().splitlines()[-1])
        pinned_by_folder = {repo_dir(cache, r).name: rev for r, rev in PINNED_KERNELS.items()}
        for path in loaded["loaded_variant_paths"]:
            folder, revision = revision_of_variant_path(path)
            if pinned_by_folder.get(folder) != revision:
                raise KernelProvenanceError(f"offline import of {repo} v{version} loaded {path}; pinned revision for "
                                            f"{folder} is {pinned_by_folder.get(folder)}")
        loaded["all_loaded_from_pinned_revisions"] = True
        log["offline_imports"][repo] = loaded
    return record, log
