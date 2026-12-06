"""Step 15c split: CPU-only pattern records (hpc/03a) and their verification in the GPU evaluation (hpc/03b).

03a writes, per array task, RESULTS_DIR/inkling2/patterns/<task name>/:
  pattern.json   the compact pattern (recipe + per-record derived seed, source fingerprint, counts, transition SHA-256)
  audit.json     the 9-check audit (inkling2_fault_audit.audit_pattern)
  record.json    written last, so its presence means the task finished: task, per-layer SHA-256 checksums,
                 SHA-256 of pattern.json, pattern digest, audit result, timings, run record

03b refuses to start without record.json (``verify_pattern_record``), checks pattern.json against it, and
then, while building the faulty weights, regenerates every record from (pattern seed, record name) and
recomputes each layer's checksum from the regenerated transitions (``RegeneratedLayerChecksums``). Any
mismatch raises ``PatternRecordError`` before evaluation. 03b does not re-run the audit.

Per-layer checksum of layer L: SHA-256 of LAYER_CHECKSUM_TAG followed by one line per record of L, in record
order (w13 experts 0..E-1, then w2 experts 0..E-1):
  <record name>|<derived seed>|<source fingerprint>|<SHA-256 of the record's (positions, before, after)>
"""

import hashlib
import json
from pathlib import Path

from fault_lora.evaluation import inkling2_hpc as H
from fault_lora.evaluation import inkling2_hpc_tasks as T
from fault_lora.memory import inkling2_faults as ik
from fault_lora.memory.device_models import device_model

PATTERNS_DIR = "patterns"
PATTERN_FILE = "pattern.json"
AUDIT_FILE = "audit.json"
RECORD_FILE = "record.json"
LAYER_CHECKSUM_TAG = b"fault_lora.inkling2.layer_checksum.v1\n"
TASK_KEYS = ("mode", "setting", "region", "seed")


class PatternRecordError(RuntimeError):
    """A 03a record is missing, incomplete, or disagrees with the pattern or its regeneration."""


def pattern_dir(base, t):
    return Path(base) / PATTERNS_DIR / T.task_name(t)


def task_fault_spec(t):
    """The fault spec of one array task (adjacent probability, or the CTT device model at that read noise)."""
    if t["mode"] == "adjacent":
        return ik.fault_spec("adjacent", probability=t["setting"])
    return ik.fault_spec("device", model=device_model(T.DEVICE, 16, read_noise_ua=t["setting"]))


def _line(name, derived_seed, fingerprint, transitions):
    return f"{name}|{derived_seed}|{fingerprint}|{transitions}\n".encode()


def layer_checksums(pattern):
    """{str(layer): SHA-256} from the stored records of a pattern."""
    digests = {}
    for name in pattern["record_order"]:
        layer = ik.parse_record_name(name)[0]
        record = pattern["records"][name]
        digest = digests.setdefault(layer, hashlib.sha256(LAYER_CHECKSUM_TAG))
        digest.update(_line(name, record["derived_seed"], record["source_fingerprint"], record["transitions_sha256"]))
    return {str(layer): digests[layer].hexdigest() for layer in sorted(digests)}


def _compare(expected, found, what):
    missing = sorted(int(k) for k in set(expected) - set(found))
    extra = sorted(int(k) for k in set(found) - set(expected))
    differ = sorted(int(k) for k in expected if k in found and expected[k] != found[k])
    if missing or extra or differ:
        raise PatternRecordError(f"{what}: layers missing {missing}, unexpected {extra}, checksum mismatch {differ}")


def verify_pattern_record(base, t, *, checkpoint_files_sha256=None):
    """Load and check the 03a outputs of task t; return (pattern, record). Raises PatternRecordError."""
    directory = pattern_dir(base, t)
    record_path = directory / RECORD_FILE
    if not record_path.exists():
        raise PatternRecordError(f"{record_path} missing: run hpc/03a_patterns.sbatch (index {t['index']}) first. "
                                 "03b does not generate or audit patterns.")
    record = json.loads(record_path.read_text())
    recorded = record.get("task", {})
    for key in TASK_KEYS:
        if recorded.get(key) != t[key]:
            raise PatternRecordError(f"{record_path}: task {key} {recorded.get(key)!r} differs from the grid ({t[key]!r})")
    if record.get("audit_passed") is not True:
        raise PatternRecordError(f"{record_path}: the 03a audit did not pass")
    if not record.get("layer_checksums"):
        raise PatternRecordError(f"{record_path}: no per-layer checksums")
    if checkpoint_files_sha256 is not None:
        theirs = record.get("run_record", {}).get("inputs", {}).get("files_sha256")
        if theirs != checkpoint_files_sha256:
            raise PatternRecordError(f"{record_path}: made from different checkpoint files than this run's setup.json")
    pattern_path = directory / PATTERN_FILE
    if not pattern_path.exists():
        raise PatternRecordError(f"{pattern_path} missing")
    if H.sha256_file(pattern_path) != record.get("pattern_json_sha256"):
        raise PatternRecordError(f"{pattern_path}: SHA-256 differs from {record_path}")
    pattern = json.loads(pattern_path.read_text())
    spec = json.loads(json.dumps(task_fault_spec(t)))        # as stored in pattern.json (tuples become lists)
    recipe = {key: pattern.get(key) for key in spec}
    if recipe != spec or pattern.get("seed") != t["seed"] or pattern.get("region") != t["region"]:
        raise PatternRecordError(f"{pattern_path}: recipe (mode, settings, seed, region) differs from task {T.task_name(t)}")
    if pattern.get("layers") != list(ik.REGIONS[t["region"]]):
        raise PatternRecordError(f"{pattern_path}: layers {pattern.get('layers')} are not region {t['region']!r}")
    _compare(record["layer_checksums"], layer_checksums(pattern), f"{pattern_path} vs {record_path}")
    if set(record["layer_checksums"]) != {str(layer) for layer in pattern["layers"]}:
        raise PatternRecordError(f"{record_path}: checksums do not cover exactly the pattern's layers")
    if H.pattern_digest(pattern) != record.get("pattern_digest"):
        raise PatternRecordError(f"{pattern_path}: pattern digest differs from {record_path}")
    return pattern, record


class RegeneratedLayerChecksums:
    """``on_entry`` hook for ik.write_expert_weights / H.build_faulty_weights.

    Every entry it sees was regenerated by ik.materialize from (pattern seed, record name); materialize has already
    required the regenerated derived seed and source fingerprint to equal the stored ones. This hook hashes the
    regenerated transitions into the layer checksum and compares it with the 03a record as soon as the layer's last
    record is seen, so a mismatch stops the build at that layer.
    """

    def __init__(self, pattern, expected):
        self.seed = pattern["seed"]
        self.records = pattern["records"]
        self.expected = dict(expected)
        self.last = {}
        for name in pattern["record_order"]:
            self.last[str(ik.parse_record_name(name)[0])] = name
        self.digests, self.done = {}, {}

    def __call__(self, layer, which, expert, entry):
        name = ik.record_name(layer, which, expert)
        key = str(layer)
        digest = self.digests.setdefault(key, hashlib.sha256(LAYER_CHECKSUM_TAG))
        digest.update(_line(name, ik.derived_seed(self.seed, name), self.records[name]["source_fingerprint"], ik.transitions_sha256(entry)))
        if name == self.last.get(key):
            self.done[key] = digest.hexdigest()
            if self.done[key] != self.expected.get(key):
                raise PatternRecordError(f"Layer {layer}: checksum of the regenerated pattern differs from the 03a record")

    def verify(self):
        """After the build: every recorded layer was regenerated and matched. Returns the checksums."""
        _compare(self.expected, self.done, "regenerated pattern vs 03a record")
        return dict(self.done)
