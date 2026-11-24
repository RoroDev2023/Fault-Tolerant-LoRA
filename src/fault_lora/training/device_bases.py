"""Recovery bases built from Step 14a device-model (CTT) patterns on the retrained ResNet-18 (Step 14b).

Used by fault_lora.training.recovery for base_kind "device-faulty" and
"device-bn-faulty". For these kinds the recovery configuration's
source_sweep_results names the Step 14a run and pattern_id one of its record
ids; source_audit_results must be the Step 11b audit that run used.

* device-faulty: the retrained (codebook+BNstats) encoding read through the
  saved Step 14a pattern; BatchNorm statistics as stored.
* device-bn-faulty: the same weights with the Step 14a BatchNorm statistics
  recalibrated for that pattern (Step 9b method), i.e. BN recalibration first,
  then LoRA on top.

Only the sorted mapping is accepted (Step 14b design). Everything is verified
through the Step 14a and Step 11b provenance chains before use.
"""

import json

import torch

from fault_lora.evaluation.clustered_baseline import sha256_file
from fault_lora.evaluation.fault_checks import require
from fault_lora.evaluation.source_hashes import compare_source_hashes
from fault_lora.memory.faults import encoding_fingerprint
from fault_lora.memory.level_faults import apply_level_fault_pattern, summarize_level_fault_pattern


DEVICE_KINDS = ("device-faulty", "device-bn-faulty")
SPLITS = ("validation", "test")


def prepare_device_sources(root, config):
    """Same return layout as recovery.prepare_sources, for a Step 14a pattern."""
    from fault_lora.evaluation.device_fault_sweep import DeviceFaultSweepConfig
    from fault_lora.training.recovery import RecoveryConfig
    from fault_lora.training.retrained_bases import prepare_retrained_sources

    require(config.base_kind in DEVICE_KINDS, "Unsupported device base kind")
    directory = root / config.source_sweep_results
    require(json.loads((directory / "status.json").read_text())["status"] == "complete" and json.loads((directory / "verification.json").read_text())["status"] == "passed",
            "Step 14a run is incomplete or unverified")
    sweep = DeviceFaultSweepConfig(**json.loads((directory / "config.json").read_text()))
    sweep.validate()
    require(sweep.source_audit_results == config.source_audit_results, "Recovery and Step 14a use different audits")
    retrained = RecoveryConfig(run_id=config.run_id, base_kind="retrained-clustered", pattern_id=None, source_sweep_results=sweep.source_sweep_results,
                               source_audit_results=sweep.source_audit_results, clean_checkpoint_sha256=config.clean_checkpoint_sha256)
    encoding, metadata, split, zero, references, paths, hashes = prepare_retrained_sources(root, retrained)
    records = json.loads((directory / "measurements.json").read_text())
    matches = [record for record in records if record["record_id"] == config.pattern_id]
    require(len(matches) == 1, "Recovery requires a saved Step 14a pattern")
    saved = matches[0]
    require(saved == json.loads((directory / "conditions" / f"{config.pattern_id}.json").read_text()), "Individual and combined Step 14a records disagree")
    require(saved["mapping"] == "sorted", "Step 14b uses the sorted mapping only")
    paths["selected_pattern"], hashes["selected_pattern"] = root / saved["pattern"], saved["pattern_sha256"]
    require(sha256_file(paths["selected_pattern"]) == hashes["selected_pattern"], "Selected Step 14a pattern file changed")
    pattern = torch.load(paths["selected_pattern"], map_location="cpu", weights_only=True)
    require(pattern["source_fingerprint"] == encoding_fingerprint(encoding) and pattern["seed"] == saved["seed"], "Selected pattern is bound to another encoding or seed")
    counts = {key: value for key, value in summarize_level_fault_pattern(encoding, pattern).items() if key != "layers"}
    require(json.loads(json.dumps(counts)) == saved["counts"], "Selected pattern counts differ from Step 14a")
    bn = config.base_kind == "device-bn-faulty"
    if bn:
        paths["selected_batchnorm"], hashes["selected_batchnorm"] = root / saved["batchnorm_statistics"], saved["batchnorm_statistics_sha256"]
        require(sha256_file(paths["selected_batchnorm"]) == hashes["selected_batchnorm"], "Selected Step 14a BatchNorm statistics changed")
    accepted = list(zero.get("accepted_source_hash_changes", []))
    accepted += compare_source_hashes(root, json.loads((directory / "source_sha256.json").read_text()), "Previously used Step 14a code changed")
    for filename in ("config.json", "plan.json", "status.json", "verification.json", "manifest.json", "measurements.json", "fault_models.json", "reference.json",
                     "source_sha256.json", f"conditions/{config.pattern_id}.json"):
        paths[f"device_sweep_{filename}"], hashes[f"device_sweep_{filename}"] = directory / filename, sha256_file(directory / filename)
    measured = saved["bn_recalibrated" if bn else "no_repair"]
    record = {"pattern_id": config.pattern_id, "seed": saved["seed"], "probability": saved["counts"]["requested_average_fault_probability"], "counts": saved["counts"],
              "measurements": {split_name: measured[split_name] for split_name in SPLITS}, "pattern": saved["pattern"], "pattern_sha256": saved["pattern_sha256"],
              "model_id": saved["model_id"], "fault_model_spec": saved["fault_model_spec"], "accepted_source_hash_changes": accepted}
    return encoding, metadata, split, record, references, paths, hashes


def build_device_state(config, encoding, paths):
    """device-faulty: weights read through the saved pattern; device-bn-faulty: plus the saved recalibrated BN statistics."""
    require(config.base_kind in DEVICE_KINDS, "Unsupported device base kind")
    state = apply_level_fault_pattern(encoding, torch.load(paths["selected_pattern"], map_location="cpu", weights_only=True))
    if config.base_kind == "device-bn-faulty":
        statistics = torch.load(paths["selected_batchnorm"], map_location="cpu", weights_only=True)["statistics"]
        require(set(statistics) <= set(state) and all(name.rsplit(".", 1)[-1] in ("running_mean", "running_var", "num_batches_tracked") for name in statistics),
                "Saved statistics are not BatchNorm buffers of this model")
        for name, value in statistics.items():
            require(value.dtype == state[name].dtype and value.shape == state[name].shape, f"BatchNorm buffer layout differs: {name}")
            state[name] = value.clone()
    return state
