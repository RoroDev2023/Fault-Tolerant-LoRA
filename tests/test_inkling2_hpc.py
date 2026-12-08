"""Step 15c: HPC task grid, collection, fault-change statistics and job scripts (no GPU, no checkpoint)."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

from fault_lora.evaluation import inkling2_hpc_tasks as T  # noqa: E402

SHELL_FILES = sorted(ROOT.glob("hpc/*.sh")) + sorted(ROOT.glob("hpc/*.sbatch"))
ARRAY_JOBS = ("03_faults.sbatch", "03a_patterns.sbatch", "03b_eval.sbatch")


def fake_result(t, accuracies, flips=7):
    return {"task": t, "prompt_format": "raw", "accuracy": dict(zip(T.TEST_SETS, accuracies)),
            "pattern_totals": {"cells": 1000, "faults": 50, "realized_fault_rate": 0.05, "value_changes": 50 - flips, "zero_sign_flips": flips},
            "pattern_digest": "d" * 64, "audit_passed": True,
            "fault_change": {"all": {"faults": 50, "zero_sign_flips": flips, "mean_abs_change_per_fault": 0.25}}}


def write_fake(root, results):
    for r in results:
        out = Path(root) / "inkling2" / "faults" / T.task_name(r["task"])
        out.mkdir(parents=True, exist_ok=True)
        (out / T.RESULT_FILE).write_text(json.dumps(r))


class GridTests(unittest.TestCase):
    def test_every_combination_exactly_once(self):
        expected = [("adjacent", p, "all", s) for p in (0.0009, 0.01, 0.05, 0.10, 0.20) for s in range(5)]
        expected += [("device", n, "all", s) for n in (0.0, 0.92, 1.29, 1.76) for s in range(5)]
        expected += [("adjacent", 0.05, r, s) for r in ("looped", "nonlooped") for s in range(5)]
        grid = [(t["mode"], t["setting"], t["region"], t["seed"]) for t in T.task_grid()]
        self.assertEqual(len(grid), 55)
        self.assertEqual(Counter(grid), Counter(expected))
        self.assertTrue(all(count == 1 for count in Counter(grid).values()))
        self.assertEqual([T.task(i)["index"] for i in range(55)], list(range(55)))
        self.assertEqual(len({T.task_name(t) for t in T.task_grid()}), 55)
        with self.assertRaises(IndexError):
            T.task(55)

    def test_sbatch_array_matches_grid(self):
        for name in ARRAY_JOBS:
            text = (ROOT / "hpc" / name).read_text()
            self.assertEqual(re.search(r"^#SBATCH --array=(\S+)$", text, re.M).group(1), T.array_spec(), name)
        self.assertEqual(T.array_spec(), "0-54")

    def test_index_mapping_identical_in_03a_and_03b(self):
        """Both array scripts pass $SLURM_ARRAY_TASK_ID unchanged as --index, and both commands resolve it with the same
        function to the same grid task and the same <task name> directory (patterns/ for 03a, faults/ for 03b)."""
        import importlib.util

        calls = {}
        for name, command in (("03a_patterns.sbatch", "pattern-task"), ("03b_eval.sbatch", "eval-task"), ("03_faults.sbatch", "fault-task")):
            lines = [l for l in (ROOT / "hpc" / name).read_text().splitlines() if l.startswith("python scripts/hpc_inkling2.py")]
            self.assertEqual(lines, [f'python scripts/hpc_inkling2.py {command} --index "${{SLURM_ARRAY_TASK_ID:?not an array task}}"'], name)
            calls[command] = lines[0]
        spec = importlib.util.spec_from_file_location("hpc_inkling2_cli", ROOT / "scripts" / "hpc_inkling2.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        from fault_lora.evaluation import inkling2_hpc_patterns as P

        for index in range(len(T.task_grid())):
            resolved = {}
            for command in calls:
                args = cli.argparse.Namespace(index=None)
                with unittest.mock.patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": str(index)}):
                    resolved[command] = cli.array_task(args)
            self.assertEqual(resolved["pattern-task"], resolved["eval-task"])
            self.assertEqual(resolved["pattern-task"], resolved["fault-task"])
            self.assertEqual(resolved["eval-task"], T.task(index))
            self.assertEqual(P.pattern_dir("/r", resolved["pattern-task"]).name, T.task_name(resolved["eval-task"]))


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.values = {}
        results = []
        for t in T.task_grid():
            t = dict(t, index=T.task_grid().index(t))
            a = 0.80 + 0.02 * t["seed"] + 0.001 * t["index"]
            b = 0.70 + 0.01 * t["seed"] ** 2
            self.values.setdefault(T.setting_label(t), []).append((a, b))
            results.append(fake_result(t, (a, b)))
        write_fake(self.tmp, results)
        clean = Path(self.tmp) / "inkling2" / "clean"
        clean.mkdir(parents=True)
        (clean / "clean_eval.json").write_text(json.dumps({"prompt_format": "raw", "accuracy": dict(zip(T.TEST_SETS, (0.9, 0.91)))}))

    def test_means_and_sds(self):
        summary, table, count = T.collect(self.tmp)
        self.assertEqual(count, 55)
        self.assertEqual(len(summary["settings"]), 11)
        for row in summary["settings"]:
            a, b = zip(*self.values[row["label"]])
            self.assertAlmostEqual(row[f"{T.TEST_SETS[0]}_mean"], sum(a) / 5, places=12)
            self.assertAlmostEqual(row[f"{T.TEST_SETS[0]}_sd"], math.sqrt(sum((x - sum(a) / 5) ** 2 for x in a) / 4), places=12)
            self.assertAlmostEqual(row[f"{T.TEST_SETS[1]}_mean"], 0.70 + 0.01 * 6, places=12)     # seeds^2 mean = 6
            self.assertAlmostEqual(row[f"{T.TEST_SETS[1]}_sd"], statistics.stdev(b), places=12)
        self.assertTrue(table.splitlines()[2].startswith("| clean (raw prompt)"))
        self.assertIn("90.00", table.splitlines()[2])
        rows = (Path(self.tmp) / "inkling2" / "summary" / "tasks.csv").read_text().splitlines()
        self.assertEqual(len(rows), 56)

    def test_refuses_missing_pattern(self):
        victim = Path(self.tmp) / "inkling2" / "faults" / T.task_name(T.task(13)) / T.RESULT_FILE
        victim.unlink()
        with self.assertRaises(T.IncompleteSettings) as raised:
            T.collect(self.tmp)
        self.assertIn("adjacent-p0.05-all: missing seeds [3]", str(raised.exception))
        self.assertFalse((Path(self.tmp) / "inkling2" / "summary" / "summary.md").exists())
        summary, table, _ = T.collect(self.tmp, partial=True)
        row = next(r for r in summary["settings"] if r["label"] == "adjacent-p0.05-all")
        self.assertEqual((row["status"], row["patterns"]), ("incomplete", 4))
        self.assertNotIn(f"{T.TEST_SETS[0]}_mean", row)
        self.assertIn("| adjacent p = 0.05 | all | 4/5 | incomplete | incomplete |", table)

    def test_collect_script_exit_codes(self):
        script = ROOT / "hpc" / "04_collect.py"
        ok = subprocess.run([sys.executable, str(script), "--results-dir", self.tmp], capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("55 of 55 tasks found", ok.stdout)
        (Path(self.tmp) / "inkling2" / "faults" / T.task_name(T.task(0)) / T.RESULT_FILE).unlink()
        refused = subprocess.run([sys.executable, str(script), "--results-dir", self.tmp], capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("Refusing to summarize", refused.stderr)

    def test_rejects_result_in_wrong_directory(self):
        src = Path(self.tmp) / "inkling2" / "faults" / T.task_name(T.task(0))
        src.rename(src.with_name(T.task_name(T.task(1)) + "-copy"))
        with self.assertRaises(ValueError):
            T.read_results(Path(self.tmp) / "inkling2" / "faults")


class FaultChangeTests(unittest.TestCase):
    def test_change_statistics_match_direct_decode(self):
        from fault_lora.evaluation.inkling2_hpc import FaultChange, pattern_digest
        from fault_lora.memory import inkling2_faults as ik
        from fault_lora.memory import nvfp4_codes as nv
        from test_inkling2_faults import synthetic_source

        source = synthetic_source(layers=(0, 6, 18))
        pattern = ik.generate_pattern(source, ik.fault_spec("adjacent", probability=0.2), seed=3, region="all",
                                      layers=(0, 6, 18), num_experts=3)
        change = FaultChange(source)
        direct = {"looped": 0.0, "nonlooped": 0.0}
        for layer in (0, 6, 18):
            for which in ik.TENSORS:
                # FaultChange uses the scales as the default decode does for bf16 params: rounded to bf16 first
                scale, amax, den = (t.to(torch.bfloat16) for t in source.scales(layer, which))
                faulty = nv.decode_packed(ik.faulty_packed(source, pattern, layer, which, on_entry=change), scale, amax, den, torch.float32)
                clean = nv.decode_packed(source.packed(layer, which), scale, amax, den, torch.float32)
                direct["looped" if layer == 6 else "nonlooped"] += float((faulty - clean).abs().double().sum())
        summary = change.summary(("all", "looped", "nonlooped"))
        totals = pattern["totals"]
        self.assertEqual(summary["all"]["faults"], totals["faults"])
        self.assertEqual(summary["all"]["zero_sign_flips"], totals["zero_sign_flips"])
        self.assertGreater(totals["zero_sign_flips"], 0)
        self.assertEqual(summary["looped"]["faults"] + summary["nonlooped"]["faults"], totals["faults"])
        for region in ("looped", "nonlooped"):
            self.assertAlmostEqual(summary[region]["sum_abs_change"], direct[region], delta=1e-5 * max(1.0, direct[region]))
        self.assertAlmostEqual(summary["all"]["mean_abs_change_per_fault"], summary["all"]["sum_abs_change"] / totals["faults"])
        other = ik.generate_pattern(source, ik.fault_spec("adjacent", probability=0.2), seed=4, region="all",
                                    layers=(0, 6, 18), num_experts=3)
        self.assertNotEqual(pattern_digest(pattern), pattern_digest(other))
        self.assertEqual(pattern_digest(pattern), pattern_digest(json.loads(json.dumps(pattern))))

    def test_logit_comparison_bound(self):
        from fault_lora.evaluation.inkling2_hpc import compare_logits

        ref = torch.tensor([[10.0, 2.0, -1.0], [0.5, 3.0, 1.0]])
        same = compare_logits(ref, ref.clone())
        self.assertTrue(same["within_bound"] and same["argmax_all_match"])
        self.assertAlmostEqual(same["bound"], 10.0 / 128)
        off = compare_logits(ref, ref + torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1]]))
        self.assertFalse(off["within_bound"])


class ShellTests(unittest.TestCase):
    def test_bash_syntax(self):
        for path in SHELL_FILES:
            run = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, f"{path}: {run.stderr}")

    @unittest.skipUnless(shutil.which("shellcheck") or os.environ.get("SHELLCHECK"), "shellcheck not installed")
    def test_shellcheck(self):
        exe = os.environ.get("SHELLCHECK") or shutil.which("shellcheck")
        run = subprocess.run([exe, "-x", "-P", str(ROOT / "hpc"), *map(str, SHELL_FILES)], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_every_job_has_the_resources(self):
        expected = {"01_load_check.sbatch": ("8", "128G", "01:00:00"), "02_clean.sbatch": ("8", "128G", "02:00:00"),
                    "03_faults.sbatch": ("8", "128G", "04:00:00"), "03a_patterns.sbatch": ("8", "64G", "03:00:00"),
                    "03b_eval.sbatch": ("8", "128G", "02:00:00"), "01b_decode_diag.sbatch": ("8", "64G", "00:30:00"),
                    "00b_prefetch_kernels.sbatch": ("4", "16G", "00:30:00"),
                    # Step 15d
                    "03c_reach.sbatch": ("8", "128G", "01:30:00"), "03d_weight_stats.sbatch": ("8", "96G", "02:00:00"),
                    "05a_control_patterns.sbatch": ("8", "64G", "06:00:00"), "05_controls.sbatch": ("8", "128G", "02:00:00"),
                    "06_ppl.sbatch": ("8", "128G", "01:30:00")}
        found = {}
        for path in ROOT.glob("hpc/*.sbatch"):
            text = path.read_text()
            self.assertIn("common.sh", text, path.name)
            found[path.name] = tuple(re.search(rf"^#SBATCH --{key}=(\S+)$", text, re.M).group(1) for key in ("cpus-per-task", "mem", "time"))
        self.assertEqual(found, expected)
        cpu_only = {p.name for p in ROOT.glob("hpc/*.sbatch") if re.search(r"^# hpc-resources: cpu-only", p.read_text(), re.M)}
        self.assertEqual(cpu_only, {"03a_patterns.sbatch", "03d_weight_stats.sbatch", "05a_control_patterns.sbatch"})
        self.assertIn("DEPRECATED", (ROOT / "hpc" / "03_faults.sbatch").read_text())
        diag = (ROOT / "hpc" / "01b_decode_diag.sbatch").read_text()
        self.assertIn("export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1", diag)              # offline, like the other jobs
        self.assertIn("scripts/diag_inkling2_decode.py --layers 0,1,19", diag)
        prefetch = (ROOT / "hpc" / "00b_prefetch_kernels.sbatch").read_text()
        self.assertIn("unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE", prefetch)              # needs the Hub
        self.assertIn("scripts/hpc_inkling2.py prefetch-kernels", prefetch)

    def test_submit_passes_cluster_settings(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        repo = tmp / "repo"
        shutil.copytree(ROOT / "hpc", repo / "hpc", ignore=shutil.ignore_patterns("cluster.env"))
        (repo / "hpc" / "cluster.env").write_text(
            f'SLURM_ACCOUNT=acct1\nSLURM_PARTITION=gpu-part\nGPU_GRES=gpu:h100:1\nSBATCH_EXTRA="--qos=q1"\nREPO_DIR="{repo}"\n'
            f'HF_HOME="{tmp}/hf"\nRESULTS_DIR="{tmp}/res"\nMODULES=""\nPYTHON_BIN=python3\n')
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "sbatch").write_text(f'#!/bin/bash\nprintf "%s\\n" "$PWD" "$@" > "{tmp}/args"\n')
        (bin_dir / "sbatch").chmod(0o755)
        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
        run = subprocess.run(["bash", str(repo / "hpc" / "submit.sh"), str(repo / "hpc" / "03_faults.sbatch"), "--array=0-3%2"],
                             capture_output=True, text=True, env=env, cwd=tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        args = (tmp / "args").read_text().splitlines()
        self.assertEqual(args[0], str(repo))
        for expected in ("--account=acct1", "--partition=gpu-part", "--gres=gpu:h100:1", "--qos=q1", "--array=0-3%2",
                         f"--chdir={repo}", f"--output={tmp}/res/logs/%x-%A_%a.out"):
            self.assertIn(expected, args)
        self.assertEqual(args[-1], str(repo / "hpc" / "03_faults.sbatch"))

        cpu_job = str(repo / "hpc" / "03a_patterns.sbatch")
        refused = subprocess.run(["bash", str(repo / "hpc" / "submit.sh"), cpu_job], capture_output=True, text=True, env=env, cwd=tmp)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("set CPU_PARTITION", refused.stderr)
        with open(repo / "hpc" / "cluster.env", "a") as handle:
            handle.write('CPU_PARTITION=cpu-part\nCPU_SBATCH_EXTRA="--qos=cq"\n')
        run = subprocess.run(["bash", str(repo / "hpc" / "submit.sh"), cpu_job], capture_output=True, text=True, env=env, cwd=tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        args = (tmp / "args").read_text().splitlines()
        self.assertIn("--partition=cpu-part", args)
        self.assertIn("--qos=cq", args)
        self.assertFalse(any(a.startswith("--gres") or a in ("--partition=gpu-part", "--qos=q1") for a in args), args)
        self.assertIn(f"--output={tmp}/res/logs/%x-%A_%a.out", args)
        run = subprocess.run(["bash", str(repo / "hpc" / "submit.sh"), str(repo / "hpc" / "03b_eval.sbatch"), "--dependency=afterok:123"],
                             capture_output=True, text=True, env=env, cwd=tmp)
        self.assertEqual(run.returncode, 0, run.stderr)
        args = (tmp / "args").read_text().splitlines()
        for expected in ("--partition=gpu-part", "--gres=gpu:h100:1", "--qos=q1", "--dependency=afterok:123"):
            self.assertIn(expected, args)
        (repo / "hpc" / "cluster.env").write_text((repo / "hpc" / "cluster.env").read_text().replace("acct1", "FILL_ME"))
        refused = subprocess.run(["bash", str(repo / "hpc" / "submit.sh"), str(repo / "hpc" / "01_load_check.sbatch")],
                                 capture_output=True, text=True, env=env, cwd=tmp)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("set SLURM_ACCOUNT", refused.stderr)


class ReferenceCopyTests(unittest.TestCase):
    @unittest.skipUnless((ROOT / "results/tinybert-sst2-clean-seed42/splits.json").exists(), "local TinyBERT run records absent")
    def test_committed_reference_copies_are_identical(self):
        import hashlib

        for rel in ("results/tinybert-sst2-clean-twotest-seed42/manifest.json", "results/tinybert-sst2-clean-twotest-seed42/test_sets.json",
                    "results/tinybert-sst2-clean-seed42/splits.json"):
            local = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            self.assertEqual(hashlib.sha256((ROOT / "hpc" / "sst2_reference" / rel).read_bytes()).hexdigest(), local, rel)


if __name__ == "__main__":
    unittest.main()
