# Fault-Tolerant Neural Networks with Low-Rank Adaptation

This research project asks whether small trainable LoRA adapters can recover
performance lost when hardware memory faults corrupt a neural network's stored
weights. Dense memory can reduce parameter-storage area, but increasing the
number of distinguishable physical levels per cell can make reads less reliable.
The intended experiments will examine the tradeoff between storage efficiency,
model performance, and adapter overhead.

## Implementation status

Steps 1–8 are complete. Clean and k=16 clustered ResNet-18 baselines have been
evaluated on CIFAR-10, and their configurations, splits, preprocessing,
checkpoints/encodings, provenance, and measured results are saved locally. The
original clean checkpoint is preserved. A simplified adjacent-level simulator
has saved one static 1%-probability fault pattern and its reconstructed faulty
checkpoint. All eight full-model Step 6 audit checks and 122 unit tests pass.
Step 7 completed 31 static-pattern evaluations across seven probabilities, with
five patterns per nonzero rate, and saved individual measurements and plots.
Step 8 trained rank-4 LoRA adapters for five epochs on one saved 1% pattern,
with all base parameters and normalization buffers frozen. Its paired test
accuracy changed from 79.91% to 91.76%.
Step 9a generalized that recovery code to clean, clustered, and faulty bases,
added a batch runner and an evaluation-only adapter-transfer utility, and ran
no new training. Step 9b trained the same LoRA recipe on clean and clustered
bases and on all 15 saved 1%, 5%, and 10% patterns (36 runs), and added a
no-training BatchNorm-recalibration baseline. LoRA reached 92.13–92.44% mean test
accuracy on every clustered or faulty base, within 0.31 pp of LoRA on the
zero-fault clustered base. Step 10a added the second model: a downloaded TinyBERT SST-2
classifier, evaluated with no fine-tuning at **88.76%** on the official
872-sentence validation split, with pinned model/data revisions and a saved
selection split. Step 10b applied the unchanged k=16 clustering and fault
simulator to TinyBERT's 26 Linear weights. Across 0–10% fault rates, mean
accuracy stayed within 0.55 percentage points of the clustered reference on
both test sets. Step 10c ran two harsher conditions. With faults in the Linear
weights at 20–100%, the mean drop reached about 18 points at 100%. With the
embeddings also clustered and faulted, at 0–50%, it reached about 18–20 points
at 50%. Step 10c also fixed the Part 7 fault rates with a rule that uses only
the selection split. Step 10d added the TinyBERT LoRA recovery code and ran one
CPU pilot on a 20% Condition B pattern. Test accuracy rose from 80.73% to 86.58%
(`sst2-validation-872`) and from 80.33% to 87.91% (`sst2-original-test-1820`).
Step 10e ran the full Part 7 matrix on MPS: 50 recovery runs plus the MPS
rerun of the pilot cell, and 63 transfer evaluations. LoRA trained on a
faulty pattern recovered most of the loss, ending 0.3–3.3 points below LoRA on
that condition's clustered base. Clustered-trained adapters did not transfer to
faulty patterns. Step 11a retrained only the 21 ResNet-18 codebooks, with every
cell index fixed and BatchNorm statistics re-estimated. Clustered test accuracy
rose from 83.29% to 91.09%, and to 91.70% when BatchNorm affine parameters and
the classifier bias also trained. All codebooks stayed strictly increasing.
Step 11b applied identical faults to the Step 4 and retrained encodings. The
retrained model starts 7.8 pp higher, and at 1% its damage falls from 2.76 to
0.71 pp. From 5% upward, however, the damage is about the same (5.52 vs
5.29 pp at 5%; 19.22 vs 18.88 pp at 10%). At 30–50% the retrained model is
damaged more. Step 11c repeated the LoRA controls on the retrained baseline (43
runs). LoRA on a faulty base reached 92.32%, 92.26%, 92.11%, and 91.72% test
accuracy at 1%, 5%, 10%, and 20%, against 92.49% for LoRA on the retrained
zero-fault base. The fault-specific gap was −0.18, −0.24, −0.38, and −0.78 pp.

## Completed workflow

1. [Repository scaffold and Python environment](#step-1-repository-scaffold-and-python-environment)
2. [Dependencies and compute setup](#step-2-dependencies-and-compute-setup)
3. [Clean ResNet-18 baseline](#step-3-clean-resnet-18-baseline)
4. [Clustered-weight baseline](#step-4-clustered-weight-baseline)
5. [Fault simulation](#step-5-fault-simulation)
6. [Fault-injection correctness checks](#step-6-fault-injection-correctness-checks)
7. [Fault-rate experiments](#step-7-fault-rate-experiments)
8. [LoRA recovery](#step-8-lora-recovery)
9. [Generalized recovery runner (9a)](#step-9a-generalized-recovery-runner)
10. [LoRA control matrix and BatchNorm recalibration (9b)](#step-9b-lora-control-matrix-and-batchnorm-recalibration)
11. [TinyBERT / SST-2 clean baseline (10a)](#step-10a-tinybert--sst-2-clean-baseline)
12. [TinyBERT clustering and fault sweep (10b)](#step-10b-tinybert-clustering-and-fault-sweep)
13. [Harsher TinyBERT fault conditions (10c)](#step-10c-harsher-tinybert-fault-conditions)
14. [TinyBERT LoRA recovery code and pilot (10d)](#step-10d-tinybert-lora-recovery-code-and-pilot)
15. [TinyBERT LoRA recovery controls (10e)](#step-10e-tinybert-lora-recovery-controls)
16. [Codebook-only retraining of the clustered ResNet-18 (11a)](#step-11a-codebook-only-retraining-of-the-clustered-resnet-18)
17. [Fault sweep on the retrained baseline (11b)](#step-11b-fault-sweep-on-the-retrained-baseline)
18. [LoRA controls on the retrained baseline (11c)](#step-11c-lora-controls-on-the-retrained-baseline)

## Step 1: Repository scaffold and Python environment

**Purpose:** establish an organized repository and a usable local Python environment.

We created the package layout, empty package initializers, configuration/script/test
folders, `.gitignore`, and the initial README. Git was initialized for the project.
A usable project-local `.venv` was inspected and reused; its executable reports
**Python 3.11.4**. System Python was not changed. Model code and experiments were
added only in the later steps documented below.

### Project structure

| Path | Purpose |
| --- | --- |
| `src/fault_lora/` | Root Python package for the research workflow. |
| `src/fault_lora/models/` | ResNet-18 loading and checkpoint restoration; convolutional and linear LoRA adapters; pinned TinyBERT loading and layer layout. |
| `src/fault_lora/data/` | Dataset preparation, preprocessing, and split handling for CIFAR-10 and SST-2. |
| `src/fault_lora/memory/` | Scalar clustering, codebooks, typed indices, reversible physical mappings, and static adjacent-level patterns; future shared component integration. |
| `src/fault_lora/evaluation/` | Classification metrics for tensor and dict-of-tensor batches, artifact audits, fault-rate plots, BatchNorm recalibration, the ResNet LoRA control analysis, and the TinyBERT evaluations. |
| `src/fault_lora/training/` | Clean CIFAR-10 fine-tuning, adapter-only recovery training on any base, the recovery matrix runner, and adapter-transfer evaluation. |
| `configs/` | Baseline, fault-generation, audit, sweep, and LoRA recovery configurations. |
| `scripts/` | Environment checks, baselines, fault generation/audits, sweeps, LoRA recovery, the recovery matrix, BatchNorm recalibration, the control analyses, and the TinyBERT workflow. |
| `tests/` | Offline baseline, representation, and integrity checks. |
| `docs/figures/` | Repository copies of verified Step 7, Step 8, Step 9b, and Step 10b–10e PNG/PDF figures embedded in this README. |
| `results/` | Generated measurements and plots; ignored by Git. |
| `checkpoints/` | Pretrained weights, clean/decoded checkpoints, clustered encodings, sparse patterns, and adapter-only checkpoints; `hf-cache/` holds the pinned TinyBERT files; ignored by Git. |
| `data/` | Downloaded CIFAR-10 files and, under `hf-cache/`, the pinned SST-2 files; ignored by Git. |
| `.venv/` | Local Python virtual environment; ignored by Git. |
| `requirements.txt` | Exact versions of the seven direct dependencies. |
| `requirements-macos-arm64.lock.txt` | Platform-specific versions and wheel hashes for all resolved dependencies. |

The root-anchored `/data/` ignore rule excludes downloaded datasets while
preserving the source package `src/fault_lora/data/`. Generated-output directories
are ignored; the selected README figures are copied into `docs/figures/`.

### Virtual environment

From the project root, activate the environment in the detected zsh shell:

```sh
source .venv/bin/activate
```

The same activation command works in bash. Verify or invoke the environment
explicitly, without relying on activation persisting across separate shells:

```sh
.venv/bin/python --version
```

For a fresh checkout without a `.venv`, use an existing Python 3.11 interpreter
to reproduce this dependency environment. Inspect any existing environment
before creating one:

```sh
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
.venv/bin/python --version
```

**Verification:** required directories and initializers existed, the environment's
Python executable worked, and generated datasets/checkpoints/results and `.venv/`
were ignored while `src/fault_lora/data/` remained available to track.

## Step 2: Dependencies and compute setup

**Purpose:** install compatible dependencies and verify the available compute devices.

We installed the core libraries into the existing `.venv`, pinned the direct
versions, and generated the macOS arm64 / CPython 3.11 lockfile with wheel hashes.
CPU and MPS tensor execution were verified before model experiments began.

| Package | Installed version | Implemented role |
| --- | --- | --- |
| PyTorch (`torch`) | 2.14.1 | Tensor operations, ResNet training, and inference. |
| `torchvision` | 0.29.1 | ResNet models, CIFAR-10 datasets, and preprocessing. |
| NumPy | 2.4.6 | Array handling and experiment data. |
| scikit-learn | 1.9.1 | Per-tensor weight clustering. |
| Matplotlib | 3.11.2 | Validation/test fault-rate plots. |

These versions were selected by resolving compatible binary wheels for the
actual environment and verifying them together. Step 10a added `transformers`
5.19.0 and `datasets` 5.1.0 and regenerated the lockfile, which now pins 64
packages; the 28-package count below describes the original Step 2 lockfile.
PEFT is not used: the adapters are this repository's own.

The ResNet-18 runs in Steps 3–9b recorded SHA-256 hashes of `requirements.txt`
and the lockfile **as they were before Step 10a** (five direct dependencies,
28-package lockfile). Those records are kept unchanged. After the TinyBERT
branch was merged, both files differ from the recorded hashes. ResNet checks
accept that difference only through a recorded decision, backed by an
evaluation-only regression run; see
[Dependency files after the TinyBERT merge](#dependency-files-after-the-tinybert-merge).

On a matching macOS arm64 / CPython 3.11 environment, install the full lockfile:

```sh
.venv/bin/python -m pip install --index-url https://pypi.org/simple --only-binary=:all: --require-hashes -r requirements-macos-arm64.lock.txt
.venv/bin/python -m pip check
.venv/bin/python scripts/check_environment.py
```

The lockfile pins all 28 resolved packages, including transitive dependencies
and the setuptools version required by PyTorch, with their exact wheel hashes.
Pip itself is not pinned. The native macOS wheels require macOS 14 or later.
This lockfile is specific to CPython 3.11 on macOS arm64; another platform or
Python minor version needs its own resolution and verification. The shorter
`requirements.txt` records direct versions, but does not lock transitive versions
or wheel hashes. A Linux/CUDA environment has not been configured or tested.

The check prints a JSON report of the Python/platform versions, package
versions, backend availability, selected device, and verification results.
It imports all five libraries, checks the headless Matplotlib Agg backend,
tests the NumPy/PyTorch bridge, performs tiny float32 matrix multiplications on
CPU and the selected device, and exercises a compiled torchvision operator on
CPU. It does not instantiate models, download anything, train, evaluate datasets,
or write plots. Import and tensor failures cause a nonzero exit status.

For an explicit device check:

```sh
.venv/bin/python scripts/check_environment.py --device cpu
.venv/bin/python scripts/check_environment.py --device mps
```

Automatic selection chooses an available CUDA device, then MPS, then CPU. An
explicit unavailable device fails rather than silently switching devices.

### Local compute

The inspected machine is an Apple M3 Pro MacBook Pro running macOS 26.6, with
11 CPU cores, a 14-core Apple GPU, and 18 GB of unified memory. Python runs
natively as arm64. The installed PyTorch build includes MPS and has no available
CUDA backend on this machine.

Library imports, CPU tensor checks, and the compiled torchvision operator check
passed. MPS was unavailable inside the Codex sandbox, but an explicit MPS check
outside the sandbox passed, including GPU matrix multiplication and transfer
back to CPU. Both CPU and MPS execution are verified; run future GPU workflows
in a process that has GPU access.

PyTorch's [MPS backend](https://docs.pytorch.org/docs/2.14/notes/mps.html) provides
GPU tensor execution through Apple's Metal framework. Backend availability must
be checked in the process that will run the experiment; restricted execution
environments may hide GPU access. These installation checks do not establish
model throughput, training capacity, or compatibility of every model operator.

### Dependency files after the TinyBERT merge

The `lora-controls` branch (Steps 1–9b) and the `tinybert-sst2` branch
(Steps 10a–10e) were merged. The merge kept the TinyBERT `requirements.txt`
(seven direct dependencies) and lockfile (64 packages). The merged lockfile
was installed into `.venv` with `--require-hashes`, and `pip check` reported no
broken requirements.

Every ResNet-18 run in Steps 3–9b recorded the **older** hashes of both files
in its `source_sha256.json`: `requirements.txt` `41d4f7c4…` and the lockfile
`9ed56bfa…`. All 50 records under `results/` carry exactly those values. The
records were not edited. Right after the merge, every ResNet code path that
compares recorded hashes stopped with an `AssertionError`.

#### Recorded decision

Mismatches are accepted only through two committed decision files, each
listing exact `{path, old_sha256, new_sha256, reason, date}` changes:

| File | May list | Entries |
| --- | --- | --- |
| `configs/accepted_dependency_changes.json` | only `requirements.txt` and the lockfile | 2 |
| `configs/accepted_source_changes.json` | only Python files under `src/fault_lora/`; also records the `commit` holding the old version, or `null` | 6 |

The dependency reason was checked against git history (`159ec94`, the last
pre-merge version). The summary is saved in
`configs/accepted_dependency_changes_lockfile_diff.json`:

- **Direct requirements:** `transformers==5.19.0` and `datasets==5.1.0` added;
  none removed.
- **Lockfile:** grew from 28 to 64 packages. 36 were added and none removed.
  Of the 28 original packages, 27 keep the same version **and** wheel hashes.
  `fsspec` moves down from 2026.9.0 to 2026.7.0, because `datasets` 5.1.0 caps it.

The source-change list exists because the fix itself had to edit four files.
Every Step 9b run recorded hashes of all of `src/fault_lora/`, so a strict
check would reject these edits. The six entries are the recorded versions of
four files whose checking code changed. None of the edits changes training,
evaluation, or result computation:

- `training/recovery.py` (old version in `159ec94`)
- `training/recovery_matrix.py` and `evaluation/lora_controls.py`: two old
  versions each, one in `7bd3d9d` and one an uncommitted Step 9b working-tree
  state recorded by the interrupted first matrix and the BatchNorm run
  (`commit: null`)
- `evaluation/bn_recalibration.py` (old version in `7bd3d9d`)

`src/fault_lora/evaluation/source_hashes.py` holds the single rule,
`compare_source_hashes`. A recorded hash passes only if it equals the current
file, or the exact `(path, recorded, current)` triple is listed in the correct
decision file. Every other file must match exactly. Each accepted mismatch is
returned and written into the caller's records: run manifests, `verify_matrix`
and `verify_recalibration` output, analysis provenance, and the regression run.
The rule is used by:

- `recovery.prepare_sources`, `run_recovery`, `load_recovered_model`, and
  `evaluate_adapter_on_base`
- `verify_run` and `verify_matrix`
- `verify_recalibration` and the BatchNorm recalibration manifest
- the Step 9b analysis input loading and its during-run check

The analysis config's `sources_allowed_to_differ` is now reported only and
grants nothing.

Two other hash checks were deliberately left unchanged:

- **Step 6 audit (`fault_checks.py`):** this file is itself in the Step 7
  sweep's recorded hashes. Editing it would make `prepare_sources` reject
  everywhere, so its own exact check stays as it was. Re-running the Step 6
  audit would still stop on the dependency files.
- **TinyBERT code:** its checks were not changed; its runs recorded the new
  dependency files.

#### Regression proof: `results/resnet18-cifar10-dependency-regression-v1/`

This run did evaluation only, on MPS with no training, and on the saved splits
with batch size 256. Adapters were reloaded with `load_recovered_model`.
"Adapter zeroed" re-evaluates the same model with every `lora_B` set to zero,
which reproduces the saved before-LoRA metrics. Correct counts had to equal the
saved values exactly. Cross-entropy was reported; every difference was 0.

| Model | Validation correct (now / saved) | Test correct (now / saved) |
| --- | ---: | ---: |
| Clean reference (Step 3) | 4,622 / 4,622 | 9,228 / 9,228 |
| Clustered reference (Step 4) | 4,167 / 4,167 | 8,329 / 8,329 |
| Step 8 adapter, `rate03-seed52` | 4,616 / 4,616 | 9,176 / 9,176 |
| Step 8, adapter zeroed | 4,013 / 4,013 | 7,991 / 7,991 |
| Step 9b clustered base, seed 42 | 4,630 / 4,630 | 9,228 / 9,228 |
| Same, adapter zeroed | 4,167 / 4,167 | 8,329 / 8,329 |
| Step 9b 10% `rate06-seed67`, seed 42 | 4,626 / 4,626 | 9,204 / 9,204 |
| Same, adapter zeroed | 3,463 / 3,463 | 6,848 / 6,848 |

The same run re-verified everything under the shared rule. All checks passed,
and each lists its accepted changes in `reverification.json`:

- `prepare_sources` for clean, clustered, and faulty bases. Only the two
  dependency changes were accepted.
- `verify_matrix` for the four complete Step 9b matrices (32 runs).
- Source-checked `verify_run` for the interrupted matrix's four finished runs.
- `verify_recalibration` for the BatchNorm run.
- The Step 9b analysis input loading. The re-derived analysis equals the saved
  `analysis.json` in every value; only the two provenance fields that list
  source differences are recomputed.

In `verification.json`, the `records` count in the combined
`accepted_source_hash_changes` list counts reporting checks, not run
records. Per-record counts are in `reverification.json`. The run took 303 s,
and SHA-256 of every pre-existing file under `results/` and `checkpoints/` was
unchanged.

```zsh
.venv/bin/python scripts/check_dependency_regression.py --config configs/resnet18_cifar10_dependency_regression.json
```

Any further edit to a file whose hash a run recorded needs a new, explicitly
reasoned entry in the matching decision file. Otherwise every check that reads
that record stops.

## Step 3: Clean ResNet-18 baseline

**Purpose:** fine-tune an ImageNet-pretrained ResNet-18 for CIFAR-10 and save a reproducible clean reference.

The selected workflow is CIFAR-10 with torchvision's
[ImageNet-pretrained ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
(`IMAGENET1K_V1`). Its final classifier is replaced with a ten-class linear
layer, and all model parameters are fine-tuned. The original convolutional stem
and max-pooling are preserved. This is a target-dataset baseline, not a direct
evaluation of an ImageNet classifier on CIFAR-10.

The initial configuration uses seed 42 and five epochs of SGD with momentum
0.9 and weight decay 0.0005. Backbone and classifier learning rates start at
0.001 and 0.01, respectively, with cosine decay. Training batch size is 128 and
evaluation batch size is 256. This bounded initial recipe is not claimed to be
an optimized CIFAR-10 result.

The completed run selected epoch 5 using validation performance and measured:

| Split | Examples | Correct | Accuracy | Mean cross-entropy |
| --- | ---: | ---: | ---: | ---: |
| Validation | 5,000 | 4,622 | 92.44% | 0.2180 |
| Official test | 10,000 | 9,228 | 92.28% | 0.2299 |

These are actual local measurements from the saved checkpoint, not published
ResNet reference numbers. The initial download/training/evaluation run took
421.4 seconds on MPS. Results describe one seeded run with the documented
96×96 preprocessing; they do not establish variability across training seeds.

The official 50,000-image training set is split into 45,000 training images and
5,000 validation images, reserving 500 per class. The explicit indices are saved.
The official 10,000-image test set is separate and is evaluated once, after all
epochs and validation-only selection of the checkpoint. Selection uses highest
validation accuracy, then lowest validation cross-entropy loss; exact ties
retain the earlier epoch. No test measurements affect checkpoint selection.

Training uses random 32-pixel crops with four pixels of padding and horizontal
flips. Images are then resized directly to 96×96 and normalized with ImageNet
mean/std. Evaluation uses the same resize and normalization with no random
augmentation. **This resolution and direct resizing differ from the pretrained
weights' default 256-resize/224-center-crop preprocessing.** They are saved as an
explicit choice for the local baseline and must remain fixed in later controlled
comparisons. Accuracy is reported as a fraction; cross-entropy is averaged over
examples, including incomplete final batches.

Run from the project root in a process with MPS and network access:

```sh
.venv/bin/python scripts/run_clean_baseline.py --config configs/resnet18_cifar10.json --download
```

`--download` permits downloading CIFAR-10 when missing. The pretrained ResNet-18
weights are cached under `checkpoints/torch-cache/`. Existing dataset files are
integrity-checked by torchvision. Change the configuration's `device` to `cpu`
to run without GPU access; an unavailable explicitly selected device fails.
Change `run_id` for a new run. The command refuses to overwrite existing run
directories. A failed or interrupted run has a status record and may retain
completed-epoch checkpoints; it is not presented as a completed baseline.
`last.pt` stores model weights, not an optimizer-resume state; reproduction
starts a fresh run with the saved configuration.

Artifacts for this run are saved under:

- `checkpoints/resnet18-cifar10-clean-seed42/best.pt`: validation-selected clean
  model, architecture, class order, preprocessing, provenance, and metadata.
- `checkpoints/resnet18-cifar10-clean-seed42/last.pt`: final completed epoch's
  weights and metadata.
- `results/resnet18-cifar10-clean-seed42/`: configuration, split indices,
  preprocessing, environment, manifest, epoch history, status, and final metrics.

The manifest records dataset integrity information, pretrained-weight and split
hashes, and checkpoint selection policy. Final metrics include the selected
checkpoint's SHA-256 hash. Checkpoints can be restored with
`fault_lora.models.resnet.load_clean_checkpoint` without another model download.
Random generators and data-loader workers are seeded; identical bits across
different devices or library versions are not guaranteed. Generated data,
checkpoints, and results remain ignored by Git.

The completed initial run also has `source_sha256.json`, recording hashes of the
source, configuration, and dependency files used for that run. The selected
checkpoint hash is
`7a9d200cbce14c01ddadb68c3a94ce8a9a7990a4cfcdfb7d9f5ae4bdfac47439`.
Seven offline correctness checks passed.

Offline checks require no model or dataset downloads:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Step 4: Clustered-weight baseline

**Purpose:** store weights using codebooks and indices, then measure clustering loss with zero faults.

The implemented representation groups similar scalar weights into clusters within
each eligible layer. Representative values form a lookup table, or codebook;
each weight position stores an index into that table. For example, a weight of
0.113 might be represented by 0.10 at codebook index 2. A memory read decodes the
stored index and retrieves its representative weight.

Two sources of performance loss must be measured separately:

- **Clustering (compression) loss:** replacing the original weights with
  representatives can change predictions even when every read is correct.
  Compare the original model with the clustered, fault-free model.
- **Fault loss:** incorrect reads cause additional substitutions. Compare the
  clustered, fault-free model with the same representation under faults.

The first configuration uses **16 clusters per eligible weight tensor** with
seed 42. Eligible tensors are all 21 ResNet-18 Conv2d/Linear weights, including
the stem, residual projection convolutions, and classifier: 11,172,032 scalar
weights in total. Biases, batch-normalization parameters, running statistics,
and counters are retained exactly from the clean model. The source is the saved
Step 3 validation-selected checkpoint; no additional training occurs.

The completed paired evaluation measured:

| Split | Clean accuracy | Clustered, zero-fault accuracy | Accuracy drop |
| --- | ---: | ---: | ---: |
| Validation (5,000 images) | 92.44% | 83.34% | 9.10 percentage points |
| Official test (10,000 images) | 92.28% | 83.29% | 8.99 percentage points |

The clustered test model made 8,329 correct predictions, with mean cross-entropy
0.5055 versus the clean model's 0.2299. The clean replay reproduced Step 3's
counts and losses exactly. This is measured clustering/compression loss with
zero faults, not fault loss. Sixteen representatives across all selected tensors
caused a substantial accuracy reduction in this experiment. This single-seed
result does not establish that other counts or layer selections behave the same
way. The clustering and paired evaluation run took 87.4 seconds.

`memory/clustering.py` fits scalar
[scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
independently per tensor using every weight, Lloyd's algorithm, k-means++
initialization, three initializations, a 100-iteration limit, and tolerance
0.0001. Tensor ordinal is added to the run seed to obtain a recorded per-tensor
seed. Four CPU threads are used. Local k-means solutions are not claimed to be
globally optimal. Each codebook is sorted and its assignment labels are remapped
to preserve the decoded weights. A tensor with fewer distinct values than the
requested cluster count uses those exact distinct values and records its actual
codebook size.

The initial physical representation assumes one memory cell per index, with
identity index-to-level mapping into levels 0–15 for each 16-entry codebook.
Both mapping directions are saved, and decoding supports a different saved
permutation. A level change would select a different representative; the
representative's numerical difference need not be one. This is an initial
experimental assumption, not a hardware-calibrated encoding or an exact
reproduction of the reference paper. Codebooks and mapping metadata are assumed
reliable. Step 4 performs **no fault injection**.

Run with existing local CIFAR-10 data and access to MPS:

```sh
.venv/bin/python scripts/run_clustered_baseline.py --config configs/resnet18_cifar10_clustered.json
```

The runner verifies the clean checkpoint hash and saved split hash before
clustering. It saves an encoding containing codebooks, uint8 indices, physical
mappings, and all untouched state, then reloads that artifact and reconstructs
the model. Index decoding and physical-level decoding must agree. The source
model state and source checkpoint file are checked for preservation.

Clean and reconstructed clustered models are evaluated on the same saved
validation and official test splits with the exact Step 3 preprocessing and
evaluation batch size. The clean model is measured again in the same run so
that the reported accuracy difference uses matched conditions. The original
Step 3 clean measurements are also recorded, along with any difference in
correct prediction count. Cluster count is fixed in advance; the run does not
select a configuration using these evaluation results.

Artifacts are stored under
`checkpoints/resnet18-cifar10-clustered-k16-seed42/` and
`results/resnet18-cifar10-clustered-k16-seed42/`:

| Artifact | Purpose |
| --- | --- |
| `encoding.pt` | Self-contained codebooks, indices, physical mappings, untouched state, and metadata. |
| `clustered_dense.pt` | Dense reconstructed weights for ordinary ResNet inference; stored separately from the encoding. |
| `layers.json` | Per-tensor codebooks, mappings, occupancy, seeds, solver iterations, and weight errors. |
| `metrics.json` | Paired clean/clustered measurements, signed accuracy drop in percentage points, and cross-entropy increase. |
| `storage.json` | Actual tensor sizes, serialized file sizes, and separately labeled bit-packing estimates. |
| `manifest.json` | Tensor scope, assumptions, source provenance, algorithm, and evaluation settings. |
| Other JSON records | Configuration, source hashes, copied splits/preprocessing, environment, and completion status. |

Indices are actually stored as uint8 values, which use eight bits each. Sixteen
indices would need four bits each in an ideal packed layout, but bit packing is
not implemented. Storage estimates include codebooks, both mapping tensors,
and all untouched model state. Serialized file sizes also include archive and
metadata overhead. Ordinary inference uses reconstructed dense weights; the
encoded artifact does not establish smaller runtime memory, faster inference,
or hardware area/energy savings.

The measured original dense state contains 44,765,128 tensor bytes. The saved
representation contains 11,255,752 tensor bytes including codebooks, mappings,
and untouched state, a 3.98× tensor-size ratio. The actual serialized encoding
file is 11,312,844 bytes. The estimated packed representation would contain
5,669,736 bytes, but that layout has not been implemented.

Seventeen offline checks passed, including the original seven baseline checks.
New checks cover label remapping, deterministic encoding, exact handling of
constant/small tensors, reversible mappings, invalid representations, model
preservation, serialization, storage accounting, and source-integrity rejection.

## Step 5: Fault simulation

**Purpose:** simulate adjacent physical-level read errors and save a fixed fault pattern with exact counts.

The starting reference is [On-Chip Deep Neural Network Storage with Multi-Level
eNVM](https://www.eecs.tufts.edu/~mdonato/assets/papers/dac2018-envm.pdf)
(Donato et al., DAC 2018). Its fault model concerns reads into neighboring
physical levels, with probabilities depending on the cell configuration and
stored level.

An adjacent-level error changes a cell's physical level by one; it is distinct
from an arbitrary binary bit flip. The level-to-information mapping determines
which weight is retrieved. If an index spans multiple cells, a one-level change
in one cell need not change the complete index by one, and it never means adding
or subtracting one from the numerical weight.

A uniform-probability adjacent-level simulator is implemented as an explicit
simplification, not an exact reproduction of the reference paper. A saved,
static fault pattern means keeping the same corruption throughout an experiment;
it does not specify whether the mechanism uses neighboring levels or bit flips.

The initial configuration uses a **0.01 selection probability per eligible
cell**, seed 42, and the saved k=16 encoding from Step 4. The denominator is
11,172,032 scalar index cells across all 21 Conv2d/Linear weight tensors.
Codebooks, mappings, biases, and batch-normalization state remain reliable.
This is a uniform software model with one cell per index; its probabilities
are simplifying assumptions, not measurements or calibration from the paper.

Each cell is selected by a separate Bernoulli draw. The requested probability
does not force an exact count. For a selected interior level, up and down each
have probability 0.5. At the lowest level, the only transition is 0 → 1; at
the highest level, it is 15 → 14. Boundary events therefore always change the
physical state, with no wraparound or clipped no-op. More generally, a tensor
with K=1 has no neighboring state and is excluded from the denominator.

For the current K=16 representation:

| Stored level | Probability of correct read | Probability of reading one level lower | Probability of reading one level higher |
| --- | ---: | ---: | ---: |
| 0 | 0.99 | 0 | 0.01 |
| 1–14 | 0.99 | 0.005 | 0.005 |
| 15 | 0.99 | 0.01 | 0 |

The generated artifact contains these actual counts:

| Quantity | Recorded value |
| --- | ---: |
| Eligible cells | 11,172,032 |
| Expected selected count (N × p) | 111,720.32 |
| Actual corrupted cells | 111,858 |
| Realized fault rate | 1.001232% |
| Upward transitions | 56,326 |
| Downward transitions | 55,532 |
| Transitions from the lowest boundary | 292 |
| Transitions from the highest boundary | 89 |
| Changed decoded scalar weights | 111,858 |

Physical-cell changes and decoded-weight changes are recorded separately. They
match in this run because the selected transitions have distinct representatives;
they need not match if representatives tie. The ±1 transition refers to the
physical level, and the saved level-to-index mapping selects the resulting
codebook value. Its numerical weight difference need not be one. Overall
up/down counts need not be equal, especially with forced boundary directions.

`src/fault_lora/memory/faults.py` exposes `generate_fault_pattern`,
`summarize_fault_pattern`, and `apply_fault_pattern`. These functions take a
saved encoding and do not depend on datasets or training. Optional tensor
selection permits later sensitivity studies. Sampling uses an isolated CPU
`torch.Generator`, sorted tensor names, float64 uniform draws for selection,
and integer direction draws for the selected cells. The seed, algorithm,
tensor order, and PyTorch version are saved. A seed alone does not promise
identical sampling across library versions; the saved transitions are the
authoritative pattern for replay.

The pattern records flattened cell positions and their exact original and
destination levels. A semantic SHA-256 fingerprint binds it to the source
codebooks, indices, both mappings, and untouched state. Application validates
that fingerprint and the sparse transitions, then reconstructs an independent
dense state from the uncorrupted encoding. Replaying the same pattern does
not accumulate faults or modify its inputs. Static faults mean these saved
substitutions stay fixed throughout a later experiment; they are not resampled
on each inference call. The uniform simulator does not model level-dependent
hardware error rates (see the optional device model below), multiple cells per
index, or faults in reliable metadata.

Generate from existing local artifacts, using CPU only:

```sh
.venv/bin/python scripts/generate_fault_pattern.py --config configs/resnet18_cifar10_faults.json
```

The command refuses to overwrite existing run directories. Change `run_id`
for another generation, along with the desired probability and seed. It
verifies the recorded Step 4 encoding/dense hashes, exact decoding agreement,
and original clean-checkpoint hash before generating a pattern. It reloads
the saved pattern, creates a faulty checkpoint, restores that checkpoint,
checks exact tensor agreement and a finite `(2, 10)` CPU forward pass on
synthetic inputs, and confirms source artifact hashes are unchanged.

Artifacts are saved under
`checkpoints/resnet18-cifar10-faults-p001-seed42/` and
`results/resnet18-cifar10-faults-p001-seed42/`:

| Artifact | Purpose |
| --- | --- |
| `pattern.pt` | Exact sparse transitions, sampling choices, source fingerprint, seed, and static-model assumptions. |
| `faulty_dense.pt` | Reconstructed faulty ResNet state with preprocessing, classes, split provenance, and pattern/source hashes. |
| `counts.json` | Actual cell and weight changes, realized rate, per-tensor counts, directions, boundaries, and level histograms. |
| `manifest.json` | Source artifact paths/hashes, scope, assumptions, generated hashes/sizes, and artifact-check results. |
| Other JSON records | Configuration, environment, source-code hashes, and completion status. |

The serialized pattern occupies 1,135,910 bytes and the dense faulty checkpoint
44,806,091 bytes. These are software artifact sizes, not hardware overhead
measurements. Generation, persistence, and artifact checks took 0.52 seconds
after source validation. Twenty-four offline unit checks passed, including
seven new simulator checks for zero faults, neighboring transitions and
boundaries, nonidentity mappings, seeded replay, singleton exclusions, changed
weight accounting, malformed patterns, and invalid configuration.

**No dataset accuracy or loss was measured in Step 5.** The synthetic forward
check establishes that the saved model runs; it does not quantify damage.
Step 6 audited the complete ResNet artifacts; Step 7 measured fault
loss against the **83.29% clustered zero-fault test baseline**, keeping it
separate from the original clean model's 92.28% accuracy and clustering loss.

### Optional: level-dependent device fault model

In a multi-level cell, the chance of a misread depends on the level a cell
stores. Cells written to one level read back a spread of signals (a Gaussian
with mean μ and spread σ for CTT). The read circuit puts a threshold between
neighboring levels, and a cell whose signal lands past one is read as the
neighbor. `src/fault_lora/memory/device_models.py` turns per-level
distributions into a `LevelFaultModel`: for each physical level, the
probability of reading one level down (`p_down`) or up (`p_up`). Physical level
i is the technology's level Li; for CTT, L0 is the unprogrammed state, which
has the most current and the widest spread.

| Device | Source | Levels |
| --- | --- | --- |
| `ctt_maxnvm2019` | 8-level 16 nm CTT test chip, 128 cells per level, read current at 0.8 V; read from the vector data of Fig. 2b in Pentecost, Donato, Reagen et al., MaxNVM (MICRO 2019) | 8 as measured; any other count rebuilt in the measured current window |
| `ctt_dac2018` | 5-level chip from Fig. 1 of the DAC 2018 reference | 5 as measured; others rebuilt |
| `rram_msxfi`, `fefet_msxfi` | `mem_data` distribution files from MemSysExplorer's msxFI fault injector, with its threshold rules | 2, 4, 8 only |

To rebuild a CTT cell with another level count, L0 stays as measured, L1 sits
the measured L0–L1 gap below it (or `l0_gap_ua`), and the remaining programmed
levels are spaced evenly down to the chip's lowest measured level. Programmed
levels share one σ: the mean measured programmed σ above 10 µA (1.29 µA for the
MaxNVM chip), or `sigma_prog_ua`. `sigma_mode: "interpolated"` instead
interpolates σ by current. Thresholds sit an equal number of σ from both
neighbors. The chip data do not include the read circuit (current-to-voltage
converter and sense amplifier), and it is not known whether the msxFI files do.
`read_noise_ua` adds read-circuit spread in quadrature to every CTT level.

Average misread probability with all levels used equally:

| Model | 16 levels | 8 levels |
| --- | ---: | ---: |
| CTT, MaxNVM chip, cell only | 1.18% | 3.8 × 10⁻⁸ (measured levels) |
| CTT, MaxNVM chip, L0 gap 30 µA | 0.21% | — |
| CTT, MaxNVM chip, read noise 0.92 / 1.29 / 1.76 µA | 3.9% / 7.0% / 12.5% | — |
| CTT, DAC chip, cell only | 6.46% | — |
| RRAM (msxFI) | not available | 0.38% |
| FeFET (msxFI) | not available | 8.1% (1.1% at 4 levels) |

The three read-noise values put the measured 8-level chip's worst level at
10⁻⁵, 10⁻⁴ and 10⁻³, the range MaxNVM reports for 3-bit cells after its read
circuit. With the cell spread alone the chip's worst 8-level rate is about
1.4 × 10⁻⁷. Print any model's per-level table with:

```sh
.venv/bin/python scripts/report_device_fault_rates.py --device ctt_maxnvm2019 --levels 16 --read-noise-ua 0.92
```

`generate_device_fault_pattern(encoding, model, seed=...)` draws one float64
uniform per cell and moves it down if the draw is below `p_down[level]`, up if
it is below `p_down[level] + p_up[level]`, and otherwise leaves it. It saves the
same sparse transitions as the uniform simulator under the kind
`static_adjacent_physical_levels_device_v1`, with the full model in the
pattern. `summarize_fault_pattern` and `apply_fault_pattern` accept both kinds.
For device patterns, the summary's expected count weights each level's fault
probability by how many cells store it, and every saved transition must have
nonzero probability under the saved model. Uniform-pattern summaries are
unchanged.

Step 5 runs the device model when the configuration sets `"fault_model":
"device"`; see `configs/resnet18_cifar10_faults_ctt16.json`. Every clustered
tensor with K > 1 must store the model's level count. The Step 6 audit and the
Step 7 sweep still cover uniform patterns only.

Which cluster occupies L0 matters, because L0 almost never faults.
`with_level_order(record, order)` and `most_common_at_level0(record)` in
`clustering.py` build a mapping that puts the most used index at physical
level 0 and keeps the rest in sorted order. Decoding without faults is
unchanged. The mapping is part of the encoding fingerprint, so using it in the
pipeline means saving a remapped Step 4 encoding; that is not wired in yet.

## Step 6: Fault-injection correctness checks

**Purpose:** verify the simulator and saved full-model artifacts before measuring fault damage.

The completed CPU audit checks the actual saved ResNet encoding, static pattern,
and faulty checkpoint across 21 clustered tensors, 11,172,032 eligible cells,
and all 122 model-state tensors. It supplements the small-tensor unit tests
with an independent decoding calculation in
`src/fault_lora/evaluation/fault_checks.py`. That calculation derives original
physical levels directly from stored indices and mappings, checks the sparse
transitions, and constructs expected weights by substituting only the selected
positions. It compares the entire reconstructed state, including all unselected
weights and reliable biases/normalization state, against the simulator output.

All eight audit checks passed:

| Check | Actual result |
| --- | --- |
| Source integrity | Recorded clean, clustered, pattern, and faulty-checkpoint hashes matched; the saved encoding reconstructed its clustered checkpoint exactly. |
| Zero faults | All 122 state tensors matched the clustered baseline; outputs for two seeded synthetic inputs were finite and exactly equal. |
| Saved pattern and checkpoint | All 111,858 transitions were valid neighbors; independent decoded weights and counts matched the saved checkpoint and count records. |
| Repeated application | Two applications to the baseline produced identical state without accumulating damage. |
| Same seed | Seed 42 regenerated every saved position, original level, and destination level exactly. |
| Different seed | Seed 43 produced a different valid pattern with 111,848 selected cells. |
| All-cell selection | p=1 selected all 11,172,032 eligible cells; every transition stayed within bounds and moved by exactly one physical level. |
| Source preservation | The in-memory baseline fingerprint and all input artifact hashes remained unchanged. |

The all-cell check exercised 28,240 lower-boundary transitions and 9,778
upper-boundary transitions, all moving inward. The zero-fault check used a
local input generator with seed 0 and ResNet in evaluation mode. The original
saved 1%-probability pattern and checkpoint were preserved. Temporary zero-fault,
all-cell, and alternate-seed patterns were used only for correctness checks and
were not saved as performance experiments.

Run the audit with existing local artifacts:

```sh
.venv/bin/python scripts/check_fault_injection.py --config configs/resnet18_cifar10_fault_checks.json
```

It refuses to overwrite the audit directory; use a new `run_id` for another
audit. Exact regeneration from the seed requires the recorded PyTorch version;
replaying saved transitions is checked separately. The audit records its own
configuration, environment, source-code hashes, status, and a detailed
`report.json` under `results/resnet18-cifar10-fault-checks-seed42/`. The completed
audit took 1.20 seconds after source loading and validation.

Thirty-one offline unit tests passed. Seven additional tests check that the
independent oracle detects wrong selected weights, changed unselected/reliable
state, invalid neighboring transitions, missing state tensors, and dtype changes;
they also cover nonidentity mappings, restricted tensor scope, pattern comparison,
and audit configuration validation.

These checks establish correctness for the implemented simplified mechanism
and the recorded artifacts. **No dataset performance was measured in Step 6.**
Hardware calibration remains separate. Step 7 evaluated accuracy across
fault probabilities and repeated patterns, always starting from the clustered
zero-fault baseline.

## Step 7: Fault-rate experiments

**Purpose:** measure performance across fault rates and independent patterns, producing the baseline for future LoRA recovery.

![Validation and test accuracy versus actual adjacent-level fault rate for the CIFAR-10 ResNet-18 model, with individual patterns, means, sample standard deviations, and clean and clustered references.](docs/figures/resnet18-cifar10-step7-fault-sweep.png)

The left panel shows validation accuracy on 5,000 images; the right shows test
accuracy on 10,000 images. Light-blue points are individual static fault patterns;
dark-blue points and bars show the mean ± one sample standard deviation across
five patterns per nonzero rate. The green dashed line is the original clean
reference, and the orange dotted line is the clustered zero-fault reference.
The x-axis uses the actual fraction of eligible cells corrupted.

Clean test accuracy was **92.28%**. Clustering alone reduced it to **83.29%**;
at 10% fault probability, mean test accuracy was **64.07% ± 9.07 percentage
points** across five patterns. These measurements use the simplified uniform
adjacent-level simulator with 16 clusters per weight tensor. They establish the
damaged-model baseline for the next step: training LoRA adapters and comparing
before/after recovery on the same saved fault patterns. Recovery is not yet
implemented.

[Download the PDF figure](docs/figures/resnet18-cifar10-step7-fault-sweep.pdf).
Detailed measurements and the method follow below.
The README figure files are repository assets copied from the verified run;
generated experiment outputs remain under the ignored `results/` directory.

### Measured results

The completed MPS sweep measured the following results. Uncertainty is sample
standard deviation across five fault patterns, expressed in percentage points;
the zero-fault row is one deterministic reference.

| Selection probability | Mean corrupted cells | Validation accuracy, mean ± SD | Test accuracy, mean ± SD | Additional test accuracy drop from clustered reference |
| --- | ---: | ---: | ---: | ---: |
| 0% | 0 | 83.34% (reference) | 83.29% (reference) | 0.00 pp |
| 0.1% | 11,199.8 | 83.15% ± 0.54 pp | 82.89% ± 0.53 pp | 0.40 pp |
| 0.5% | 55,954.0 | 82.84% ± 1.47 pp | 82.38% ± 1.40 pp | 0.91 pp |
| 1% | 111,569.0 | 81.12% ± 2.46 pp | 80.53% ± 2.44 pp | 2.76 pp |
| 2% | 223,478.0 | 80.48% ± 4.28 pp | 79.97% ± 4.21 pp | 3.32 pp |
| 5% | 558,662.2 | 78.11% ± 5.26 pp | 77.77% ± 5.01 pp | 5.52 pp |
| 10% | 1,117,265.8 | 64.40% ± 9.40 pp | 64.07% ± 9.07 pp | 19.22 pp |

Mean accuracy decreased across these predeclared rates, while pattern variation
increased. At 10%, test accuracy ranged from 49.09% to 73.16%. Some individual
patterns improved on the clustered reference: the 5% pattern with seed 64
achieved 85.35% test accuracy, while that rate's five-pattern mean was 77.77%.
These observations describe one trained checkpoint and five sampled patterns
per nonzero rate; they do not establish that faults generally improve accuracy
or that the means would remain identical with more patterns.

The clean replay reproduced 92.44% validation and 92.28% test accuracy, and the
clustered replay reproduced 83.34% and 83.29%, with the prior counts and losses.
The 8.99 pp clean-to-clustered test drop remains compression loss; the 19.22 pp
mean additional drop at 10% is fault loss. The run took 191.6 seconds after
source validation, including plotting. All 31 saved patterns, 62 validation/test
records, CSV records, means/sample standard deviations, plot hashes, prior
source hashes, and input artifact hashes were verified. The exported PNG was
visually inspected. These checks are recorded in `verification.json`.

The initial sweep uses selection probabilities of 0%, 0.1%, 0.5%, 1%, 2%, 5%,
and 10%. Each nonzero probability has five independent static patterns. The
zero-fault model is evaluated once because it is a deterministic reference,
giving 31 pattern evaluations in total. Nonzero patterns use unique seeds
42–71, allocated in ascending rate order; the zero pattern uses seed 42 with
no corrupted cells. Rates and seeds are declared before evaluation.

Every pattern is applied to the same uncorrupted k=16 encoding. The complete
reconstructed model state is loaded before evaluation, including all reliable
state, so faults do not accumulate across runs. The exact sparse pattern is
saved and reloaded before use, and stays fixed for both validation and test.
Clean and clustered zero-fault references are replayed in the same run.
Compression loss is recorded separately from the signed additional fault loss
relative to the clustered reference. Negative fault-loss values are retained
if a particular pattern improves accuracy; monotonic degradation is not assumed.

The saved 5,000-image validation split and official 10,000-image test split,
96×96 preprocessing, and evaluation batch size 256 are preserved. Both splits
are evaluated for every pattern, using MPS and no training or augmentation.
Test results characterize the predeclared sweep; they do not select weights,
rates, seeds, or hyperparameters. The completed Step 6 audit and the hashes
of its input artifacts are checked before the sweep starts.

Run with existing local data and MPS access:

```sh
.venv/bin/python scripts/run_fault_sweep.py --config configs/resnet18_cifar10_fault_sweep.json
```

Choose a new `run_id` for another sweep; existing output directories cannot be
overwritten. For CPU execution, explicitly set `device` to `cpu`. An unavailable
explicit device fails. Individual measurements and completion progress are saved
after every pattern; a failed/interrupted run is labeled and retains its finished
records. The current command starts a fresh run and does not resume partial runs.

The run saves artifacts under
`results/resnet18-cifar10-fault-sweep-seed42/` and
`checkpoints/resnet18-cifar10-fault-sweep-seed42/`:

| Artifact | Purpose |
| --- | --- |
| `plan.json` | Predeclared probabilities, unique pattern seeds, and pattern IDs. |
| Checkpoint `patterns/*.pt` | Exact sparse transitions and source fingerprints for every pattern, including zero. |
| Result `patterns/*.json` | Each pattern's actual cell/weight changes, per-layer counts, validation/test metrics, signed fault losses, and pattern hash. |
| `measurements.json` / `measurements.csv` | All individual measurements; one CSV row per pattern and split. |
| `aggregate.json` | Per-rate means, sample standard deviations, minima, maxima, seeds, actual counts/rates, accuracies, losses, and fault losses. |
| `references.json` | Replayed clean/clustered metrics and differences from Steps 3/4. |
| `accuracy_vs_fault_rate.png` / `.pdf` | Exportable two-panel validation/test figure. |
| `verification.json` | Post-run consistency checks for all patterns, measurements, aggregation, CSV records, plots, and source preservation. |
| Other JSON records | Configuration, splits, preprocessing, environment, source-code hashes, provenance, source preservation, and status. |

The plots use **actual corrupted cells divided by eligible cells**, expressed
as a percentage, on the x-axis. They show individual patterns and per-rate
mean accuracy with ±1 sample standard deviation (ddof=1). This describes variation
over fault patterns on a fixed trained model and fixed dataset; it is neither a
confidence interval nor variation over training seeds. The single zero-fault
reference has no estimated standard deviation (`null` in the aggregate). The
original clean and clustered zero-fault accuracies are distinct reference lines.
The accuracy axis is bounded from the observed values and labeled in percent.

Only sparse patterns are duplicated per run. Dense faulty weights can be
reconstructed with `apply_fault_pattern(source_encoding, saved_pattern)` when
needed for recovery. The source encoding, clean checkpoint, original Step 5
pattern, and all previously audited artifacts are preserved. The experiment
continues to use uniform adjacent-level probabilities and one cell per index;
it is not a hardware-calibrated result.

## Step 8: LoRA recovery

**Purpose:** test whether a small trainable adapter can improve predictions from
one model affected by a saved, fixed fault pattern while preserving its base state.

The first experiment used `rate03-seed52`, the first saved pattern at p=0.01 in
Step 7's declared order. It was chosen by order, rather than by its accuracy.
This pattern corrupts **111,322 of 11,172,032 eligible cells**
(actual rate **0.996435%**). The same substitutions
remain fixed during training, validation, and both sides of the test comparison.

### Adapter architecture and training

We added rank-4 adapters to **all 21 Conv2d/Linear layers**, including the stem,
residual convolutions, projection shortcuts, and classifier. Scaling uses
alpha=4, so alpha/r=1. Linear layers compute:

```text
h = W_faulty x + (alpha / r) B(Ax)
```

For convolutions, A maps input channels to four channels using the original
kernel, stride, padding, and dilation; B is a bias-free 1×1 convolution mapping
those four channels to the original output width. The effective kernel update,
flattened as output channels by input patch entries, has rank at most four.
The base and adapter outputs are added before the existing normalization and
activation. Both adapter branches have no bias or dropout. A starts with Kaiming
initialization and B starts at zero, making the initial adapter output zero.
This full-model identity was checked with exact synthetic logits and the saved
validation result before training.

All original weights, biases, BatchNorm affine parameters, running means,
running variances, and counters were frozen. The model stays in evaluation mode
while gradients remain enabled for A and B. This prevents BatchNorm updates
from contributing to recovery. Exact equality of **all 122 base state tensors**
was checked after every epoch and after selected-checkpoint evaluation.

Training reused the original **45,000 training / 5,000 validation / 10,000 test**
partition and 96×96 preprocessing. Training retained random crops and flips;
validation/test used deterministic preprocessing. The recipe was five epochs,
batch size 128, AdamW learning rate 0.001, weight decay 0.0001, cosine scheduling,
gradient-norm clipping at 1.0, and adapter/data seed 42 on Apple MPS.
No additional packages, models, or datasets were downloaded.

Checkpoint selection used highest validation accuracy, then lowest validation
cross-entropy; exact ties retain the earlier epoch. The initial zero-output
adapter (epoch 0) also competed. **Epoch 3 was selected.**
The test comparison ran only after selection, once for the selected adapter and
once for the same faulty base with the initial zero-output adapter restored.

### Measured recovery

| Split | Same faulty model before LoRA | After selected LoRA | Accuracy gain |
| --- | --- | --- | --- |
| Validation | 80.26% | 92.32% | +12.06 pp |
| Test | 79.91% | 91.76% | +11.85 pp |

Test cross-entropy changed from
**0.602161 to 0.238646**.
For context, the original clean test reference remains **92.28%** and the
clustered zero-fault reference remains **83.29%**. The before-LoRA value is this
individual pattern's paired baseline, rather than the average of Step 7's five
1% patterns.

![Step 8: validation training curve and paired test recovery](docs/figures/resnet18-cifar10-step8-lora-recovery.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step8-lora-recovery.pdf)

The left panel shows validation accuracy at epoch 0 and after each training
epoch; the star marks the selected checkpoint. The right panel compares the
same test pattern before and after LoRA. Horizontal lines show the previously
measured clean and clustered references. This is **one fault pattern and one
training seed**, so the plot has no uncertainty bars.

The adapters contain **145,780 trainable parameters**, or
**1.304%** of the 11,181,642 frozen base
parameters. Their float32 tensors occupy **583,120 bytes**
(569.45 KiB), while the selected serialized checkpoint occupies
606,741 bytes including metadata and archive overhead. Training plus
per-epoch validation took 243.8 seconds; the full run including
paired evaluation, reload checks, and plot export took 282.9 seconds.
These are software measurements on this machine. Adapters use reliable storage
and remain separate residual branches; compressed-runtime inference, hardware
storage area, and inference speed gains have not been measured.

### Why might recovery be this effective?

The result is plausible because the adapters started from a trained network
that still classified most images correctly and learned against one fixed
fault pattern. The following explanations are hypotheses supported by the
experiment's setup; their individual contributions have not been measured:

1. **Useful features may have survived.** The base had already been pretrained
   on ImageNet and fine-tuned on CIFAR-10. Clustering approximated its weights,
   and this pattern changed approximately 1% of the stored indices. Its 79.91%
   starting test accuracy suggests substantial useful information remained.
2. **Small updates act throughout the network.** Rank 4 was applied to all
   21 convolutional and linear layers, providing 145,780 trainable parameters.
   Corrections at multiple layers can jointly change predictions. Training
   optimizes classification, so it does not require exact reconstruction of
   every original weight.
3. **The correction target was stable.** The same faulty weights were used for
   every training batch and evaluation. Adapter parameters were treated as
   reliable. Transfer to different patterns or changing faults was not tested.
4. **The adapters received additional supervised training.** Five epochs on
   45,000 labeled images provided an opportunity to improve task performance.
   We have not separated that benefit from compensation for clustering and
   faults.

The accuracy changes make the attribution issue explicit:

| Stage | Test accuracy | Change from preceding stage |
| --- | --- | --- |
| Original clean model | 92.28% | — |
| Clustered model, zero faults | 83.29% | −8.99 pp |
| Selected static fault pattern | 79.91% | −3.38 pp |
| Same pattern with trained LoRA | 91.76% | +11.85 pp |

**The 11.85-point gain measures improvement from the combined clustered and
faulty starting model.** It exceeds the 3.38-point drop caused by this fault
pattern alone, so the entire gain cannot be attributed specifically to fault
compensation. The adapted result remained 0.52 points below the original clean
test reference.

The audit confirmed preservation of all 122 base state tensors, and the selected
validation accuracy (92.32%) was close to test accuracy (91.76%). These checks
support the reported measurement. They do not establish the cause of recovery
or its consistency across patterns and training seeds.

Step 9 should use the same adapter architecture and training budget on clean
and zero-fault clustered models, repeat recovery across saved patterns and
training seeds, and evaluate adapters on unseen patterns. These controls will
help distinguish additional task training, compensation for clustering, and
compensation for faults. They have not been run.

### Commands, files, and verification

Run a fresh experiment from the project root with:

```zsh
.venv/bin/python scripts/run_lora_recovery.py --config configs/resnet18_cifar10_lora.json
```

Existing output directories are preserved; choose a new `run_id` in a copied
configuration for another run. Rank, alpha, layer names, pattern, seed, and
training recipe are explicit configuration fields. `target_names: null` selects
all Conv2d/Linear layers; a list selects specific existing layers. Grouped
convolutions are rejected by this implementation.

- `src/fault_lora/models/lora.py`: convolutional/linear residuals, adapter-only
  state loading, and reconstruction of original base state names.
- `src/fault_lora/training/recovery.py`: source audits, frozen-state training,
  validation selection, checkpoint reconstruction, paired evaluation, and plots.
- `tests/test_lora_recovery.py`: seven offline checks covering effective-kernel
  equivalence, zero-output identity, gradient isolation, normalization buffers,
  checkpoint reloads, invalid input, and a complete temporary recovery workflow.

Generated results are in
`results/resnet18-cifar10-lora-r4-p001-seed52-train42/`: configuration, source
hashes, environment, original splits/preprocessing, fault counts, adapter layout,
epoch history, before/after metrics, manifest, verification, and PNG/PDF plots.
Adapter-only `initial.pt`, `best.pt`, and `last.pt` are in the matching checkpoint
directory. Checkpoints record the exact source encoding/pattern hashes and
adapter architecture; `load_recovered_model(checkpoint_path, project_root)`
reconstructs the faulty base and loads the saved adapters without downloads.
These are evaluation checkpoints; optimizer state for interrupted-run resume
is not saved. The code and inputs from Steps 3–7 were verified unchanged.

The full offline suite passes **44 tests**. The completed run also verified
zero-output identity, base preservation each epoch, exact selected-adapter logits
on reload, consistency of the validation selection and metrics, and preserved
source artifacts. The adapter design applies the frozen-base low-rank principle
from the [LoRA paper](https://arxiv.org/abs/2106.09685) to this ResNet convolution
geometry; it is not a replication of the paper's Transformer experiments.

## Step 9a: generalized recovery runner

**Purpose:** let the unchanged Step 8 LoRA recipe run on any base, so later
controls can separate additional task training, clustering repair, and fault
repair. **This step ran no training and measured no new accuracy.**

### Method

`RecoveryConfig` gained two fields; every other field and default is unchanged,
so `configs/resnet18_cifar10_lora.json` still loads and means what it did.

| Field | Values | Meaning |
| --- | --- | --- |
| `base_kind` | `"clean"`, `"clustered"`, `"faulty"` (default) | Which frozen state the adapters are attached to. |
| `pattern_id` | saved Step 7 ID, or `null` | Required for `"faulty"`; must be `null` otherwise. |
| `clean_checkpoint_sha256` | 64 hex characters, or `null` (default) | Optional pin; when set, the clean checkpoint must hash to it for every base kind. |

`build_base_state` produces the frozen state:

| `base_kind` | Frozen base | Before-LoRA count must equal |
| --- | --- | --- |
| `clean` | Step 3 validation-selected checkpoint; its non-clustered tensors must equal the encoding's untouched state. | Step 7 clean replay |
| `clustered` | `decode_state` of the Step 4 encoding; no pattern applied. | Step 7 clustered zero-fault replay |
| `faulty` | `apply_fault_pattern` of the same encoding and the saved pattern: the Step 8 path. | That pattern's Step 7 record |

All three share the Step 8 source audit, splits, preprocessing, recipe, epoch-0
competition, validation-only selection, per-epoch exact-equality check of all
base tensors, paired test evaluation after selection, and saved artifacts. A
clean base has no stored cells, so its fault probability, corrupted-cell count,
and realized rate are recorded as `null`; a clustered base records zero.
`fault_counts.json` is written only for a faulty base.

`scripts/run_lora_matrix.py` takes a configuration whose `runs` list declares
each run as exactly `base_kind`, `pattern_id`, `rank`, `alpha`, and `seed`; the
shared recipe fields sit beside the list. Run IDs follow
`resnet18-cifar10-lora-{base}-{pattern or none}-r{rank}-train{seed}`. Alpha is
not part of the ID, so two runs differing only in alpha are rejected. Before
anything is created, the runner rejects an existing matrix directory, any
existing run directory, and any pattern that is not a saved nonzero Step 7
pattern. It then executes each run as an independent `run_recovery` call with
its own result and checkpoint directories, rewrites the summary and status
after every run, and stops at the first failure, recording the failed run ID.
It never skips or resumes a run.

`evaluate_adapter_on_base(adapter_checkpoint, base_kind, pattern_id, project_root)`
loads a saved adapter onto a possibly different base and returns
validation/test metrics with the adapter and with its output zeroed. The split
hash, encoding fingerprint, architecture, classes, preprocessing, and complete
adapter layout must match the checkpoint. It trains nothing, selects nothing,
and writes nothing; `load_adapter_on_base` returns the model itself.

### Checks performed

No table of accuracies is reported because nothing was trained or evaluated on
CIFAR-10. The following were checked on the real saved artifacts, on CPU, with
synthetic inputs only:

| Check | Result |
| --- | --- |
| Step 7 pattern IDs | `rate01`–`rate06` are 0.1%, 0.5%, 1%, 2%, 5%, 10% with seeds 42–46, 47–51, 52–56, 57–61, 62–66, 67–71, as in `plan.json` and the 31 saved pattern files. |
| Clean checkpoint hash | `7a9d200cbce14c01ddadb68c3a94ce8a9a7990a4cfcdfb7d9f5ae4bdfac47439`; a different configured digest is rejected. |
| Base states | Each kind builds 122 tensors. Clean and clustered differ in 11,172,030 scalars; clustered and `rate03-seed52` differ in 111,322, that pattern's recorded corrupted-cell count. |
| Step 8 adapter | The saved `best.pt` (epoch 3) still loads through `load_recovered_model`; `load_adapter_on_base` on the same pattern gives exactly equal logits, and loading onto the clean, clustered, and `rate03-seed53` bases runs with finite, different logits. |
| Existing artifacts | SHA-256 of every file under `results/` and `checkpoints/` was identical before and after. |

### Commands and files

```zsh
.venv/bin/python scripts/run_lora_matrix.py --config configs/<matrix>.json
.venv/bin/python -m unittest discover -s tests -v
```

`--config` is required; no matrix configuration is committed yet because no
experiment has been declared. A configuration has this form:

```json
{
  "matrix_id": "resnet18-cifar10-lora-matrix-example",
  "clean_checkpoint_sha256": "7a9d200cbce14c01ddadb68c3a94ce8a9a7990a4cfcdfb7d9f5ae4bdfac47439",
  "runs": [
    {"base_kind": "clean", "pattern_id": null, "rank": 4, "alpha": 4.0, "seed": 42},
    {"base_kind": "clustered", "pattern_id": null, "rank": 4, "alpha": 4.0, "seed": 42},
    {"base_kind": "faulty", "pattern_id": "rate03-seed52", "rank": 4, "alpha": 4.0, "seed": 42}
  ]
}
```

Omitted shared fields take the Step 8 values (five epochs, batch size 128,
AdamW learning rate 0.001, weight decay 0.0001, cosine schedule, gradient
clipping 1.0, MPS).

- `src/fault_lora/training/recovery.py`: `base_kind`, `build_base_state`,
  `load_adapter_on_base`, and `evaluate_adapter_on_base`.
- `src/fault_lora/training/recovery_matrix.py`: `MatrixConfig`, `run_matrix`,
  and `verify_matrix`.
- `tests/test_lora_matrix.py`: seven offline checks on tiny synthetic models.

A matrix writes `results/<matrix_id>/`; each run writes the same files as Step 8
under its own run ID.

| Artifact | Purpose |
| --- | --- |
| `config.json` / `plan.json` | Declared matrix and the derived run IDs. |
| `summary.csv` / `summary.json` | One row per run: run ID, base kind, pattern, fault probability, corrupted cells, realized rate, rank, alpha, seed, selected epoch, before/after validation and test accuracy and cross-entropy, accuracy gains, trainable parameters, and seconds. |
| `status.json` | Completed and planned run counts; the failed run ID on failure. |
| `verification.json` | Post-run re-read of every run: completion, configuration, summary rows against saved metrics, CSV against JSON, selected epoch recomputed from validation records, checkpoint hashes, input artifact hashes, and source-code hashes. |
| Other JSON records | Environment, source-code hashes, and manifest with policies. |

The full offline suite passes **51 tests** (44 existing, 7 new). The new tests
cover the pattern-iff-faulty rule, loading the Step 8 configuration, the state
built for each base kind, invalid matrix configurations, a two-run toy matrix
with its summary and verification, rejection of unknown patterns and stopping
at the first failure, and transfer evaluation that is exact on the adapter's
own base and runs on other bases.

### Limitations

- At the time of Step 9a no recovery run existed for a clean or clustered base;
  Step 9b ran them.
- The before-LoRA check requires the exact Step 7 correct-prediction count, so a
  run on a device that reproduces different counts fails instead of proceeding.
- An interrupted matrix is not resumed. Its finished runs keep their
  directories, so the remaining runs need a new configuration and `matrix_id`.
- `evaluate_adapter_on_base` saves nothing; a transfer experiment still needs
  its own configuration, script, and saved records.
- Step 3–7 source files were not modified. `training/recovery.py` was, so its
  hash differs from the one recorded by the Step 8 run.

## Step 9b: LoRA control matrix and BatchNorm recalibration

**Purpose:** find out what Step 8's LoRA gain actually repairs. Is it
clustering loss, fault loss, or simply extra training? And how much of it would
a no-training fix of the BatchNorm statistics already recover?

![Test accuracy versus actual fault rate: Step 7 faulty means, faulty plus BatchNorm recalibration, faulty plus LoRA, with clean, clustered, LoRA-on-clean, and LoRA-on-clustered references; right panel zooms on the LoRA results.](docs/figures/resnet18-cifar10-step9b-lora-controls.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step9b-lora-controls.pdf).
The left panel shows the full test-accuracy range; the right panel zooms in on
the LoRA results. Orange is Step 7 with no repair, green is BatchNorm
recalibration, and blue is LoRA; bars are ±1 sample SD. Small blue dots are
individual LoRA runs.

### Answer in brief

- **LoRA brings every damaged base to about the same accuracy.** Mean test
  accuracy after LoRA was 92.44% on the zero-fault clustered base and 92.31%,
  92.27%, and 92.13% at 1%, 5%, and 10% faults. Before LoRA, the same bases
  ranged from 49.09% to 85.35%.
- **LoRA(faulty) ≈ LoRA(clustered), with a small deficit that grows with
  rate.** The fault-specific gap was −0.13 ± 0.22 pp at 1%, −0.17 ± 0.30 pp at
  5%, and −0.31 ± 0.11 pp at 10%. At 10%, all ten runs fell below the
  LoRA(clustered) mean, by 0.06 to 0.46 pp.
- **Extra training alone is worth about half a point.** LoRA on the
  undamaged clean model gave +0.47 ± 0.11 pp (92.75%).
- **BatchNorm statistics account for most of the damage.** Recalibration
  alone, with no training and no labels, raised clustered accuracy from
  83.29% to 89.86% and the worst 10% pattern from 49.09% to 86.75%. LoRA's
  advantage over recalibration was +2.58 pp on the clustered base and +2.89,
  +3.18, and +4.70 pp at 1%, 5%, and 10%.

### Method

**LoRA runs.** The Step 8 recipe was reused unchanged: rank 4, alpha 4, all 21
Conv2d/Linear layers, five epochs, batch size 128, AdamW learning rate 0.001,
weight decay 0.0001, cosine schedule, gradient clipping 1.0, and MPS. Base state
was frozen and checked for exact equality every epoch. Checkpoints were
selected on validation only, with the epoch-0 zero-output adapter competing.
All 36 runs were declared in one configuration before any of them started:

| Base | Patterns | Training seeds | Runs |
| --- | --- | --- | ---: |
| Clean (Step 3 checkpoint) | — | 42, 43, 44 | 3 |
| Clustered, zero faults | — | 42, 43, 44 | 3 |
| Faulty, 1% | `rate03-seed52`–`seed56` | 42, 43 | 10 |
| Faulty, 5% | `rate05-seed62`–`seed66` | 42, 43 | 10 |
| Faulty, 10% | `rate06-seed67`–`seed71` | 42, 43 | 10 |

**BatchNorm recalibration.** This is a separate run with its own directories
and does not touch the LoRA frozen-state checks. It covers the clustered base
and all 15 patterns. For each condition:

1. Reset every BatchNorm running mean, running variance, and counter, and set
   `momentum=None` (cumulative average).
2. Forward a fixed subset once in `train()` mode under `torch.no_grad()`. The
   subset is 5,000 of the 45,000 training images, drawn with seed 42, with
   deterministic evaluation preprocessing. It is fed as 20 equal batches of 250
   images, and labels are dropped before the loop.
3. Evaluate in `eval()` mode.

Every weight, bias, and BatchNorm affine parameter was checked to stay exactly
equal; only the running statistics and counters changed. Each condition's
before-recalibration counts matched Step 7 exactly.

**Analysis definitions** (fixed in code before any LoRA result existed):

- **Condition statistics:** mean ± sample SD over every run of the condition.
  At a fault rate that is 5 patterns × 2 seeds, so the before-LoRA SD counts
  each pattern twice; Step 7's pattern-level SDs are 2.44, 5.01, and 9.07 pp.
- **Normalized recovery:** R = (after − before) / (clean − before) per run,
  with clean = 92.28% test. R is undefined for the clean base.
- **Fault-specific gain:** LoRA(faulty) minus the mean LoRA(clustered) accuracy
  over its three seeds, per faulty run. A seed-matched version subtracts the
  LoRA(clustered) run with the same seed.
- **LoRA minus BatchNorm recalibration:** per pattern, the LoRA mean over its two
  seeds minus the recalibrated accuracy, then mean ± SD across patterns.

### Measured results (official test set, 10,000 images)

| Base | Runs | Before LoRA | After LoRA | Gain (pp) | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 3 | 92.28% | 92.75% ± 0.11 | +0.47 ± 0.11 | — |
| Clustered, zero faults | 3 | 83.29% | 92.44% ± 0.14 | +9.15 ± 0.14 | 1.018 ± 0.016 |
| Faulty, 1% | 10 | 80.53% | 92.31% ± 0.22 | +11.79 ± 2.24 | 1.004 ± 0.020 |
| Faulty, 5% | 10 | 77.77% | 92.27% ± 0.30 | +14.50 ± 4.74 | 0.999 ± 0.026 |
| Faulty, 10% | 10 | 64.07% | 92.13% ± 0.11 | +28.06 ± 8.56 | 0.994 ± 0.005 |

After-LoRA ranges were 92.28–92.56% (clustered), 91.76–92.53% (1%), 91.65–92.68%
(5%), and 91.98–92.38% (10%). R slightly above 1 means the adapted model passed
the clean reference. That is possible because LoRA on the clean model itself
gained 0.47 pp.

| Fault rate | LoRA(faulty) − LoRA(clustered), pp | Seed-matched, pp | Range over runs, pp |
| --- | ---: | ---: | ---: |
| 1% | −0.13 ± 0.22 | −0.11 ± 0.19 | −0.68 to +0.09 |
| 5% | −0.17 ± 0.30 | −0.15 ± 0.27 | −0.79 to +0.24 |
| 10% | −0.31 ± 0.11 | −0.29 ± 0.15 | −0.46 to −0.06 |

| Condition | Before | BatchNorm recalibration | LoRA | LoRA − recalibration (pp) | R, recalibration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clustered, zero faults | 83.29% | 89.86% | 92.44% ± 0.14 | +2.58 | 0.731 |
| Faulty, 1% (5 patterns) | 80.53% ± 2.44 | 89.42% ± 0.19 | 92.31% ± 0.22 | +2.89 ± 0.27 | 0.749 ± 0.052 |
| Faulty, 5% (5 patterns) | 77.77% ± 5.01 | 89.09% ± 0.31 | 92.27% ± 0.30 | +3.18 ± 0.42 | 0.756 ± 0.088 |
| Faulty, 10% (5 patterns) | 64.07% ± 9.07 | 87.43% ± 0.48 | 92.13% ± 0.11 | +4.70 ± 0.48 | 0.819 ± 0.041 |

Before-LoRA, recalibration, and LoRA-minus-recalibration SDs are across the 5
patterns. The LoRA column shows mean ± SD over all 10 runs of each rate.
Validation results show the same pattern. LoRA(faulty) − LoRA(clustered) on
validation was −0.07 ± 0.16, −0.15 ± 0.20, and −0.16 ± 0.14 pp. LoRA minus
recalibration on validation was +2.74, +2.93, +3.18, and +4.67 pp. All values are
in `analysis.json`.

**Interpretation, limited to these measurements:** the 11.85 pp gain in Step 8 was
mostly repair of clustering damage, not of fault damage. Most of the clustering
and fault loss here comes from mismatched BatchNorm running statistics.
Recalibrating them recovers about three quarters of the gap to the clean model
(R ≈ 0.73–0.82). LoRA then adds another 2.6–4.7 pp, more at higher fault rates.
The faults leave a small residual that LoRA does not remove: up to about 0.3 pp
on average at 10%. Because LoRA(clustered) itself exceeds the clean model,
"LoRA restores the clean model" overstates what is shown. LoRA restores a
damaged model to roughly what LoRA achieves on the undamaged clustered one.

### Step 8 regression check

The Step 8 condition was rerun as `resnet18-cifar10-lora-faulty-rate03-seed52-r4-train42`
and compared with the original Step 8 run, with a 0.3 pp tolerance. It
reproduced Step 8 **exactly**:

- the same selected epoch (3);
- identical before/after correct counts (validation 4,013 → 4,616; test
  7,991 → 9,176);
- identical cross-entropy (test 0.602161 → 0.238646).

### Run history and provenance

The 36 runs ran across five matrices, all read by the analysis:

| Matrix | Runs used | Status |
| --- | ---: | --- |
| `resnet18-cifar10-lora-controls-matrix` | 4 of 36 declared (clean ×3, clustered seed 42) | interrupted |
| `resnet18-cifar10-lora-controls-b` | 2 (clustered seeds 43, 44) | complete, verified |
| `resnet18-cifar10-lora-faulty-p001` | 10 | complete, verified |
| `resnet18-cifar10-lora-faulty-p005` | 10 | complete, verified |
| `resnet18-cifar10-lora-faulty-p010` | 10 | complete, verified |

The first matrix's process was killed during run 5 when the session that
launched it ended. That partial run (`resnet18-cifar10-lora-clustered-none-r4-train43`,
one epoch) was moved intact to `results/_aborted/` and `checkpoints/_aborted/`,
with a README recording why. The run was then redone under the same run ID.
The first matrix's `status.json` was set to `interrupted` by hand, with its
completed-run count and the interrupted run ID; nothing else in it changed.
The remaining 32 runs ran detached in four matrices from `run_part2.sh`; they
took 2 h 42 min. Each run took 262–286 s.
The analysis re-verifies all 36 runs, uses only runs listed in a matrix summary,
and never reads `_aborted/`. Two files changed between the first matrix and the
analysis: `recovery_matrix.py` (per-run verification was factored out) and
`lora_controls.py`. The analysis checks that no other source file used by any
run changed.

All runs have 145,780 trainable adapter parameters. The selected epoch was 5 in
32 runs, 4 in two runs, and 3 in two runs. BatchNorm recalibration took 216.6 s
for 16 conditions.

### Commands and files

```zsh
.venv/bin/python scripts/run_bn_recalibration.py --config configs/resnet18_cifar10_bn_recalibration.json
.venv/bin/python scripts/run_lora_matrix.py --config configs/resnet18_cifar10_lora_controls_matrix.json   # interrupted after 4 runs
nohup caffeinate -i ./run_part2.sh > results/part2_matrices.log 2>&1 &   # remaining 32 runs, four matrices
.venv/bin/python scripts/analyze_lora_controls.py --config configs/resnet18_cifar10_lora_controls.json
```

- `src/fault_lora/evaluation/bn_recalibration.py`: label-free recalibration,
  seeded subset, per-condition records, and post-run verification.
- `src/fault_lora/evaluation/lora_controls.py`: design validation against Step 7,
  formulas, multi-matrix loading, the Step 8 regression check, and the figure.
- `src/fault_lora/training/recovery_matrix.py`: `verify_run`, reused by the
  analysis.
- Tests: `tests/test_bn_recalibration.py` (5) and `tests/test_lora_controls.py` (4).

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-lora-controls/analysis.json` | All condition statistics, per-run values, gains, R, fault-specific gains, recalibration comparison, matrix provenance, and Step 8 regression, for validation and test. |
| `…/conditions.csv` | One row per split and condition. |
| `…/step8_regression.json` | Step 8 rerun comparison. |
| `…/lora_controls.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `…/verification.json`, `manifest.json` | Re-verification of all 36 runs, recomputation from re-read inputs, 111 input-file hashes, and plot hashes. |
| `results/resnet18-cifar10-bn-recalibration-seed42/` | Per-condition records, CSV, aggregate, calibration indices, verification; statistics in the matching checkpoint directory. |
| `results/resnet18-cifar10-lora-*-r4-train*/` | Per-run artifacts as in Step 8. |

The full offline suite passes **60 tests**.

### Limitations

- **Seeds and patterns:** two training seeds per faulty pattern and three per
  control; five patterns per rate. SDs describe these runs only.
- **One recipe:** rank 4 on all layers, five epochs. Smaller ranks or fewer
  epochs might separate faulty and clustered bases more.
- **Recalibration settings:** one subset size (5,000), batch size (250), and
  seed. Combining recalibration with LoRA was not tested; LoRA runs keep the
  original frozen statistics.
- **No transfer test:** each adapter was trained and tested on the same fixed
  pattern, so it may simply memorize that one pattern.
- **Model and fault model:** results are for ResNet-18/CIFAR-10 and the uniform
  adjacent-level simulator only. A model without BatchNorm, such as TinyBERT
  with LayerNorm, may behave differently.

## Step 10a: TinyBERT / SST-2 clean baseline

**Purpose:** add a second model and task, a small text classifier, and fix its
data splits, tokenization, label order, and clean reference before any
clustering, fault, or LoRA experiment touches it. **Nothing was trained.**

### Model and data

| Item | Pinned source | Revision |
| --- | --- | --- |
| Model and tokenizer | [`Vishnou/TinyBERT_SST2`](https://huggingface.co/Vishnou/TinyBERT_SST2), a fine-tune of `huawei-noah/TinyBERT_General_4L_312D` | `5aa94d561e626f70a4380e2a51c786e64f3acad7` |
| Dataset | [`stanfordnlp/sst2`](https://huggingface.co/datasets/stanfordnlp/sst2) | `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb` |
| Candidate second test set | [`SetFit/sst2`](https://huggingface.co/datasets/SetFit/sst2) | `00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0` |

Only full 40-character commit hashes are accepted; a branch or tag name is
rejected. The model and its tokenizer come from the same repository commit. Six
files are fetched (`config.json`, `model.safetensors`, the three tokenizer
files, and `vocab.txt`); the repository's pickled `training_args.bin` is not
downloaded. Model files are cached under `checkpoints/hf-cache/` and dataset
files under `data/hf-cache/`. The weight file `model.safetensors` is 57,411,808
bytes with SHA-256
`2b15f95bae36f14f3124420e8341531a6f4dc312b3d1fe5bf3e849480e39dcc4`; the
manifest records the size and hash of every downloaded file.

The model is a 4-layer, 312-wide `BertForSequenceClassification` with
**14,350,874 parameters**. `layers.json` records the name and shape of all
**26 `nn.Linear` and 3 `nn.Embedding`** modules:

| Module group | Count | Weight shape | Scalars |
| --- | ---: | --- | ---: |
| Word embeddings | 1 | 30,522 × 312 | 9,522,864 |
| Position embeddings | 1 | 512 × 312 | 159,744 |
| Token-type embeddings | 1 | 2 × 312 | 624 |
| Attention query / key / value / output, per layer | 16 | 312 × 312 | 1,557,504 |
| Intermediate, per layer | 4 | 1,200 × 312 | 1,497,600 |
| Output, per layer | 4 | 312 × 1,200 | 1,497,600 |
| Pooler | 1 | 312 × 312 | 97,344 |
| Classifier | 1 | 2 × 312 | 624 |

These weights total 14,333,904 scalars. The remaining parameters are 11,354
Linear biases and 5,616 LayerNorm values. Word embeddings alone are 66% of the
model. Which of these tensors become clustered memory cells is a later decision.

### Splits

GLUE's SST-2 test labels are hidden: all 1,821 are stored as -1. That split is
therefore unused, and the roles are:

| Split | Source | Examples | Negative / positive | Role |
| --- | --- | ---: | --- | --- |
| Selection | carved from the official train split | 5,000 | 2,211 / 2,789 | Every validation-only choice in later steps. |
| LoRA training | rest of the official train split | 62,349 | 27,569 / 34,780 | Adapter training in later steps; not evaluated here. |
| Test | official validation split | 872 | 428 / 444 | Reported only. Never used for any selection. |

The selection split is label-proportional over the 67,349 train examples
(29,780 negative, 37,569 positive) with largest-remainder rounding, drawn with
seed 42 by shuffling each label's indices with one NumPy generator. Indices are
row positions in the pinned train file, which equal its `idx` column. Both index
lists are saved in `splits.json`; its hash is
`f265c2d6ba992b5f0406f8a0671479dff067b1812c0f84ca4681a776310488fc`.

**The model card's 88.65% was reported on this same 872-sentence official
validation split**, which is the test split here. It is the only labelled
held-out SST-2 data in this dataset, so it cannot also serve for selection.

### Second test set: checked and not used

`SetFit/sst2` distributes the original SST-2 sentence-level splits with labels.
Its test split has 1,821 real labels (912 negative, 909 positive), and 1,731 of
its sentences equal sentences of GLUE's hidden-label test split. The rule,
fixed in code before any evaluation, admits it as `sst2-original-test` only if
its labels are real and no sentence also occurs in the SST-2 train or validation
split:

| Compared with | Byte-identical strings | Equal after whitespace normalization |
| --- | ---: | ---: |
| SST-2 train (67,349) | 0 | **1** |
| SST-2 validation (872) | 0 | 0 |

GLUE stores sentences with a trailing space, so byte comparison finds nothing
by construction; the meaningful comparison collapses whitespace. One test
sentence, `what 's next ?`, is also a train-split phrase. **The overlap is not
zero, so the set was skipped and no accuracy was measured on it.** The check
and the matching sentence are saved in `second_test_set.json`. Step 10b later
admitted this set with that one sentence removed, as a separate run.

### Tokenization

Each stored sentence is passed unmodified to the model's own tokenizer
(`BertTokenizer`, 30,522 entries) with special tokens, truncation at
`max_length` 128, and padding to the longest sentence in each batch. **No
sentence is truncated: 0 of 68,221 (0.00%)** across the selection, LoRA
training, and test splits. The longest is 66 tokens; means are 13.2
(selection), 13.3 (training), and 25.2 (test) tokens. The train split holds
phrases as well as sentences, which is why it is shorter.

### Label mapping

The mapping is **0 = negative, 1 = positive**. The model's `config.json` stores
no `id2label`, so `transformers` reports the generic `LABEL_0` / `LABEL_1` and
the configuration alone cannot confirm the order. It was confirmed instead by
three recorded checks, none of which uses a test split:

- the dataset's own label names are `["negative", "positive"]`;
- selection accuracy is 95.58% with this order and 4.42% with it reversed;
- two fixed probe sentences, one plainly negative and one plainly positive, are
  predicted as 0 and 1.

The run stops before evaluating any test set if these checks fail.

### Clean measurements

The downloaded checkpoint was evaluated as-is on CPU with batch size 256:

| Test set | Examples | Correct | Accuracy | Mean cross-entropy |
| --- | ---: | ---: | ---: | ---: |
| `sst2-validation-872` (official validation) | 872 | 774 | 88.76% | 0.5172 |

The test result is one sentence above the model card's 773 of 872 (88.65%,
loss 0.5142). The cause was not identified; a separate, unsaved diagnostic gave
774 at batch sizes 1, 8, 256, and 872 and with padding to 128 tokens, so
batching and padding do not explain it. The run took 16.2 seconds.

**Selection-split accuracy is not a held-out estimate for this checkpoint.**
Its publisher fine-tuned on the full SST-2 train split, which contains all 5,000
selection examples. The split is therefore used only for checkpoint selection
in later steps and is never reported as a result. It is held out from later
LoRA training only. Selection measurements are saved in each run's JSON
records for that purpose; the label-order check above also uses it.

Step 10b added the second test set, `sst2-original-test-1820`, in a separate
run; [its clean result](#step-10b-tinybert-clustering-and-fault-sweep) is
reported there.

### Evaluation function

`evaluate_sequence_classifier` in `evaluation/sequence_classification.py` is a
sibling of `evaluate_classifier` for dict-of-tensor batches. It removes the
labels, calls `model(**batch)`, accepts either a logits tensor or an output
with `.logits`, and returns the same four measurements with the same
example-weighted loss and mode restoration. Labels outside the class range,
such as GLUE's -1, raise an error instead of being scored.

`evaluate_classifier` itself was not edited. Steps 4–9 record the SHA-256 of
every file under `src/fault_lora/` and refuse to continue when a recorded file
has changed, so all Step 10a code is in new files and every earlier source file
is byte-identical.

### Commands, files, and verification

```zsh
.venv/bin/python scripts/run_tinybert_baseline.py --config configs/tinybert_sst2.json --download
.venv/bin/python -m unittest discover -s tests -v
```

`--download` fetches missing pinned files; without it nothing is fetched and a
missing file is an error. Existing run directories are never overwritten;
choose a new `run_id`. A failed or interrupted run keeps a status record.

- `src/fault_lora/models/tinybert.py`: pinned snapshot fetching, model and
  tokenizer loading, the Linear/Embedding layout, and `load_tinybert_checkpoint`.
- `src/fault_lora/data/sst2.py`: file reading, the proportional selection
  split, sentence-overlap counts, batch tokenization, and truncation counts.
- `src/fault_lora/evaluation/tinybert_baseline.py`: `TinyBertConfig`,
  `run_tinybert_baseline`, `check_second_test`, and `verify_tinybert_baseline`.
- `tests/test_tinybert_baseline.py`: 14 offline checks.

Artifacts are in `results/tinybert-sst2-clean-seed42/` and
`checkpoints/tinybert-sst2-clean-seed42/`:

| Artifact | Purpose |
| --- | --- |
| `clean.pt` | Downloaded weights, model configuration, classes, tokenization, split hash, and provenance; restores without a download. SHA-256 `eace4b3b8cb22e94151b3091b9a6b216afc1443d371cb449f68ba5d512d347f6`. |
| `metrics.json` | Selection and test counts, accuracy, cross-entropy, the model-card reference, and checkpoint/split hashes. |
| `splits.json` | Selection and LoRA-training indices, rule, seed, and the test-split definition. |
| `layers.json` | Name, type, and shape of every Linear and Embedding, with parameter totals. |
| `label_mapping.json` | The mapping, the stored and resolved `id2label`, and the three checks. |
| `truncation.json` / `preprocessing.json` | Token-length counts per split and the tokenization settings. |
| `second_test_set.json` | The SetFit/sst2 label and overlap check and its decision. |
| `manifest.json` | Repositories, revisions, downloaded-file sizes and hashes, split sizes and label counts, and policies. |
| `verification.json` | Post-run re-read of the records below. |
| Other JSON records | Configuration, environment, source-code hashes, and status. |

After the run, `verify_tinybert_baseline` re-read the saved files and passed:
the selection and training indices partition the 67,349 train rows and the
split hash agrees across records; every downloaded file still matches its
hash; **all 73 saved state tensors equal the downloaded `model.safetensors`
exactly**, which is the check that no fine-tuning occurred; the recorded layout
matches the restored model; measurement counts match the split sizes; the label
mapping is confirmed; and source code is unchanged. The restored checkpoint
also reproduced the original logits exactly.

Dependencies: `transformers==5.19.0` and `datasets==5.1.0` were added to
`requirements.txt`. The lockfile was regenerated from the installed
environment with wheel hashes and now pins 64 packages (28 before), all as
binary wheels; a `--require-hashes` resolution of the full lockfile and
`pip check` both pass. One existing pin changed: `fsspec` 2026.9.0 became
2026.7.0, because `datasets` 5.1.0 caps it. The full offline suite passes
**74 tests** (60 existing, 14 new). The new tests use a tiny randomly
initialized `BertForSequenceClassification`, a local vocabulary, and a
hand-built local cache, and download nothing. They cover agreement with a
direct calculation across batch sizes, mode and state preservation, tensor
outputs and custom label keys, rejection of empty batches and hidden labels,
padding and truncation, the split, the overlap counts, the second-test rule,
the layout, revision and configuration validation, a complete run with its
verification, exclusion of a leaking second test set, and stopping on a
reversed label order or a missing file.

### Limitations

- This is one downloaded checkpoint. Its training recipe is known only from
  its model card, and variability across fine-tuning seeds is not measured.
- The only held-out measurement is 872 sentences; one sentence is 0.11
  percentage points.
- The train split repeats some sentences, so the index partition is not a
  sentence partition: 59 of the 5,000 selection sentences also occur in the
  LoRA training split. Selection results in later steps are therefore slightly
  optimistic as estimates of held-out accuracy.
- Changing `requirements.txt` and the lockfile changes hashes that the ResNet
  runs recorded. Those runs live in a separate checkout and are unaffected,
  but after a merge the ResNet LoRA runner's check of the Step 7 sweep's
  recorded source hashes would reject the two dependency files.
- `memory/` and `models/lora.py` were not changed in this step. Clustering
  currently selects Conv2d/Linear weights only, so embeddings are not yet
  eligible cells.

## Step 10b: TinyBERT clustering and fault sweep

**Purpose:** repeat Steps 4–7 on TinyBERT with the same clustering algorithm
and fault simulator, measuring clustering loss and fault loss on two separately
reported test sets. **Nothing was trained.**

No existing source file was modified. `cluster_model`, `decode_state`,
`storage_estimates`, the fault simulator in `memory/faults.py`, the Step 6
oracle `inspect_transitions`, and the Step 7 `sweep_plan` are imported
unchanged by new sibling modules. Steps 3–10a record the SHA-256 of every
existing `src/fault_lora/` file and refuse to continue when one changes. All
runs used the CPU.

### Test sets and reporting

Every result below is reported per test set; the two are never pooled.

| Name | Source | Examples | Negative / positive |
| --- | --- | ---: | --- |
| `sst2-validation-872` | official SST-2 validation split (Step 10a's test split) | 872 | 428 / 444 |
| `sst2-original-test-1820` | `SetFit/sst2` test split at the pinned revision, one sentence removed | 1,820 | 912 / 908 |

The removed sentence is SetFit test row 1450, `what 's next ?` (label 1,
positive). It equals SST-2 train row 26,224 (`what 's next ? `, label 1) after
whitespace normalization, so it is not held out from the data the checkpoint
was fine-tuned on. The rule removes every SetFit test sentence whose
whitespace-normalized text matches any SST-2 train or validation sentence. No
other sentence matched. The removal, both matching rows, and a content hash of
each test set are saved in `test_sets.json` of every Step 10b run.

The selection split is measured in every run for later checkpoint selection
only. As noted in Step 10a, it is not a held-out estimate for this checkpoint
and is not reported as a result.

The clean checkpoint was first re-evaluated under a new run ID,
`tinybert-sst2-clean-twotest-seed42`. That run reproduced Step 10a's counts
exactly and added the second test set. The Step 10a run was left as it was.

| Test set | Correct | Clean accuracy | Mean cross-entropy |
| --- | ---: | ---: | ---: |
| `sst2-validation-872` | 774 / 872 | 88.76% | 0.5172 |
| `sst2-original-test-1820` | 1,608 / 1,820 | 88.35% | 0.5032 |

### Eligible cells: Linear weights only

`cluster_model`'s existing eligibility rule (Conv2d/Linear weights) was run on
the real checkpoint and selected exactly the **26 `nn.Linear` weights**, with
**4,650,672 eligible weights**. In each of the 4 layers these are the query,
key, value, attention-output, FFN-intermediate, and FFN-output weights, plus
the pooler dense and classifier weights. The run requires this list to equal
the model's Linear weights and records it in `scope.json`.

Kept exactly and treated as reliable storage, never clustered or faulted:

| Protected state | Tensors | Values | Share of 14,350,874 parameters |
| --- | ---: | ---: | ---: |
| Embedding tables (word, position, token type) | 3 | 9,683,232 | 67.5% |
| LayerNorm weights and biases | 18 | 5,616 | 0.04% |
| Linear biases | 26 | 11,354 | 0.08% |
| **Eligible Linear weights** | 26 | 4,650,672 | **32.4%** |

**The embeddings (9.68 million of 14.35 million parameters, 67.5%; the word
embeddings alone are 66.4%) are protected in this first condition.** The
fault-rate denominator therefore covers only the Linear weights: a 1% rate
corrupts about 46,500 cells, roughly 0.32% of all parameters. This differs from
ResNet-18, whose 21 Conv2d/Linear weights hold nearly every parameter.

### Clustering (Step 4 settings)

The source was the Step 10a checkpoint, whose SHA-256
`eace4b3b8cb22e94151b3091b9a6b216afc1443d371cb449f68ba5d512d347f6` is pinned in
the configuration and checked. Settings were unchanged from Step 4:

- 16 clusters per tensor, seed 42 plus the tensor ordinal;
- scalar Lloyd k-means with k-means++ initialization, 3 initializations, 100
  iterations, and tolerance 0.0001;
- sorted codebooks with an identity index-to-level mapping, one cell per index.

Every tensor received 16 representatives. The most iterations any tensor
needed was 75, so none reached the limit. Per-tensor relative L2 weight error
was 9.0%–20.0% (median 12.1%). The saved encoding reconstructs its dense
checkpoint exactly, and its untouched state equals the clean checkpoint.

| Test set | Clean | Clustered, zero faults | Clustering loss (clean − clustered) | Cross-entropy change |
| --- | ---: | ---: | ---: | ---: |
| `sst2-validation-872` | 88.76% (774) | 88.30% (770) | +0.46 pp | 0.5172 → 0.5123 |
| `sst2-original-test-1820` | 88.35% (1,608) | 88.79% (1,616) | **−0.44 pp** | 0.5032 → 0.4961 |

Clustering changed accuracy by 4 and 8 sentences, in opposite directions on
the two test sets, and lowered cross-entropy on both. Clustering loss for
ResNet-18 was 8.99 points. The negative loss on `sst2-original-test-1820` is
one measurement with one clustering seed and is within a few sentences of
zero; it does not show that clustering improves this model.

Storage, with the same accounting as Step 4: the dense state holds 57,403,496
tensor bytes; the encoding holds 43,459,800, a **1.32×** ratio. An ideal 4-bit
packing would be 41,134,464 bytes (1.40×). The ratio is small because the
protected embeddings (38.8 MB of untouched float32 state) dominate. The
serialized encoding is 43,509,102 bytes.

### Fault-injection audit (Step 6 checks)

`tinybert-sst2-fault-checks-seed42` ran the Step 6 checks on the saved encoding
with the unchanged simulator and the Step 6 independent decoding oracle. **All
eight passed:**

| Check | Actual result |
| --- | --- |
| Source integrity | Clean, encoding, and dense hashes matched; the encoding reconstructed the dense checkpoint exactly; reliable state equals the clean checkpoint; clustered tensors are exactly the 26 Linear weights. |
| Zero faults | All 73 state tensors equal the clustered model; logits for a fixed synthetic token batch (seed 0) were finite and exactly equal. |
| Reference pattern | A p=0.01, seed 42 pattern, saved to a temporary file and reloaded, selected 46,206 of 4,650,672 cells (0.9935%; 23,233 up, 22,973 down). Every transition was a valid ±1 neighbor, and independent decoding matched the simulator for every tensor. |
| Repeated application | Two applications were identical and the baseline was unchanged. |
| Same seed | Seed 42 regenerated every position and transition. |
| Different seed | Seed 43 produced a different valid pattern (46,840 cells). |
| All-cell selection | p=1 moved all 4,650,672 cells by one level, including 8,296 lower-boundary and 9,055 upper-boundary cells, all moving inward; reliable state was unchanged. |
| Source preservation | The in-memory fingerprint and all 38 input-file hashes were unchanged. |

TinyBERT has no separately saved Step 5 pattern, so the audit generates its
own reference pattern; it is not a performance experiment. The sweep refuses
to start unless this audit passed and its inputs are unchanged.

### Fault sweep (Step 7 design)

![Accuracy versus actual fault rate in TinyBERT Linear weights on the SST-2 validation split and the SST-2 original test split with overlap removed, with individual patterns, means, sample standard deviations, and clean and clustered references.](docs/figures/tinybert-sst2-step10b-fault-sweep.png)

[Download the PDF figure](docs/figures/tinybert-sst2-step10b-fault-sweep.pdf).

The sweep used the Step 7 design without change: rates 0, 0.1, 0.5, 1, 2, 5,
and 10%; five static patterns per nonzero rate; seeds 42–71 allocated in
ascending rate order by Step 7's own `sweep_plan`; and IDs `rate00-zero`,
`rate01-seed42` … `rate06-seed71`. Every pattern is applied to the uncorrupted
encoding and the complete state is reloaded before each evaluation, so faults
never accumulate. The zero pattern reproduced the clustering run's counts
exactly, and the clean replay reproduced the two-test clean run.

Accuracy is mean ± sample SD over five patterns, in percentage points. The
drop is measured from the clustered zero-fault reference; negative means
higher than that reference.

| Selection probability | Mean corrupted cells | `sst2-validation-872` accuracy | Drop | `sst2-original-test-1820` accuracy | Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 88.30% (reference) | 0.00 pp | 88.79% (reference) | 0.00 pp |
| 0.1% | 4,703.0 | 88.30% ± 0.11 pp | 0.00 pp | 88.89% ± 0.18 pp | −0.10 pp |
| 0.5% | 23,184.0 | 88.19% ± 0.33 pp | 0.11 pp | 88.79% ± 0.23 pp | 0.00 pp |
| 1% | 46,469.8 | 88.37% ± 0.41 pp | −0.07 pp | 88.42% ± 0.20 pp | 0.37 pp |
| 2% | 93,300.4 | 88.46% ± 0.13 pp | −0.16 pp | 88.51% ± 0.34 pp | 0.29 pp |
| 5% | 232,388.8 | 88.28% ± 0.25 pp | 0.02 pp | 88.55% ± 0.23 pp | 0.24 pp |
| 10% | 464,959.2 | 87.75% ± 0.27 pp | 0.55 pp | 88.27% ± 0.39 pp | 0.52 pp |

**This model is nearly insensitive to these faults.** Up to 5%, no rate's mean
differs from the clustered reference by more than 0.16 points on
`sst2-validation-872` or 0.37 points on `sst2-original-test-1820` (under two and
about seven sentences). Pattern spread is of a similar size. At 10% the mean drop is about half a point on both
test sets: worst patterns 87.39% and 87.80%. Fourteen of the 30 faulty
patterns scored above the clustered reference on at least one test set (10 on
`sst2-validation-872`, 7 on `sst2-original-test-1820`). For
comparison, ResNet-18's mean test accuracy fell 19.22 points at 10%.

A one-level substitution is not numerically small here. Its expected size is
0.30–0.54 of each tensor's weight standard deviation (median 0.37), from an
unsaved diagnostic on the saved encoding. The following explanations are
hypotheses; none was measured:

1. The 67.5% of parameters in the embeddings are protected, so faults reach
   only a third of the model.
2. Each faulted weight is one of 312 or 1,200 terms in a dot product.
   Independent, zero-mean ±1-level errors may largely cancel.
3. LayerNorm re-normalizes activations after every sublayer, using statistics
   computed from the current input. ResNet's BatchNorm uses fixed running
   statistics, which cannot absorb a shift.
4. SST-2 is a binary task with many confident predictions, so small logit
   changes rarely flip a label.

### Commands, files, and verification

Run in this order from the project root (CPU, no downloads):

```zsh
.venv/bin/python scripts/run_tinybert_clean_eval.py --config configs/tinybert_sst2_clean_twotest.json
.venv/bin/python scripts/run_tinybert_clustered.py --config configs/tinybert_sst2_clustered.json
.venv/bin/python scripts/check_tinybert_faults.py --config configs/tinybert_sst2_fault_checks.json
.venv/bin/python scripts/run_tinybert_fault_sweep.py --config configs/tinybert_sst2_fault_sweep.json
```

Each step verifies the previous step's status, recorded file hashes, and
source-code hashes before it starts, and refuses to overwrite an existing run
directory. Measured times: 9.3 s for the clean evaluation, 26.0 s for
clustering with paired evaluation, 1.4 s for the audit after loading, and
284 s for the sweep.

| Module | Role |
| --- | --- |
| `evaluation/tinybert_sources.py` | Verified Step 10a inputs, the two test sets and the removal rule, loaders, and model rebuilding. |
| `evaluation/tinybert_clean_eval.py` | Two-test clean evaluation and its verification. |
| `evaluation/tinybert_clustered.py` | Clustering with `cluster_model` and paired clean/clustered evaluation. |
| `evaluation/tinybert_fault_checks.py` | The eight-check audit, reusing `inspect_transitions`. |
| `evaluation/tinybert_fault_sweep.py` | The sweep, per-split aggregation, CSV, the figure, and post-run verification. |

Results go under `results/<run_id>/`; checkpoints go under
`checkpoints/<run_id>/`:

| Run | Key artifacts |
| --- | --- |
| `tinybert-sst2-clean-twotest-seed42` | `metrics.json`, `test_sets.json` (removal record), `verification.json`. |
| `tinybert-sst2-clustered-k16-seed42` | Checkpoints `encoding.pt` and `clustered_dense.pt`; `scope.json` (eligible list and protected state), `layers.json`, `storage.json`, `metrics.json` (paired, per test set). |
| `tinybert-sst2-fault-checks-seed42` | `report.json` with all eight checks and input hashes. |
| `tinybert-sst2-fault-sweep-seed42` | All 31 checkpoint `patterns/*.pt` (43,952,519 bytes), per-pattern JSON, `measurements.json` / `.csv`, `aggregate.json`, `references.json`, PNG/PDF figure, `verification.json`. |

The sweep's post-run verification passed. It re-read all 31 saved patterns and
checked them against their hashes and recomputed counts. Each pattern was
regenerated from its seed, and its dense state was decoded independently with
the Step 6 oracle. Fault losses, the aggregate, and the CSV were recomputed;
the zero pattern was compared with the clustered reference; and the plot,
42 input-file, and source-code hashes were checked. The README figures are
byte-identical copies of the run's PNG and PDF.

The full offline suite passes **80 tests** (74 existing, 6 new, in
`tests/test_tinybert_memory.py`). The new tests check:

- `cluster_model` selects exactly the Linear weights of a tiny BERT;
- the unchanged clustering and fault code preserve every reliable tensor and
  give exact zero-fault logits;
- the second-test filter removes and records overlapping sentences and rejects
  hidden labels;
- the per-split aggregate rejects incomplete, off-plan, or reordered records;
- invalid configurations are rejected;
- a complete offline pipeline works: Step 10a, two-test evaluation, clustering
  (including a wrong-hash rejection), audit, and sweep. The sweep's
  verification must pass, the sweep refuses to start before the audit, and it
  detects a changed input.

### Limitations

- One clean checkpoint, one clustering seed, and five fault patterns per rate.
  The test sets have 872 and 1,820 sentences, so one sentence is 0.11 and 0.055
  points. Most differences reported above are a few sentences.
- Embeddings, LayerNorm, biases, codebooks, and mappings are treated as
  reliable. Including the embedding tables as faulty cells would be a separate
  condition with a different denominator; it has not been run.
- The fault model is still the uniform adjacent-level simplification with one
  cell per index, not a hardware-calibrated model.
- **At these rates there is little fault loss to recover:** at most 0.55 points
  on average. A TinyBERT LoRA recovery experiment at 0–10% faults in Linear
  weights alone would therefore separate clustering repair, fault repair, and
  additional task training poorly.

## Step 10c: harsher TinyBERT fault conditions

**Purpose:** Step 10b showed at most about half a point of fault loss, too
little for a LoRA recovery experiment to measure. This step runs two harsher
conditions with the unchanged clustering algorithm and fault simulator, and
fixes the Part 7 rates by a rule declared in advance. **Nothing was trained.**
All runs used the CPU. Every earlier run directory was left as it was, and no
existing source file was modified.

Throughout, **drop** is the mean accuracy decrease, in percentage points (pp),
from that condition's own clustered zero-fault reference; negative means
higher. Accuracies are mean ± sample SD over five static patterns. The
selection-split columns are **selection-only**: they are inputs to the rate rule
below, not held-out results, because the checkpoint was fine-tuned on the full
train split.

### Condition A: Linear weights only, 20–100%

Condition A reuses the audited Step 10b encoding unchanged: 26 Linear weights,
4,650,672 eligible cells. Rates are 20, 30, 50, 75, and 100%, with five static
patterns each. Seeds 72–96 continue Step 10b's in ascending rate order, and IDs
continue its labels: `rate07-seed72` … `rate11-seed96`. The run refuses a
pattern ID, seed, rate label, or rate that does not continue after Step 10b's.

There is no new zero pattern. The uncorrupted encoding was replayed instead:
both the clean and the clustered references equal Step 10b's exactly
(`sst2-validation-872` 770, `sst2-original-test-1820` 1,616, selection 4,763).

| Rate | Mean corrupted cells | `sst2-validation-872` | Drop | `sst2-original-test-1820` | Drop | Selection-only drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% (Step 10b reference) | 0 | 88.30% | 0.00 | 88.79% | 0.00 | 0.00 |
| 20% | 929,435.4 | 85.94% ± 1.40 | 2.36 | 86.67% ± 1.32 | 2.12 | 1.47 |
| 30% | 1,394,639.8 | 85.53% ± 0.67 | 2.78 | 85.85% ± 1.30 | 2.95 | 2.89 |
| 50% | 2,325,723.2 | 82.68% ± 2.18 | 5.62 | 83.58% ± 2.02 | 5.21 | 5.56 |
| 75% | 3,488,021.0 | 80.11% ± 2.59 | 8.19 | 79.49% ± 2.25 | 9.30 | 8.24 |
| 100% | 4,650,672.0 | 70.55% ± 4.63 | 17.75 | 70.84% ± 5.86 | 17.96 | 18.28 |

At 100%, every Linear-weight cell holds a neighboring representative. All five
100% patterns select the same cells and differ only in up/down directions, yet
`sst2-validation-872` ranges from 66.06% to 76.49%. Accuracy stays well above
chance (50%) throughout.

![Condition A: accuracy versus actual fault rate in TinyBERT Linear weights from 0 to 100%, combining the Step 10b run (circles, 0–10%) and the Step 10c condition A run (squares, 20–100%), one panel per test set, with clean, clustered, and chance reference lines.](docs/figures/tinybert-sst2-step10c-linear-high.png)

[Download the PDF figure](docs/figures/tinybert-sst2-step10c-linear-high.pdf).
Circles are the Step 10b run (0–10%) and squares this run (20–100%). Both use
the same encoding and the same clustered reference. The figure was drawn from
the two runs' saved records.

### Condition B: Linear weights and embeddings

**Eligible cells now cover the Linear weights and all three embedding tables:
29 tensors, 14,333,904 cells, 99.88% of the 14,350,874 parameters.** That is
4,650,672 Linear cells plus 9,683,232 embedding cells (word 9,522,864, position
159,744, token type 624). **The fault-rate denominator therefore covers Linear +
embeddings,** about 3.1 times Step 10b's. Only the 18 LayerNorm tensors (5,616
values) and 26 biases (11,354 values) stay reliable.

Clustering used the Step 4 settings: 16 clusters per tensor, k-means++ with 3
initializations, 100 iterations, tolerance 0.0001, sorted codebooks, and an
identity index-to-level mapping. The 26 Linear records are Step 10b's, copied
exactly from its verified encoding, so the Linear cells are identical in both
conditions. The embedding tables were clustered here with the unchanged
`cluster_tensor`, using ordinals 26–28 (seeds 68–70). All three received 16
representatives; their relative L2 weight errors are 12.7% (word), 16.4%
(position), and 10.5% (token type).

`cluster_model` cannot take an embedding list, so the new
`memory/selected_clustering.py` applies the same per-tensor function and seed
rule to an explicit tensor list. The first attempt,
`tinybert-sst2-clustered-k16-linear-emb-seed42`, re-clustered the Linear weights
and stopped on its own check: their codebooks were not bit-identical to Step
10b's. Re-clustering one tensor showed why. Two 4-thread runs differed by
1.2e-7 once and matched once; a 1-thread run differed by 4.7e-5, with 7 indices
reassigned. **Multithreaded scikit-learn k-means is reproducible here only to
about the last float32 bit, not bitwise.** The failed attempt's directory keeps
its status record. The completed run is
`tinybert-sst2-clustered-k16-linear-emb-reuse10b-seed42`.

This clustering loss is a different clean→clustered step from Step 10b's and is
reported separately:

| Test set | Clean | Condition B clustered | Clustering loss (clean − B) | Step 10b loss, Linear only | Added by clustering embeddings |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sst2-validation-872` | 88.76% (774) | 86.24% (752) | **2.52 pp** | 0.46 pp | 2.06 pp |
| `sst2-original-test-1820` | 88.35% (1,608) | 87.97% (1,601) | **0.38 pp** | −0.44 pp | 0.82 pp |

The two test sets disagree by about two points about embedding clustering.
Cross-entropy rose from 0.5172 to 0.5557 on `sst2-validation-872` and fell from
0.5032 to 0.4997 on `sst2-original-test-1820`. The encoding now holds
14,411,064 tensor bytes against 57,403,496 dense, a **3.98×** ratio, or 7.92×
with ideal 4-bit packing, which is not implemented.

The Step 6-style audit, `tinybert-sst2-fault-checks-linear-emb-seed42`, ran the
same eight checks as Step 10b on this encoding. **All eight passed.** The
reference pattern (p=0.01, seed 42) selected 143,677 of 14,333,904 cells,
including 95,385 word-embedding, 1,557 position-embedding, and 6 token-type
cells. Every transition was a valid ±1 neighbor and independent decoding
matched. At p=1, all 14,333,904 cells moved one level, with 30,140 lower and
38,815 upper boundary transitions, all inward; LayerNorm and biases were
unchanged.

The sweep used rates 0, 0.1, 0.5, 1, 2, 5, 10, 20, and 50%, with five patterns
per nonzero rate and **fresh declared seeds 1000–1039**. It follows Step 7's
allocation rule with base seed 1000: IDs `rate00-zero`, then `rate01-seed1000` …
`rate08-seed1039`. The zero pattern reproduced the clustering run's counts.

| Rate | Mean corrupted cells | `sst2-validation-872` | Drop | `sst2-original-test-1820` | Drop | Selection-only drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0 | 86.24% (reference) | 0.00 | 87.97% (reference) | 0.00 | 0.00 |
| 0.1% | 14,297.0 | 86.47% ± 0.14 | −0.23 | 88.07% ± 0.12 | −0.10 | 0.00 |
| 0.5% | 71,397.6 | 86.56% ± 0.30 | −0.32 | 88.19% ± 0.27 | −0.22 | 0.01 |
| 1% | 143,563.0 | 86.10% ± 0.70 | 0.14 | 87.88% ± 0.72 | 0.09 | 0.28 |
| 2% | 286,529.0 | 86.72% ± 0.45 | −0.48 | 87.91% ± 0.51 | 0.05 | 0.29 |
| 5% | 717,495.0 | 84.01% ± 0.81 | 2.22 | 85.45% ± 1.46 | 2.52 | 1.40 |
| 10% | 1,432,762.4 | 84.17% ± 1.22 | 2.06 | 85.34% ± 0.71 | 2.63 | 1.61 |
| 20% | 2,867,759.2 | 80.23% ± 1.65 | 6.01 | 80.85% ± 1.84 | 7.12 | 5.69 |
| 50% | 7,167,849.0 | 67.89% ± 7.60 | 18.35 | 67.70% ± 8.36 | 20.26 | 17.76 |

At 50% the patterns spread widely: 57.80%–74.77% on `sst2-validation-872` and
55.88%–75.66% on `sst2-original-test-1820`.

![Condition B: accuracy versus actual fault rate when TinyBERT Linear weights and embedding tables are both clustered and faulted, 0–50%, one panel per test set, with clean, clustered, and chance reference lines.](docs/figures/tinybert-sst2-step10c-linear-emb.png)

[Download the PDF figure](docs/figures/tinybert-sst2-step10c-linear-emb.pdf).

**Comparison.** Per selected cell, the two conditions behave alike. Condition
B at 5% corrupts 717,495 cells and drops 2.2–2.5 points; Condition A at 20%
corrupts 929,435 cells and drops 2.1–2.4 points. By rate, Condition B is harsher
because the same rate reaches 3.1 times as many cells. This is an observation
from one checkpoint and five patterns per rate; per-cell sensitivity was not
measured separately for embedding and Linear cells.

### Verification

| Run | Result |
| --- | --- |
| `tinybert-sst2-fault-sweep-linear-high-seed72` (A) | Verification passed for all 25 patterns: hashes, recomputed counts, seed regeneration, Step 6 independent decoding, fault losses, aggregate, CSV, plots, 50 input-file hashes, and unchanged source code. References equal Step 10b's. |
| `tinybert-sst2-clustered-k16-linear-emb-reuse10b-seed42` (B) | Linear records and decoded Linear weights equal Step 10b's; physical-level and index decoding agree; reliable state equals the clean checkpoint; clean replay matches. |
| `tinybert-sst2-fault-checks-linear-emb-seed42` (B) | 8/8 checks passed. |
| `tinybert-sst2-fault-sweep-linear-emb-seed1000` (B) | Verification passed for all 41 patterns, with the same checks and 42 input-file hashes. |

Run times: 271.5 s for Condition A's sweep, 35.2 s for Condition B clustering
with paired evaluation, 1.7 s for its audit after loading, and 374.4 s for its
sweep. The saved sparse patterns occupy 640,011,785 bytes for A and 636,134,274
bytes for B. These are software artifact sizes, under the ignored
`checkpoints/` directory.

### Proposed Part 7 LoRA conditions (not run)

The rule was declared before Part 7 and is applied by
`scripts/propose_tinybert_lora_rates.py`. For each condition, it selects every
rate whose mean **selection-split** drop from that condition's clustered
reference is at least 3 pp, plus the next lower rate below the lowest such
rate. The script receives only selection-split aggregates; test-set values
never reach it. The Linear-only ladder combines Step 10b's and Condition A's
rates, which share one encoding and reference. The output is saved in
`results/tinybert-sst2-lora-rate-proposal/proposal.json`.

| Condition | Selection-only drop by rate | Selected rates (reason) |
| --- | --- | --- |
| Linear only | 0.1–10%: −0.04 to 0.41 · 20%: 1.47 · 30%: 2.89 · 50%: 5.56 · 75%: 8.24 · 100%: 18.28 | **30%** (neighbor below), **50%**, **75%**, **100%** |
| Linear + embeddings | 0.1–2%: 0.00 to 0.29 · 5%: 1.40 · 10%: 1.61 · 20%: 5.69 · 50%: 17.76 | **10%** (neighbor below), **20%**, **50%** |

The 30% rate entered as the neighbor; its selection drop, 2.89 pp, is just below
the threshold. The selected patterns are `rate08-seed77`…`rate11-seed96`
(Linear only) and `rate06-seed1025`…`rate08-seed1039` (Linear + embeddings);
their IDs are listed in `proposal.json`.

Proposed design for Part 7, to be confirmed before anything runs:

- **Adapters:** rank-4, alpha-4 LoRA on all 26 Linear layers using the existing
  `attach_lora`. It supports `nn.Linear` but not `nn.Embedding`, so in the
  Linear + embeddings condition the adapters can only compensate downstream of
  faulty embeddings.
- **Data and frozen state:** train on the 62,349-example LoRA split. Select
  checkpoints on the selection split only, with the initial zero-output adapter
  competing as in Step 8. Freeze all base parameters and buffers.
- **Patterns:** per selected rate, at least the first declared pattern; the
  number of patterns and training seeds is open.
- **Controls:** the same adapter recipe on the clean model, on the Linear-only
  clustered base, and on the Linear + embeddings clustered base. These separate
  added task training from clustering repair and fault repair, as Step 9
  intended for ResNet.
- **Reporting:** both test sets, each separately, for every run.
- **Still open:** the training recipe (epochs, learning rate, batch size) and
  CPU time. Training also needs a new sibling TinyBERT recovery module.

### Commands and files

```zsh
.venv/bin/python scripts/run_tinybert_condition_sweep.py --config configs/tinybert_sst2_fault_sweep_linear_high.json
.venv/bin/python scripts/run_tinybert_embedding_clustered_reuse.py --config configs/tinybert_sst2_clustered_linear_emb_reuse10b.json
.venv/bin/python scripts/check_tinybert_condition_faults.py --config configs/tinybert_sst2_fault_checks_linear_emb.json
.venv/bin/python scripts/run_tinybert_condition_sweep.py --config configs/tinybert_sst2_fault_sweep_linear_emb.json
.venv/bin/python scripts/propose_tinybert_lora_rates.py --config configs/tinybert_sst2_lora_rate_proposal.json
```

| Module | Role |
| --- | --- |
| `memory/selected_clustering.py` | `cluster_named_tensors`: the unchanged `cluster_tensor` and seed rule over an explicit tensor list. |
| `evaluation/tinybert_embedding_clustered.py` | Condition B configuration, tensor order, and the first attempt, which re-clusters the Linear weights and requires bit identity. |
| `evaluation/tinybert_embedding_clustered_reuse.py` | Condition B as run: Step 10b Linear records plus newly clustered embeddings. |
| `evaluation/tinybert_condition_audit.py` | The eight-check audit for the Condition B encoding. |
| `evaluation/tinybert_condition_sweep.py` | Sweeps for both conditions, the per-split aggregate, figures, and verification. |
| `evaluation/tinybert_lora_proposal.py` | The selection-only rate rule. |

Each sweep writes the Step 10b set of files: plan, per-pattern JSON,
`measurements.json` / `.csv`, `aggregate.json` (every split, including
selection), `references.json`, `test_sets.json`, PNG/PDF, `manifest.json`, and
`verification.json`; its patterns go under `checkpoints/<run_id>/patterns/`.

The full offline suite passes **87 tests** (80 existing, 7 new, in
`tests/test_tinybert_conditions.py`). The new tests check:

- the wrapper reproduces `cluster_model` and leaves Linear records unchanged
  when embeddings are added;
- the unchanged simulator faults embedding cells and leaves reliable state
  alone;
- Condition B's plan equals Step 7's `sweep_plan`, and Condition A's continues
  labels 07–11 and seeds 72–96;
- invalid configurations are rejected, and incomplete aggregates are rejected;
- the rule selects the neighbor below only for the lowest qualifying rate,
  keeps non-contiguous qualifying rates, and selects nothing below threshold;
- the proposal reads only the selection split and never writes test-set
  values;
- a complete offline pipeline runs both conditions and the proposal, including
  rejection of colliding Condition A seeds.

### Limitations

- One clean checkpoint, one clustering seed per tensor, and five fault patterns
  per rate. The selected-rate decision rests on selection-split means that are
  themselves measured on data the checkpoint was trained on.
- The 3 pp threshold separates 30% (2.89 pp) from 50% only narrowly; a
  different pattern draw could move 30% across it.
- At high rates the five patterns spread by 10–20 points, so a recovery result
  on one pattern may not represent its rate.
- The fault model remains the uniform adjacent-level simplification. LayerNorm,
  biases, codebooks, mappings, and future adapters are treated as reliable.

## Step 10d: TinyBERT LoRA recovery code and pilot

**Purpose:** prepare Part 7 with recovery code that works on all three
TinyBERT base kinds, then run **one pilot** to check the declared recipe and
measure its cost. The full matrix below is a proposal and was not run.

### Recipe (declared before the pilot; not tuned)

**Fixed parts of the TinyBERT recipe from Part 7 on:** the classifier adapter
uses rank-4 factors with effective rank at most 2 (`CappedRankLoRALayer`), and
the cosine learning-rate schedule steps once per optimizer step (per batch),
not per epoch. Both were confirmed after the pilot and apply to every Part 7
run.

- **Adapters:** rank 4, alpha 4 (scale 1), on all 26 `nn.Linear` layers. A
  starts Kaiming-uniform and B starts at zero, so the initial output is zero.
  There is no adapter dropout.
- **Frozen base:** all weights, biases, embeddings, and LayerNorm parameters.
  The model stays in `eval()` mode, which also disables BERT's dropout;
  gradients flow only into A and B.
- **Training:** AdamW with learning rate 0.001 and weight decay 0.0001,
  gradient-norm clipping at 1.0, batch size 32, and 2 epochs over the 62,349
  LoRA-training sentences (1,949 steps per epoch), shuffled with the training
  seed. The cosine schedule anneals **per optimizer step** over all 3,898 steps
  to zero. The recipe did not say per step or per epoch; this granularity is
  fixed in the configuration (`schedule: cosine-per-step`). The ResNet runner
  stepped its cosine once per epoch.
- **Selection:** the selection split is evaluated every half epoch. The epoch-0
  zero-output adapter competes. The highest selection accuracy wins, then the
  lowest selection cross-entropy; exact ties keep the earlier point. Both test
  sets are evaluated only after selection, each separately.

**One deviation forced by the existing code.** The classifier is a 312 → 2
Linear layer. The existing `attach_lora` rejects a rank above either matrix
dimension, so rank 4 cannot be attached there. The new
`models/tinybert_lora.py` keeps `models/lora.py` unchanged; its
`attach_linear_lora` does the following:

- uses the original `LoRALayer` on the 25 layers where rank 4 fits, with the
  same seeded initialization order as `attach_lora`;
- on the classifier only, uses `CappedRankLoRALayer`, a subclass that skips
  that one check. It keeps the declared factors (A 4×312, B 2×4), but **their
  product has rank at most 2**. The adapter layout records
  `effective_rank_bound: 2` for that layer.

### Code

| File | Role |
| --- | --- |
| `models/tinybert_lora.py` | `attach_linear_lora` and `CappedRankLoRALayer`. As subclasses of `LoRALayer`, the existing `adapter_state_dict`, `load_adapter_state`, and `base_state_dict` apply unchanged. |
| `training/tinybert_recovery.py` | `TinyBertRecoveryConfig`, `run_tinybert_recovery`, `load_tinybert_recovered_model`, `evaluate_tinybert_adapter_on_base` (transfer, evaluation only), and `verify_tinybert_recovery`. |
| `training/tinybert_recovery_matrix.py` | Declared matrix: independent runs with derived IDs, then saved transfer evaluations; refuses existing directories and stops at the first failure. |

Supported bases mirror the ResNet runner:

- `clean`: the Step 10a checkpoint;
- `clustered`: the Linear-only encoding (`condition: linear-only`) or the Linear
  + embeddings encoding (`linear-and-embeddings`);
- `faulty`: a condition plus a saved pattern from the Step 10b sweep or a Step
  10c sweep.

Each run re-verifies the full source chain: Step 10a, the clean evaluation,
clustering, the audit, and the sweep, including recorded input and code
hashes. It then checks:

- the before-LoRA selection result equals the sweep's record for that base;
- the zero-output identity on a fixed synthetic token batch;
- the frozen base, the adapter-only trainable set, no base gradients, and
  eval mode, at every evaluation point;
- an independent reload of the selected adapter, with exactly equal logits;
- the paired before/after test results, with "before" equal to the sweep's
  record.

Run IDs are `tinybert-sst2-lora-{base}-{none|lin|linemb}-{pattern|none}-r{rank}-train{seed}`.

### Pilot: Condition B, 20% pattern `rate07-seed1030`, training seed 42, CPU

Run `tinybert-sst2-lora-faulty-linemb-rate07-seed1030-r4-train42` used the first
declared 20% Condition B pattern: 2,870,659 of 14,333,904 Linear + embedding
cells corrupted (20.03%). It has **92,072 trainable adapter parameters**, 0.64%
of the 14,350,874 frozen base parameters; the selected adapter file is 401,369
bytes.

| Point | Selection accuracy | Training loss (half-epoch mean) |
| --- | ---: | ---: |
| 0 (zero-output adapter) | 87.14% | — |
| 0.5 | 93.30% | 0.1775 |
| 1.0 | 94.18% | 0.1463 |
| 1.5 | 94.16% | 0.1268 |
| **2.0 (selected)** | **94.26%** | 0.1231 |

**Training loss stayed finite and decreased.** The half-epoch means fell at
every point. The 100-step windows were noisy but trended down from 0.242 to
0.112, with a minimum of 0.108. Learning rate 0.001 did not diverge. The
selection-only values above choose the checkpoint; they are not held-out
results.

Both test sets were evaluated once each, after selection, against the same
faulty base with the zero-output adapter:

| Test set | Faulty base, before | Selected LoRA, after | Gain | Condition B clustered reference | Clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sst2-validation-872` | 80.73% (704) | **86.58%** (755) | +5.85 pp | 86.24% | 88.76% |
| `sst2-original-test-1820` | 80.33% (1,462) | **87.91%** (1,600) | +7.58 pp | 87.97% | 88.35% |

Cross-entropy fell from 0.6832 to 0.3784 and from 0.6876 to 0.3272. After LoRA,
both test sets are within a few sentences of the Condition B clustered
reference: 3 above it on `sst2-validation-872`, 1 below on
`sst2-original-test-1820`. As in Step 8, **this gain mixes fault repair,
clustering repair, and additional task training on 62,349 labelled sentences.**
The controls proposed below are needed to separate them. This is one pattern
and one training seed.

**Time on CPU (4 threads):** epoch 1 took 242.1 s and epoch 2 246.5 s of wall
clock, including two selection evaluations each; training alone took 224.1 s
and 230.2 s. The whole run took 522.5 s after source verification and about
533 s from start to completion. The ResNet runs held the GPU, so MPS was not
used or measured.

### Proposed Part 7 matrix (not run)

`configs/tinybert_sst2_lora_matrix_part7_proposed.json` declares the following
for `scripts/run_tinybert_recovery_matrix.py`. It uses the recipe above with
`device: mps`. The faulty rates are the ones Step 10c's selection-only rule
chose. Each rate uses its first three declared patterns:

- **Linear only, from the Condition A sweep:**
  - 30%: `rate08-seed77/78/79`
  - 50%: `rate09-seed82/83/84`
  - 75%: `rate10-seed87/88/89`
  - 100%: `rate11-seed92/93/94`
- **Linear + embeddings, from the Condition B sweep:**
  - 10%: `rate06-seed1025/1026/1027`
  - 20%: `rate07-seed1030/1031/1032`
  - 50%: `rate08-seed1035/1036/1037`

| Group | Runs |
| --- | ---: |
| Clean controls, seeds 42/43/44 | 3 |
| Clustered Linear-only controls, seeds 42/43/44 | 3 |
| Clustered Linear + embeddings controls, seeds 42/43/44 | 3 |
| Faulty Linear only: 4 rates × 3 patterns × seeds 42/43 | 24 |
| Faulty Linear + embeddings: 3 rates × 3 patterns × seeds 42/43 | 18 |
| **Total cells** | **51** |
| Already run: this pilot is one of the faulty Linear + embeddings cells | −1 |
| **Training runs in the configuration** | **50** |
| Transfer evaluations: each clustered-control adapter (3 per condition) on the same 21 faulty patterns of its condition, 4×3×3 + 3×3×3 | **63** |

The pilot is excluded from the configuration because its run directory exists
and runs are never re-run in place; its saved results stand in for that cell.
A transfer evaluation loads a clustered-trained adapter onto a faulty base of
the same encoding. It measures the selection split and both test sets with the
adapter and with its output zeroed, and trains nothing. The zero-output result
must reproduce the sweep's record.

**Time estimate.**

| Device | Training runs (50) | Transfer evaluations (63) | Total |
| --- | ---: | ---: | ---: |
| CPU, 4 threads, measured per run | 50 × ~533 s ≈ **7.4 h** | ~45 s each ≈ **0.8 h** | **≈ 8.2 h** |
| MPS, **not measured** | ≈ 1.5–3.7 h if 2–5× faster than CPU | ≈ 0.2–0.4 h | **≈ 2–4 h (assumption)** |

The CPU figure is the pilot's measured time per run. The pilot's selection
evaluations imply about 9 s per 5,000 sentences, which gives the per-transfer
cost estimate. The MPS row assumes a 2–5× speedup, which has not been measured
for this model, batch size, or sequence lengths. Small batches of short
sequences may gain little on a GPU. One timed MPS run, once the ResNet runs
release the GPU, should replace this assumption before scheduling.

### Tests

The full offline suite passes **90 tests** (87 existing, 3 new, in
`tests/test_tinybert_recovery.py`). The new tests check:

- the existing `attach_lora` rejects rank 4 on the 2-output classifier, while
  `attach_linear_lora` covers every Linear layer, caps only the classifier,
  and matches `attach_lora`'s seeded initialization on the other layers;
- zero-output identity, gradients only in adapters, deterministic eval-mode
  forwards, and `assert_frozen_base` failing if the model leaves eval mode;
- configuration rules and run IDs;
- a complete offline pipeline: faulty, clean, and clustered recovery runs with
  passing verification, half-epoch points, reload, and refusal to overwrite; a
  clustered→faulty transfer reproducing the sweep record; rejection of a
  mismatched condition; and a two-run matrix with one transfer.

## Step 10e: TinyBERT LoRA recovery controls

**Purpose:** run the Part 7 matrix proposed in Step 10d and separate added task
training, clustering repair, and fault repair, as the ResNet controls analysis
does. Every number below is a test-set accuracy measured after per-run
checkpoint selection on the selection split. The two test sets are reported
separately and never pooled.

### MPS timing check

The pilot cell (Condition B, `rate07-seed1030`, training seed 42) was rerun on
MPS as `tinybert-sst2-lora-faulty-linemb-rate07-seed1030-r4-train42-mps`. Its
verification passed.

| | CPU pilot | MPS rerun | Difference |
| --- | ---: | ---: | ---: |
| Epoch 1 / epoch 2 wall clock | 242.1 s / 246.5 s | **73.2 s / 65.4 s** | about 3.5× faster |
| Before LoRA (selection / validation-872 / original-1820) | 4,357 / 704 / 1,462 | 4,357 / 704 / 1,462 | identical |
| Selected point | 2.0 | 2.0 | same |
| `sst2-validation-872` after | 86.58% (755) | 86.58% (755) | 0 |
| `sst2-original-test-1820` after | 87.91% (1,600) | 88.13% (1,604) | +4 sentences, +0.22 pp |
| Selection after (selection only) | 94.26% (4,713) | 94.38% (4,719) | +6 sentences |

The faulty base evaluates identically on both devices. The trained adapters
differ slightly because MPS and CPU arithmetic differ.

### Matrix run

`run_part7.sh` ran `configs/tinybert_sst2_lora_matrix_part7_proposed.json` on
MPS. It was launched detached with `nohup caffeinate -i` in its own session,
logged to `results/part7_matrices.log`, and recorded its PID in
`results/part7_matrices.pid`. **All 50 runs and all 63 transfer evaluations
completed** in 7,717 s (2 h 9 min). Runs took 137–149 s each (mean 140 s);
epochs took 62.8–70.0 s. Every run's verification passed and every training
loss was finite. The half-epoch mean training loss fell at every point in 47 of
50 runs; the three exceptions are seed-44 controls whose last half-epoch rose by
at most 0.002. Selected points: 2.0 in 31 runs, 1.5 in 14, 1.0 in 5; the
epoch-0 adapter was never kept.

The MPS rerun of the pilot fills the one cell the configuration omits, so every
analyzed run used MPS. The CPU pilot is not part of the analysis.
`scripts/analyze_tinybert_lora_controls.py` (configuration
`configs/tinybert_sst2_lora_controls.json`) produced the tables below. It
checks the declared design cell by cell and that each run is complete,
verified, and on MPS. Each transfer must be clustered → faulty within one
condition, and its zero-adapter base must equal the trained run's before-LoRA
base. The analysis reproduces from the saved records, and its verification
passed.

### Definitions (as in the ResNet controls analysis)

- **Variability:** mean ± sample SD. A faulty rate pools 3 patterns × 2
  training seeds (6 runs). Clean and clustered controls pool 3 seeds.
- **Extra-training effect:** LoRA(clean) − clean.
- **Clustering repair:** LoRA(clustered) − clustered, per condition.
- **Normalized recovery R:** (after − before) / (clean − before), per run.
  A version normalized to the condition's clustered reference is also saved,
  but it is unstable where faults barely lower accuracy. One example: Linear +
  embeddings at 10% on `sst2-validation-872` gives 5.94 ± 7.47.
- **Fault-specific gain:** LoRA(faulty) − mean LoRA(clustered) of the same
  condition, per faulty run. A seed-matched version is also saved; it agrees
  within 0.15 pp.
- **Transfer:** a clustered-trained adapter (3 seeds) applied, without
  training, to the same 3 faulty patterns. Transfer gain = with adapter −
  same faulty base.

### Controls

| | `sst2-validation-872` | `sst2-original-test-1820` |
| --- | ---: | ---: |
| Clean | 88.76% | 88.35% |
| LoRA on clean | 88.34 ± 0.35% | 88.97 ± 0.18% |
| **Extra-training effect** | **−0.42 ± 0.35 pp** | **+0.62 ± 0.18 pp** |
| Clustered, Linear only | 88.30% | 88.79% |
| LoRA on clustered, Linear only (clustering repair) | 88.84 ± 0.26% (+0.54 ± 0.26) | 88.85 ± 0.33% (+0.05 ± 0.33) |
| Clustered, Linear + embeddings | 86.24% | 87.97% |
| LoRA on clustered, Linear + embeddings (clustering repair) | 87.84 ± 0.11% (+1.61 ± 0.11) | 88.90 ± 0.27% (+0.93 ± 0.27) |

**Added task training does little for TinyBERT:** under one point, and with
opposite signs on the two test sets. Clustering repair is small for Linear only
and about one to one and a half points for Linear + embeddings.

### Faulty bases

Before = the same faulty base with the zero-output adapter; after = selected
LoRA. Gain, R, and fault-specific gain are per run, then averaged.

**`sst2-validation-872`**

| Condition | Rate | Before | After LoRA | Gain (pp) | R | Fault-specific gain (pp) | Transfer accuracy | Transfer gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear only | 30% | 85.78 ± 0.27 | 88.13 ± 0.38 | 2.35 ± 0.44 | 0.79 ± 0.13 | −0.71 ± 0.38 | 85.46 ± 0.66 | −0.32 ± 0.58 |
| Linear only | 50% | 82.07 ± 2.53 | 86.96 ± 0.41 | 4.89 ± 2.47 | 0.69 ± 0.14 | −1.87 ± 0.41 | 81.47 ± 3.23 | −0.60 ± 1.22 |
| Linear only | 75% | 81.04 ± 2.78 | 87.33 ± 0.45 | 6.29 ± 3.11 | 0.77 ± 0.16 | −1.51 ± 0.45 | 78.81 ± 3.20 | −2.23 ± 1.03 |
| Linear only | 100% | 72.71 ± 4.36 | 86.07 ± 1.01 | 13.36 ± 3.60 | 0.83 ± 0.04 | −2.77 ± 1.01 | 70.08 ± 4.61 | −2.62 ± 1.95 |
| Linear + emb. | 10% | 84.21 ± 1.54 | 87.14 ± 0.70 | 2.92 ± 1.16 | 0.64 ± 0.10 | −0.71 ± 0.70 | 85.16 ± 1.27 | +0.94 ± 0.69 |
| Linear + emb. | 20% | 81.15 ± 0.36 | 87.14 ± 0.52 | 5.98 ± 0.66 | 0.79 ± 0.07 | −0.71 ± 0.52 | 82.38 ± 1.21 | +1.22 ± 0.92 |
| Linear + emb. | 50% | 68.96 ± 5.61 | 84.50 ± 0.96 | 15.54 ± 4.77 | 0.78 ± 0.03 | −3.34 ± 0.96 | 67.35 ± 4.50 | −1.61 ± 1.49 |

**`sst2-original-test-1820`**

| Condition | Rate | Before | After LoRA | Gain (pp) | R | Fault-specific gain (pp) | Transfer accuracy | Transfer gain (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear only | 30% | 85.84 ± 1.51 | 88.53 ± 0.39 | 2.69 ± 1.37 | 1.14 ± 0.26 | −0.31 ± 0.39 | 85.66 ± 1.30 | −0.18 ± 0.34 |
| Linear only | 50% | 83.26 ± 2.33 | 87.80 ± 0.17 | 4.54 ± 2.31 | 0.86 ± 0.10 | −1.04 ± 0.17 | 81.99 ± 2.81 | −1.27 ± 1.13 |
| Linear only | 75% | 80.22 ± 2.55 | 87.51 ± 0.38 | 7.29 ± 2.84 | 0.88 ± 0.07 | −1.34 ± 0.38 | 78.23 ± 2.93 | −1.99 ± 1.32 |
| Linear only | 100% | 72.64 ± 6.49 | 86.22 ± 0.63 | 13.58 ± 6.43 | 0.85 ± 0.06 | −2.63 ± 0.63 | 70.10 ± 6.06 | −2.53 ± 2.17 |
| Linear + emb. | 10% | 85.49 ± 0.20 | 88.64 ± 0.26 | 3.14 ± 0.43 | 1.10 ± 0.08 | −0.27 ± 0.26 | 86.58 ± 0.43 | +1.09 ± 0.53 |
| Linear + emb. | 20% | 81.19 ± 0.91 | 88.22 ± 0.35 | 7.03 ± 0.90 | 0.98 ± 0.05 | −0.68 ± 0.35 | 82.99 ± 0.77 | +1.79 ± 0.69 |
| Linear + emb. | 50% | 69.40 ± 5.86 | 86.73 ± 0.80 | 17.34 ± 5.24 | 0.92 ± 0.03 | −2.17 ± 0.80 | 68.37 ± 5.03 | −1.03 ± 1.28 |

R above 1 means LoRA exceeded the clean model's accuracy on that test set.
That happens on `sst2-original-test-1820`, where LoRA on clean is itself 0.62
points above clean.

![TinyBERT LoRA recovery controls: accuracy versus actual fault rate for each condition (rows) and test set (columns), showing faulty bases without repair, LoRA trained on each base, and clustered-trained adapters transferred to faulty patterns, with clean, clustered, and LoRA-on-clean reference lines.](docs/figures/tinybert-sst2-step10e-lora-controls.png)

[Download the PDF figure](docs/figures/tinybert-sst2-step10e-lora-controls.pdf).
Rows are conditions and columns are test sets. Orange: faulty bases without
repair, as sweep means over five patterns; the Linear-only row shows Condition
A's 20–100% sweep. Blue: LoRA trained on that base, with the clustered control
at 0%. Green: clustered-trained adapters transferred without training.

### What the controls show

1. **Most of the gain is fault repair, not added task training.** On clean,
   LoRA changes accuracy by −0.42 and +0.62 points. On faulty bases the gains
   are 2.3–17.3 points, growing with damage. R falls in 0.64–1.14, so LoRA
   closes most of the gap to the clean model on both test sets.
2. **Recovery is incomplete, and the residual grows with the rate.** The
   fault-specific gain is negative in every row, from −0.27 to −3.34 points.
   LoRA on a faulty pattern ends below LoRA on the same condition's clustered
   base, and the shortfall grows with the fault rate (about −2.6 to −3.3 points
   at the highest rates).
3. **The repair is pattern-specific.** A clustered-trained adapter applied to a
   faulty pattern changes accuracy by −2.6 to +1.8 points. It helps a little
   for Linear + embeddings at 10–20% and hurts in every other row. LoRA trained
   on the pattern beats the transferred adapter by 2.0–18.4 points. The
   adapters learn corrections for a particular set of corrupted cells, not
   general robustness to clustering.
4. **The pattern-to-pattern spread shrinks after LoRA.** At Linear-only 100%,
   the before-LoRA SD is 4.4–6.5 points; after LoRA it is 0.6–1.0. At Linear +
   embeddings 50%, it falls from 5.6–5.9 to 0.8–1.0.

### Limitations

- Three patterns per rate, two training seeds, one clean checkpoint, and one
  clustering. The SDs describe variation over patterns × seeds, not
  confidence intervals.
- The selection split was part of the checkpoint's original fine-tuning data,
  so selection accuracy is optimistic. It was used only to choose a point
  within each run.
- Most runs selected epoch 1.5 or 2.0, so longer training might change the
  results. The recipe was declared in advance and not tuned.
- The classifier adapter's effective rank is at most 2 (Step 10d). Adapters
  are stored reliably and are not themselves faulted.
- Training reused the full 62,349-sentence LoRA split for every run. Gains
  include whatever that data adds, which the clean control bounds at under one
  point here.

### Commands and files

```zsh
.venv/bin/python scripts/run_tinybert_recovery.py --config configs/tinybert_sst2_lora_pilot_mps.json
/usr/bin/python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup caffeinate -i ./run_part7.sh > results/part7_matrices.log 2>&1 < /dev/null &
echo $! > results/part7_matrices.pid
.venv/bin/python scripts/analyze_tinybert_lora_controls.py --config configs/tinybert_sst2_lora_controls.json
```

| Path | Contents |
| --- | --- |
| `results/tinybert-sst2-lora-matrix-part7/` | Plan, per-run summary (JSON/CSV), `transfers.json` (63 evaluations), manifest, status. |
| `results/tinybert-sst2-lora-*-r4-train{42,43,44}/` | Each run's configuration, history, metrics, adapter layout, plots, manifest, and verification; adapter-only checkpoints under `checkpoints/`. |
| `results/tinybert-sst2-lora-controls/` | `analysis.json`, `conditions.csv`, PNG/PDF figure, input hashes, and verification. |
| `src/fault_lora/evaluation/tinybert_lora_controls.py` | The analysis. It was added after the matrix finished, so no run recorded it. |

The full offline suite passes **93 tests** (90 existing, 3 new, in
`tests/test_tinybert_lora_controls.py`). The new tests check:

- every definition against hand calculations;
- rejection of missing or extra cells, incomplete transfers, and a transfer
  whose zero-adapter base differs from the trained run's;
- an end-to-end tiny matrix with an extra run, including refusal of a run on
  another device.

## Step 11a: codebook-only retraining of the clustered ResNet-18

**Purpose:** improve the k=16 clustered ResNet-18 without changing a single
stored cell. Every weight keeps its cluster index; only the codebook values are
fine-tuned, and the BatchNorm statistics are re-estimated. **No faults were
injected in this step.**

### Method

- **Sources:** the Step 4 encoding (k=16, sorted codebooks, identity mapping;
  SHA-256 `67f9169b…`) and the Step 3 clean checkpoint (`7a9d200c…`). Both
  hashes are pinned in the configuration and checked through the audited Step 7
  source chain.
- **Shared weights:** each of the 21 Conv2d/Linear weights is computed as
  `codebook[indices]` in the forward pass. Indices are a fixed `uint8` buffer;
  the original dense weight no longer exists as a parameter. A codebook entry's
  gradient is therefore the sum of its member weights' gradients, as in Deep
  Compression (Han et al., 2016). The wrapped model reproduces the Step 4 logits
  exactly before training.
- **Variants:**

  | Variant | Trainable | Parameters |
  | --- | --- | ---: |
  | `codebook+BNstats` (main) | the 21 codebooks only | **336** (21 × 16) |
  | `codebook+BNaffine` (ablation) | codebooks + BatchNorm weight/bias + classifier bias | **9,946** (336 + 9,600 + 10) |

  In both variants BatchNorm layers run in `train()` mode during training, so
  their running means/variances are re-estimated for the clustered weights
  (momentum 0.1, starting from the Step 4 statistics). Everything else stays
  frozen and is checked for exact equality after every epoch, together with
  every index. The codebooks, BatchNorm parameters, and biases are assumed to be
  reliable memory.
- **Recipe (declared before running):** Step 3 split and 96×96 preprocessing
  with training augmentation; 5 epochs; batch 128; AdamW learning rate 1e-4,
  weight decay 0, cosine schedule; gradient clipping 1.0; seed 42; MPS.
  Validation ran every epoch. Epoch 0 (the Step 4 model with its original
  BatchNorm statistics) competed. Selection used the highest validation
  accuracy, then the lowest validation cross-entropy, keeping the earlier epoch
  on ties. Test ran once per model, after both variants were selected and saved.
- **Ordering check:** after selection, every codebook had to stay **strictly
  increasing**, because a one-level fault must land on a neighboring value.
  Codebooks are never re-sorted and indices never remapped. An order violation
  would keep the run but save no encoding.

### Measured results

Both variants selected **epoch 5**. Validation correct counts by epoch (epoch 0 = 4,167):

| Variant | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `codebook+BNstats` | 4,165 | 4,580 | 4,587 | 4,591 | 4,592 |
| `codebook+BNaffine` | 4,586 | 4,569 | 4,621 | 4,621 | 4,626 |

Paired evaluation in one run (official test 10,000 images; validation 5,000).
The clean, clustered, and recalibrated models were re-evaluated and match their
saved Step 3, Step 4, and Step 9b counts exactly.

| Model | Validation | Test | Test correct | Test cross-entropy | Test gap to clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean (Step 3) | 92.44% | 92.28% | 9,228 | 0.2299 | — |
| Clustered (Step 4) | 83.34% | 83.29% | 8,329 | 0.5055 | 8.99 pp |
| Clustered + BN recalibration (Step 9b) | 90.00% | 89.86% | 8,986 | 0.3043 | 2.42 pp |
| **Retrained, `codebook+BNstats`** | 91.84% | **91.09%** | 9,109 | 0.2600 | **1.19 pp** |
| Retrained, `codebook+BNaffine` | 92.52% | 91.70% | 9,170 | 0.2472 | 0.58 pp |

Validation correct counts were 4,622, 4,167, 4,500, 4,592, and 4,626 in table
order. On validation, the ablation is 0.08 pp *above* clean; on test it is
0.58 pp below.

- **Ordering:** all 21 codebooks of both selected models stayed strictly
  increasing. The smallest adjacent gap fell from 0.00374 (Step 4) to 0.00293
  (main) and 0.00309 (ablation). Every epoch's codebooks were also strictly
  increasing.
- **Size of the change:** relative weight-space change per tensor was 2.6–9.1%
  (main) and 2.1–7.1% (ablation). The classifier `fc.weight` changed most in
  both. The largest single codebook value change was 0.0331 (main) and 0.0258
  (ablation). Per-tensor before/after codebooks are in
  `codebook_changes_<variant>.json`.

### Saved encodings

Each selected model is saved in the Step 4 encoding format with identical
`indices`, `index_to_level`, and `level_to_index` for all 21 tensors, verified
bit for bit. Only the retrained codebooks and the new untouched state differ:

- **Main:** 60 BatchNorm buffers changed: running means, running variances, and
  counters.
- **Ablation:** also the BatchNorm affine parameters and the classifier bias.

A dense reconstruction is saved next to each encoding. `decode_state` of each
saved encoding equals the selected model's effective weights exactly.

| Variant | Encoding fingerprint | `encoding.pt` SHA-256 |
| --- | --- | --- |
| `codebook+BNstats` | `18e55d67952361ebb6c47a4dc29887d17df2f367e2cf3fc22c116b72b9075220` | `e3e9248b…` |
| `codebook+BNaffine` | `e088d98014a97c630f99bbee2d93a4766087955506a5ac0393e042ddd8c6f0ce` | `5bcc762a…` |

The fingerprints differ from Step 4, so saved Step 7 patterns cannot be
applied to these encodings. They must be regenerated against them; since the
indices are unchanged, the same seeds should give identical positions and
levels (Step 11b).

### Commands and files

```zsh
.venv/bin/python scripts/run_codebook_finetune.py --config configs/resnet18_cifar10_codebook_finetune.json
```

The run took 618 s on MPS, including both trainings and the paired evaluation.

- `src/fault_lora/training/codebook_finetune.py`: the shared-weight layer,
  trainable-set control, frozen-state checks, ordering check, encoding
  construction, paired evaluation, and post-run verification. This is a new
  file; no previously hash-recorded file changed, so no new accepted-change
  entry was needed.
- `tests/test_codebook_finetune.py`: eight offline checks:
  - indices and frozen state never change;
  - gradients reach only the declared parameters;
  - each codebook gradient equals the summed member-weight gradient;
  - the saved encoding reconstructs the trained weights exactly with identical
    cells;
  - an order violation is detected and blocks the encoding;
  - invalid configurations are rejected;
  - a full patched run;
  - an order-violation run that saves no encoding.

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-codebook-finetune-k16-seed42/` | Configuration, sources, environment, per-variant histories, trainable counts, ordering report, codebook changes, encodings record, paired evaluation (JSON/CSV), manifest, verification. |
| `checkpoints/…/<variant>/encoding.pt`, `dense.pt` | New encodings and their dense reconstructions. |
| `checkpoints/…/<variant>/best.pt`, `last.pt` | Selected and final codebooks plus BatchNorm state. |

The full offline suite passes **109 tests**.

### Limitations

- **One run:** one seed and one recipe; no learning-rate or epoch study.
- **Epoch 1 of the main variant:** validation dropped slightly (4,165 vs 4,167)
  before improving.
- **Selection at the last epoch:** both variants selected epoch 5, so longer
  training might help further. This was not tested.
- **Reliable memory assumed:** codebooks, BatchNorm parameters, and biases are
  assumed reliable; the ablation also enlarges that reliable state to 9,946
  values.
- **No fault robustness measured:** fault behavior of the retrained encodings
  is not measured yet (Step 11b).
- **Nondeterminism:** codebook gradients are scatter-add sums whose
  floating-point order is not guaranteed to be identical across runs on MPS.

## Step 11b: fault sweep on the retrained baseline

**Purpose:** find out how much of Step 7's fault damage came from the stale
clustered baseline. The Step 11a `codebook+BNstats` encoding (fingerprint
`18e55d67…`) is the new baseline; `codebook+BNaffine` is an ablation only. **No
LoRA was trained.**

![Test accuracy versus actual fault rate for the Step 4 clustered baseline, the codebook-retrained baseline, and the BNaffine ablation under identical faults, from 0 to 50 percent and zoomed to 0 to 10 percent.](docs/figures/resnet18-cifar10-step11b-retrained-fault-sweep.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step11b-retrained-fault-sweep.pdf).
Points and bars are mean ± 1 sample SD over 5 patterns per nonzero rate.
Dotted lines mark each encoding's zero-fault accuracy.

### Method

1. **Regenerated patterns.** For all 31 Step 7 patterns (same IDs, seeds 42–71,
   probabilities 0–10%), a pattern was generated against the retrained encoding
   with the same seed and probability. Positions, before-levels, and
   after-levels were compared tensor by tensor with the saved Step 7 pattern.
   **All 31 were identical**, as expected, since Step 11a left every index
   unchanged.
2. **Higher rates, declared before running:** 20%, 30%, and 50%, 5 patterns
   each, with new seeds 72–86 in ascending rate order (`rate07`–`rate09`). Each
   was generated against the retrained encoding and required to match the same
   seed regenerated against the Step 4 encoding. **All 15 were identical.**
   Patterns at the ablation's rates were also matched against the ablation
   encoding, and every one was identical.
3. **All 46 identity checks finished before any evaluation.** A difference would
   have stopped the run without evaluating anything.
4. **Audit.** The eight Step 6 checks were run on the retrained encoding
   (`results/resnet18-cifar10-retrained-fault-checks-seed42/`). **All passed.**
   The audit's saved p=0.01, seed-42 pattern has exactly Step 5's cells: 111,858
   corrupted, each changing a weight. Seed 43 selected 111,848. The all-cell
   check corrupted all 11,172,032 cells, with 28,240 lower-boundary and 9,778
   upper-boundary transitions, matching Step 6.
5. **Evaluation.** Every pattern was evaluated on validation and test. Step 7's
   saved patterns were applied to the Step 4 baseline, and its re-evaluation
   matched every Step 7 count exactly. Saved retrained-bound patterns were
   applied to the retrained baseline. The ablation was evaluated at 0, 1, 5, 10,
   20, and 50%. The clean model and all three zero-fault models reproduced their
   saved Step 3/11a counts.

**Fault damage** = that encoding's zero-fault accuracy minus its accuracy under
the pattern. It is reported per pattern as mean ± sample SD across the 5
patterns. Retrained-bound patterns are saved under the run's
`checkpoints/…/patterns/` (633 MB). For the Step 4 baseline at the new rates and
for the ablation, the pattern was regenerated in memory and checked to have
identical cells.

### Measured results (official test set)

| Rate | Step 4 accuracy | Retrained accuracy | Step 4 damage (pp) | Retrained damage (pp) | Step 4 − retrained damage |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 83.29% | 91.09% | 0 | 0 | — |
| 0.1% | 82.89 ± 0.53 | 90.98 ± 0.14 | 0.40 ± 0.53 | 0.11 ± 0.14 | +0.29 |
| 0.5% | 82.38 ± 1.40 | 90.83 ± 0.25 | 0.91 ± 1.40 | 0.26 ± 0.25 | +0.65 |
| 1% | 80.53 ± 2.44 | 90.38 ± 0.14 | 2.76 ± 2.44 | 0.71 ± 0.14 | +2.05 |
| 2% | 79.97 ± 4.21 | 89.06 ± 1.26 | 3.32 ± 4.21 | 2.03 ± 1.26 | +1.29 |
| 5% | 77.77 ± 5.01 | 85.80 ± 1.16 | 5.52 ± 5.01 | 5.29 ± 1.16 | +0.23 |
| 10% | 64.07 ± 9.07 | 72.21 ± 7.20 | **19.22 ± 9.07** | **18.88 ± 7.20** | +0.34 |
| 20% | 50.50 ± 3.75 | 60.07 ± 8.70 | 32.79 ± 3.75 | 31.02 ± 8.70 | +1.77 |
| 30% | 40.28 ± 6.13 | 42.91 ± 9.58 | 43.01 ± 6.13 | 48.18 ± 9.58 | −5.16 |
| 50% | 22.86 ± 4.60 | 20.99 ± 5.46 | 60.43 ± 4.60 | 70.10 ± 5.46 | −9.67 |

Actual fault rates matched the requested ones to within 0.003 percentage points
of the cells (mean of 5 patterns). The new rates realized 20.0024%, 29.9994%,
and 50.0025% of 11,172,032 cells.

**Ablation (`codebook+BNaffine`), test accuracy:**

| Rate | Accuracy | Damage (pp) |
| ---: | ---: | ---: |
| 0% | 91.70% | 0 |
| 1% | 90.95 ± 0.12 | 0.75 ± 0.12 |
| 5% | 87.26 ± 0.49 | 4.44 ± 0.49 |
| 10% | 76.30 ± 5.76 | 15.40 ± 5.76 |
| 20% | 62.55 ± 4.86 | 29.15 ± 4.86 |
| 50% | 23.69 ± 5.85 | 68.01 ± 5.85 |

Validation shows the same pattern. Retrained-baseline damage on validation was
0.78 pp at 1%, 5.86 pp at 5%, and 18.84 pp at 10%; the Step 4 baseline's was
2.22, 5.23, and 18.94 pp. All values are in `aggregate.json`.

**Interpretation, limited to these measurements:**

- **Low rates (≤2%):** the stale baseline did add damage. The retrained model
  loses less, 0.71 vs 2.76 pp at 1%, and it varies much less across patterns
  (SD 0.14 vs 2.44 pp).
- **5% and 10%:** the damage is essentially the same, 5.29 vs 5.52 pp and
  18.88 vs 19.22 pp. **The ~19 pp at 10% was not caused by the stale baseline.**
  The retrained model ends higher there (72.21% vs 64.07%) only because it
  starts 7.8 pp higher.
- **30% and 50%:** the retrained baseline is damaged more. At 50% its accuracy
  is slightly lower in absolute terms (20.99% vs 22.86%). One possible cause is
  that its smaller codebook gaps (Step 11a) or re-estimated BatchNorm statistics
  matter differently under massive corruption. That was not tested.
- **Ablation:** it is slightly more robust from 5% upward (4.44 pp at 5%,
  15.40 pp at 10%). It also trains 9,946 reliable parameters instead of 336.

### Commands and files

```zsh
.venv/bin/python scripts/check_retrained_faults.py --config configs/resnet18_cifar10_retrained_fault_checks.json
.venv/bin/python scripts/run_retrained_fault_sweep.py --config configs/resnet18_cifar10_retrained_fault_sweep.json
```

The audit took 1.3 s. The sweep took 4,249 s on MPS: 46 patterns, 118 paired
model evaluations on both splits, plus the clean reference.

- `src/fault_lora/evaluation/retrained_faults.py`: pattern identity across
  encodings, the extended plan, both runners, aggregation, the figure, and
  post-run verification. It is a new file; no previously hash-recorded file
  changed.
- `tests/test_retrained_faults.py`: seven offline checks:
  - identical cells across encodings with the same indices;
  - differing indices are detected and rejected;
  - the extended seed plan;
  - the damage formula;
  - a full patched audit and sweep;
  - a sweep that stops on mismatched cells before any evaluation;
  - invalid configurations are rejected.

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-retrained-fault-checks-seed42/` | Eight-check audit report, counts, configuration, and source hashes; audit pattern in the matching checkpoint directory. |
| `results/resnet18-cifar10-retrained-fault-sweep-seed42/pattern_identity.json` | Per-pattern identity result, what each was compared with, and counts. |
| `…/measurements.json`, `measurements.csv`, `patterns/*.json` | Every model × pattern × split measurement with its fault damage. |
| `…/aggregate.json` | Per-model, per-rate statistics and the side-by-side damage table. |
| `…/retrained_fault_sweep.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `…/verification.json`, `manifest.json` | Post-run checks: identity, records, aggregate recomputation, CSV, input and plot hashes. |

The full offline suite passes **116 tests**.

### Limitations

- **Patterns:** five per rate, and one retrained model (one Step 11a seed). SDs
  describe variation across patterns only.
- **Explanation not tested:** why the retrained model is damaged more at 30–50%
  was not investigated.
- **Fault model:** uniform adjacent-level simulator only; no hardware
  calibration.
- **Reliable memory:** codebooks, BatchNorm state, and biases are treated as
  reliable.

## Step 11c: LoRA controls on the retrained baseline

**Purpose:** repeat the Step 9b controls on the codebook-retrained baseline
(Step 11a `codebook+BNstats`). Clustering loss is now largely removed before any
fault, so LoRA(faulty) − LoRA(retrained clustered) measures fault repair alone.

![No repair, BatchNorm recalibration, and LoRA test accuracy versus requested fault probability, for the Step 4 clustered baseline (left) and the retrained baseline (right), with clean, LoRA-on-clean, and LoRA-on-clustered reference lines.](docs/figures/resnet18-cifar10-step11c-retrained-lora-controls.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step11c-retrained-lora-controls.pdf).
The left panel shows the Step 4 baseline, from Steps 7, 9b, and 11b; the right
panel shows the retrained baseline, from Steps 11b and 11c. On the Step 4
baseline, LoRA and BatchNorm recalibration were run only up to 10%.

### Method

- **Base kinds.** The recovery runner gained two base kinds,
  `retrained-clustered` and `retrained-faulty`. `recovery.py` only dispatches
  them to the new `training/retrained_bases.py`. That module verifies the Step
  11b sweep, the Step 11b audit, the pinned Step 11a encoding, and each Step 11b
  retrained-bound pattern before use. For these kinds, the existing
  `source_sweep_results` / `source_audit_results` fields name the Step 11b sweep
  and audit. No configuration field was added, so every saved run's
  configuration still verifies.
- **Decision file.** `recovery.py`'s hash was recorded by earlier runs, so its
  entries in `configs/accepted_source_changes.json` were updated with this
  reason. The versions recorded by the Step 9b runs and by the Step 9a–11b
  records now point to the new file. A new test fails whenever any listed entry
  no longer matches the current file.
- **Recipe:** exactly Step 9b's: rank 4, alpha 4, all 21 layers, 5 epochs,
  batch 128, AdamW 1e-3, weight decay 1e-4, cosine schedule, gradient clipping
  1.0. Base state and BatchNorm were frozen in eval mode and checked every
  epoch. Selection used validation only, with epoch 0 competing. Device: MPS.
- **Matrix, declared before running (43 runs):**
  - retrained-clustered × seeds 42, 43, 44;
  - retrained-faulty at 1%, 5%, 10%, and 20% × all 5 Step 11b patterns
    (`rate03`, `rate05`, `rate06`, `rate07`) × seeds 42, 43.

  The runs were split into five matrices and launched detached by
  `run_step11c.sh`.
- **Extra-training control:** the three Step 9b clean-base runs (seeds 42–44).
  The clean base is unchanged, so they were reused and re-verified rather than
  rerun.
- **BatchNorm recalibration:** the Step 9b method (5,000 seeded training images,
  20 batches of 250, labels dropped, `momentum=None`) on the retrained encoding
  at 0% and on all 20 faulty patterns.
- **Analysis:** the Step 9b formulas, unchanged, applied to the retrained runs,
  plus a side-by-side table with the saved Step 9b analysis. "No repair" is the
  Step 11b retrained measurement.

### Measured results (official test set)

Two columns need a note:

- **Before LoRA:** mean ± SD over all runs; at a fault rate, each pattern counts
  twice. Step 11b's pattern-level SDs are 0.14, 1.16, 7.20, and 8.70 pp.
- **R (normalized recovery)** = (after − before) / (92.28% − before).

| Base | Runs | Before LoRA | After LoRA | Gain (pp) | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean (Step 9b runs, reused) | 3 | 92.28% | 92.75% ± 0.11 | +0.47 ± 0.11 | — |
| Retrained clustered | 3 | 91.09% | 92.49% ± 0.22 | +1.40 ± 0.22 | 1.179 ± 0.185 |
| Retrained, 1% | 10 | 90.38% | 92.32% ± 0.23 | +1.94 ± 0.21 | 1.023 ± 0.114 |
| Retrained, 5% | 10 | 85.80% | 92.26% ± 0.19 | +6.46 ± 1.01 | 0.998 ± 0.029 |
| Retrained, 10% | 10 | 72.21% | 92.11% ± 0.14 | +19.90 ± 6.74 | 0.991 ± 0.007 |
| Retrained, 20% | 10 | 60.07% | 91.72% ± 0.23 | +31.65 ± 8.34 | 0.980 ± 0.011 |

R above 1 means the adapted model passed the clean reference. Near 0–1% the
denominator is small (1.2–1.9 pp), so R is noisy there.

**Fault-specific gain: LoRA(faulty) − LoRA(retrained clustered)**, in pp, against
the mean over three seeds:

| Rate | Gain | Seed-matched | Range over runs |
| ---: | ---: | ---: | ---: |
| 1% | −0.18 ± 0.23 | −0.17 ± 0.23 | −0.70 to +0.11 |
| 5% | −0.24 ± 0.19 | −0.23 ± 0.26 | −0.54 to +0.13 |
| 10% | −0.38 ± 0.14 | −0.38 ± 0.21 | −0.61 to −0.11 |
| 20% | −0.78 ± 0.23 | −0.77 ± 0.26 | −1.18 to −0.48 |

**No repair vs BatchNorm recalibration vs LoRA.** No-repair, recalibration, and
LoRA-minus-recalibration SDs are across patterns:

| Condition | No repair | BN recalibration | LoRA | LoRA − BN recal. (pp) | R, BN recal. |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retrained clustered | 91.09% | 90.72% | 92.49% | +1.77 | −0.311 |
| 1% | 90.38 ± 0.14 | 90.46 ± 0.14 | 92.32 | +1.86 ± 0.26 | 0.035 ± 0.111 |
| 5% | 85.80 ± 1.16 | 89.66 ± 0.16 | 92.26 | +2.60 ± 0.20 | 0.584 ± 0.076 |
| 10% | 72.21 ± 7.20 | 88.27 ± 0.44 | 92.11 | +3.84 ± 0.40 | 0.787 ± 0.052 |
| 20% | 60.07 ± 8.70 | 87.19 ± 0.80 | 91.72 | +4.53 ± 0.85 | 0.832 ± 0.057 |

**Side by side with Step 9b (Step 4 baseline), test accuracy:**

| Rate | Step 4: none / BN recal. / LoRA | Retrained: none / BN recal. / LoRA | Fault-specific gain, Step 4 → retrained |
| ---: | --- | --- | --- |
| 0% | 83.29 / 89.86 / 92.44 | 91.09 / 90.72 / 92.49 | — |
| 1% | 80.53 / 89.42 / 92.31 | 90.38 / 90.46 / 92.32 | −0.13 → −0.18 pp |
| 5% | 77.77 / 89.09 / 92.27 | 85.80 / 89.66 / 92.26 | −0.17 → −0.24 pp |
| 10% | 64.07 / 87.43 / 92.13 | 72.21 / 88.27 / 92.11 | −0.31 → −0.38 pp |
| 20% | 50.50 / — / — | 60.07 / 87.19 / 91.72 | — → −0.78 pp |

Validation shows the same picture. Fault-specific gain there was +0.04, −0.19,
−0.28, and −0.64 pp at 1, 5, 10, and 20%. All values for both splits are in
`analysis.json` and `side_by_side.csv`.

**Interpretation, limited to these measurements:**

- **LoRA's endpoint barely depends on the baseline.** After LoRA, accuracy on
  the Step 4 and retrained bases agrees within 0.05 pp at every shared rate.
  Retraining moved the starting point, not where LoRA ends.
- **Fault repair is now measured directly.** LoRA recovers almost all of the
  fault damage, but a residual remains and grows with the fault rate: about
  0.2 pp at 1–5%, 0.4 pp at 10%, and 0.8 pp at 20%. All 10 runs at 10% and at
  20% ended below LoRA(retrained clustered).
- **The extra-training effect is unchanged:** +0.47 pp on the clean base.
  LoRA(retrained clustered) at 92.49% sits between clean (92.28%) and
  LoRA(clean) (92.75%).
- **BatchNorm recalibration slightly hurts the zero-fault retrained base**
  (91.09% → 90.72%) and barely helps at 1%. Step 11a already re-estimated those
  statistics during training with augmented inputs. From 5% upward it still
  helps substantially, but LoRA adds 2.6–4.5 pp beyond it.

### Run history and provenance

- **Timing:** BatchNorm recalibration took 5 min; the five matrices took
  3 h 39 min (02:56–06:35 UTC); each run took 265–281 s.
- **Verification:**
  - all matrices, the BatchNorm run, and the analysis passed;
  - the analysis re-verified 46 runs: the 43 new runs and the 3 reused clean
    runs.
- **Selected epochs:** epoch 5 in 37 runs, epoch 4 in 5, and epoch 3 in 1
  (`retrained-faulty-rate03-seed52-train42`). No run selected epoch 0.
- **Accepted source changes:** the analysis's
  `accepted_source_hash_changes` lists the two dependency files and the four
  recorded Python files, all through the committed decision files.

```zsh
nohup caffeinate -i ./run_step11c.sh > results/step11c_runs.log 2>&1 &   # BN recalibration + five matrices
.venv/bin/python scripts/analyze_retrained_lora_controls.py --config configs/resnet18_cifar10_retrained_lora_controls.json
```

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-lora-retrained-{controls,p001,p005,p010,p020}/` | Matrix plans, summaries, verification; per-run directories `resnet18-cifar10-lora-retrained-*`. |
| `results/resnet18-cifar10-retrained-bn-recalibration-seed42/` | BatchNorm recalibration records, aggregate, and verification. |
| `results/resnet18-cifar10-retrained-lora-controls/` | `analysis.json`, `conditions.csv`, `side_by_side.csv`, figure, manifest, and verification. |
| `src/fault_lora/training/retrained_bases.py`, `evaluation/retrained_lora_controls.py` | Retrained base kinds and the Step 11c analysis. |
| `tests/test_retrained_recovery.py` | Six offline checks: base-kind rules; sources and states; rejected patterns; an end-to-end retrained matrix with adapter reload; that the analysis reproduces the Step 9b formulas exactly on the same numbers; and decision-file currency. |

The full offline suite passes **122 tests**.

### Limitations

- **Sample sizes:** two training seeds per pattern, five patterns per rate, and
  one Step 11a retraining seed.
- **One recipe:** rank 4 on all layers; the residual might change with rank or
  placement.
- **Transfer not tested:** each adapter is trained and tested on its own fixed
  pattern; transfer across patterns was not evaluated.
- **BatchNorm recalibration settings:** recalibration used the Step 9b settings,
  which are not tuned for an already re-estimated baseline.

## Step 12a: codebook-only retraining of the clustered TinyBERT

**Purpose:** do for TinyBERT what Step 11a did for ResNet-18. The clustered
encodings are improved without changing a single stored cell: every weight
keeps its cluster index, and only codebook values are fine-tuned. Step 12b then
measures fault damage from this closer-to-clean baseline. **No faults were
injected in this step.**

### Preparation (commit `64a5a20`)

- **Inputs:** the TinyBERT results, checkpoints, and data of Steps 10a–10e were
  copied byte-identically from the `tinybert-sst2` worktree into this checkout.
  The sibling worktree was not changed. Four TinyBERT exact source-hash checks
  now use the shared rule, with reasoned entries in
  `configs/accepted_source_changes.json`.
- **Regression run:** an evaluation-only run,
  `tinybert-sst2-dependency-regression-v1`, passed all 15 verifiers on MPS. It
  reproduced every saved count exactly: clean, both clustered encodings, two
  faulty bases, and five adapters.
- **Embedding LoRA:** `EmbeddingLoRALayer` and `attach_linear_embedding_lora`
  were added for later Step 12 work. Linear adapters and their seeded
  initialization are unchanged.

### Method

- **Sources:** the Condition B encoding (Step 10c; Linear + embeddings, 29
  tensors, fingerprint `c175667d…`) and the Linear-only encoding (Step 10b; 26
  tensors, `c6a21291…`).
- **Shared weights:** every clustered Linear and Embedding weight is computed
  as `codebook[indices]` in the forward pass. Indices are a fixed buffer. Before
  training, the wrapped model had to reproduce the clustered selection count
  exactly, and it did.
- **Variants:**

  | Variant | Encoding | Trainable | Parameters |
  | --- | --- | --- | ---: |
  | `linemb-codebook` (main) | Condition B | the 29 codebooks only | **464** (29 × 16) |
  | `linemb-codebook-lnbias` (ablation) | Condition B | codebooks + LayerNorm + all biases | **17,434** (464 + 5,616 + 11,354) |
  | `lin-codebook` (ablation) | Linear only | the 26 codebooks only | **416** (26 × 16) |

  Everything else stays frozen and is checked for exact equality at every
  evaluation, together with every index. Codebooks, LayerNorm, and biases are
  assumed to be reliable memory.
- **Recipe:** the 62,349-example LoRA training split; 2 epochs; batch 32;
  AdamW, learning rate 1e-4, weight decay 0; cosine schedule per step; gradient
  clipping 1.0; `eval()` mode (dropout off; LayerNorm has no running
  statistics); seed 42; MPS.
- **Selection:** the 5,000-example selection split, every half epoch. The rule
  was highest selection accuracy, then lowest selection cross-entropy, keeping
  the earlier point on exact ties. Epoch 0 (the clustered encoding) competed.
  Each test set was evaluated once per model, after every variant was selected
  and saved. The two test sets are never pooled.
- **Ordering check:** after selection every codebook must stay **strictly
  increasing**, because a one-level fault must land on a neighboring value.
  Codebooks are never re-sorted and indices never remapped.

### First run: stopped by the ordering check

The first run, `tinybert-sst2-codebook-finetune-k16-seed42`, trained the 16
codebook values directly. **It stopped by design.** The selected codebooks of
all three variants broke strict order:

- `linemb-codebook-lnbias`: 7 tensors;
- `linemb-codebook`: 8 tensors;
- `lin-codebook`: 9 tensors.

The broken tensors were layer 2's intermediate weight, four to six layer-3
tensors, the pooler, and the classifier. As the rule requires, no encoding was
saved, nothing was re-sorted, and no test set was evaluated. The directory is
kept as a record.

### Monotone rerun

The rerun, `tinybert-sst2-codebook-finetune-monotone-k16-seed42`, uses the same
configuration with one new field, `parameterization: "monotone"`. Each codebook
is stored as

`codebook = c0 + [0, cumsum(softplus(g))]`,

which is strictly increasing by construction. The trainable parameters are
`c0` (1 value) and `g` (15 gaps), so the parameter counts above are unchanged.
`g` starts at the inverse softplus of the sorted codebook's gaps, computed in
float64. The largest starting error over all tensors is 9.5e-7 (float32
rounding).

The field's default, `direct`, is the stopped run's behavior, so that run's
configuration still verifies. The file's hash had been recorded by the stopped
run, so the change has a reasoned entry in the decision file.

### Measured results

Selection correct counts per half epoch. These are selection-only, because the
checkpoint was fine-tuned on the full train split:

| Variant | 0 | 0.5 | 1.0 | 1.5 | 2.0 | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `linemb-codebook` | 4,707 | 4,725 | 4,723 | 4,728 | 4,728 | **1.5** |
| `linemb-codebook-lnbias` | 4,707 | 4,742 | 4,746 | 4,748 | 4,749 | **2.0** |
| `lin-codebook` | 4,763 | 4,753 | 4,760 | 4,761 | 4,762 | **0** |

- **Main variant:** epochs 1.5 and 2.0 tied on accuracy. Epoch 1.5 won on
  cross-entropy (0.1551 vs 0.1552).
- **`lin-codebook`:** selection cross-entropy fell from 0.1944 to 0.1462, but
  accuracy never passed epoch 0's 4,763, so the accuracy-first rule kept epoch
  0. **The Linear-only "retrained" encoding is therefore the Step 10b encoding,
  up to the float32 rounding of the monotone start.** Its largest codebook
  difference is 1.9e-6. Its fingerprint differs (`1fbf143a…`), but its correct
  counts are identical on every split.

Paired evaluation in one run. The clean and both clustered models were
re-evaluated and match their saved Step 10b/10c counts exactly. Selection
accuracy is shown for reference only.

| Model | Selection | `sst2-validation-872` | Gap to clean | Cross-entropy | `sst2-original-test-1820` | Gap to clean | Cross-entropy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean (Step 10a) | 95.58% | 88.76% (774) | — | 0.5172 | 88.35% (1,608) | — | 0.5032 |
| Condition B clustered (Step 10c) | 94.14% | 86.24% (752) | 2.52 pp | 0.5557 | 87.97% (1,601) | 0.38 pp | 0.4997 |
| **Retrained, `linemb-codebook`** | 94.56% | **87.61% (764)** | **1.15 pp** | 0.3617 | **88.46% (1,610)** | **−0.11 pp** | 0.3246 |
| Retrained, `linemb-codebook-lnbias` | 94.98% | 88.07% (768) | 0.69 pp | 0.3524 | 88.79% (1,616) | −0.44 pp | 0.3160 |
| Linear-only clustered (Step 10b) | 95.26% | 88.30% (770) | 0.46 pp | 0.5123 | 88.79% (1,616) | −0.44 pp | 0.4961 |
| `lin-codebook` (epoch 0) | 95.26% | 88.30% (770) | 0.46 pp | 0.5123 | 88.79% (1,616) | −0.44 pp | 0.4961 |

- **Clustering loss:** the main variant recovered 1.38 of the 2.52 pp lost on
  `sst2-validation-872`. On `sst2-original-test-1820` it ends 0.11 pp above
  clean, which is 2 sentences.
- **Cross-entropy:** both Condition B variants end far below clean's
  cross-entropy on both test sets (0.36 vs 0.52 and 0.32 vs 0.50), although
  their accuracy is not higher. This was not investigated further.
- **The 12b baseline:** the main variant, as declared. The `lnbias` ablation
  was not swept.
- **Ordering:** all 29 codebooks of both Condition B variants stayed strictly
  increasing at every evaluation. The smallest adjacent gap over all tensors
  fell from 0.001586 to 0.001546 (main) and 0.001563 (ablation). No gap came
  near the 1e-4 report threshold.

### Size of the change

Relative weight change per tensor, ‖W_new − W_old‖ / ‖W_old‖:

| Variant | 27 other tensors | Pooler | Classifier | Largest single codebook change |
| --- | ---: | ---: | ---: | ---: |
| `linemb-codebook` | 1.3–79% | 469% | 708% | 0.163 |
| `linemb-codebook-lnbias` | 0.4–81% | 160% | 601% | 0.138 |

**Almost all of each change is a common shift.** In the monotone form, `c0`
moves all 16 values of a codebook together. Remove each tensor's mean per-cell
change, and what is left is only 0.2–4.2% of ‖W_old‖ (main) and 0.1–2.3%
(ablation). The relative numbers are large where the shift is large compared
with the tensor's typical weight:

- **Classifier: the shift cancels in the softmax.** In the main variant, all 16
  classifier codebook values rose by between +0.1602 and +0.1626 (mean
  +0.1614), about 9 times the mean |weight| of 0.0185.
  - Every codebook value is used in both class rows. The mean part therefore
    adds the same vector, 0.1614 · **1**, to w₀ and to w₁.
  - For a pooled input h, both logits rise by the same amount, 0.1614 · Σⱼ hⱼ.
    Because softmax(z + c·**1**) = softmax(z), probabilities, loss, and
    predictions are unchanged by this part.
  - The output depends on the classifier only through w₁ − w₀ and b₁ − b₀. The
    main variant does not train the bias. w₁ − w₀ changed by **2.05%** of its
    norm (0.98% in the ablation), and its direction kept a cosine of 1.000000
    with the old one.
  - Along a shift common to both rows, the cross-entropy gradient is exactly
    zero, so the loss did not drive this shift. Over the selected 1.5 epochs,
    AdamW's roughly learning-rate-sized steps allow `c0` to move at most about
    0.19 (Σ learning rates ≈ 0.4875 × 1e-4 × 3,898 steps). The 0.161 shift is
    about 85% of that bound. This fits AdamW's per-parameter normalization
    amplifying a rounding-level gradient of consistent sign, but that
    explanation was not tested.
- **Pooler: a real functional change.** All 16 pooler values rose by +0.0299 to
  +0.0306 (mean +0.0303), 5.7 times the mean |weight| of 0.0053. The ablation's
  shift was +0.0103.
  - The pooler computes tanh(W h_CLS + b). A common shift δ adds δ · Σⱼ h_CLS,j
    to all 312 pre-activations.
  - Nothing downstream removes this offset. It depends on the input through
    Σⱼ h_CLS,j, and tanh is nonlinear.
  - It therefore changes the model's function, and the accuracies above include
    its effect. Its separate contribution was not measured.
- **The next-largest changes are also mostly common shifts:** layer 2's FFN
  output weight (79%, mean shift −0.051), position embeddings (66%, −0.018),
  and layer 3's value weight (59%, −0.052).
  - A shift cancels exactly for tensors whose output goes straight into a
    LayerNorm: the three embedding tables (summed, then normalized) and every
    attention-output and FFN-output weight. There it adds the same value to all
    312 components of each token's vector, which LayerNorm's mean subtraction
    removes.
  - It does not cancel for query, key, value, intermediate, or pooler weights.

Per-tensor before/after codebooks are in `codebook_changes_<variant>.json`, and
per-tensor gaps in `codebook_gaps.json`.

### Saved encodings

Each selected model is saved in the Step 10b/10c encoding format. `indices`,
`index_to_level`, and `level_to_index` are identical for all tensors and
verified bit for bit. `decode_state` of each encoding equals the selected
model's effective weights exactly. Untouched state is unchanged except for the
ablation's 44 LayerNorm and bias tensors.

| Variant | Encoding fingerprint | `encoding.pt` SHA-256 |
| --- | --- | --- |
| `linemb-codebook` | `c80d058d984ee407f81985f5b6e7774058ea97fb520aed9db800c33c8148a07d` | `48f0dd9f…` |
| `linemb-codebook-lnbias` | `9bf3f6b907fe72788c1f219c6a7f73f050d81191d1ed9d26e5b1e383197600d3` | `5895d132…` |
| `lin-codebook` | `1fbf143a2b44e11fe8a8493e4eda24e46f645d12470043fb7b29f6e1b30abea8` | `cb90aa00…` |

### Commands and files

```zsh
.venv/bin/python scripts/run_tinybert_codebook_finetune.py --config configs/tinybert_sst2_codebook_finetune_monotone.json
```

The run took 505 s on MPS, including all three trainings (33–45 s per half
epoch) and the paired evaluation. Verification passed: selection reproduced from
the selection split only, saved reference counts matched, and 100 source
artifacts were verified.

- `src/fault_lora/training/tinybert_codebook_finetune.py`: shared-weight
  Linear and Embedding layers, `MonotoneCodebook`, the trainable-set control,
  frozen-state checks, the ordering check, the gap report, encoding
  construction, paired evaluation, and verification.
- `tests/test_tinybert_codebook.py`: two new Step 12a checks:
  - the monotone form starts at the sorted codebook, stays strictly increasing,
    and trains only `c0` and `g`;
  - on the same toy problem, monotone retraining keeps the order that direct
    retraining breaks.

| Artifact | Purpose |
| --- | --- |
| `results/tinybert-sst2-codebook-finetune-monotone-k16-seed42/` | Configuration, sources, environment, histories, trainable counts, ordering and gap reports, codebook changes, encodings record, paired evaluation (JSON/CSV), manifest, verification. |
| `checkpoints/…/<variant>/encoding.pt`, `dense.pt` | New encodings and their dense reconstructions. |
| `checkpoints/…/<variant>/best.pt`, `last.pt` | Selected and final codebooks plus untouched state. |
| `results/tinybert-sst2-codebook-finetune-k16-seed42/` | The stopped direct run, kept as a record. |

### Limitations

- **One run:** one seed and one recipe; no learning-rate or epoch study.
- **Lower selection accuracy than the direct run:** the stopped direct run
  reached higher selection counts: 4,761, 4,764, and 4,767 vs 4,728, 4,749,
  and 4,762 here, in table order. Those models broke codebook order and cannot
  be saved as encodings, and the comparison is selection-only.
- **Linear-only not retrained in effect:** `lin-codebook` kept epoch 0, so it
  is a control for the pipeline, not a retraining result.
- **Common shifts in unconstrained directions:** the optimizer moved `c0` where
  the loss gradient is zero (the classifier and LayerNorm-fed tensors). This is
  harmless to the function there. Adjacent gaps, which set a fault's size, do
  not change with a common shift.
- **Reliable memory assumed:** codebooks, LayerNorm, and biases are assumed
  reliable. The ablation enlarges that reliable trained state to 17,434 values.
- **Nondeterminism:** codebook gradients are scatter-add sums whose
  floating-point order is not guaranteed on MPS.

## Step 12b: fault sweep on the retrained TinyBERT baseline

**Purpose:** as in Step 11b, find out how much of the Condition B fault damage
came from the stale clustered baseline. The Step 12a `linemb-codebook` encoding
(fingerprint `c80d058d…`) is the new baseline. `lin-codebook` is a Linear-only
ablation. **No LoRA was trained.**

![Accuracy versus requested fault probability, 0 to 50 percent, for the clustered and codebook-retrained TinyBERT encodings under identical faults: Linear-only (top) and Linear plus embeddings (bottom), one column per test set, with clean reference lines.](docs/figures/tinybert-sst2-step12b-retrained-fault-sweep.png)

[Download the PDF figure](docs/figures/tinybert-sst2-step12b-retrained-fault-sweep.pdf).
Points and bars are mean ± 1 sample SD over 5 patterns per nonzero rate. In the
top row the two curves coincide, because the Linear-only encodings are the same
model (Step 12a).

### Method

1. **Regenerated patterns (52).** Every pattern was regenerated against the
   retrained encoding with its original seed and probability. Positions,
   before-levels, and after-levels were compared tensor by tensor with the
   saved pattern. **All 52 were identical**, as expected, since Step 12a left
   every index unchanged. All identity checks finished before any evaluation; a
   difference would have stopped the run.
   - **Condition B (26):** Step 10c's patterns at 0, 1, 5, 10, 20, and 50%:
     `rate00-zero`, `rate03-seed1010`–`1014`, `rate05-seed1020`–`1024`,
     `rate06-seed1025`–`1029`, `rate07-seed1030`–`1034`, and
     `rate08-seed1035`–`1039`.
   - **Linear only (26):** Step 10b's `rate00-zero`, `rate03` (seeds 52–56),
     `rate05` (62–66), and `rate06` (67–71), plus Step 10c Condition A's
     `rate07` (72–76) and `rate09` (82–86).
2. **Audit.** The eight Step 6 checks were run on the retrained Condition B
   encoding, and **all passed**:
   - source integrity: fingerprint, all 29 tensors' cells identical to the old
     encoding, strictly increasing codebooks, exact dense reconstruction;
   - zero-fault identity: 0 cells corrupted and logits exactly equal;
   - the saved p=0.01, seed-42 pattern: 143,677 corrupted cells, each changing
     a weight, the same cells as on the old encoding and Step 10c's count;
   - replay without accumulation;
   - same-seed reproduction;
   - a different seed (43): 143,544 cells;
   - all-cell selection: all 14,333,904 cells, with 30,140 lower-boundary and
     38,815 upper-boundary transitions, matching Step 10c;
   - source preservation.
3. **Evaluation.** Each pattern was applied to the old encoding (its saved
   pattern) and to the retrained one (its saved retrained-bound pattern). Both
   were evaluated on selection and on both test sets.
   - The old re-evaluation had to match every saved Step 10b/10c count exactly,
     and it did.
   - The retrained zero-fault counts had to match Step 12a's, and they did.

**Fault damage** = that encoding's own zero-fault accuracy minus its accuracy
under the pattern, in pp. It is reported as mean ± sample SD across the 5
patterns. The selection split is measured but is not a result. Requested and
realized rates agreed within 0.02 pp of the cells (mean of 5 patterns).
Retrained-bound patterns are saved under the run's `checkpoints/…/patterns/`
(780 MB).

### Measured results: Condition B (Linear + embeddings)

**Paired** = retrained − old accuracy on the same pattern, mean ± SD over the 5
patterns. Positive means the retrained baseline is more accurate.

**`sst2-validation-872`:**

| Rate | Old accuracy | Retrained accuracy | Old damage (pp) | Retrained damage (pp) | Paired (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 86.24% | 87.61% | 0 | 0 | +1.38 |
| 1% | 86.10 ± 0.70 | 86.26 ± 0.77 | 0.14 ± 0.70 | 1.35 ± 0.77 | +0.16 ± 0.70 |
| 5% | 84.01 ± 0.81 | 85.28 ± 0.86 | 2.22 ± 0.81 | 2.34 ± 0.86 | +1.26 ± 0.35 |
| 10% | 84.17 ± 1.22 | 85.23 ± 1.64 | 2.06 ± 1.22 | 2.39 ± 1.64 | +1.06 ± 0.96 |
| 20% | 80.23 ± 1.65 | 81.33 ± 1.90 | 6.01 ± 1.65 | 6.28 ± 1.90 | +1.10 ± 0.74 |
| 50% | 67.89 ± 7.60 | 67.64 ± 7.52 | 18.35 ± 7.60 | 19.98 ± 7.52 | −0.25 ± 2.61 |

**`sst2-original-test-1820`:**

| Rate | Old accuracy | Retrained accuracy | Old damage (pp) | Retrained damage (pp) | Paired (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 87.97% | 88.46% | 0 | 0 | +0.49 |
| 1% | 87.88 ± 0.72 | 88.27 ± 0.51 | 0.09 ± 0.72 | 0.19 ± 0.51 | +0.40 ± 0.28 |
| 5% | 85.45 ± 1.46 | 87.25 ± 0.92 | 2.52 ± 1.46 | 1.21 ± 0.92 | +1.80 ± 0.88 |
| 10% | 85.34 ± 0.71 | 86.29 ± 1.15 | 2.63 ± 0.71 | 2.18 ± 1.15 | +0.95 ± 0.75 |
| 20% | 80.85 ± 1.84 | 82.35 ± 1.55 | 7.12 ± 1.84 | 6.11 ± 1.55 | +1.51 ± 1.35 |
| 50% | 67.70 ± 8.36 | 67.33 ± 8.62 | 20.26 ± 8.36 | 21.13 ± 8.62 | −0.37 ± 3.24 |

The old columns equal Step 10c's Condition B table.

### Linear-only ablation

The old and retrained encodings gave **identical correct counts for every
pattern on every split**, as expected after Step 12a selected epoch 0 for
`lin-codebook`.

| Rate | `sst2-validation-872` | Damage (pp) | `sst2-original-test-1820` | Damage (pp) |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 88.30% | 0 | 88.79% | 0 |
| 1% | 88.37 ± 0.41 | −0.07 ± 0.41 | 88.42 ± 0.20 | 0.37 ± 0.20 |
| 5% | 88.28 ± 0.25 | 0.02 ± 0.25 | 88.55 ± 0.23 | 0.24 ± 0.23 |
| 10% | 87.75 ± 0.27 | 0.55 ± 0.27 | 88.27 ± 0.39 | 0.52 ± 0.39 |
| 20% | 85.94 ± 1.40 | 2.36 ± 1.40 | 86.67 ± 1.32 | 2.12 ± 1.32 |
| 50% | 82.68 ± 2.18 | 5.62 ± 2.18 | 83.58 ± 2.02 | 5.21 ± 2.02 |

These equal the Step 10b and Step 10c Condition A values.

**Interpretation, limited to these measurements:**

- **The starting point improved; the fault damage did not consistently fall.**
  Retraining raised zero-fault accuracy by 1.38 pp (`sst2-validation-872`) and
  0.49 pp (`sst2-original-test-1820`).
  - On `sst2-validation-872`, retrained damage was higher at every rate, by
    0.11–1.63 pp.
  - On `sst2-original-test-1820`, it was lower at 5, 10, and 20% (by 1.31,
    0.45, and 1.01 pp) and higher at 1 and 50%.
  - The two test sets disagree in sign at 5–20%, so neither direction holds on
    both.
- **From 1% to 20%, the retrained baseline stays ahead by roughly its starting
  margin.** It was more accurate on 35 of the 40 paired pattern–test
  comparisons, by +0.16 to +1.80 pp on average.
- **At 50% it is not ahead.** The paired means are −0.25 and −0.37 pp, with
  SDs of 2.6–3.2 pp. Pattern `rate08-seed1036` cost the retrained encoding
  4.70 and 5.99 pp more than the old one.
- **Condition B's damage was not caused by the stale baseline:** 1.2–2.6 pp at
  5–10%, 6–7 pp at 20%, and 18–21 pp at 50% remain. This differs from
  ResNet-18 (Step 11b), where retraining cut the damage at ≤2%. Here the damage
  at 1% was already near zero (0.1 pp) before retraining.
- **Linear-only ablation:** a pipeline control. Regenerated patterns and an
  encoding with a different fingerprint, but the same values, reproduce every
  count. It says nothing about retraining.

### Commands and files

```zsh
.venv/bin/python scripts/run_tinybert_retrained_fault_sweep.py --config configs/tinybert_sst2_retrained_fault_sweep.json
```

- **Timing:** the run recorded 825.7 s of monotonic time on MPS for the audit,
  52 identity checks, 104 paired model evaluations on three splits, and the
  figure. Its files span 18:56 on 2026-10-28 to 06:46 on 2026-10-29, local
  time. The macOS monotonic clock does not advance during sleep, so the machine
  most likely slept during the run.
- **Verification:** passed. It covers 52 patterns verified identical, the audit,
  the aggregate recomputed, CSV equal to JSON, and 104 source artifacts. The
  run accepted no source-hash change of its own. Its manifest lists the
  inherited source-chain entries from the committed decision file.
- `src/fault_lora/evaluation/tinybert_retrained_faults.py`: source loading, the
  audit, pattern identity, both encodings' evaluation, aggregation, the figure,
  and verification. It is a new file; no previously hash-recorded file changed.
- `tests/test_tinybert_codebook.py`: one new offline end-to-end check of the
  audit, identical cells, and the damage measurement.

| Artifact | Purpose |
| --- | --- |
| `results/tinybert-sst2-retrained-fault-sweep-seed1000/audit.json` | Eight-check audit of the retrained Condition B encoding. |
| `…/pattern_identity.json` | Per-pattern identity result and what each was compared with. |
| `…/measurements.json`, `measurements.csv`, `patterns/*.json` | Every encoding × pattern × split measurement with its fault damage. |
| `…/aggregate.json` | Per-group, per-encoding, per-rate statistics on all three splits. |
| `…/retrained_fault_sweep.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `…/verification.json`, `manifest.json` | Post-run checks, fingerprints, and input and plot hashes. |

The full offline suite passes **132 tests**: 129 at `64a5a20`, plus the three
new Step 12a/12b checks.

### Limitations

- **Patterns:** five per rate, and one Step 12a retraining seed. SDs describe
  variation across patterns only.
- **Small test sets:** one sentence is 0.11 pp of `sst2-validation-872` and
  0.05 pp of `sst2-original-test-1820`. Differences of about 1 pp are 5–10
  sentences.
- **Ablations:** the `lnbias` ablation was not swept. The Linear-only ablation
  tests the pipeline, not retraining.
- **Explanation not tested:** why the retrained encoding loses more at 50% on
  some patterns was not investigated.
- **Fault model:** uniform adjacent-level simulator only; no hardware
  calibration.
- **Reliable memory:** codebooks, LayerNorm, and biases are treated as reliable.

## Step 12c: LoRA recovery on the retrained TinyBERT baseline, two adapter placements

**Purpose:** repeat Step 10e's Condition B controls on the codebook-retrained
baseline (Step 12a `linemb-codebook`, Step 12b patterns), and compare two
adapter placements:

- How much fault damage does LoRA leave once most of the clustering loss is
  removed before any fault?
- Does adapting the embedding tables help? They hold 9,683,232 of the
  14,333,904 faulted cells (67.6%).

### Method

- **Adapter placements.** Both use the Step 10d/10e recipe unchanged. Sizes are
  measured from the runs. The percentage is relative to the bit-packed
  Condition B model, 7,244,112 bytes: 4-bit indices 7,166,952, codebooks 1,856,
  mappings 7,424, and reliable LayerNorm and biases 67,880 (Step 10c
  `storage.json`).

  | Placement | Adapted layers | Trainable parameters | float32 bytes | % of bit-packed Condition B |
  | --- | --- | ---: | ---: | ---: |
  | `linear` | the 26 `nn.Linear` layers, exactly as in Step 10e | 92,072 | 368,288 | **5.08%** |
  | `linear+emb` | the same, plus the word, position, and token-type embeddings | 219,960 | 879,840 | **12.15%** |

  The embedding adapters add 127,888 parameters. 122,088 of them (95.5%) are
  the word-embedding A table (30,522 × 4).
- **Embedding adapters.** These use `EmbeddingLoRALayer` from `64a5a20`. For
  token ids, the output is `base(ids) + scale · B(A[ids])`. A is a trainable
  num × 4 lookup table initialized N(0, 1); B is 4 → 312 and starts at zero.
  The correction to the table, A Bᵀ, has rank at most 4 (2 for the 2-row
  token-type table).
  - **This is the initialization for embedding adapters in this step.**
    Implementations differ for embeddings. Some initialize A at zero and B
    randomly, and a Kaiming bound has no single meaning for a lookup table.
  - **The property that matters is the exact zero-output start.** It holds:
    every run checked that attaching the adapters left the logits bit-identical.
  - Linear adapters keep Kaiming-uniform A and zero B, with the same seeded
    draws as Step 10e.
- **Recipe (unchanged):** rank 4, alpha 4, base fully frozen in `eval()` mode,
  AdamW 1e-3 with weight decay 1e-4, cosine schedule per batch, gradient
  clipping 1.0, batch 32, 2 epochs over the 62,349-sentence LoRA split, and
  half-epoch selection on the selection split with epoch 0 competing. Device:
  MPS.
- **Bases:**
  - **clean:** the Step 10a checkpoint, through the Condition B sweep's
    verified chain;
  - **retrained clustered:** the Step 12a encoding with zero faults (87.61% /
    88.46%);
  - **retrained faulty:** the first three Step 12b retrained-bound patterns at
    10% (`rate06-seed1025`–`1027`), 20% (`rate07-seed1030`–`1032`), and 50%
    (`rate08-seed1035`–`1037`). These are the same cells as Step 10e's
    Condition B patterns, so each Linear run here pairs with a Step 10e run on
    the same pattern and seed.
- **Checks in every run**, beyond Step 10d's: the Step 12b sweep, its audit,
  pattern identity, and source-code record; the pinned Step 12a encoding (hash,
  fingerprint, identical cells, strict order, dense reconstruction); and the
  selected pattern (hash, bound fingerprint, seed, rate, counts). The base with
  zero adapters had to reproduce the Step 12b record exactly on all three
  splits.
- **Matrix, declared before running (48 runs):** each placement × (clean × seeds
  42–44, retrained clustered × seeds 42–44, 3 rates × 3 patterns × seeds 42–43).
  Runs were ordered so every new code path ran within the first 14 runs.
- **Transfer (evaluation only, 54):** for each placement, the 3
  retrained-clustered adapters on all 9 faulty patterns. Each was also measured
  with the adapter output zeroed, which had to reproduce the Step 12b record.
- **Time estimate before launch:** Step 10e took 140 s per run on MPS (137–149
  s) and about 11 s per transfer. That gives 48 × ~145 s + 54 × ~11 s ≈ 2.1 h.

![Accuracy versus requested fault probability on the codebook-retrained TinyBERT Condition B base, one panel per test set: no repair, LoRA with Linear adapters, LoRA with Linear plus embedding adapters, both placements' transferred retrained-clustered adapters, and the Step 10e Linear LoRA reference.](docs/figures/tinybert-sst2-step12c-retrained-lora-controls.png)

[Download the PDF figure](docs/figures/tinybert-sst2-step12c-retrained-lora-controls.pdf).

### Measured results

All runs finished and verified: 48 of 48 trainings and 54 of 54 transfer
evaluations. Values are mean ± sample SD.

- Faulty rates pool 3 patterns × 2 training seeds (6 runs). Each pattern
  appears twice in the "Before" SD.
- The clean and retrained-clustered controls pool 3 training seeds.
- Test sets are never pooled.

**Noise scale.** One run's accuracy has a binomial sampling SD of **1.07 pp**
on `sst2-validation-872` and **0.75 pp** on `sst2-original-test-1820`, at the
clean accuracy. No difference below the observed spread is claimed as an
effect.

#### Accuracy before and after LoRA

"Before" is the base with no adapter. It is the same for both placements and
equals the Step 12b record of that base.

**`sst2-validation-872`:**

| Base | Before | Linear after | Linear + emb after |
| --- | ---: | ---: | ---: |
| clean | 88.76% | 88.34 ± 0.35 | 88.76 ± 0.00 |
| retrained clustered (0%) | 87.61% | 88.23 ± 0.93 | 87.46 ± 0.43 |
| retrained faulty 10% | 85.78 ± 1.59 | 86.98 ± 0.64 | 87.02 ± 0.81 |
| retrained faulty 20% | 82.61 ± 0.65 | 87.18 ± 0.58 | 86.95 ± 0.68 |
| retrained faulty 50% | 68.12 ± 4.83 | 84.65 ± 0.63 | 84.79 ± 0.78 |

**`sst2-original-test-1820`:**

| Base | Before | Linear after | Linear + emb after |
| --- | ---: | ---: | ---: |
| clean | 88.35% | 88.97 ± 0.18 | 88.35 ± 0.00 |
| retrained clustered (0%) | 88.46% | 89.25 ± 0.06 | 89.12 ± 0.11 |
| retrained faulty 10% | 86.98 ± 0.30 | 88.62 ± 0.29 | 88.63 ± 0.26 |
| retrained faulty 20% | 83.32 ± 0.47 | 88.22 ± 0.20 | 88.05 ± 0.45 |
| retrained faulty 50% | 68.41 ± 6.23 | 86.89 ± 0.40 | 86.56 ± 0.53 |

#### Derived quantities

All values are in pp, except R.

- **Extra-training effect** = LoRA(clean) − clean, per seed.
- **Clustering repair** = LoRA(retrained clustered) − retrained clustered.
- **Fault damage left** = LoRA(retrained faulty) − mean LoRA(retrained
  clustered) of the same placement. This is Step 10e's "fault-specific gain".
  Negative means LoRA on the faulty base ends below LoRA on the fault-free base.
- **R** = (after − before) / (clean − before), per run. It is defined for every
  faulty run here.

**`sst2-validation-872`:**

| Quantity | Linear | Linear + emb |
| --- | ---: | ---: |
| Extra-training effect | −0.42 ± 0.35 [−0.80, −0.11] | 0.00 (epoch 0 selected, 3/3) |
| Clustering repair | +0.61 ± 0.93 [−0.46, +1.15] | −0.15 ± 0.43 [−0.46, +0.34] |
| Damage left, 10% | −1.24 ± 0.64 | −0.44 ± 0.81 |
| Damage left, 20% | −1.05 ± 0.58 | −0.52 ± 0.68 |
| Damage left, 50% | −3.57 ± 0.63 | −2.68 ± 0.78 |
| R, 10% | 0.32 ± 0.23 | 0.33 ± 0.30 |
| R, 20% | 0.74 ± 0.10 | 0.70 ± 0.12 |
| R, 50% | 0.79 ± 0.05 | 0.79 ± 0.08 |

**`sst2-original-test-1820`:**

| Quantity | Linear | Linear + emb |
| --- | ---: | ---: |
| Extra-training effect | +0.62 ± 0.18 [+0.49, +0.82] | 0.00 (epoch 0 selected, 3/3) |
| Clustering repair | +0.79 ± 0.06 [+0.71, +0.82] | +0.66 ± 0.11 [+0.55, +0.77] |
| Damage left, 10% | −0.63 ± 0.29 | −0.49 ± 0.26 |
| Damage left, 20% | −1.03 ± 0.20 | −1.07 ± 0.45 |
| Damage left, 50% | −2.36 ± 0.40 | −2.56 ± 0.53 |
| R, 10% | 1.20 ± 0.21 | 1.20 ± 0.21 |
| R, 20% | 0.97 ± 0.04 | 0.94 ± 0.09 |
| R, 50% | 0.92 ± 0.02 | 0.91 ± 0.02 |

- R above 1 at 10% on `sst2-original-test-1820` means LoRA ended above the clean
  model there. LoRA on the retrained clustered base also ends above clean on
  that set (89.25% vs 88.35%).
- Seed-matched damage left (subtracting the same-seed clustered run) is in
  `analysis.json`. It differs from the values above by at most 0.3 pp.
- The Linear clean runs are the Step 10e clean runs, reproduced exactly (paired
  difference 0.00 on both test sets for all three seeds). Their extra-training
  effect has opposite signs on the two test sets, as in Step 10e.

#### Does adapting the embeddings help?

Linear + emb minus Linear, paired by base, pattern, and training seed, in pp.
The range is in brackets.

| Base | `sst2-validation-872` | `sst2-original-test-1820` |
| --- | ---: | ---: |
| clean | +0.42 ± 0.35 [+0.11, +0.80] | −0.62 ± 0.18 [−0.82, −0.49] |
| retrained clustered | −0.76 ± 1.36 [−1.61, +0.80] | −0.13 ± 0.06 [−0.16, −0.05] |
| faulty 10% (LoRA) | +0.04 ± 0.53 [−0.46, +0.80] | +0.01 ± 0.26 [−0.33, +0.44] |
| faulty 20% (LoRA) | −0.23 ± 0.66 [−0.92, +0.92] | −0.17 ± 0.34 [−0.77, +0.16] |
| faulty 50% (LoRA) | +0.13 ± 1.04 [−0.92, +1.38] | −0.33 ± 0.53 [−1.21, +0.27] |
| faulty 10% (transfer) | +0.23 ± 0.66 [−0.46, +1.03] | +0.46 ± 0.54 [−0.16, +1.37] |
| faulty 20% (transfer) | +0.80 ± 1.48 [−0.80, +3.67] | +0.81 ± 1.04 [−0.77, +2.91] |
| faulty 50% (transfer) | −0.76 ± 3.07 [−6.08, +4.36] | −1.84 ± 3.51 [−8.74, +1.59] |

- **On faulty bases the two placements reached the same accuracy within the
  spread** at every rate on both test sets: paired means of −0.33 to +0.13 pp
  against SDs of 0.26–1.04 pp. Every faulty-rate range includes zero.
- **The clean rows are not a placement effect.** All three Linear + emb clean
  runs selected epoch 0, so their "after" is the clean base itself. These rows
  only restate the Linear extra-training effect with the sign flipped.
- **Retrained clustered:** the `sst2-original-test-1820` difference is −0.13
  ± 0.06 pp, 1–3 sentences in each of the three seeds. This is far below the
  0.75 pp sampling SD. On `sst2-validation-872` the spread is 1.36 pp.
- **Lower damage left for Linear + emb on `sst2-validation-872` is not
  evidence for embedding adapters.** It is 0.5–0.9 pp lower there because its
  clustered reference is 0.76 pp lower (87.46% vs 88.23%); its faulty
  accuracies are the same as Linear's. On `sst2-original-test-1820` the two
  placements' damage left agrees within 0.2 pp.

#### Transfer: retrained-clustered adapters on faulty patterns, no training

Each cell covers 9 evaluations: 3 adapters × 3 patterns.

- **Gain** = with the adapter minus the same faulty base without it.
- **Trained − transfer** = mean LoRA trained on that pattern (same placement)
  minus the transfer accuracy.

**`sst2-validation-872`:**

| Rate | Linear accuracy | Linear gain | Linear trained − transfer | L+emb accuracy | L+emb gain | L+emb trained − transfer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 85.91 ± 1.17 | +0.13 ± 0.53 | +1.08 ± 0.60 | 86.14 ± 1.44 | +0.36 ± 0.70 | +0.89 ± 0.98 |
| 20% | 82.20 ± 2.09 | −0.41 ± 1.55 | +4.98 ± 1.94 | 83.00 ± 0.99 | +0.40 ± 0.68 | +3.94 ± 0.99 |
| 50% | 68.45 ± 4.21 | +0.33 ± 0.99 | +16.20 ± 3.90 | 67.69 ± 5.29 | −0.43 ± 3.24 | +17.10 ± 5.57 |

**`sst2-original-test-1820`:**

| Rate | Linear accuracy | Linear gain | Linear trained − transfer | L+emb accuracy | L+emb gain | L+emb trained − transfer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 86.93 ± 0.28 | −0.05 ± 0.39 | +1.69 ± 0.24 | 87.39 ± 0.37 | +0.42 ± 0.45 | +1.23 ± 0.39 |
| 20% | 83.35 ± 0.95 | +0.03 ± 0.98 | +4.88 ± 0.85 | 84.16 ± 0.87 | +0.84 ± 0.89 | +3.89 ± 0.81 |
| 50% | 69.93 ± 4.29 | +1.53 ± 2.13 | +16.95 ± 4.17 | 68.10 ± 6.75 | −0.31 ± 3.11 | +18.46 ± 6.41 |

- No transfer gain exceeds its spread.
- Every transfer gain is below the one-run sampling SD except two on
  `sst2-original-test-1820`: Linear +1.53 pp at 50% (SD 2.13 pp), and
  Linear + emb +0.84 pp at 20% (SD 0.89 pp).
- Training on the faulty pattern beat transfer by 1–2 pp at 10%, 4–5 pp at
  20%, and 16–18 pp at 50%, as in Step 10e.

#### Side by side with Step 10e (Linear adapters only)

**What is compared:** Step 10e Linear LoRA on the old Condition B encoding
against Step 12c Linear LoRA on the retrained encoding.

- **Same:** fault cells, patterns, training seeds, recipe, and device.
- **Different:** only the codebook values.
- **Pairing:** by pattern and seed. Paired = 12c − 10e in pp.

Step 10e had no embedding adapters, so Linear + emb has no Step 10e
counterpart.

**`sst2-validation-872`:**

| Base | 10e before | 12c before | Paired before | 10e after | 12c after | Paired after | 10e damage left | 12c damage left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 86.24% | 87.61% | +1.38 | 87.84 ± 0.11 | 88.23 ± 0.93 | +0.38 ± 0.93 | — | — |
| 10% | 84.21 ± 1.54 | 85.78 ± 1.59 | +1.57 ± 0.31 | 87.14 ± 0.70 | 86.98 ± 0.64 | −0.15 ± 0.56 | −0.71 ± 0.70 | −1.24 ± 0.64 |
| 20% | 81.15 ± 0.36 | 82.61 ± 0.65 | +1.45 ± 0.36 | 87.14 ± 0.52 | 87.18 ± 0.58 | +0.04 ± 0.82 | −0.71 ± 0.52 | −1.05 ± 0.58 |
| 50% | 68.96 ± 5.61 | 68.12 ± 4.83 | −0.84 ± 3.09 | 84.50 ± 0.96 | 84.65 ± 0.63 | +0.15 ± 0.73 | −3.34 ± 0.96 | −3.57 ± 0.63 |

**`sst2-original-test-1820`:**

| Base | 10e before | 12c before | Paired before | 10e after | 12c after | Paired after | 10e damage left | 12c damage left |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 87.97% | 88.46% | +0.49 | 88.90 ± 0.27 | 89.25 ± 0.06 | +0.35 ± 0.33 | — | — |
| 10% | 85.49 ± 0.20 | 86.98 ± 0.30 | +1.48 ± 0.18 | 88.64 ± 0.26 | 88.62 ± 0.29 | −0.02 ± 0.25 | −0.27 ± 0.26 | −0.63 ± 0.29 |
| 20% | 81.19 ± 0.91 | 83.32 ± 0.47 | +2.12 ± 0.67 | 88.22 ± 0.35 | 88.22 ± 0.20 | +0.00 ± 0.34 | −0.68 ± 0.35 | −1.03 ± 0.20 |
| 50% | 69.40 ± 5.86 | 68.41 ± 6.23 | −0.99 ± 3.93 | 86.73 ± 0.80 | 86.89 ± 0.40 | +0.16 ± 0.42 | −2.17 ± 0.80 | −2.36 ± 0.40 |

Transfer accuracy (Linear) on the same patterns:

| Rate | `sst2-validation-872`: 10e | 12c | `sst2-original-test-1820`: 10e | 12c |
| ---: | ---: | ---: | ---: | ---: |
| 10% | 85.16 ± 1.27 | 85.91 ± 1.17 | 86.58 ± 0.43 | 86.93 ± 0.28 |
| 20% | 82.38 ± 1.21 | 82.20 ± 2.09 | 82.99 ± 0.77 | 83.35 ± 0.95 |
| 50% | 67.35 ± 4.50 | 68.45 ± 4.21 | 68.37 ± 5.03 | 69.93 ± 4.29 |

#### Training behavior of the embedding adapters

Linear + emb trained to a higher loss than Linear **at every half-epoch point
in all 24 base–seed pairs**. The paired excess shrank over training:

| Epoch | 0.5 | 1.0 | 1.5 | 2.0 |
| --- | ---: | ---: | ---: | ---: |
| Training cross-entropy, Linear + emb − Linear (range over 24 pairs) | +0.077 to +0.124 | +0.053 to +0.076 | +0.030 to +0.048 | +0.011 to +0.026 |

- On the clean base, Linear + emb never got back to the base's selection
  accuracy: 95.58% before training, at most 95.36% afterwards. So all three runs
  selected epoch 0. Linear's best checkpoints reached 95.66–95.74%.
- On the retrained clustered base (94.56% before training), Linear + emb's
  best checkpoints reached 94.84–95.14% selection accuracy, against
  95.30–95.36% for Linear.
- The adapters start with exactly zero output. The early disruption is caused
  by training, not by the starting point.
- **One possible cause, not tested:** with A ~ N(0, 1), each step on B moves
  the embedding output by an amount that is large relative to the embedding
  values.
- The placement comparison therefore measures embedding adapters **as
  initialized and trained here**. It does not show that embedding adapters
  cannot help.

**Interpretation, limited to these measurements:**

- **After Linear LoRA, the retrained baseline ends where the old one did.**
  - Codebook retraining gave a head start before LoRA of +1.45 to +2.12 pp at
    10–20%, paired, on both test sets.
  - After LoRA, the paired differences against Step 10e are −0.15 to +0.16 pp,
    with SDs of 0.25–0.82 pp.
  - At 50% neither the starting point nor the result differs beyond the
    spread.
- **Fault damage left is not smaller on the retrained baseline.**
  - The point estimates are 0.2–0.5 pp more negative than Step 10e's.
  - That follows from a higher LoRA(clustered) reference (+0.35 to +0.38 pp),
    not from lower faulty accuracy.
  - The differences are within the spread.
- **What remains after LoRA:** about 0.4–1.2 pp at 10–20% and 2.4–3.6 pp at 50%,
  measured against LoRA on the retrained clustered base.
- **Adapting the embeddings, as done here, did not measurably help.** It cost
  2.4× the adapter bytes: 12.15% vs 5.08% of the bit-packed model.
  - On faulty bases both placements end at the same accuracy within the spread
    on both test sets.
  - On clean, the selection rule kept the clean model.
  - This holds even though the embeddings hold 67.6% of the faulted cells.
- **Transfer of a retrained-clustered adapter gave no gain beyond the spread**
  for either placement. This is unchanged from Step 10e.

### Run history and provenance

- **Launch:** one detached job (`nohup caffeinate -i`, own session, PID file,
  stop on first failure), from 18:36:55 to 20:46:04 UTC on 2026-10-29: 2 h 09
  min, against the 2.1 h estimate.
  - Linear runs took 135–162 s (mean 144 s).
  - Linear + emb runs took 142–164 s (mean 151 s).
  - The 54 transfers took the rest.
- **Outcome:** no failures, restarts, or reruns. Every run's `verification.json`
  passed.
- **Re-verification:** the analysis re-verified all 48 runs and recomputed every
  table from saved files.
- **Accepted source change:** `src/fault_lora/training/tinybert_recovery.py`
  gained dispatch-only hooks (recorded config class, adapter attachment,
  retrained sources) in `3ce0e5a`, before the matrix started. That change is in
  `configs/accepted_source_changes.json`. No hash-recorded file changed during
  the matrix.
  - Existing Step 10e runs and the Step 12b sweep still re-verify.
  - Linear clean runs reproduce Step 10e exactly.

### Commands and files

```zsh
/usr/bin/python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup caffeinate -i ./run_step12c.sh > results/step12c_matrix.log 2>&1 < /dev/null &   # 48 runs + 54 transfers
# run_step12c.sh calls:
.venv/bin/python scripts/run_tinybert_retrained_recovery_matrix.py --config configs/tinybert_sst2_lora12c_matrix.json
.venv/bin/python scripts/analyze_tinybert_retrained_lora_controls.py --config configs/tinybert_sst2_lora12c_controls.json
```

- `src/fault_lora/training/tinybert_retrained_recovery.py`: retrained-base
  source checks, the run config with `adapter_placement`, run ids, and the
  matrix runner with transfers.
- `src/fault_lora/evaluation/tinybert_retrained_lora_controls.py`: the analysis,
  tables, figure, and verification. It reads saved runs only.
- `tests/test_tinybert_retrained_recovery.py`: three offline checks.
  - Configs and run ids.
  - Both placements trained, verified, reloaded, and transferred on a tiny
    retrained chain.
  - The analysis definitions, placement pairing, and design checks.

| Artifact | Purpose |
| --- | --- |
| `results/tinybert-sst2-lora12c-matrix/` | Matrix config, plan, status, `summary.json`/`.csv`, `transfers.json`, manifest. |
| `results/tinybert-sst2-lora12c-{linear,linear-emb}-{base}-{pattern}-r4-train{seed}/` | 48 runs: config, adapter layout, history, metrics, checkpoints, verification. |
| `results/tinybert-sst2-lora12c-controls/analysis.json`, `conditions.csv` | All tables above, with per-run values and paired differences. |
| `…/retrained_lora_controls.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `…/verification.json`, `inputs_sha256.json`, `source_sha256.json` | Re-verification, input hashes, and source hashes. |
| `results/step12c_matrix.log` | The detached job's log. |

The full offline suite passes **135 tests**: 132 at `d2f7c37`, plus the three
Step 12c checks.

### Limitations

- **Scale:**
  - 3 patterns per rate, 2 training seeds on faulty bases, and 3 on controls.
    SDs mix pattern and seed variation.
  - One Step 12a retraining seed.
- **Small test sets:** most placement differences are at or below the one-run
  sampling SD and cannot be resolved with this design.
- **One embedding-adapter initialization and recipe:** the embedding adapters
  were not tuned (initialization, learning rate, or rank). The recipe was fixed
  by the request to keep Step 10e's unchanged.
- **Cause of the early training disruption:** not investigated.
- **Fault model and reliable memory:** as in Step 12b. Adapters are assumed
  stored in reliable memory, with no faults in the adapters.

## Hardware-derived fault rate (Step 13a)

**Purpose:** turn an on-chip memory budget into a cell fault probability. The
question is how many cells the clustered weights need, how many levels per cell
the budget forces, and what fault probability that number of levels implies
for a given device.

This step is analytic. It trains nothing, samples no faults, and reruns no
experiment. It reads only the saved encodings: their weight count and how often
each physical level is used.

### Assumptions, in plain language

- **Megabytes:** 1 MB = 2^20 bytes = 8,388,608 bits (or one-bit cells).
- **Storage need:** each weight stores a cluster index of ceil(log2 k) bits
  (4 bits for k = 16).
  - Codebooks are reported separately and assumed stored reliably elsewhere.
  - Indices are packed back to back into cells of b bits (L = 2^b levels).
  - Cells needed = ceil(N × index bits / b).
- **Two meanings of the budget** (both always printed):
  - **`slc-area`** (default): the budget is the area of budget_mb × 8 × 2^20
    one-bit cells, and a multi-level cell takes the same area. Packing more bits
    per cell therefore stretches the budget.
  - **`capacity`**: the budget is a number of stored bits, at whatever density.
    Here the number of levels per cell does not change whether the model fits.
- **Device model:**
  - The L levels are evenly spaced across one fixed read window, the same
    window for every b. So spacing Δ = window / (L − 1).
  - Each level reads as a Gaussian with the same σ, given as
    **`sigma_over_window`** (σ divided by the full window).
  - Thresholds sit halfway between neighbors. Each existing neighbor is
    therefore read with probability Q(Δ / 2σ). Interior levels have two
    neighbors; edge levels have one.
  - Jumps of two or more levels are left out of the fault probability. Their
    probability Q(3Δ / 2σ) per direction is reported.
- **`--level0-safe`:** level 0 is never misread. Level 1 can still be misread
  as level 0.
- **Level use:**
  - "Occupancy" weights each level by how often it occurs in the saved
    encoding. The bit stream is the tensors in sorted name order, row-major,
    with index bits most significant first, cut into b-bit cells; a cell's
    bits are read as a binary number.
  - For b = 4 this is exactly the per-level histogram.
  - "Uniform" weights all levels equally.
- **Runnable now:** only b = 4, one 16-level cell per 4-bit index, matches the
  current simulator. b = 1–3 need several cells per index, or cells that
  straddle two indices. They are reported, but need a multi-cell simulator that
  does not exist yet.
- **Not modeled:** faults are independent and static. Retention drift,
  temperature, write errors, and sensing-circuit area are not modeled.

### Where the device numbers come from

The source is Donato et al., DAC 2018 (the
[author-hosted PDF](https://www.eecs.tufts.edu/~mdonato/assets/papers/dac2018-envm.pdf),
SHA-256 `2a47c961…0a5a13`, read on 2026-11-02).

| Item | Status | Where in the paper |
| --- | --- | --- |
| Each level's read distribution is Gaussian | **From the paper** | Section 2.2, page 2 (Figure 1 measurements) |
| A fault is a read into an adjacent level, set by reference thresholds. A programmed level fails into either tail; the initial level into one. | **From the paper** | Section 3.1, page 3, Eqs. 1–2 and Figure 3 |
| Multi-level jumps are negligible | **From the paper** (and checked here) | Section 3.1, page 3 |
| 2 to 16 levels per cell are reasonable | **From the paper** | Section 2.2, page 2 |
| An MLC cell is the same size as an SLC cell (8 F² for CTT), which is the basis of `slc-area` | **From the paper** | Table 1, page 2 (NVSim, 2 MB, 22 nm) |
| The initial state can be separated from the other levels to protect it, which is the basis of `--level0-safe` | **From the paper** | Sections 3.1 and 4.3.1, pages 3–4 |
| Value of σ / window | **Not in the paper. Required input; swept 0.005–0.05.** | — |
| Evenly spaced levels with the same σ, a fixed window for all b, midpoint thresholds | **Assumed** | The paper uses a wider σ for the initial state and a separately tunable gap Δ_init (Sections 2.2 and 3.1) |
| Per-level error probabilities | **Not in the paper** | No table or text value |

**What the paper gives as numbers.** No σ, read window, threshold, or per-level
error probability is printed in its text or tables.

- Figure 1 (page 2) plots five measured CTT levels at V_DD = 0.8 V, roughly
  18–116 µA, with 2σ bands. σ could only be read off the plot, and the
  normalization of its pdf panel is not stated. **This step does not use it.**
- The 3- to 16-level distributions came from SPICE Monte Carlo
  (Section 2.2, Figure 2), and their parameters are not given.

So `sigma_over_window` is a required input. Without it, the script reports the
sensitivity table below.

### Results: storage and where the budget binds

N comes from the saved encodings, which are recorded with their SHA-256 hashes
and fingerprints:

- **ResNet-18:** the Step 11a `codebook-bnstats` encoding.
- **TinyBERT:** the Step 12a monotone `linemb-codebook` (Condition B) and
  `lin-codebook` (Linear-only) encodings.

Every tensor has k = 16 and an identity index-to-level mapping. Codebook
retraining keeps the indices, so level use is the same as in the Step 4 and
Step 10 clustered encodings.

**Minimum budget at which b bits per cell fit** (MB = 2^20 bytes):

| Model | N | Index MB (4 bits) | Codebooks | b = 1 | b = 2 | b = 3 | b = 4 (simulator) | `capacity`, any b |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 11,172,032 | 5.327 | 1,344 B | 5.327 | 2.664 | 1.776 | 1.332 | 5.327 |
| TinyBERT Condition B | 14,333,904 | 6.835 | 1,856 B | 6.835 | 3.417 | 2.278 | 1.709 | 6.835 |
| TinyBERT Linear-only | 4,650,672 | 2.218 | 1,664 B | 2.218 | 1.109 | 0.739 | 0.554 | 2.218 |
| Custom 7B | 7,000,000,000 | 3,337.86 | — | 3,337.86 | 1,668.93 | 1,112.62 | 834.47 | 3,337.86 |

The b = 1–4 columns are under the `slc-area` meaning.

**Cells needed:**

| Model | b = 1 | b = 2 | b = 3 | b = 4 |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 | 44,688,128 | 22,344,064 | 14,896,043 | 11,172,032 |
| TinyBERT Condition B | 57,335,616 | 28,667,808 | 19,111,872 | 14,333,904 |

**Fit at the requested budgets** (`slc-area` / `capacity`, headroom = budget ÷
used):

| Budget | ResNet-18 | TinyBERT Condition B | TinyBERT Linear-only | Custom 7B |
| ---: | --- | --- | --- | --- |
| 8 MB | all b fit; b = 1 has 1.50× headroom | all b fit; b = 1 has 1.17× headroom | all b fit; b = 1 has 3.61× headroom | nothing fits |
| 32 MB | all fit; b = 1 has 6.0× headroom | all fit; b = 1 has 4.7× headroom | all fit; b = 1 has 14.4× headroom | nothing fits |
| **128 MB** | **all fit; b = 1 has 24.0×, b = 4 has 96.1× headroom** | **all fit; b = 1 has 18.7×, b = 4 has 74.9× headroom** | all fit; b = 1 has 57.7× headroom | nothing fits (b = 4 has 0.15×) |
| 512 MB | all fit; b = 1 has 96× headroom | all fit; b = 1 has 75× headroom | all fit | nothing fits (b = 4 has 0.61×) |
| 4096 MB | all fit | all fit | all fit | all b fit; b = 1 has 1.23× headroom |

- **Our models:** the budget binds below 5.3 MB (ResNet-18) and 6.8 MB (TinyBERT
  Condition B). Under `slc-area`, 16-level cells become the only option between
  1.71 and 2.28 MB for TinyBERT Condition B, and between 1.33 and 1.78 MB for
  ResNet-18. Below those ranges nothing fits.
- **The paper's reference capacity:** Donato et al. use 2 MB as "representative
  of on-chip storage capabilities in modern SoCs using SRAM" (Section 2.3). There,
  TinyBERT Condition B needs b = 4 and ResNet-18 needs b = 3.
- **Custom 7B:** at 4-bit indices, 16-level cells fit from 834 MB and one-bit
  cells from 3,338 MB.

### Results: fault probability for the b = 4 (current simulator) configuration

These probabilities do not depend on the budget. They depend only on
σ / window. Spacing is Δ = window / 15.

| σ / window | Δ / 2σ | Edge level (0 or 15) | Interior level (1–14) | Average, ResNet-18 occupancy | Average, TinyBERT Condition B | Average, Linear-only | Average, uniform | Two-level jumps, ResNet-18 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 6.67 | 1.3e-11 | 2.6e-11 | 2.6e-11 | 2.6e-11 | 2.6e-11 | 2.5e-11 | 5e-89 |
| 0.006 | 5.56 | 1.4e-8 | 2.8e-8 | 2.8e-8 | 2.8e-8 | 2.8e-8 | 2.6e-8 | 2e-62 |
| 0.007 | 4.76 | 9.6e-7 | 1.9e-6 | 1.9e-6 | 1.9e-6 | 1.9e-6 | 1.8e-6 | 3e-46 |
| 0.008 | 4.17 | 1.6e-5 | 3.1e-5 | 3.1e-5 | 3.1e-5 | 3.1e-5 | 2.9e-5 | 7e-36 |
| 0.009 | 3.70 | 1.1e-4 | 2.1e-4 | 2.1e-4 | 2.1e-4 | 2.1e-4 | 2.0e-4 | 1e-28 |
| 0.010 | 3.33 | 4.3e-4 | 8.6e-4 | 8.6e-4 | 8.6e-4 | 8.6e-4 | 8.0e-4 | 2e-23 |
| 0.0125 | 2.67 | 3.8e-3 | 7.7e-3 | 7.6e-3 | 7.6e-3 | 7.6e-3 | 7.2e-3 | 1e-15 |
| 0.015 | 2.22 | 1.3e-2 | 2.6e-2 | 2.6e-2 | 2.6e-2 | 2.6e-2 | 2.5e-2 | 3e-11 |
| 0.020 | 1.67 | 4.8e-2 | 9.6e-2 | 9.5e-2 | 9.5e-2 | 9.5e-2 | 9.0e-2 | 6e-7 |
| 0.030 | 1.11 | 0.133 | 0.267 | 0.266 | 0.266 | 0.266 | 0.250 | 8e-4 |
| 0.040 | 0.83 | 0.202 | 0.405 | 0.404 | 0.404 | 0.404 | 0.379 | 1.2e-2 |
| 0.050 | 0.67 | 0.252 | 0.505 | 0.504 | 0.504 | 0.504 | 0.473 | 4.5e-2 |

- **Interior and edge levels:** every interior level has the same probability,
  split evenly between up and down. Edge levels have half of it.
- **Occupancy against uniform:** the three encodings put only 0.1–0.3% of cells
  on each edge level (level 0: 0.25%, 0.21%, and 0.18%). So the
  occupancy-weighted average is almost exactly the interior value. It is about
  6% above the uniform average, which counts two of the 16 levels as edges.
- **`--level0-safe` changes almost nothing here.** It removes the fault
  probability of the 0.2% of cells on level 0, lowering the average by under
  0.3% relative. With our sorted codebooks, level 0 is the most negative
  cluster, not the most frequent one.
- **Two-level jumps** are negligible up to σ / window ≈ 0.02. At 0.03–0.05 they
  reach 0.08–4.5%, and the adjacent-only model stops being accurate.

**σ / window that gives the fault rates already simulated** (b = 4, ResNet-18
occupancy; uniform in brackets):

| Average cell fault probability | 0.1% | 1% | 5% | 10% | 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| σ / window | 0.0101 [0.0102] | 0.0129 [0.0131] | 0.0170 [0.0173] | 0.0203 [0.0207] | 0.0260 [0.0268] |

Both TinyBERT encodings give the same values to four decimals. The whole range
our sweeps covered, 0.1–20%, corresponds to σ between about 1.0% and 2.6% of
the read window. In that band the fault rate changes by two orders of magnitude.

**Fewer levels per cell** (average fault probability, uniform; ResNet-18
occupancy within 11% of it):

| σ / window | b = 1 | b = 2 | b = 3 | b = 4 |
| ---: | ---: | ---: | ---: | ---: |
| 0.01 | < 1e-300 | 1.7e-62 | 8.0e-13 | 8.0e-4 |
| 0.02 | 3e-138 | 5.9e-17 | 3.1e-4 | 9.0e-2 |
| 0.03 | 1e-62 | 2.1e-8 | 1.5e-2 | 0.25 |
| 0.05 | 8e-24 | 6.4e-4 | 0.13 | 0.47 |

**Interpretation, limited to this model:**

- **At 128 MB the budget does not bind for either model.** ResNet-18 and
  TinyBERT Condition B fit as one-bit cells with 24× and 18.7× headroom under
  either meaning. With the fewest levels that fit, the predicted fault
  probability is negligible (below 1e-23 for every σ / window ≤ 0.05).
- **A nonzero fault rate at 128 MB therefore needs a different premise.** Either
  16-level cells are chosen anyway (to save area or energy), or most of the
  128 MB is used for something else.
- **The b = 4 fault rate is set entirely by σ / window, which we do not have.**

### Decisions needed

1. **The device parameter (from the hardware team).** We need σ / window for
   16-level cells, or a per-level table of up and down read-error
   probabilities. The script accepts either (`--sigma-over-window`, or
   `--level-error-table` with a named source). Also wanted:
   - whether the read window stays fixed as levels are added;
   - whether the initial state has a wider σ or a larger gap;
   - whether thresholds sit at midpoints.
2. **What the 128 MB means:**
   - all of it for weights, or a share;
   - `slc-area` or `capacity`;
   - whether to fix b = 4 regardless of fit (the only configuration the
     simulator runs).
   At 128 MB the budget alone selects one-bit cells.
3. **Level 0 protection:** Donato et al. put the most frequent cluster on the
   protected initial level (Table 3). Ours puts the most negative cluster there
   (0.2% of cells). Protecting the most frequent cluster (13–16% of cells)
   would need a new cluster-to-level mapping, which is a Part B decision.
4. **Multi-cell configurations:** b = 1–3 need a simulator, and a choice of
   bit-to-level code (natural binary, as assumed here, or Gray).

### Commands and files

```zsh
.venv/bin/python scripts/estimate_fault_rate.py --budget-mb 128 --model resnet18
.venv/bin/python scripts/estimate_fault_rate.py --budget-mb 128 --model tinybert-linear-emb
.venv/bin/python scripts/estimate_fault_rate.py --budget-mb 128 --model tinybert-linear
.venv/bin/python scripts/estimate_fault_rate.py --budget-mb 128 --model custom --num-weights 7000000000
# options: --sigma-over-window 0.013  --level0-safe  --budget-meaning capacity  --clusters 16
#          --level-error-table table.json  --run-id <new id>
```

- **What one command produces:** each command writes
  `results/fault-rate-estimate-<model>-<budget>mb/`. Its reports cover the
  given budget plus 8, 32, 128, 512, and 4096 MB, under both meanings.
  - Without `--sigma-over-window`, the fault tables are a sweep over σ / window
    from 0.005 to 0.05.
  - An existing run id is never overwritten.
- `src/fault_lora/memory/fault_rate_estimate.py`: the model, the occupancy, the
  report, and the CLI. It is a new file; no hash-recorded file changed.
- `scripts/estimate_fault_rate.py` and `configs/fault_rate_estimate.json` (the
  defaults, the budgets, the σ grid, and the encoding paths).
- `tests/test_fault_rate_estimate.py`: six offline checks.
  - Q-function values.
  - Spacing, edges, two-level jumps, and `--level0-safe`.
  - The explicit-table validation.
  - Cell counts, fit, and headroom under both meanings, including padding.
  - Bit-stream occupancy and the σ inversion.
  - A budget change alters only the budget-dependent part of the report.

| Artifact | Purpose |
| --- | --- |
| `…/report.json` | Inputs (CLI, config, resolved settings, source hashes), budget-independent results, then one block per budget. |
| `…/budgets.csv` | Fit and headroom per budget, meaning, and b. |
| `…/fault_probabilities.csv` | Per-level down/up/fault/two-level probabilities and occupancy, then the averages. |
| `…/report.txt` | The terminal tables. |

The full offline suite passes **141 tests**: 135 at `c1e0d57`, plus the six
Step 13a checks.

### Limitations

- **The device number is missing.** All fault probabilities are conditional on
  σ / window.
- **Simplified device model:** one σ for all levels, evenly spaced levels, and
  midpoint thresholds. It is not calibrated against any measured device.
- **Area:** `slc-area` treats an MLC cell as the same area as an SLC cell and
  ignores sense-amplifier and periphery area. In Donato et al. Table 1, the
  2 MB CTT-MLC array is 0.38 mm² against 0.81 mm² for CTT-SLC, not 4× smaller.
- **Encoding storage:** codebooks, mappings, biases, and normalization state are
  excluded from the budget and assumed reliable.

## Step 13b: level-dependent faults and level-0 protection (ResNet-18, evaluation only)

**Purpose:** replace the uniform fault rate with the per-level read errors of the
Step 13a device model, and test the mentor's suggestion to protect level 0.

**Key question:** if the most common cluster is stored on a fault-free level 0,
does the damage go down compared with the current sorted mapping, and by how
much?

**Scope:** evaluation only. Weights are not trained and no LoRA is used. The
only repair measured is BatchNorm recalibration (the Step 9b method,
unchanged).

![Realized cell fault rate, test accuracy with no repair, and test accuracy after BatchNorm recalibration versus sigma over window, for the sorted mapping, sorted with level 0 protected, and most frequent cluster on protected level 0.](docs/figures/resnet18-cifar10-step13b-level-faults.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step13b-level-faults.pdf).

### Method

- **Level-dependent simulator** (new sibling module
  `src/fault_lora/memory/level_faults.py`; pattern kind
  `static_level_dependent_adjacent_levels_v1`).
  - **Probabilities:** each 16-level cell is read one level down with
    probability p_down[level] and one level up with p_up[level]. Both come from
    the Step 13a Gaussian model: Q(Δ / 2σ) per existing neighbor, Δ =
    window / 15. Level 0 is optionally fault-free.
  - **One random draw per cell:** u < p_down means down; p_down ≤ u <
    p_down + p_up means up.
  - **Pairing:** with the same seed, every condition sees the same random number
    at each cell position. The level-0-protected pattern is therefore exactly
    the unprotected one minus its level-0 cells.
  - **Storage and decoding:** patterns use the existing sparse layout
    (positions, before levels, after levels). They are applied through the
    existing `decode_state` / `decode_layer`.
- **Two cluster-to-level mappings** on the Step 11a `codebook-bnstats` encoding.
  These are design-time choices. Indices and codebook values are unchanged;
  only `index_to_level` / `level_to_index` differ.
  - **`sorted`** (current): the identity mapping. Level 0 is the most negative
    cluster.
  - **`frequent-at-0`:** per tensor, the most frequently used cluster goes on
    level 0, and the other 15 go in sorted order on levels 1–15.
  - **Decoding check:** the fault-free model decodes identically under both
    mappings (every state tensor compared exactly).
  - **Reference reproduction:** the fault-free accuracy reproduces the Step 11b
    record exactly. The fault-free BatchNorm recalibration reproduces Step 11c
    exactly (0 differences on both splits).
- **Conditions, declared before running:**
  - σ / window ∈ {0.013, 0.020, 0.026}. These give about 1%, 10%, and 20%
    faults under the sorted mapping (Step 13a inversion).
  - Three conditions: `sorted`, `sorted` + level 0 protected, and
    `frequent-at-0` + level 0 protected.
  - Pattern seeds 1300–1304.
  - That makes 45 patterns, plus the fault-free reference. Each was measured
    with no repair and after BatchNorm recalibration (5,000 unlabeled training
    images, seed 42).
- **Audit of every pattern** (Step 6 style), all of which passed:
  - seeded regeneration is identical;
  - the saved file round-trips;
  - the existing independent decoding oracle (`inspect_transitions`) matches
    the applied state. That confirms only ±1 transitions, edges moving inward,
    and every unselected weight and reliable tensor unchanged.
  - a protected level 0 never faults;
  - no zero-probability transition occurs;
  - the realized per-level, per-direction counts match the requested
    probabilities: |z| ≤ 5 was required, and the largest observed over all 45
    patterns × 32 cells was 2.92;
  - the pattern is rejected by the other mapping's encoding (fingerprint
    binding).

### Mapping report: share of cells on level 0, and the level 1 → 0 jump

Across the 21 tensors (cell-weighted), level 0 holds **0.25%** of cells under
`sorted` and **13.1%** under `frequent-at-0` (12.1–33.2% per tensor).

- **Where the most frequent cluster sits:** always sorted index 6, 7, or 8, the
  near-zero weights.
- **What level 1 becomes:** under `frequent-at-0`, level 1 is the most negative
  cluster (0.25% of cells). A fault from level 1 down to level 0 now decodes to
  the frequent cluster's value.
- **The size of that jump:** median **11.1×** the sorted mapping's median
  neighbor gap (range 6.8–17.6×).

| Tensor | Cells | Frequent index | Level-0 share, sorted | Level-0 share, frequent-at-0 | Level 1→0 jump (frequent-at-0) | Sorted median neighbor gap | Jump ÷ gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv1.weight` | 9,408 | 6 | 0.50% | 33.2% | 0.6021 | 0.0750 | 8.0× |
| `fc.weight` | 5,120 | 7 | 0.80% | 13.2% | 0.1343 | 0.0199 | 6.8× |
| `layer1.0.conv1.weight` | 36,864 | 8 | 0.11% | 28.2% | 0.4939 | 0.0401 | 12.3× |
| `layer1.0.conv2.weight` | 36,864 | 8 | 0.04% | 15.7% | 0.3260 | 0.0185 | 17.6× |
| `layer1.1.conv1.weight` | 36,864 | 7 | 0.09% | 18.8% | 0.4159 | 0.0383 | 10.8× |
| `layer1.1.conv2.weight` | 36,864 | 8 | 0.15% | 15.5% | 0.2494 | 0.0207 | 12.1× |
| `layer2.0.conv1.weight` | 73,728 | 8 | 0.27% | 15.2% | 0.1989 | 0.0203 | 9.8× |
| `layer2.0.conv2.weight` | 147,456 | 8 | 0.14% | 16.2% | 0.2055 | 0.0185 | 11.1× |
| `layer2.0.downsample.0.weight` | 8,192 | 7 | 0.31% | 19.7% | 0.4596 | 0.0433 | 10.6× |
| `layer2.1.conv1.weight` | 147,456 | 7 | 0.11% | 16.1% | 0.2076 | 0.0178 | 11.7× |
| `layer2.1.conv2.weight` | 147,456 | 7 | 0.14% | 13.8% | 0.1528 | 0.0126 | 12.1× |
| `layer3.0.conv1.weight` | 294,912 | 7 | 0.09% | 15.9% | 0.1850 | 0.0163 | 11.3× |
| `layer3.0.conv2.weight` | 589,824 | 7 | 0.10% | 13.8% | 0.1494 | 0.0102 | 14.6× |
| `layer3.0.downsample.0.weight` | 32,768 | 7 | 0.16% | 16.0% | 0.1827 | 0.0174 | 10.5× |
| `layer3.1.conv1.weight` | 589,824 | 7 | 0.11% | 13.6% | 0.1250 | 0.0095 | 13.1× |
| `layer3.1.conv2.weight` | 589,824 | 8 | 0.09% | 14.0% | 0.1198 | 0.0100 | 12.0× |
| `layer4.0.conv1.weight` | 1,179,648 | 7 | 0.25% | 12.3% | 0.0745 | 0.0073 | 10.3× |
| `layer4.0.conv2.weight` | 2,359,296 | 7 | 0.09% | 12.9% | 0.0802 | 0.0074 | 10.8× |
| `layer4.0.downsample.0.weight` | 131,072 | 7 | 0.09% | 14.4% | 0.2003 | 0.0154 | 13.0× |
| `layer4.1.conv1.weight` | 2,359,296 | 7 | 0.32% | 12.1% | 0.0642 | 0.0070 | 9.2× |
| `layer4.1.conv2.weight` | 2,359,296 | 6 | 0.52% | 12.6% | 0.0369 | 0.0049 | 7.5× |

**A second effect of the remap, found in the results:** removing the frequent
cluster from the middle of the sorted order makes its two neighbors adjacent
levels.

- Those neighbors (indices f − 1 and f + 1) are the next most used clusters.
- A fault between them now skips a cluster, so it changes the weight by about
  two codebook gaps instead of one.
- The diagnostic below measures how much this matters.

### Results: accuracy and realized fault rate

Values are mean ± sample SD over 5 pattern seeds. The fault-free reference is
**91.09%** test (91.84% validation) with no repair, and **90.72%** test (90.80%
validation) after recalibration.

**Test split (10,000 images):**

| σ / window | Condition | Realized cell fault rate | No repair | BN recalibrated | BN gain (pp) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.013 | sorted | 1.03% | 90.43 ± 0.53 | 90.50 ± 0.24 | +0.07 ± 0.40 |
| 0.013 | sorted + level 0 protected | 1.03% | 90.46 ± 0.50 | 90.48 ± 0.27 | +0.01 ± 0.38 |
| 0.013 | frequent-at-0 + level 0 protected | 0.90% | 90.20 ± 0.61 | 90.51 ± 0.17 | +0.31 ± 0.46 |
| 0.020 | sorted | 9.54% | 78.10 ± 6.67 | 89.07 ± 0.48 | +10.97 ± 6.36 |
| 0.020 | sorted + level 0 protected | 9.53% | 77.72 ± 7.03 | 89.04 ± 0.47 | +11.31 ± 6.65 |
| 0.020 | frequent-at-0 + level 0 protected | 8.30% | 75.54 ± 5.79 | 88.76 ± 0.45 | +13.22 ± 5.40 |
| 0.026 | sorted | 19.95% | 69.66 ± 8.41 | 87.79 ± 0.35 | +18.13 ± 8.68 |
| 0.026 | sorted + level 0 protected | 19.92% | 70.46 ± 6.60 | 87.81 ± 0.40 | +17.35 ± 6.94 |
| 0.026 | frequent-at-0 + level 0 protected | 17.36% | 56.65 ± 13.23 | 87.00 ± 0.40 | +30.35 ± 13.11 |

**Validation split (5,000 held-out training images):**

| σ / window | sorted: no repair / BN | sorted + level 0 protected | frequent-at-0 + level 0 protected |
| ---: | --- | --- | --- |
| 0.013 | 91.08 ± 0.22 / 90.79 ± 0.12 | 91.12 ± 0.19 / 90.80 ± 0.16 | 90.92 ± 0.55 / 90.78 ± 0.17 |
| 0.020 | 78.13 ± 6.99 / 89.31 ± 0.38 | 77.80 ± 7.48 / 89.38 ± 0.35 | 76.11 ± 5.49 / 88.81 ± 0.31 |
| 0.026 | 70.10 ± 8.86 / 88.07 ± 0.56 | 70.72 ± 7.19 / 88.07 ± 0.36 | 56.68 ± 13.51 / 87.24 ± 0.63 |

Realized rates match the requested averages: the largest deviation is 0.021 pp,
and the SD across seeds is at most 0.01 pp.

**Paired against `sorted`** (same σ and seed; condition minus sorted, in pp;
range in brackets):

| σ / window | Condition | Test, no repair | Test, BN | Validation, no repair | Validation, BN |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.013 | sorted + level 0 protected | +0.04 ± 0.09 [−0.08, +0.17] | −0.02 ± 0.04 [−0.07, +0.02] | +0.04 ± 0.07 | +0.02 ± 0.06 |
| 0.020 | sorted + level 0 protected | −0.37 ± 0.92 [−1.61, +0.40] | −0.03 ± 0.08 [−0.10, +0.10] | −0.32 ± 1.01 | +0.06 ± 0.12 |
| 0.026 | sorted + level 0 protected | +0.80 ± 2.86 [−3.84, +3.38] | +0.02 ± 0.15 [−0.13, +0.21] | +0.62 ± 2.86 | 0.00 ± 0.30 |
| 0.013 | frequent-at-0 + level 0 protected | −0.23 ± 0.25 [−0.65, +0.03] | +0.01 ± 0.13 [−0.19, +0.16] | −0.16 ± 0.44 [−0.82, +0.18] | −0.00 ± 0.15 [−0.18, +0.14] |
| 0.020 | frequent-at-0 + level 0 protected | −2.55 ± 4.15 [−9.67, +0.61] | **−0.31 ± 0.16 [−0.48, −0.12]** | −2.02 ± 3.79 [−8.38, +0.40] | **−0.50 ± 0.12 [−0.64, −0.34]** |
| 0.026 | frequent-at-0 + level 0 protected | **−13.01 ± 6.19 [−17.73, −2.33]** | **−0.79 ± 0.58 [−1.82, −0.45]** | **−13.41 ± 6.05 [−18.22, −3.34]** | **−0.83 ± 0.46 [−1.54, −0.38]** |

Bold marks differences whose range excludes zero: all 5 seeds have the same
sign.

### Diagnostic: decoded weight error of the saved patterns

This reads the saved patterns only (new run
`resnet18-cifar10-level-faults-seed1300-weight-errors`). For each fault, Δw is
the decoded weight change, in units of that tensor's median sorted neighbor
gap. Values are means over 5 seeds.

| σ / window | Condition | Mean \|Δw\| per fault (gaps) | Faults landing ≥ 2 clusters away | Mean Δw² per cell (gaps²) | Total ΣΔw² (raw) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.013 | sorted | 0.919 | 0% | 0.0121 | 10.3 |
| 0.013 | sorted + level 0 protected | 0.916 | 0% | 0.0119 | 10.2 |
| 0.013 | frequent-at-0 + level 0 protected | 1.066 | 14.6% | 0.0145 | 12.3 |
| 0.020 | sorted | 0.918 | 0% | 0.1107 | 94.2 |
| 0.020 | sorted + level 0 protected | 0.915 | 0% | 0.1093 | 92.9 |
| 0.020 | frequent-at-0 + level 0 protected | 1.063 | 14.5% | 0.1325 | 112.5 |
| 0.026 | sorted | 0.918 | 0% | 0.2318 | 197.9 |
| 0.026 | sorted + level 0 protected | 0.915 | 0% | 0.2288 | 194.9 |
| 0.026 | frequent-at-0 + level 0 protected | 1.063 | 14.5% | 0.2773 | 236.8 |

- **Where the long jumps come from:** at σ / window = 0.026, `frequent-at-0`
  faults are 85.5% one-cluster, 14.35% two-cluster (between f − 1 and f + 1),
  and 0.15% six-to-eight-cluster (level 1 → 0).
- **Net effect:** the remap removes 13% of faults but raises the total squared
  weight error by about 20% at every σ.

**Interpretation, limited to these measurements:**

- **Protecting level 0 under the sorted mapping does nothing measurable.** It
  protects 0.25% of cells and cuts the fault rate by 0.03 pp. No-repair
  accuracy moves by up to ±3.8 pp per seed, but in both directions (mean
  +0.80 ± 2.86 at 0.026). BN-recalibrated accuracy moves by at most 0.46 pp.
  - That spread is the no-repair noise floor at 10–20% faults: patterns that
    differ in only 2,777–2,857 of 11.2M cells changed accuracy by several pp.
- **Putting the most common cluster on a protected level 0 increases damage**,
  even though it has 13% fewer faults (17.4% vs 20.0% at 0.026; 8.3% vs 9.5% at
  0.020).
  - At 0.026 it costs **−13.0 pp** with no repair and **−0.8 pp** after
    recalibration on the test split, against sorted. All 5 seeds are worse on
    both splits.
  - At 0.020 it costs −0.3 pp (test) and −0.5 pp (validation) after
    recalibration, again on all 5 seeds. The no-repair result is mixed.
  - At 0.013 no difference exceeds the spread.
- **The diagnostic shows why:**
  - 14.5% of the remaining faults now skip a cluster, between the frequent
    cluster's two most used neighbors.
  - A few level 1 → 0 reads jump 6–8 clusters.
  - Total squared weight error rises by about 20%.
- **BatchNorm recalibration recovers most of the no-repair damage under every
  mapping:** to within 1.6–3.7 pp of the fault-free BN reference at 10–20%. It
  also shrinks the mapping difference from −13 pp to −0.8 pp.
- **Caveats on scope:** this mapping, in these conditions, makes protecting
  level 0 harmful. It does not rule out a protected level 0 combined with an
  ordering that keeps neighbors one gap apart, such as Donato et al.'s
  minimum-distance mappings (Table 3). That was not tested.

### Commands and files

```zsh
/usr/bin/python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup caffeinate -i ./run_step13b.sh > results/step13b_level_faults.log 2>&1 < /dev/null &
# run_step13b.sh calls:
.venv/bin/python scripts/run_level_fault_sweep.py --config configs/resnet18_cifar10_level_faults.json
.venv/bin/python scripts/analyze_level_fault_errors.py   # weight-error diagnostic, reads saved patterns only
```

- **Run history:** one detached job, 17:10:58–17:21:58 UTC on 2026-11-02 (621 s
  on MPS: about 13 s per condition including the audit). No failures or
  reruns.
  - Verification passed: all 45 records, re-hashed and re-summarized patterns,
    45 audits, identical fault-free decoding under both mappings, a recomputed
    aggregate, CSV equal to JSON, 62 input artifacts, and unchanged source.
  - No hash-recorded file was edited; all code is in new files.
- `src/fault_lora/memory/level_faults.py`: Gaussian per-level probabilities,
  pattern generation, validation and per-level counts, apply, z-scores, and the
  two mappings with the mapping report.
- `src/fault_lora/evaluation/level_fault_sweep.py`: verified Step 11b sources,
  the fault-free reproduction checks, the per-pattern audit, no-repair and
  BatchNorm-recalibration measurements, aggregation with pairing, the figure,
  and verification.
- `src/fault_lora/evaluation/level_fault_errors.py`: the weight-error
  diagnostic.
- `tests/test_level_faults.py`: eight offline checks.
  - The probabilities match Step 13a.
  - Patterns are adjacent-only, seeded, and match per-level rates; level 0 is
    protected; protected patterns nest inside unprotected ones.
  - Tampered and mismatched patterns are rejected.
  - Mapping decode equality, fingerprint rebinding, and the level 1 → 0 value.
  - An end-to-end tiny sweep with audit, verification, and pairing.
  - The audit rejects altered copies and wrong states.
  - Invalid configurations are rejected.
  - The diagnostic's cluster distances.

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-level-faults-seed1300/measurements.json`, `.csv`, `conditions/` | Every pattern's counts and accuracy on both splits, with no repair and with BN recalibration. |
| `…/aggregate.json` | Per σ × condition statistics and paired differences against `sorted`. |
| `…/reference.json` | Fault-free reference and its Step 11b / 11c reproduction. |
| `…/mapping_report.json`, `.csv` | The per-tensor table above. |
| `…/probabilities.json` | Per-level down/up probabilities for every σ and condition. |
| `…/audit/*.json` | Per-pattern audit, including the per-level z-scores. |
| `…/level_faults.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `…/verification.json`, `manifest.json` | Checks and input hashes. |
| `checkpoints/resnet18-cifar10-level-faults-seed1300/` | Both mapped encodings, 45 patterns, and BN statistics (492 MB). |
| `results/resnet18-cifar10-level-faults-seed1300-weight-errors/` | The diagnostic. |

The full offline suite passes **149 tests**: 141 at `3906ec2`, plus the eight
Step 13b checks.

### Limitations and open decisions

- **σ / window is still assumed.** The three values are chosen to reproduce
  1/10/20% faults. They are not device measurements.
  - Step 13a found that a 128 MB budget alone would select one-bit cells. These
    conditions assume 16-level cells are used anyway.
- **One alternative mapping.** Minimum-distance orderings that protect the
  frequent cluster without separating its neighbors were not tested. Whether to
  try them is a decision for you or your mentor.
- **Same σ for every level.** A protected level 0 is modeled as fault-free; the
  levels next to it keep their nominal error rates. A real wider Δ_init would
  also reduce level 1 → 0 reads.
- **Small samples:** 5 seeds per cell of the table. The no-repair SDs are 5–13
  pp at 10–20% faults, so only differences where all seeds share a sign are
  called effects.
- **Scope:** ResNet-18 only. TinyBERT and LoRA are not included (Part B, later
  stages).

## Step 14a: CTT device faults on ResNet-18 (evaluation only)

**Purpose:** rerun the Step 13b design with Akshath's measured CTT device model in place of the
assumed Gaussian σ / window, and recheck the most-frequent-cluster-on-level-0 mapping under that
model.

**Scope:** evaluation only. No LoRA and no weight training; the only repair is BatchNorm
recalibration.

> **Provisional device numbers.** The four device conditions are provisional until Akshath
> confirms them:
>
> - the CTT 16-level rebuild of the 8-level MaxNVM chip: fixed read window, flat programmed σ =
>   1.29 µA, and even spacing below L1;
> - the read-noise values 0.92, 1.29 and 1.76 µA.
>
> The σ / window grid of Steps 13a/13b is kept only as a sensitivity axis.

![Realized cell fault rate, test accuracy with no repair, and test accuracy after BatchNorm recalibration for four CTT conditions and two cluster-to-level mappings.](docs/figures/resnet18-cifar10-step14a-ctt-faults.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step14a-ctt-faults.pdf).

### Preparation: one level-dependent fault path

Branch `device-fault-merge` merges Akshath's `level-dependent-faults` (`d1c39e4`) into
Steps 1–13b. It implements the unification proposed in
[`docs/fault-model-comparison.md`](docs/fault-model-comparison.md).

- **Probabilities:** `device_models.LevelFaultModel` is the one source of per-level
  probabilities.
  - The Step 13a Gaussian is now a device, `gaussian_window`.
  - Level-0 protection (`protect_level0`) is a transform allowed for the Gaussian model only;
    measured devices model L0 physically.
  - `fault_rate_estimate.gaussian_level_errors` and `level_faults.gaussian_level_probabilities`
    are wrappers. They reproduce the saved Step 13b probabilities bit for bit.
- **Sampling:** `faults.generate_device_fault_pattern` is the one sampler, and
  `static_adjacent_physical_levels_device_v1` is the one kind written for new patterns.
  - `level_faults.generate_level_fault_pattern` is a wrapper over it.
  - **All 45 saved Step 13b transitions are reproduced exactly** from the saved probabilities and
    seeds. A test checks one pattern per σ × condition.
- **Validation and decoding:** `faults.summarize_fault_pattern` / `apply_fault_pattern` read the
  uniform, device and legacy Step 13b kinds. The saved Step 13b run re-verifies in full.
- **Audit:** the Step 13b audit is generalized in `evaluation/level_fault_audit.py` and used for
  every new level-dependent pattern.
  - For expected counts below 5 (such as CTT L0, about 10⁻¹² per cell), a count bound replaces the
    z-score.
  - The Step 6 audit stays frozen for uniform patterns.
- **Mapping:** `clustering.with_level_order` + `most_common_at_level0` is the one mapping
  implementation. `level_faults.remap_encoding` wraps it and rebuilds the saved Step 13b
  encodings exactly: same tensors, dtypes and fingerprints.
- **The uniform Step 5–7 path is unchanged.** The Step 5 and Step 7 uniform patterns regenerate
  byte-identically, and all eight Step 6 checks reproduce the original report.
- **Step 13a CLI:** gains `--device` with `--read-noise-ua`, `--l0-gap-ua`, `--sigma-prog-ua` and
  `--sigma-mode`, and prints correctly when results go outside the repository.
- **Accepted source changes:** one set of seven entries, from the old hashes to the final hashes,
  dated 2026-11-24.
  - Four shared files, old versions from `3362f7b`: `faults.py`, `clustering.py`,
    `fault_simulation.py`, `fault_checks.py`.
  - Three Step 13a/13b files the refactor had to change, recorded by the Step 13b run (old
    versions from `0a0db99`): `level_faults.py`, `level_fault_sweep.py`,
    `fault_rate_estimate.py`.
  - With them, the Step 11b, 12b and 13b source records are accepted again.

### Budget table: 64 / 128 / 256 MB, CTT MaxNVM

The budget never binds for these models at 64–256 MB under either meaning. One-bit cells (b = 1)
always fit: they need 44.7M cells for ResNet-18, 18.6M for TinyBERT Linear-only, and 57.3M for
TinyBERT Linear + embeddings, against 537M one-bit cells in 64 MB.

- **At the fewest bits per cell that fit (b = 1)**, the CTT cell fault probability is negligible:
  6.6 × 10⁻¹³ (cell only), 7.7 × 10⁻¹², 4.7 × 10⁻¹¹ and 5.2 × 10⁻¹⁰ (read noise 0.92 / 1.29 /
  1.76 µA).
- **With b = 4 forced** (one 16-level cell per 4-bit index, the configuration the simulator
  runs), the table below applies. The numbers do not depend on the budget, because b = 4 fits at
  64–256 MB.

| Condition | L0 | L1 | L2–L14 | L15 | Mean, ResNet-18 level use | Mean, TinyBERT Linear-only | Mean, TinyBERT Linear + emb | Mean, equal use |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cell only | 6.6e-13 | 0.674% | 1.35% | 0.674% | 1.33% | 1.34% | 1.34% | 1.18% |
| + 0.92 µA read noise | 7.7e-12 | 2.20% | 4.41% | 2.20% | 4.36% | 4.38% | 4.37% | 3.86% |
| + 1.29 µA | 4.7e-11 | 4.01% | 8.02% | 4.01% | 7.94% | 7.97% | 7.96% | 7.02% |
| + 1.76 µA | 5.2e-10 | 7.17% | 14.3% | 7.17% | 14.2% | 14.2% | 14.2% | 12.5% |

- **L1** reads up (to L2) at the listed rate; its read down to L0 is about as rare as L0's own
  faults.
- **Cells needed at b = 1 / 2 / 3 / 4:**
  - ResNet-18: 44,688,128 / 22,344,064 / 14,896,043 / 11,172,032;
  - TinyBERT Linear-only: 18,602,688 / 9,301,344 / 6,200,896 / 4,650,672;
  - TinyBERT Linear + emb: 57,335,616 / 28,667,808 / 19,111,872 / 14,333,904.

Command and output:

```zsh
.venv/bin/python scripts/device_budget_table.py --budget-mb 64 128 256 --model resnet18 tinybert-linear tinybert-linear-emb \
    --read-noise-ua 0 0.92 1.29 1.76 --run-id ctt-budget-table-64-128-256mb
```

The full table (per-level values, both budget meanings) is in
`results/ctt-budget-table-64-128-256mb/summary.{json,csv,md}`.

### Method

- **Conditions, declared before running:** CTT MaxNVM, 16 levels, with read noise 0 (cell only),
  0.92, 1.29 and 1.76 µA. Each is crossed with the `sorted` mapping and the
  most-frequent-cluster-at-level-0 mapping (`frequent-at-0`), with pattern seeds 1400–1404.
  - That makes 40 patterns plus the fault-free reference.
  - Base: the retrained ResNet-18 (Step 11a `codebook-bnstats`) through the verified Step 11b
    chain.
  - No `level0_safe` flag: under CTT, L0 is protected by the measured 50.3 µA L0–L1 gap.
- **Measurements:** each pattern was measured with no repair and after BatchNorm recalibration
  (Step 9b method: 5,000 unlabeled training images, seed 42), on validation (5,000) and test
  (10,000).
- **Reference:** the fault-free reference reproduced the Step 11b record (no repair) and the
  Step 11c record (BN recalibrated) exactly.
- **Audit:** every pattern passed the generalized audit:
  - seeded regeneration and saved round trip;
  - the independent decoding oracle (±1 only, edges inward, unselected and reliable state
    unchanged);
  - no zero-probability transition;
  - per-level rates within sampling error (largest |z| = 2.86);
  - binding to its mapping's encoding.

  No L0 transition occurred in any pattern. Realized rates are within 0.02 pp of the requested
  level-use averages.
- **Weight-error diagnostic:** the Step 13b diagnostic is now computed for every pattern inside
  the run.

### Results

Values are mean ± sample SD over 5 seeds. The fault-free reference is **91.09%** test (91.84%
validation) with no repair, and **90.72%** test (90.80% validation) after BN recalibration.

**Test split (10,000 images):**

| Condition | Mapping | Realized cell fault rate | No repair | BN recalibrated | BN gain (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| cell only | sorted | 1.33% | 90.25 ± 0.38 | 90.35 ± 0.16 | +0.10 ± 0.37 |
| cell only | frequent-at-0 | 1.17% | 89.44 ± 1.39 | 90.26 ± 0.15 | +0.82 ± 1.28 |
| + 0.92 µA | sorted | 4.36% | 87.82 ± 1.72 | 90.06 ± 0.42 | +2.24 ± 1.33 |
| + 0.92 µA | frequent-at-0 | 3.82% | 87.35 ± 1.10 | 89.86 ± 0.34 | +2.51 ± 0.81 |
| + 1.29 µA | sorted | 7.95% | 83.90 ± 1.29 | 89.39 ± 0.45 | +5.49 ± 1.09 |
| + 1.29 µA | frequent-at-0 | 6.96% | 81.55 ± 3.97 | 88.96 ± 0.64 | +7.41 ± 3.52 |
| + 1.76 µA | sorted | 14.21% | 71.14 ± 8.51 | 88.32 ± 0.77 | +17.18 ± 7.86 |
| + 1.76 µA | frequent-at-0 | 12.44% | 72.75 ± 6.96 | 88.14 ± 1.14 | +15.39 ± 5.89 |

**Validation split, no repair / BN recalibrated:**

| Condition | sorted | frequent-at-0 |
| --- | --- | --- |
| cell only | 91.04 ± 0.39 / 90.42 ± 0.15 | 90.26 ± 1.45 / 90.44 ± 0.17 |
| + 0.92 µA | 88.50 ± 1.66 / 90.24 ± 0.33 | 87.68 ± 1.37 / 90.02 ± 0.30 |
| + 1.29 µA | 84.31 ± 0.87 / 89.69 ± 0.39 | 82.21 ± 3.88 / 89.63 ± 0.55 |
| + 1.76 µA | 71.11 ± 8.82 / 88.44 ± 0.81 | 73.12 ± 7.12 / 88.33 ± 1.26 |

**frequent-at-0 minus sorted**, paired by condition and seed, in pp (range in brackets). Bold
marks a range that excludes zero.

| Condition | Test, no repair | Test, BN | Validation, no repair | Validation, BN |
| --- | ---: | ---: | ---: | ---: |
| cell only | −0.81 ± 1.31 [−3.06, +0.20] | −0.09 ± 0.16 [−0.29, +0.09] | −0.78 ± 1.39 [−3.16, +0.22] | +0.02 ± 0.13 [−0.12, +0.22] |
| + 0.92 µA | −0.47 ± 0.84 [−1.54, +0.53] | −0.20 ± 0.24 [−0.57, +0.01] | −0.82 ± 0.71 [−1.56, +0.10] | **−0.22 ± 0.12 [−0.36, −0.04]** |
| + 1.29 µA | −2.35 ± 3.25 [−6.79, +1.03] | −0.43 ± 0.35 [−0.95, +0.02] | −2.10 ± 3.36 [−6.38, +1.24] | −0.06 ± 0.19 [−0.26, +0.24] |
| + 1.76 µA | +1.61 ± 7.66 [−8.16, +9.57] | −0.18 ± 0.68 [−0.81, +0.62] | +2.02 ± 7.88 [−7.54, +10.16] | −0.12 ± 0.61 [−0.92, +0.74] |

**Decoded weight error per cell** (in squared units of the tensor's median sorted neighbor gap):

| | cell only | + 0.92 µA | + 1.29 µA | + 1.76 µA |
| --- | ---: | ---: | ---: | ---: |
| sorted | 0.0142 | 0.0465 | 0.0846 | 0.1511 |
| frequent-at-0 | 0.0172 | 0.0565 | 0.1028 | 0.1835 |

Under `frequent-at-0`, 14.4% of faults land exactly two clusters away and none further; under
`sorted` every fault moves one cluster.

**Interpretation, limited to these measurements:**

- **Under CTT the sorted mapping already has a protected level 0.** The measured L0 gap makes L0
  faults, and L1 → L0 reads, about 10⁻¹² to 10⁻¹⁰ per cell. So `frequent-at-0` no longer creates
  the 6–8-cluster level 1 → 0 jumps seen in Step 13b.
- **The neighbor skip remains.** Removing the frequent cluster from the middle of the order makes
  its two neighbors adjacent, so 14.4% of faults skip a cluster. The mapping has about 12% fewer
  faults but about 21% more squared weight error in every condition.
- **`frequent-at-0` does not improve accuracy under any CTT condition.**
  - 13 of the 16 paired means are negative.
  - Only one comparison has all five seeds sharing a sign: validation after BN at 0.92 µA,
    −0.22 pp.
  - The harm is smaller than in Step 13b (where the Gaussian model also allowed the long level
    1 → 0 jumps). Most differences are within the seed spread.
- **No-repair damage with the sorted mapping** is 0.84 pp (cell only, 1.33% faults), 3.3 pp,
  7.2 pp, and 20.0 pp (14.2% faults).
- **BatchNorm recalibration recovers most of it:** to within 0.4–2.4 pp (sorted) and 0.5–2.6 pp
  (`frequent-at-0`) of the fault-free BN reference.
- **Agreement with Step 13b:** the cell-only condition (1.33% faults) behaves like Step 13b's
  σ / window = 0.013 (1.03% faults). BN-recalibrated accuracy is 90.35 vs 90.50.

### Commands and files

```zsh
/usr/bin/python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup caffeinate -i ./run_step14a.sh > results/step14a_ctt_faults.log 2>&1 < /dev/null &
# run_step14a.sh calls:
.venv/bin/python scripts/run_device_fault_sweep.py --config configs/resnet18_cifar10_ctt_faults.json
.venv/bin/python scripts/estimate_fault_rate.py --model resnet18 --device ctt_maxnvm2019 --read-noise-ua 0.92   # Step 13a CLI with a device
```

- **Run history:** one detached job, ending 16:55:26 UTC on 2026-11-24, 541 s on MPS (about 12 s
  per pattern). No failures or reruns.
  - Verification passed: 40 records, patterns re-hashed and re-summarized, 40 audits, 4 fault
    models reproduced from their specs, identical fault-free decoding under both mappings, a
    recomputed aggregate, CSV equal to JSON, 62 input artifacts, and unchanged source.
- **New code:**
  - `src/fault_lora/evaluation/device_fault_sweep.py` (the runner);
  - `src/fault_lora/evaluation/level_fault_audit.py` (the generalized audit);
  - `src/fault_lora/memory/device_budget.py` and `scripts/device_budget_table.py` (the budget
    table);
  - `scripts/run_device_fault_sweep.py` and `configs/resnet18_cifar10_ctt_faults.json`.
- **Changed code:** the seven files listed under Preparation; `device_models.py` gains
  `gaussian_window`, `protect_level0`, and their `device_model` options.
- **Tests:** `tests/test_device_fault_sweep.py` (2) and additions to `tests/test_level_faults.py`
  (4) and `tests/test_fault_rate_estimate.py` (3).
  - The Gaussian model and the level-0 transform.
  - The legacy kind through the shared validator.
  - The CTT audit.
  - The saved Step 13b encodings and transitions reproduced (needs the local artifacts).
  - The 13a `--device` path and the print fix.
  - The budget table.
  - An end-to-end tiny CTT sweep with verification.

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-ctt-faults-seed1400/measurements.json`, `.csv`, `conditions/` | Every pattern's counts, weight error, and accuracy on both splits, with no repair and with BN recalibration. |
| `…/aggregate.json` | Per condition × mapping statistics and paired differences against `sorted`. |
| `…/fault_models.json` | The four `LevelFaultModel`s (per-level probabilities, chip parameters). |
| `…/reference.json`, `mapping_report.json`, `audit/*.json` | Fault-free reference, per-tensor mapping table, per-pattern audits. |
| `…/device_faults.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `…/verification.json`, `manifest.json` | Checks and input hashes. |
| `checkpoints/resnet18-cifar10-ctt-faults-seed1400/` | Both mapped encodings, 40 patterns, and BN statistics (303 MB). |

The full offline suite passes **170 tests**: 161 after the merge, plus nine new checks.

### Limitations

- **Provisional device numbers:** the 16-level CTT rebuild and the read-noise values await
  Akshath's sign-off.
- **Cell model only:** the chip data describe the cell; the read circuit enters only as the added
  read noise. No temperature, drift, or write errors.
- **b = 4 (16-level cells) is an assumption.** At 64–256 MB the budget alone would pick one-bit
  cells, with negligible faults (6.6 × 10⁻¹³ to 5.2 × 10⁻¹⁰ per cell). 16-level cells are chosen
  for density and area, not because capacity requires them.
- **One older record still refuses re-verification.** The Step 8 pilot run
  `resnet18-cifar10-lora-r4-p001-seed52-train42` recorded a `training/recovery.py` hash
  (`784fbef0…`) that no accepted-change entry covers. It predates this work and is left as is.
- **Small samples:** 5 seeds per entry. No-repair SDs reach 7–9 pp at 14% faults.
- **Scope:** ResNet-18 only. No TinyBERT, no LoRA, and no minimum-distance mapping.

## Step 14b: LoRA on the Step 14a CTT bases, with and without BN recalibration

**Answer.** On test accuracy, LoRA adds this much over BN recalibration of the same pattern:

| Condition | Faults | LoRA on top of BN recalibration | LoRA alone | Accuracy after BN + LoRA |
| --- | ---: | ---: | ---: | ---: |
| +0.92 µA | 4.4% | +2.2 pp | +2.1 pp | 92.3% |
| +1.29 µA | 8.0% | +2.7 pp | +2.9 pp | 91.9% |
| +1.76 µA | 14.2% | +3.5 pp | +3.5 pp | 92.1% |

All 6 of 6 pairs are positive in every cell. BN + LoRA ends 0.2–0.6 pp below LoRA on the
fault-free base (92.49%).

About 1.8 pp of each gain is what the same LoRA recipe also adds to the fault-free model
(90.72% after BN recalibration → 92.49%). The fault-specific part is roughly **+0.4, +0.9 and
+1.8 pp**.

**Purpose:** measure LoRA recovery at the provisional CTT fault rates of Step 14a, on the
faulty base and on the BN-recalibrated faulty base. Then test whether each adapter still works
on fault patterns it never saw.

**Scope:**

- **Setup:** ResNet-18 / CIFAR-10, the retrained (Step 11a) baseline, sorted mapping only.
- **Conditions:** the three read-noise CTT conditions. Cell only stays an evaluation-only
  reference from Step 14a.
- **Provisional numbers:** the CTT 16-level rebuild and the read-noise values are provisional
  pending Akshath's sign-off.
- **Excluded:** TinyBERT.

### Method

- **Arms, per condition:**
  1. **No repair** and **BN recalibration**: the saved Step 14a measurements, not rerun. Each
     run's before-LoRA accuracy was checked to equal them exactly.
  2. **LoRA on the faulty base** (`device-faulty`).
  3. **LoRA on the BN-recalibrated faulty base** (`device-bn-faulty`): the base uses Step 14a's
     saved recalibrated statistics for that pattern, and LoRA trains on top.
  4. **Control:** LoRA on the fault-free retrained base. These are the Step 11c
     `retrained-clustered` runs for training seeds 42 and 43, reused because the recipe is
     identical. The analysis checks this field by field.
- **Recipe:** unchanged Step 11c, through `recovery.run_recovery`.
  - Rank 4, α 4, 145,780 adapter parameters.
  - 5 epochs, batch 128, AdamW (lr 1e-3, wd 1e-4), clipping 1.0, cosine schedule.
  - Selection on validation only, with epoch 0 (no adapter) allowed to win. Every run selected
    epoch 4 or 5; epoch 0 never won.
  - The base was verified frozen in every epoch.
- **Design:** the first three of the five saved Step 14a patterns per condition (seeds
  1400–1402) × 2 training seeds (42, 43) × 2 LoRA arms, giving **36 runs**.
- **Transfer (evaluation only):** each faulty-base adapter is evaluated on the condition's other
  two saved patterns, using the same base kind, giving **72 evaluations**.
  - For BN + LoRA, the target base is that pattern's own BN recalibration. The adapter moves;
    the unlabeled recalibration is redone for each pattern, as Step 14a did.
  - **Transfer gap** = accuracy of the same arm trained on the target pattern (mean of both
    seeds) − the transferred adapter's accuracy.
- **Pairing:**
  - A LoRA run is paired with BN recalibration of its own pattern.
  - BN + LoRA − LoRA is paired by pattern and seed.
  - "Damage left" is paired with the fault-free LoRA control of the same training seed.
- **Variability:** sample SD over 3 patterns for the base arms, and over 6 pattern × seed runs
  for the LoRA arms. This is not a confidence interval.

### Results

![Left: test accuracy by arm against read noise, including transferred adapters. Right: paired gain of LoRA and of BN recalibration plus LoRA over BN recalibration, with sign counts.](docs/figures/resnet18-cifar10-step14b-lora-controls.png)

[Download the PDF figure](docs/figures/resnet18-cifar10-step14b-lora-controls.pdf).

**Test accuracy (%), mean ± SD.**

| Condition | Faults | No repair (n = 3) | BN recal. (n = 3) | LoRA (n = 6) | BN recal. + LoRA (n = 6) |
| --- | ---: | ---: | ---: | ---: | ---: |
| cell only (reference, patterns 1400–1402) | 1.33% | 90.08 ± 0.29 | 90.31 ± 0.22 | — | — |
| +0.92 µA | 4.37% | 87.51 ± 2.16 | 90.07 ± 0.52 | 92.22 ± 0.07 | 92.28 ± 0.08 |
| +1.29 µA | 7.95% | 83.27 ± 1.27 | 89.26 ± 0.57 | 92.16 ± 0.14 | 91.93 ± 0.23 |
| +1.76 µA | 14.21% | 76.29 ± 5.41 | 88.55 ± 0.76 | 92.01 ± 0.10 | 92.09 ± 0.20 |

Fault-free references:

- 91.09% with no repair;
- 90.72% after BN recalibration;
- 92.49 ± 0.31% for LoRA on the fault-free base (92.27% for seed 42, 92.71% for seed 43).

**Paired differences, test (pp): mean ± SD [min, max], positive / negative out of n.**

| Condition | LoRA − BN recal. | BN + LoRA − BN recal. | BN + LoRA − LoRA | BN recal. − no repair |
| --- | --- | --- | --- | --- |
| +0.92 µA | +2.15 ± 0.51 [+1.64, +2.84], 6/0 | +2.21 ± 0.43 [+1.76, +2.76], 6/0 | +0.07 ± 0.14 [−0.15, +0.24], 4/2 | +2.56 ± 1.64, 3/0 |
| +1.29 µA | +2.90 ± 0.53 [+2.22, +3.45], 6/0 | +2.67 ± 0.31 [+2.19, +2.92], 6/0 | −0.23 ± 0.28 [−0.58, +0.17], 1/5 | +5.99 ± 1.08, 3/0 |
| +1.76 µA | +3.46 ± 0.72 [+2.53, +4.16], 6/0 | +3.54 ± 0.58 [+2.72, +4.24], 6/0 | +0.08 ± 0.26 [−0.24, +0.51], 4/2 | +12.26 ± 4.66, 3/0 |

**Damage left (pp)** is accuracy minus the fault-free LoRA control of the same seed. Values are
mean, then negative / n.

| Condition | LoRA | BN + LoRA |
| --- | --- | --- |
| +0.92 µA | −0.27 (6/6) | −0.21 (3/6) |
| +1.29 µA | −0.33 (6/6) | −0.56 (6/6) |
| +1.76 µA | −0.48 (6/6) | −0.40 (6/6) |

On validation the picture is the same:

- LoRA − BN recalibration: +2.36, +2.89 and +3.58 pp.
- BN + LoRA − BN recalibration: +2.26, +2.92 and +3.40 pp.
- All pairs are positive.
- BN + LoRA − LoRA: −0.10, +0.03 and −0.18 pp, with mixed signs.

**Transfer to the two unseen patterns of the same condition, test.** Each cell is a mean over
12 evaluations (6 adapters × 2 patterns). "vs BN recal." means against BN recalibration of the
target pattern; "k/12" is the number positive.

| Condition | Arm | Accuracy (%) | vs its own base (pp) | vs BN recal. (pp) | Transfer gap (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| +0.92 µA | LoRA | 85.38 ± 2.49 | −2.13 (2/12) | −4.69 (0/12) | 6.83 ± 2.51 |
| +0.92 µA | BN + LoRA | 91.11 ± 0.26 | +1.05 (12/12) | +1.05 (12/12) | 1.17 ± 0.26 |
| +1.29 µA | LoRA | 78.96 ± 6.38 | −4.30 (2/12) | −10.29 (0/12) | 13.19 ± 6.39 |
| +1.29 µA | BN + LoRA | 90.08 ± 0.33 | +0.82 (11/12) | +0.82 (11/12) | 1.85 ± 0.38 |
| +1.76 µA | LoRA | 70.92 ± 5.60 | −5.37 (2/12) | −17.63 (0/12) | 21.09 ± 5.65 |
| +1.76 µA | BN + LoRA | 88.57 ± 0.84 | +0.01 (6/12) | +0.01 (6/12) | 3.53 ± 0.85 |

For BN + LoRA, "its own base" is the BN-recalibrated target, so the two middle columns are equal.

### Interpretation

- **LoRA repairs all three conditions to about 92%,** above both the fault-free model (91.09%)
  and BN recalibration. That holds with or without BN recalibration first.
- **Part of the gain is not fault repair.** The same recipe lifts the fault-free model by
  1.4–1.8 pp. Against that control, what LoRA cannot repair grows with the fault rate:
  0.2–0.6 pp left.
- **BN recalibration before LoRA does not change the trained result.** BN + LoRA − LoRA is within
  ±0.25 pp, with mixed signs, at every condition.
- **BN recalibration before LoRA does decide transfer:**
  - A LoRA adapter trained on a faulty base without recalibration is pattern-specific. On an
    unseen pattern it is worse than leaving that pattern unrepaired (10 of 12 below at each
    condition) and far worse than recalibrating it. Most likely the adapter absorbs that
    pattern's BatchNorm-statistic shift.
  - With BN recalibration on both patterns, adapters transfer. They keep +1.0 and +0.8 pp over
    BN recalibration at 0.92 and 1.29 µA, and break even at 1.76 µA. The transfer gap is
    1.2–3.5 pp, against 7–21 pp without recalibration.
- **Most of the transferable part is again the generic LoRA gain:** about 1.8 pp on the
  fault-free model. Transferred BN + LoRA adapters are therefore below that level.
- **Recalibration needs no labels.** In a deployment where the pattern is unknown at training
  time, it is the part that must be redone per chip.

### Commands and files

```zsh
/usr/bin/python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' nohup caffeinate -i ./run_step14b.sh > results/step14b_lora.log 2>&1 < /dev/null &
# run_step14b.sh calls:
.venv/bin/python scripts/run_device_lora_matrix.py --config configs/resnet18_cifar10_lora14b_matrix.json
# analysis (reads saved runs only):
.venv/bin/python scripts/analyze_device_lora_controls.py --config configs/resnet18_cifar10_lora14b_controls.json
```

- **Run history:** one detached job on MPS, 17:08–22:00 UTC on 2026-11-24, 4.3 h in total.
  - The estimate before launch was 3.2 h.
  - 36 runs took 3.05 h. The median run took 270 s; one run took 1,288 s, most likely because
    the machine was busy (its training is unaffected).
  - 72 transfers took about 76 min, about 63 s each against the estimated 25 s.
  - No failures or reruns.
- **Verification passed:**
  - 36 runs, with configurations, metrics, selection and checkpoint hashes rechecked;
  - the base frozen every epoch;
  - 2,610 source artifacts;
  - unchanged source code;
  - 72 transfers, each using the selected checkpoint and an unchanged Step 14a base;
  - in the analysis, the matrix re-verified, the control recipe checked, and the analysis
    reproduced.
- **New code:**
  - `src/fault_lora/training/device_bases.py` (the two device base kinds);
  - `src/fault_lora/training/device_recovery_matrix.py` (matrix and transfers);
  - `src/fault_lora/evaluation/device_lora_controls.py` (analysis and figure);
  - `scripts/run_device_lora_matrix.py` and `scripts/analyze_device_lora_controls.py`;
  - the two configs.
- **Changed code:** `training/recovery.py` (dispatch hooks only; accepted-change entry added) and
  the single-mapping fix in `device_fault_sweep.py` (accepted).
- **Tests:** `tests/test_device_recovery.py` (3).
  - An end-to-end tiny matrix on both base kinds with transfers and verification.
  - Rejection of invalid matrices: non-device base kinds, same-pattern, out-of-range or
    duplicate transfers, unknown patterns and mismatched audits.
  - The analysis: pairing, sign counts, transfer gap and controls.

| Artifact | Purpose |
| --- | --- |
| `results/resnet18-cifar10-lora14b-matrix/summary.json`, `.csv` | One row per run: before/after accuracy and loss on both splits, selected epoch, time. |
| `…/transfers.json` | Every transfer, with and without the adapter. |
| `…/verification.json`, `manifest.json`, `source_sha256.json` | Checks, inputs and code hashes. |
| `results/resnet18-cifar10-lora14b-<base kind>-<pattern>-r4-train<seed>/` | Per-run metrics and training history. |
| `results/resnet18-cifar10-lora14b-controls/analysis.json`, `conditions.csv` | All arms, paired differences, transfers and controls, both splits. |
| `…/lora14b_controls.png` / `.pdf` | The figure above; byte-identical copies in `docs/figures/`. |
| `checkpoints/resnet18-cifar10-lora14b-*/` | Selected adapters. |

The full offline suite passes **173 tests**.

### Limitations

- **Provisional device numbers:** the CTT 16-level rebuild and the read-noise values await
  Akshath's sign-off.
- **b = 4 is an assumption** (density and area, not capacity), as in Step 14a.
- **Small samples:** 3 patterns × 2 training seeds per arm. Base arms rest on 3 patterns; the
  no-repair SD at 1.76 µA is 5.4 pp.
- **The control does not match the arms exactly.** The fault-free LoRA control trains without BN
  recalibration and has 2 seeds. The "fault-specific" split of the gain subtracts it from BN
  recalibration of the fault-free model (90.72%) and is approximate.
- **Transfer stays within one condition and one base kind.** There is no transfer across
  conditions or from fault-free adapters.
- **Recipe fixed at Step 11c:** rank 4 only, no rank or placement sweep.
- **Scope:** ResNet-18 only (no TinyBERT), sorted mapping only, and the cell-only condition was
  not trained.

## Inkling 2 Mini: results at a glance

Measured on NYU HPC (one H100 80 GB per GPU job), 2026-12-07 to 2026-12-08. Faults are written only into the NVFP4
expert codes of layers 0–19 (20,384,317,440 four-bit cells); everything else stays reliable. Every number below
comes from the job outputs. Tracked copies of the small ones are in [`docs/results/inkling2/`](docs/results/inkling2/).

The copies in `docs/results/inkling2/` are redacted. In their run records:
- the cluster scratch prefix is replaced by `$SCRATCH`;
- the Slurm account by `<slurm-account>`;
- the node hostnames (GPU, CPU and login nodes) by `<node>`.

No measured value was changed. Because of the redaction, these copies no longer hash-match the originals, so a
SHA-256 recorded inside one run record (for example `setup_json_sha256` in `load_check.json`) refers to the
unredacted file on the cluster. The unredacted outputs stay in the git-ignored `results/hpc/inkling2/`.

- **Clean model:** SST-2 **95.30%** on sst2-validation-872 and **96.54%** on sst2-original-test-1820, using the raw
  4-shot prompt. The raw prompt was chosen over the chat format on prompt-selection-500 (93.40% vs 93.20%).
  WikiText-2 perplexity is **7.449**. See [Step 15c](#step-15c-what-we-did--what-happened).
- **No-repair sweep, 55 tasks (11 settings × 5 patterns):** no setting lost more than **0.35 pp** in mean accuracy,
  and the largest SD over 5 patterns was 0.39 pp. That covers adjacent p = 0.09–20%, CTT read noise 0–1.76 µA
  (realized rates 1.19–12.65%), and p = 5% on the looped or the non-looped layers only. At p = 20%: 95.46 ± 0.35% /
  96.26 ± 0.31%. See [Step 15c](#step-15c-what-we-did--what-happened).
- **The faults reach the evaluated model.** At p = 1%, 5% and 20% (seed 0), the number of live bf16 expert elements
  that differ from the clean decode equals the expected number of value-changing faults exactly, in every one of
  the 40 tensors. That is 196,815,602, 984,041,003 and 3,936,130,305 elements. The logits move by up to 1.84, 1.60
  and 3.85. See [Step 15d](#step-15d-what-we-did--what-happened).
- **Positive controls:**
  - With every cell faulted (adjacent p = 100%), the model keeps **94.38% / 95.49%**.
  - Replacing every code with a random 4-bit code, or setting every code to +0, drops it to **50.92% / 49.89%**.
    Both models predict "positive" for almost every sentence.

  See [Step 15d](#step-15d-what-we-did--what-happened).
- **Perplexity (seed 0):** WikiText-2 goes 7.449 (clean) → 7.470 (p = 5%) → 7.549 (20%) → 7.755 (50%) → 8.596 (100%).
  Random codes give 373.7 and zero codes 277.4. See [Step 15d](#step-15d-what-we-did--what-happened).
- **Weight scale:** the expert weights have mean |w| 0.0187. One adjacent fault changes a weight by 0.387 × mean |w|
  on average. The relative Frobenius error grows as √p: 0.037 at p = 1%, 0.163 at 20%, 0.365 at 100%. See
  [Step 15d](#step-15d-what-we-did--what-happened).
- **ResNet-18 comparison at 20% adjacent faults:** the retrained clustered ResNet-18 falls from **91.09% to
  60.07 ± 8.70%** (Step 11b). Inkling 2 Mini stays at 96.26 ± 0.31% on its test set. The two setups differ in
  scope, task and encoding. See [Step 15d](#step-15d-what-we-did--what-happened) and
  [the interpretation](#inkling-2-mini-interpretation-and-open-questions).

## Step 15a: Inkling 2 Mini setup

**Purpose:** add a third model, Inkling 2 Mini
([`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
Apache-2.0, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`), text only. Part 1 is setup
only. No weights were downloaded, nothing ran on a GPU, and nothing was trained or evaluated.
(Named 15a because Step 14a is the CTT step above.)

**Environment.** A separate `.venv-inkling` (git-ignored), from `requirements-inkling.txt`:
torch 2.14.1, transformers 5.26.0, accelerate 1.16.0, safetensors 0.8.0, datasets 5.2.0,
huggingface_hub 2.6.0, numpy 2.4.6, peft 0.22.0, tokenizers 0.23.3 (Python 3.11.4). The main
`.venv` was not touched: its `pip freeze` is byte-identical before and after, and its full
suite still passes (183 tests, 4 skipped; the skips are the tiny-model tests, which need
transformers ≥ 5.24).

```bash
/usr/local/bin/python3.11 -m venv .venv-inkling
.venv-inkling/bin/pip install -r requirements-inkling.txt
.venv-inkling/bin/python scripts/inspect_inkling2.py          # metadata + headers only
.venv-inkling/bin/python -m unittest tests.test_inkling2_tiny tests.test_inkling2_budget
.venv/bin/python scripts/estimate_fault_rate.py --model inkling2-mini --budget-mb 128
```

**Inspection (`scripts/inspect_inkling2.py`).** It downloads only the config, generation,
processor, tokenizer, index and quant-config files and the model card. It reads the
safetensors headers through HTTP range requests and builds
`Inkling2LoopForConditionalGeneration` on the meta device. Every tensor, with its group, layer,
loop placement and checkpoint dtype, goes to `results/inkling2/architecture.json`. The counts the
budget estimate needs go to the committed `configs/inkling2_mini_inventory.json`.

| group (transformers names) | params | tensors |
|---|---:|---:|
| attention projections (q, k, v, o, output gate, sink, relative-state) | 645,414,912 | 168 |
| MoE expert weights | 24,461,180,928 | 48 |
| MoE router | 7,077,888 | 24 |
| shared / dense MLP | 0 | 0 |
| norms | 216,576 | 106 |
| token embedding | 463,159,296 | 1 |
| lm_head (not tied) | 460,933,632 | 1 |
| vision tower | 292,041,728 | 420 |
| multimodal projector | 26,214,400 | 2 |
| other (loop message gates 28.3M, short convolutions, attention-residual queries, relative-position tables) | 30,173,184 | 321 |
| **total** | **26,386,412,544** | |
| **text path** (total minus vision tower and projector) | **26,068,156,416** | |

- **Loop:** layers 6–17 (12 layers) run 3 passes, and 0–5 and 18–23 run once, giving 48 layer
  visits. Text-path params: looped layers 12,586,129,920; pre-loop 6,278,906,880; post-loop
  6,278,909,184; outside the layers (embedding, lm_head, final norm, residual queries)
  924,210,432. The loop iterates the same `nn.Module` objects, so no weights are copied. Loop
  layers have extra rank-64 message gates.
- **Experts:** fused 3-D tensors per layer: `gate_up_proj [128, 2304, 2304]` and
  `down_proj [128, 2304, 1152]` (2 × 24 = 48 tensors, or 6,144 matrices if split per expert).
  There are 128 experts per layer, 8 active per token, and no shared expert. The router weight is
  [128, 2304] and runs in fp32, with a 128-entry bias buffer.
- **Checkpoint (one 19,525,870,752-byte file, plus `mtp.safetensors`):**
  - Experts in layers 0–19 are **NVFP4**: U8 with two FP4 values per byte (`w13 [128, 2304, 1152]`).
    Each has an F8_E4M3 scale per 16 values, a per-expert F32 `amax`, and an F32 outer-scale
    denominator.
  - Experts in layers 20–23 are **MXFP8**: F8_E4M3 weights with a U8 scale per 32 input values.
    `hf_quant_config.json` lists the weight block as [32, 32].
  - Every other weight is BF16, except the F32 attention-residual queries and router bias, and
    none has a scale tensor.
  - There is no official bf16 checkpoint. The model card describes only this mixed NVFP4/MXFP8
    checkpoint, and the thinkingmachines HF account has no other Inkling-2-Mini repo.
  - `mtp.safetensors` (317,897,872 BF16 params) is a multi-token-prediction head that the
    transformers classes do not load.
- **Active params** (text path, lm_head included): 3.14 B with the embedding counted once per
  physical layer, and +1.12 B per extra loop pass, giving 5.38 B effective. The card states 3.4 B
  active, about 1.0 B per extra pass, and 5.4 B effective. The effective total matches, but I
  could not reproduce the card's split into active and per-pass.

**Tiny test model (`src/fault_lora/models/inkling2_tiny.py`).** The same
`Inkling2LoopTextConfig` / `Inkling2LoopForCausalLM`, with hidden size 64, 4 experts (2 active),
6 layers with layers 2–3 looped 3×, sliding and full attention inside and outside the loop, and
vocabulary 256. `tests/test_inkling2_tiny.py` builds it on CPU and runs random token IDs. It
checks the visit order (10 visits), finite logits, that every pass of a looped layer sees the
same module and the same parameter objects (`is` and `data_ptr`), and that no parameter storage
is duplicated. 4/4 pass in `.venv-inkling`. A peft 0.22.0 smoke test on this model attached LoRA
to the attention linears and, through `target_parameters`, to the fused expert tensors.
Gradients reached every adapter and the logits at initialization were unchanged. This was not
committed as a test.

**Budget (`scripts/estimate_fault_rate.py --model inkling2-mini`).**
`fault_rate_estimate.py` is pinned by hash in the Step 13b/14a/14b run records, so it is
unchanged. The new `fault_lora/memory/inventory_fault_rate.py` adds inventory models and runs
the Step 13a `main` for them. The weight count comes from the inventory, so there is no
encoding and level use is uniform only. With the defaults (k = 16, 4 index bits):

- **Default scope** (attention + experts + router): N = 25,113,673,728, requiring
  100,454,694,912 bits = 11,975.1 MB.

  | b (levels) | cells needed | min MB slc-area | min MB capacity |
  |---|---:|---:|---:|
  | 1 (2) | 100,454,694,912 | 11,975.1 | 11,975.1 |
  | 2 (4) | 50,227,347,456 | 5,987.6 | 11,975.1 |
  | 3 (8) | 33,484,898,304 | 3,991.7 | 11,975.1 |
  | 4 (16) | 25,113,673,728 | 2,993.8 | 11,975.1 |

  **Nothing fits at 2, 128 or 1024 MB under either meaning**: the best headroom is 0.0007×,
  0.043× and 0.342× respectively, all at b = 4, slc-area. Of the compared budgets, only
  4096 MB fits, with slc-area and b ≥ 3; under capacity nothing below 11,975 MB fits.
- **Reported separately** (min MB slc-area at b = 1/4; capacity is the b = 1 value at every b):
  - token embedding (463,159,296): 220.9 / 55.2 MB;
  - lm_head (460,933,632): 219.8 / 54.9 MB;
  - other text matrices (30,071,808): 14.3 / 3.6 MB;
  - scope + embedding + lm_head (26,037,766,656): 12,415.8 / 3,103.9 MB.
- **Regression check:** before and after the change, `resnet18`, `tinybert-linear-emb` and
  `tinybert-linear` at `--budget-mb 128` and `2` give byte-identical `report.txt`,
  `budgets.csv`, `fault_probabilities.csv` and stdout. `report.json` is identical except for the
  recorded hash of `scripts/estimate_fault_rate.py`, which no earlier run record pins.

**Open for Part 2:** how to cluster the expert tensors (per fused tensor, per expert, or reuse the
16-value FP4 code of layers 0–19 directly); where the block scales, router and loop gates are
stored; whether to dequantize to bf16 or work from the NVFP4 values; and an evaluation set.

### Step 15a: what we did / what happened

**What we did.** We read the model's configuration and safetensors headers without downloading the weights. We
built the model on the meta device to count every parameter, and computed how much dense memory the weights would
need. Nothing was run on a GPU.

**What happened** (sources: `results/inkling2/architecture_summary.txt` and `results/inkling2/architecture.json`,
which are git-ignored; `configs/inkling2_mini_inventory.json`, which is tracked):

- **Size.** 26,386,412,544 parameters in total, 26,068,156,416 of them on the text path.
- **The experts dominate.** They hold 24,461,180,928 parameters in 48 fused tensors:
  - 128 experts per layer, 8 active per token;
  - 7,962,624 parameters per expert per layer.

  For comparison: attention 645,414,912, router 7,077,888, token embedding 463,159,296, lm_head 460,933,632, vision
  tower 292,041,728, projector 26,214,400, norms 216,576, other 30,173,184. There is no dense or shared MLP.
- **Looped layers.** Layers 6–17 run 3 times, so the 24 layers give 48 layer visits. The 12 looped layers hold
  12,586,129,920 parameters. Layers 0–5 hold 6,278,906,880, layers 18–23 hold 6,278,909,184, and parameters outside
  the layers 924,210,432.
- **Checkpoint formats.** There is one weight file of 19,525,870,752 bytes without its header, or 19,526,019,168
  bytes with it (from `setup.json`, Step 15c).
  - **NVFP4 experts, layers 0–19:**
    - U8 codes, two per byte: `w13` [128, 2304, 1152], `w2` [128, 2304, 576];
    - F8_E4M3 block scales, one per 16 values: [128, 2304, 144] and [128, 2304, 72];
    - an F32 `amax` per expert [128];
    - one F32 outer-scale denominator [1].
  - **MXFP8 experts, layers 20–23:** F8_E4M3 weights with a U8 scale per 32 values.
  - **Everything else:** BF16 (994 tensors) or F32 (50 tensors), with no scale tensors.
- **Memory budget.** Source: `results/fault-rate-estimate-inkling2-mini-{2,128,1024}mb-{slc-area,capacity}/budgets.csv`
  (git-ignored). The default scope is attention + experts + router, 25,113,673,728 weights, at 4 index bits per
  weight. Headroom is the budget divided by what is needed; 1.0 would just fit.

  | budget | cells needed at b = 4 (16 levels) | cells available, slc-area | headroom, slc-area, b = 4 | headroom, capacity (any b) |
  |---:|---:|---:|---:|---:|
  | 2 MB | 25,113,673,728 | 16,777,216 | 0.00067 | 0.00017 |
  | 128 MB | 25,113,673,728 | 1,073,741,824 | 0.0428 | 0.0107 |
  | 1024 MB | 25,113,673,728 | 8,589,934,592 | 0.342 | 0.0855 |

  The weights do not fit at any of the three budgets. The narrower fault scope chosen in Step 15b (the NVFP4 expert
  codes of layers 0–19, 20,384,317,440 cells) is also larger than the 8,589,934,592 cells of 1024 MB.

## Step 15b: Inkling 2 Mini fault scope, codec, fault patterns, SST-2 scoring and LoRA (code only)

**Purpose:** Part 2 builds everything needed to put Akshath-style memory faults on Inkling 2
Mini and to train LoRA against them. Nothing was evaluated or trained on the real model:

- no full-weight download (only layer 0's expert tensors were range-read);
- no GPU;
- pinned files unchanged (all code is in new sibling modules);
- the main `.venv` unchanged: its versions still equal the lockfile, and the full suite passes
  with 203 tests, 12 skipped (183 before, plus the 20 new tests).

**Decisions (D1–D4).**
- **D1, faulty scope:** the NVFP4 expert codes of layers 0–19 (`gate_up_proj` and `down_proj`,
  20 × 128 experts). Each FP4 E2M1 code is one 16-level cell. There is no k-means.
- **D2, reliable memory:** all scales (block, amax, outer), the MXFP8 experts of layers 20–23,
  attention, router, norms, loop gates and short convolutions, embedding, lm_head and vision.
- **D3, levels:** the codes are sorted by value, −6, −4, −3, −2, −1.5, −1, −0.5, −0, +0, +0.5, +1,
  +1.5, +2, +3, +4, +6, giving levels 0–15.
- **D4, base:** the native checkpoint. Faults go on the packed codes, which are then decoded as
  code value × block scale × amax / denominator and cast to bf16.

**Step 0: Akshath's device model (reused unchanged).** `device_models.ctt_model` takes the
measured MaxNVM-2019 CTT read currents: 8 levels, mean and σ in µA at 0.8 V.

- **Rebuilding 16 levels:** L0 stays as measured, L1 sits at the measured L0–L1 gap, and the rest
  are evenly spaced inside the measured window, all with a flat programmed σ of 1.29 µA.
- **Fault rates:** equal-tail read thresholds between neighbouring levels, with read noise added
  in quadrature, give each level a `p_down` and a `p_up` (`LevelFaultModel`).
- **Sampling:** `faults.generate_device_fault_pattern` draws one float64 uniform per cell and
  compares it with the stored level's `p_down` and `p_down + p_up`.
- **Resulting rates:**
  - L0 is about 10⁻¹² (6.6e-13 to 5.2e-10 over read noise 0–1.76 µA);
  - L1 only moves up, at half the rate;
  - L15 only moves down;
  - mean rate at equal level use: 1.18%, 3.86%, 7.02% and 12.5% for read noise 0, 0.92, 1.29
    and 1.76 µA.

This is the second fault mode (`--mode device`). The first is `--mode adjacent`: Bernoulli p
per cell, ±1 with 50/50, boundary levels move inward (`faults.generate_fault_pattern`).

**Step 1: codec (`fault_lora/memory/nvfp4_codes.py`).** It copies transformers 5.26.0
`core_model_loading.Inkling2LoopDequantizeExperts` (E2M1 table, low nibble first, float32
arithmetic, then `.to(dtype)`) and `Interleave(dim=1)` for `gate_up`. The gate_up rows are
interleaved in the checkpoint (2i = gate, 2i+1 = up), while transformers stores the gates first.
`tests/test_nvfp4_codes.py` checks:

- pack/unpack round trips;
- the 16 codes decode to the grid, including the sign of −0;
- level↔code mapping is monotone;
- bitwise equality with the transformers op on random data.

**Step 2: real layer 0** (`scripts/fetch_inkling2_expert_slices.py`,
`scripts/verify_inkling2_codec.py`). The range reads downloaded 573,458,376 bytes: the header
plus the 8 tensors of layer 0's experts. Our decode and transformers' op give bit-identical bf16
for `gate_up_proj [128, 2304, 2304]` and `down_proj [128, 2304, 1152]` (max |diff| 0.0), and
pack(unpack) reproduces the bytes.

Code use over 1,019,215,872 cells:

| level | value | share | level | value | share |
|---:|---:|---:|---:|---:|---:|
| 0 | −6 | 5.589% | 8 | +0 | 3.435% |
| 1 | −4 | 6.833% | 9 | +0.5 | 6.747% |
| 2 | −3 | 7.592% | 10 | +1 | 6.397% |
| 3 | −2 | 7.555% | 11 | +1.5 | 5.859% |
| 4 | −1.5 | 5.861% | 12 | +2 | 7.552% |
| 5 | −1 | 6.397% | 13 | +3 | 7.586% |
| 6 | −0.5 | 6.748% | 14 | +4 | 6.829% |
| 7 | −0 | 3.436% | 15 | +6 | 5.583% |

±0 together are 6.87% of cells. The boundary levels hold 5.589% (level 0) and 5.583% (level 15).

**Step 3: fault patterns (`fault_lora/memory/inkling2_faults.py`, `scripts/make_inkling2_fault_pattern.py`).**

*How it reuses `faults.py`.* Each expert's fused tensor is a "record" in `faults.py` terms. Its
codebook is the 16 sorted grid values and its indices are the D3 levels, so
`generate_fault_pattern`, `generate_device_fault_pattern` and `summarize_fault_pattern` run
unchanged.

*Seeding.* Every record gets its own seed: the first 4 bytes of
SHA-256(`fault_lora.inkling2.v1|seed|record name`). A record's faults therefore depend only on
(seed, name). For example, the `looped` pattern is exactly the looped part of the `all` pattern.

*Zero-sign flips.* A ±0 flip is counted as a fault but changes no value, and is reported
separately (`zero_sign_flips` = faults − value_changes).

*Audit.* `evaluation/inkling2_fault_audit.py` adapts the 8-check audit:

1. source integrity;
2. p = 0 gives identical codes and bf16;
3. saved checksums, plus an independent oracle (±1 only, boundaries inward);
4. replay does not accumulate;
5. the same seed reproduces;
6. a different seed gives a valid pattern;
7. p = 1 selects every cell and handles the boundaries;
8. the source is unchanged;
9. per-level rates are within sampling error (z ≤ 5).

| region | layers | cells |
|---|---|---:|
| all | 0–19 | 20,384,317,440 |
| looped | 6–17 | 12,230,590,464 |
| nonlooped | 0–5, 18, 19 | 8,153,726,976 |

*Storage.* A sparse fault list (10 B/fault) for `all` would take:

| p | faults | size |
|---:|---:|---:|
| 0.0009 | 18.3 M | 0.18 GB |
| 0.01 | 203.8 M | 2.04 GB |
| 0.05 | 1.019 B | 10.2 GB |
| 0.10 | 2.038 B | 20.4 GB |
| 0.20 | 4.077 B | 40.8 GB |

Above about 5 GB the lists are too large, so the choice is **regenerate + checksum**.
`pattern.json` keeps the recipe and a SHA-256 of each record's (positions, before, after), about
215 KB per layer. `materialize` regenerates one record and refuses it if the checksum or the
source fingerprint differs.

*Measured on real layer 0* (region nonlooped, `--only-available`, seed 1500, this Mac):

| | adjacent p = 0.01 | device CTT, read noise 1.29 µA |
|---|---:|---:|
| faults | 10,186,020 (0.9994%) | 72,095,923 (7.0737%; expected 7.0750%) |
| value changes / ±0 flips | 9,836,111 / 349,909 | 69,287,496 / 2,808,427 |
| at level 0 (−6) / at level 15 (+6) | 570,159 / 568,964 | 0 / 2,281,819 |
| generation | 10.5 s | 12.5 s |
| audit (9 checks) | all pass, max \|z\| 2.35, 115 s | all pass, max \|z\| 2.60, 123 s |

**Step 4: SST-2 scoring (`fault_lora/evaluation/inkling2_sst2.py`).**

- **Score:** the log-probabilities of " negative" and " positive" as the next token. margin =
  logp(positive) − logp(negative), and the prediction is positive if margin > 0.
- **Tokenization:**
  - " positive" = 151180 and " negative" = 152085, each a single token;
  - "Sentiment:" = [33673, 4177, 25];
  - no BOS; pad = 199999 `<|endoftext|>`;
  - left padding is done by hand, with `position_ids` computed from the mask.
- **Formats:**
  - **raw:** an instruction and 4 demonstrations, then "Review: …\nSentiment:";
  - **chat:** the chat template with `reasoning_effort="none"` (rendered as "Thinking effort
    level: 0"), then `<|message_model|><|content_text|>` pre-filled with "Sentiment:". The
    special tokens are single ids 200001 and 200004.
- **Prompt lengths on original-test-1820:** raw median 134, max 180 tokens; chat median 63, max 109.
- **The format is not chosen yet.** Part 3 picks it on prompt-selection-500.
- **Data:** the TinyBERT sets, rebuilt with the existing loaders and checked against the hashes
  in `results/tinybert-sst2-clean-twotest-seed42/test_sets.json`:
  - selection 5,000;
  - sst2-validation-872;
  - sst2-original-test-1820.

  From TinyBERT's training rows (fixed seed 1515), disjoint from each other:
  - prompt-selection-500 (279 positive);
  - 4 demonstrations (rows 24783, 23095, 19600, 27751);
  - LoRA training pool, 61,845 rows.

**Step 5: LoRA (`fault_lora/models/inkling2_lora.py`, peft 0.22.0).**

- **Option A:** r = 4, α = 4, B = 0, on q, k, v, o of all 24 layers. That is **1,671,168**
  parameters (69,632 per layer). A looped layer is one module, so its adapter is shared by the 3
  visits.
- **Option B:** A plus `target_parameters` on the fused expert tensors of layers 0–19, for
  **84,246,528** parameters (experts 82,575,360). It works as follows:
  - peft's `ParamWrapper` gives **each expert its own rank-4 pair**:
    - `gate_up`: `lora_A` (512, 2304) and `lora_B` (2304, 512), where 512 = r × 128;
    - `down`: (512, 1152) and (2304, 512).
  - In the experts' forward, the tensor is reparametrized as W + (α/r)·B_e A_e in one
    `baddbmm`. This **materializes a full new bf16 expert tensor per forward**.
  - The factors are cast to the parameter dtype, while the adapters themselves are float32.
- **Training:** cross-entropy over the 2 label logits, frozen base, AdamW (lr 1e-3, wd 1e-4),
  cosine per step, clip 1.0, gradient checkpointing.
  - Selection is on the 5,000 held-out train rows by (accuracy, −CE), strict improvement only,
    with the untrained adapter as candidate 0.
  - The model has no dropout (this is checked), so train mode only switches on checkpointing.

**Tiny-model tests (`tests/test_inkling2_sst2_lora.py`, 7/7 pass in `.venv-inkling`; the
model is the Step 15a tiny model, with synthetic NVFP4 codes and an adjacent p = 0.05 pattern
written into its experts):**

- **Scoring:** shapes are correct and the log-probabilities are ≤ 0. Each sentence scores the
  same alone as in a left-padded batch of 4 (tolerance 1e-5).
- **One training step,** for A and for B:
  - only adapter weights change and `lora_B` moves;
  - every base parameter and every packed code is bit-identical afterwards.
- **Looped adapter:** the q-projection adapter of looped layer 2 is called 3 times per forward.
  Its `lora_B` gradient equals the sum of the 3 per-visit contributions, and each contribution is
  non-zero.
- **Checkpointing:** with gradient checkpointing, Option B gives the same adapter gradients as
  without it.
- **Counts:** the parameter counts match the arithmetic, the expert `lora_A` has shape
  (r × experts, in), and no adapter sits outside the requested expert layers.

**Step 6: memory for one 80 GB GPU (`scripts/estimate_inkling2_gpu_memory.py`; arithmetic, not
measured).**

*Where the codes live.* The codes and scales stay on CPU. A faulty base is built once per
pattern, layer by layer, by `inkling2_faults.write_expert_weights`:

1. regenerate the pattern and check its checksum;
2. apply it to a copy of the packed codes;
3. decode in 8-expert chunks, exactly as transformers does;
4. copy into the bf16 GPU parameter.

| case | estimate |
|---|---:|
| bf16 text-path weights (26,068,156,416 params) | 52.14 GB |
| (a) evaluation, batch 16 × seq 180 | 52.43 GB |
| (b) Option A training, batch 8 × seq 96 / 180, with checkpointing | 52.52 / 52.83 GB |
| (c) Option B training, batch 8 × seq 96, with checkpointing | 57.92 GB |
| (c) Option B without checkpointing: W′ kept for backward | 89.7 GB (44 visits × 2.04 GB): does not fit |

Activation and logit terms are small because evaluation uses `logits_to_keep=1` and
`use_cache=False`. Not included: the CUDA context and fragmentation (budget 2–4 GB), and any
extra state the attention-residual queries keep across layers.

**Findings that go against the decisions or need a choice:**
- **D3 with the CTT model is asymmetric.** Level 0 (−6) is protected (about 10⁻¹²) and level 1
  (−4) faults at half rate. Level 15 (+6) is not protected. Layer 0 holds 5.589% of cells at −6
  and 5.583% at +6, so the device mode protects only the negative extreme.
- **Inward-only boundaries, device mode:** in device mode, "boundary levels move inward" holds
  because the boundary levels' outward probability is zero.
- **±0 flips:** they are 3.4% (adjacent) and 3.9% (device) of the faults and change no value. A
  fault count that includes them overstates the damage.
- **Extra dependencies:** to reuse `faults.py` unchanged, `.venv-inkling` needed torchvision
  0.29.1 and scikit-learn 1.9.1. `faults.py` imports `clustering.py`, which imports sklearn, and
  `fault_checks.py` imports torchvision. Both are now pinned in `requirements-inkling.txt`.
- **Transformers comparison:** it calls the dequantize op that `from_pretrained` runs for this
  checkpoint directly. The full `from_pretrained` path was not run, because that needs the full
  download.
- **Option B needs gradient checkpointing** (see Step 6).

```bash
.venv-inkling/bin/python scripts/fetch_inkling2_expert_slices.py --layers 0
.venv-inkling/bin/python scripts/verify_inkling2_codec.py results/inkling2/checkpoint_slices/layers00_experts.safetensors
.venv-inkling/bin/python scripts/make_inkling2_fault_pattern.py --codes results/inkling2/checkpoint_slices/layers00_experts.safetensors \
    --region nonlooped --only-available --mode adjacent --fault-probability 0.01 --seed 1500 --audit
.venv-inkling/bin/python scripts/make_inkling2_fault_pattern.py --codes results/inkling2/checkpoint_slices/layers00_experts.safetensors \
    --region nonlooped --only-available --mode device --read-noise-ua 1.29 --seed 1500 --audit
.venv-inkling/bin/python scripts/estimate_inkling2_gpu_memory.py
.venv-inkling/bin/python -m unittest tests.test_nvfp4_codes tests.test_inkling2_faults tests.test_inkling2_sst2_lora tests.test_inkling2_tiny
```

### Step 15b: what we did / what happened

**What we did.** We decided where the faults go: the 4-bit expert codes of layers 0–19, one cell per code, with the
16 codes sorted by value as levels 0–15. We wrote a codec that turns codes into bf16 weights and a fault generator
on top of the existing `faults.py`. We checked the codec on the real layer 0, downloaded with range reads.

**What happened.**

- **Codec on real layer 0** (`results/inkling2/codec_check.json`, git-ignored):
  - Our decode matched transformers' dequantize op, called directly on the stored tensors, bit for bit (max |diff|
    0.0, no NaN). This held for `gate_up_proj` [128, 2304, 2304] and `down_proj` [128, 2304, 1152].
  - Packing the decoded codes back reproduced the original bytes.
  - The outer-scale denominator is 2688.0. `amax` ranges over 0.105–0.331 (w13) and 0.152–0.444 (w2), and block
    scales over 16–448 and 14–448. The largest decoded |weight| is 0.330 (w13) and 0.443 (w2).
  - This check later turned out to be the wrong reference: `from_pretrained` rounds the scales to bf16 before that
    op runs. See [Step 15c-fix](#step-15c-fix-what-we-did--what-happened).
- **Code histogram, layer 0** (1,019,215,872 cells): −0 holds 3.436% and +0 3.435%, so ±0 together hold 6.87%. The
  boundary levels hold 5.589% (level 0, −6) and 5.583% (level 15, +6).
- **Code histogram, all of layers 0–19** (20,384,317,440 cells, from `pattern_totals.cells_per_level` in
  `results/hpc/inkling2/faults/adjacent-p0.2-all-seed0/result.json`):
  - −0 holds 703,609,090 cells and +0 703,647,091, so ±0 together hold 6.90%;
  - level 0 holds 5.605% and level 15 5.607%;
  - the most-used levels are 2 and 13 (−3 and +3), at 7.56% each.

  Because ±0 hold 6.90% of cells, a fault there can swap −0 and +0 without changing any value. In the HPC sweep those
  swaps were 3.45% of adjacent faults and 3.91% of CTT device faults (`docs/results/inkling2/summary/tasks.csv`).
- **How fault patterns are stored.** Writing out every fault would cost 10 bytes each, 40.8 GB at p = 0.20. Instead,
  each pattern is stored as a recipe plus SHA-256 checksums, and the faults are regenerated when needed. On the
  cluster, 03a wrote one checksum per layer. In all 55 03b tasks, regenerating the faults reproduced every layer
  checksum: every 03b log says "all … regenerated layer checksums match the 03a record".

## Step 15c: HPC runs (Inkling 2 Mini, NYU HPC / Slurm)

**Purpose:** job scripts for the first real Inkling 2 Mini runs. They were **not run** here: no
GPU, no full download. What was checked locally:

- every stage ran on CPU on the tiny model, with synthetic codes and a fake tokenizer
  (`tests/test_inkling2_hpc_smoke.py`);
- the task grid, the collector and the shell scripts have their own tests
  (`tests/test_inkling2_hpc.py`, including `bash -n` and shellcheck 0.11.0);
- results: 40/40 pass in `.venv-inkling`; in the main `.venv` the suite passes with 219 tests,
  16 skipped, and its package versions still equal the lockfile.
- after the 03a/03b split: the 03a -> 03b -> 04 chain ran on CPU on the tiny model, including refusals on a
  missing record and on a corrupted record (`tests/test_inkling2_hpc_smoke.py`, `tests/test_inkling2_hpc_patterns.py`).
  Results: `tests/test_inkling2*.py` 54 passed in `.venv-inkling`; 1 skipped, the shellcheck test, because
  shellcheck was not installed this time (`bash -n` passes). The main `.venv` suite runs 233 tests, OK, 17 skipped.

**Files.**

| file | role |
|---|---|
| `hpc/cluster.env.example` | template; copy to `hpc/cluster.env` (git-ignored) and fill in account, partition, GPU gres, `REPO_DIR`, `HF_HOME`, `RESULTS_DIR`, modules |
| `hpc/common.sh` | sourced by every script: checks `cluster.env`, loads modules, activates `.venv-inkling`, sets `PYTHONPATH`, thread counts, offline mode for jobs |
| `hpc/submit.sh` | `sbatch` with account, partition, gres and log path from `cluster.env` (extra flags pass through) |
| `hpc/00_setup.sh` | login node: venv from `requirements-inkling.txt`; checkpoint download (without `mtp.safetensors`); SHA-256 checks; pinned SST-2 files |
| `hpc/01_load_check.sbatch` | 1 h: transformers' load vs our code path |
| `hpc/02_clean.sbatch` | 2 h: prompt choice, clean accuracy, 80% gate, LoRA timing benchmark |
| `hpc/03a_patterns.sbatch` | **CPU only**, 3 h per task, array 0–54: pattern, 9-check audit, per-layer SHA-256 checksums |
| `hpc/03b_eval.sbatch` | GPU, 2 h per task, array 0–54: verify the 03a record, regenerate + checksum, faulty weights, both test sets |
| `hpc/03_faults.sbatch` | **deprecated**: the old single GPU job (pattern + audit + evaluation, 4 h per task); still works |
| `hpc/04_collect.py` | merge array outputs; mean ± SD over the 5 patterns; checks 03b results against their 03a records |
| `hpc/sst2_reference/` | byte-identical copies of the three TinyBERT run records the SST-2 loader needs (`manifest.json`, `test_sets.json`, `splits.json`) |
| `scripts/hpc_inkling2.py` | the stages: `setup`, `load-check`, `clean`, `benchmark`, `pattern-task` (03a), `eval-task` (03b), `fault-task` (deprecated 03) |
| `src/fault_lora/evaluation/inkling2_hpc.py`, `inkling2_hpc_tasks.py` | run records, model loading, evaluation, faulty weights, task grid, collection |
| `src/fault_lora/evaluation/inkling2_hpc_patterns.py` | 03a records (per-layer checksums) and their verification in 03b |
| `scripts/profile_inkling2_fault_task.py` | times the parts of one fault task: real layer-0 codes (`--codes`) or the tiny model (`--tiny`) |

Every GPU job asks for 1 GPU (`GPU_GRES`, ≥ 80 GB; checked at start), 8 CPUs and 128 GB RAM. `03a` is marked
`# hpc-resources: cpu-only`: `hpc/submit.sh` sends it to `CPU_PARTITION` (with `CPU_SBATCH_EXTRA`) with no `--gres`,
asking for 8 CPUs and 64 GB RAM.

Every output carries a `run_record`:
- git commit, branch and dirty files;
- all package versions, Python, torch, CUDA, cuDNN;
- GPU name, memory and capability, and `nvidia-smi` name, driver and memory;
- Slurm ids, host, seeds;
- input hashes: checkpoint SHA-256, `setup.json`, SST-2 set hashes and `prompt_choice.json`;
- for fault tasks, the pattern checksums: one digest over every record's regeneration checksum,
  and the SHA-256 of `pattern.json`.

**What each stage does.**
- **00 setup.**
  - Downloads `thinkingmachines/Inkling-2-Mini` at revision `fcd43a42…` into `HF_HOME`,
    skipping `mtp.safetensors` (635,801,416 bytes). The weight file is 19,526,019,168 bytes
    including its header; Step 15a's 19,525,870,752 excludes the 148,416-byte header.
  - Checks every file's size, and the SHA-256 of LFS files against the Hub (weights:
    `65e60f51…39d1`).
  - Downloads the six SST-2 files at the revisions the TinyBERT manifest pins. Their sizes and
    LFS SHA-256 were re-read from the Hub on 2026-12-06 and match the manifest.
  - Rebuilds and hash-checks the sets and prints the bytes downloaded.
- **01 load check.** Loads `Inkling2LoopForConditionalGeneration` with `from_pretrained` (bf16),
  the class transformers' Inkling checkpoint conversion targets. Only text is fed; the vision
  tower is loaded but unused, and LoRA never targets it. Then:
  1. computes full-vocabulary next-token logits on 20 fixed prompts: the first 10
     sst2-validation sentences in each of the two formats, one prompt at a time;
  2. compares all 40 expert tensors of layers 0–19 bit for bit with our decode;
  3. zeroes those tensors, rebuilds them with `write_expert_weights` from the packed codes on
     CPU, and recomputes the logits.

  It reports max |Δlogit|, argmax agreement and peak GPU memory. It **exits non-zero** if any
  tensor differs, if max |Δlogit| exceeds one bf16 step (2⁻⁷ × max |logit|), or if any argmax
  differs.
- **02 clean.**
  1. Scores raw and chat formats on prompt-selection-500 only and picks the higher accuracy (tie:
     shorter mean prompt). The choice goes to `clean/prompt_choice.json`, which later stages read.
  2. Evaluates sst2-validation-872 and sst2-original-test-1820 and saves per-example margins.
  3. **Gate:** if validation accuracy is < 80%, it prints a warning, skips the benchmark, and
     `03` refuses to run. `INKLING2_IGNORE_GATE=1` overrides this after you have looked.
  4. Benchmark: 30 Option A and 10 Option B LoRA steps (batch 8, checkpointing on, chosen
     format). It reports measured seconds per step (mean and median of steps 2–N) and peak
     memory.
- **03a patterns** (CPU only; array task i = `inkling2_hpc_tasks.task(i)`, the same mapping as 03b).
  Needs only 00 (it can run while 01 and 02 run). Generates the pattern (regenerate + checksum
  storage), runs the 9-check audit, and writes `patterns/<task>/`:
  - `pattern.json` (recipe + per-record derived seed, source fingerprint, counts, transition SHA-256);
  - `audit.json`;
  - `record.json`, written last: the task, one SHA-256 per layer (over that layer's records, in
    order: `name|derived seed|source fingerprint|transitions SHA-256`), the SHA-256 of
    `pattern.json`, the pattern digest, the audit result, timings and a run record.

  A task whose `record.json` exists is skipped.
- **03b eval** (GPU; same index mapping). **Refuses to start**, before touching the GPU, if
  `record.json` is missing, or if `pattern.json`, the task, the region's layers or the checkpoint
  hashes disagree with it. It also refuses if the 80% gate failed. It does **not** re-run the
  audit. It loads the model and writes the faulty bf16 weights for the region's layers (other
  layers stay clean). While doing so it regenerates every record from (pattern seed, record name),
  checks it against the stored record checksum, and recomputes each layer's SHA-256 from the
  regenerated transitions. It **stops at the first layer** whose checksum differs from the 03a
  record. It then evaluates both test sets with the chosen format and records:
  - faulted cells and ±0 flips per region;
  - mean |change| of the decoded weight per fault and per value change, per region, in float32
    units before the bf16 cast;
  - the 03a record's SHA-256 and the verified layer checksums.

  A task whose `result.json` exists is skipped, so resubmitting the whole array is safe.
- **03 faults (deprecated).** The old single job: pattern, audit, build and evaluation in one GPU
  task, writing `pattern.json` and `audit.json` next to `result.json`. It still works and gives the
  same numbers for the same task (tested on the tiny model). Its results are marked
  `"pipeline": "03 (deprecated single job)"`.
- **04 collect.** Writes `summary/tasks.csv` (one row per task), `summary.csv`, `summary.json`
  and `summary.md`: mean ± SD (n − 1) over the 5 patterns per setting, for both test sets, with
  the clean accuracy on top. It **refuses (exit 2)** while any setting lacks a pattern;
  `--partial` reports such settings as "incomplete" without numbers. Result paths are unchanged
  (`faults/<task>/result.json`). It also refuses (exit 2) if a 03b result no longer matches its
  `patterns/<task>/record.json` (pattern digest, passed audit). `tasks.csv` has a `pipeline` column.

**Array: 55 tasks.**
- Adjacent p ∈ {0.0009, 0.01, 0.05, 0.10, 0.20}, region all: 25 tasks.
- CTT read noise ∈ {0, 0.92, 1.29, 1.76} µA, region all: 20 tasks.
- Adjacent p = 0.05 on regions looped and nonlooped: 10 tasks.

Each setting uses pattern seeds 0–4. A record's faults depend only on (seed, record name), so the
looped and nonlooped patterns of seed s are exactly the two parts of the region-all p = 0.05
pattern of seed s.

**Time per task, and GPU-hour / CPU-hour estimates.**

*Measured* with `scripts/profile_inkling2_fault_task.py` on real layer-0 codes on this Mac (Apple M3 Pro,
torch 2.14.1, 5 torch threads; one run per setting, seed 0): adjacent p = 0.01 and 0.20, CTT read noise 1.29 and
1.76 µA. The full table is in the script's output; the ranges below span the four settings.

| part | per layer (measured) | per region-all task (× 20 layers) | runs in |
|---|---:|---:|---|
| pattern generation | 8.1–14.2 s | 2.7–4.7 min | 03a |
| 9-check audit | 109–128 s | 36–43 min | 03a |
| per-layer checksums + pattern digest + write and hash `pattern.json` | 0.005–0.007 s | < 0.2 s | 03a |
| faulty-weight rebuild, old path (regenerate + apply + decode to bf16) | 10.3–11.6 s | 3.4–3.9 min | 03 |
| faulty-weight rebuild with 03b's per-layer checksum verification | 8.8–13.8 s | 2.9–4.6 min | 03b |
| clean decode only (reference) | 2.8 s | 0.9 min | — |
| model load (`from_pretrained`, 19.5 GB) | not measured | not measured | 03b |
| evaluation of the 2,692 test prompts | not measured | not measured | 03b |

- `pattern.json` is 282–294 KB per layer, about 5.8 MB per region-all task.
- Peak memory for one layer through the audit was 7.1 GB (RSS). The audit holds every layer's faulty packed
  tensors at once (0.51 GB per layer), so a region-all task should peak near 17 GB. That is an estimate,
  not a measurement; 03a asks for 64 GB.
- With 1 torch thread instead of 5 (`--threads 1 --skip-audit`, same settings), generation took 14–26 s per
  layer and the rebuild 15–28 s, about 1.7–2× slower. One generation (CTT 1.29 µA) took 77 s, an outlier
  this single run does not explain. More cores help, but less than linearly; 03a asks for 8 CPUs.
- The tiny model (`--tiny`: 6 layers × 4 experts, synthetic codes) runs every stage of a region-all task,
  including load and evaluation, in under 0.6 s. That checks the code path only; its seconds do not scale.
- **Model load and evaluation are unmeasured.** `02` records both (`load_seconds`, per-set `seconds`). The
  estimates below keep the earlier assumption of **15 min per task** for the two together.

Task counts in layers: 45 region-all tasks × 20 + 5 looped × 12 + 5 nonlooped × 8 = 1,000 layer-tasks.

| | old 03 (deprecated) | new 03a (CPU) | new 03b (GPU) |
|---|---:|---:|---:|
| per region-all task | 58–66 min (43–51 CPU-only + 15 assumed) | 39–47 min | 18–20 min (2.9–4.6 rebuild + 15 assumed) |
| whole array | **49–57 GPU-h** | **33–40 task-h** on 8-CPU tasks (261–317 core-h) | **16–18 GPU-h** |

- **GPU hours saved:** about 33–39 GPU-h, the pattern generation and audit that the old job ran while holding
  a GPU.
- **Hard ceilings** from the time limits: 03b 55 × 2 h = 110 GPU-h; 03a 55 × 3 h = 165 task-h. If `02`
  shows load + evaluation above ~90 min, raise 03b's `--time` before submitting.
- All CPU times assume cluster cores as fast as this Mac's. Core-hours count 8 allocated CPUs per task,
  even though torch used 5 threads here.
- **Does regeneration dominate 03b?** No, if the 15-min assumption for load + evaluation holds:
  regeneration with verification is 2.9–4.6 of 18–20 min (16–23%). Of the rebuild, 2.8 s per layer is the
  clean decode; the rest is regeneration, application and hashing. If evaluation turns out much faster,
  regeneration would become the largest part. Faster paths that keep the pattern bit-identical (proposed,
  **not implemented**):
  1. regenerate the records with a pool of worker processes, since each record has its own derived seed
     and is independent of the others; the job already holds 8 CPUs;
  2. overlap regeneration on the CPU with `from_pretrained`, which waits on disk and the GPU;
  3. have 03a store the faulty packed codes (0.51 GB per layer, about 10 GB per region-all task and
     about 510 GB for the array), so that 03b only hashes and decodes them. This needs scratch space.

  A GPU random generator would be faster still, but it would draw different faults. The patterns would
  then need a new version and a new audit.

**Command sequence on the cluster.** The branch was not pushed from here, so push `inkling2-mini`
first.

```bash
ssh <netid>@<login-host>
cd /scratch/$USER
git clone git@github.com:RoroDev2023/Fault-Tolerant-LoRA.git lora-fault-tolerance   # first time
cd lora-fault-tolerance && git fetch && git checkout inkling2-mini && git pull           # every time
cp hpc/cluster.env.example hpc/cluster.env && nano hpc/cluster.env                     # fill in, once
source hpc/cluster.env                                                                  # for $RESULTS_DIR below

mkdir -p "$RESULTS_DIR/logs" && bash hpc/00_setup.sh 2>&1 | tee "$RESULTS_DIR/logs/00_setup.log"      # ~20 GB download, login/transfer node
hpc/submit.sh hpc/00b_prefetch_kernels.sbatch                       # Step 15c-fix: GPU node with internet; every later job needs it
hpc/submit.sh hpc/01_load_check.sbatch
squeue -u $USER                                                     # wait until it is gone
sacct -j <jobid> --format=JobID,JobName,State,Elapsed,MaxRSS         # COMPLETED?
tail -n 5 "$RESULTS_DIR"/logs/ink2-01-load-<jobid>.out              # must end with LOAD CHECK PASSED

hpc/submit.sh hpc/02_clean.sbatch
squeue -u $USER
grep -E "Chosen format|accuracy|WARNING|s/step" "$RESULTS_DIR"/logs/ink2-02-clean-<jobid>.out
cat "$RESULTS_DIR/inkling2/clean/gate.json"                         # passed: true, or stop here and look

jid=$(hpc/submit.sh hpc/03a_patterns.sbatch --parsable)              # CPU-only array, 55 tasks (may start right after 00)
jid=${jid%%;*}; echo "$jid"                                         # 03a array job id (--parsable may add ";cluster")
squeue -u $USER
ls "$RESULTS_DIR"/inkling2/patterns/*/record.json | wc -l          # 55 when done
hpc/submit.sh hpc/03a_patterns.sbatch --array=<missing indices>     # only if some failed; finished ones are skipped

hpc/submit.sh hpc/03b_eval.sbatch --dependency=afterok:"$jid"       # GPU array; starts when every 03a task succeeded
squeue -u $USER                                                     # add --array=0-54%8 to cap concurrency
ls "$RESULTS_DIR"/inkling2/faults/*/result.json | wc -l            # 55 when done
hpc/submit.sh hpc/03b_eval.sbatch --array=<missing indices>         # only if some failed; finished ones are skipped
source .venv-inkling/bin/activate && python hpc/04_collect.py

# on your own machine:
scp -r <netid>@<transfer-host>:/scratch/<netid>/lora-fault-tolerance-results/inkling2/summary results/inkling2/hpc-summary
```

If an 03a task fails, `afterok` leaves the whole 03b array pending with reason
`DependencyNeverSatisfied`. Rerun the failed 03a indices, then `scancel` the pending 03b array and
submit it again (without the dependency, or with the new 03a job id). A 03b task never runs without
its record: it exits with an error naming the missing `record.json`.

**Logs:** `$RESULTS_DIR/logs/<job-name>-<jobid>.out`, and `<job-name>-<arrayjobid>_<task>.out`
for the arrays. Outputs are under `$RESULTS_DIR/inkling2/{setup,load_check,clean,patterns,faults,summary}`.

**Open, needs cluster information:**
- **Slurm settings:** account, partition and GPU gres or constraint names, and whether a QoS is
  needed (`SBATCH_EXTRA`).
- **Python 3.11:** whether a 3.11 module exists, or whether a conda or Singularity overlay should
  be used instead of a venv on scratch (inode quota).
- **CUDA build:** whether the default PyPI CUDA build of torch 2.14.1 suits the node driver; if
  not, set `TORCH_INDEX_URL`.
- **Download location:** whether the 20 GB download is allowed on a login node or must go
  through a transfer node or interactive job.
- **Scratch purge policy:** copy `summary/` and the run records out before files expire.
- **Array concurrency:** the cap (`%N`) the allocation allows.
- **CPU partition** for 03a (`CPU_PARTITION`), and whether its nodes are as fast per core as the
  M3 Pro the timings come from.

### Step 15c: what we did / what happened

**What we did.** We ran the jobs on NYU HPC, in this order:
1. setup;
2. hub-kernel prefetch;
3. load check (after the Step 15c-fix);
4. clean evaluation and LoRA timing benchmark;
5. the 55 CPU pattern tasks (03a);
6. the 55 GPU evaluation tasks (03b);
7. the collector (04).

Every GPU job used one NVIDIA H100 80GB HBM3. **No LoRA was trained**; only the step timings were measured. Logs:
`results/hpc/logs/` (git-ignored).

**Setup** (source: `docs/results/inkling2/setup/setup.json`; log `00_setup-25880634.out`):
- Ran on 2026-12-07 at commit `019e2c6`.
- Versions: Python 3.11.18, torch 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24.0), transformers 5.26.0, accelerate 1.16.0,
  peft 0.22.0, datasets 5.2.0, huggingface_hub 2.6.0, safetensors 0.8.0, kernels 0.19.1.
- Model snapshot `fcd43a42…` is 19,555,844,488 bytes in total, of which the weight file is 19,526,019,168 bytes. Its
  SHA-256 `65e60f51…39d1` equals the Hub LFS hash. `mtp.safetensors` was skipped.
- This job downloaded 262,593 model bytes, because the weights were already in the cache, and 4,822,876 dataset
  bytes.
- All four SST-2 sets were rebuilt with their recorded SHA-256 (5,000 / 872 / 1,820 / 500 rows).

**Hub kernels** (source: `docs/results/inkling2/setup/kernels.json`). The prefetch job 25885835 ended with `KERNELS OK`,
and every later job loaded these exact builds:

| repo | pinned revision | build folder | files | requested as |
|---|---|---|---:|---|
| `kernels-community/activation` | `4f0a0db9ca95992e611290b1c22809ff9e261117` | `torch-stable-abi210-cu130-x86_64-linux` | 8 | v2 |
| `kernels-community/einops` | `6e7a7a8cef4c5838c0048ed1e6d68159ffc21f62` | `torch-cuda` | 20 | dependency of mamba-ssm |
| `kernels-community/mamba-ssm` | `e0af59c9cc2e04cf9510f9a99246c7ed2d7a0256` | `torch214-cu130-x86_64-linux` | 43 | v7 |

Failed attempts, all fixed:
- Two load checks failed offline because kernels were not yet cached (jobs 25882412 for mamba-ssm v7, 25883062 for
  activation v2).
- The first prefetch (job 25885316) assumed one build folder for all three kernels.

**Clean model** (sources: `docs/results/inkling2/clean/prompt_choice.json`, `clean_eval.json`, `gate.json`; job
25887708, commit `d7df67b`):

| | raw (4-shot) | chat |
|---|---:|---:|
| prompt-selection-500 accuracy | **93.40%** (467/500) | 93.20% (466/500) |
| mean prompt length (tokens) | 123.1 | 52.1 |

- **Prompt choice.** The raw format was chosen (higher accuracy). Its four demonstrations are training rows 24783,
  23095, 19600 and 27751.
- **Labels.** " negative" = 152085 and " positive" = 151180, each a single token.
- **Clean accuracy:**
  - sst2-validation-872: **95.30%** (831/872; 2 ties; 14.5 s);
  - sst2-original-test-1820: **96.54%** (1,757/1,820; 30.0 s).
- **Load and memory.** Model load took 16.3 s; peak GPU memory was 54.59 GB allocated.
- **Gate.** The 80% gate passed.

**LoRA step timing** (sources: `docs/results/inkling2/clean/benchmark_A.json`, `benchmark_B.json`; batch 8, gradient
checkpointing, raw prompt):

| option | trainable params | steps | s/step, mean (median) of steps 2–N | peak GPU allocated (reserved) |
|---|---:|---:|---:|---:|
| A: attention q/k/v/o | 1,671,168 | 30 | **0.91** (0.79) | **57.11 GB** (57.36) |
| B: A + experts of layers 0–19 | 84,246,528 | 10 | **1.47** (1.44) | **60.42 GB** (60.78) |

**03a patterns** (CPU only; source: logs `ink2-03a-patterns-*.out`; array 25887954):
- All 55 tasks finished, and every audit passed all 9 checks.
- Per task: pattern generation took 149–684 s (median 436) and the audit 1,415–5,704 s (median 3,827). In total
  0.43–1.73 h per task, 62.1 task-hours for the array.
- That is above the Step 15c estimate of 39–47 min per task and 33–40 task-hours. The audit is the main cost.
- **Task 42** (`device-rn1.76ua-all-seed2`) timed out the first time:
  - job 25887997: generation took 7,544 s, and Slurm cancelled the job at its 3 h limit during the audit;
  - rerun, job 25931213: generation took 495 s, and the audit passed all 9 checks in 4,642 s;
  - both runs drew the same 2,578,266,180 faults.

**03b evaluation** (GPU; source: `timings` in `results/hpc/inkling2/faults/*/result.json`; array 25931253):
- All 55 tasks finished.
- Per task: model load 8.0–28.3 s (median 9.0), faulty-weight build 150–1,475 s (median 419), and both SST-2 sets
  45.1–46.4 s. Peak GPU memory was 54.18–54.66 GB allocated.
- These stages add up to 7.46 h for the array, a median of 7.9 min per task. Step 15c had assumed 15 min for load +
  evaluation; the measured value is about 1 min. Rebuilding the faulty weights dominates.
- Task 42's evaluation ran after its 03a rerun (job 25951119).

**Realized fault rates** (source: `docs/results/inkling2/summary/tasks.csv`):
- Adjacent tasks are within 0.000004 of the requested p.
- CTT read noise 0 / 0.92 / 1.29 / 1.76 µA gave 1.189% / 3.886% / 7.074% / 12.649% of cells. Step 15b estimated
  1.18%, 3.86%, 7.02% and 12.5% assuming equal use of every level.

**The whole sweep**: mean ± SD over the 5 patterns per setting, 55 tasks (source: `docs/results/inkling2/summary/summary.md`;
the per-task rows are in `tasks.csv`):

| setting | region | patterns | sst2-validation-872 acc % (mean ± SD) | sst2-original-test-1820 acc % (mean ± SD) |
|---|---|---:|---:|---:|
| clean (raw prompt) | — | — | 95.30 | 96.54 |
| adjacent p = 0.0009 | all | 5/5 | 95.53 ± 0.18 | 96.49 ± 0.19 |
| adjacent p = 0.01 | all | 5/5 | 95.60 ± 0.28 | 96.43 ± 0.15 |
| adjacent p = 0.05 | all | 5/5 | 95.30 ± 0.27 | 96.22 ± 0.21 |
| adjacent p = 0.1 | all | 5/5 | 95.16 ± 0.25 | 96.19 ± 0.11 |
| adjacent p = 0.2 | all | 5/5 | 95.46 ± 0.35 | 96.26 ± 0.31 |
| CTT read noise 0 µA | all | 5/5 | 95.39 ± 0.30 | 96.38 ± 0.18 |
| CTT read noise 0.92 µA | all | 5/5 | 95.41 ± 0.14 | 96.36 ± 0.12 |
| CTT read noise 1.29 µA | all | 5/5 | 95.46 ± 0.34 | 96.47 ± 0.05 |
| CTT read noise 1.76 µA | all | 5/5 | 95.30 ± 0.39 | 96.20 ± 0.08 |
| adjacent p = 0.05 | looped | 5/5 | 95.28 ± 0.29 | 96.37 ± 0.16 |
| adjacent p = 0.05 | nonlooped | 5/5 | 95.41 ± 0.30 | 96.32 ± 0.13 |

Every setting is within 0.35 pp of clean in mean accuracy:
- the largest drop is −0.35 pp on the test set (p = 0.1: 96.19%);
- the largest gain is +0.30 pp on validation (p = 0.01: 95.60%);
- the SDs are 0.05–0.39 pp.

Step 15d checks whether that means the model tolerates the faults, or that the faults never reached it.

## Step 15c-fix: diagnose the 01 load-check failure; pin the hub kernels; match transformers' decode

**Status.** The first HPC load check (`hpc/01_load_check.sbatch`, job 25883601, one H100, commit 019e2c6)
**failed**: logits over 20 prompts max |diff| 2.37465 (bf16 bound 0.2206), argmax 20/20, expert tensors
bit-identical: False (`layer00.w13`, `layer00.w2`, `layer01.w13`, `layer01.w2`, `layer02.w13`, ...), peak GPU
54.66 GB; transformers printed "Unknown quantization type, got modelopt ... we will skip the quantization".
In Part 2 our codec was bit-identical to `Inkling2LoopDequantizeExperts` called directly on layer 0, so the real
`from_pretrained` path differs from that direct call.

**Diagnostic result** (`hpc/01b_decode_diag.sbatch`, job 25885846, real checkpoint, one H100):
- transformers 5.26.0's loader casts every expert source tensor (U8 codes, F8_E4M3 block scales, F32 amax,
  F32 outer-scale denominator) to bf16 **before** `Inkling2LoopDequantizeExperts`; the op then computes in
  float32 (`core_model_loading.py` 804-815);
- variants `sources_cast_to_param_dtype` and `amax_cast_to_param_dtype_only` are bit-identical to the runtime
  tensors of layers 0, 1 and 19, w13 and w2 (0 differing elements); our decode at that time
  (fp32 amax / denominator) differed in 21-25% of elements (21.1-25.1% per tensor in `decode_diag.json`), by at most 1 bf16 ULP;
- logits on the 20 prompts: closest variant max |diff| 0, our decode at that time 2.37; argmax 20/20 for both;
- peak GPU memory 59.44 GB in the diagnostic job.

**Decision: match transformers.** The default NVFP4 decode (`fault_lora.memory.nvfp4_codes`,
`DEFAULT_DECODE = "sources_cast_to_param_dtype"`) now does what `from_pretrained` does: round the block scale,
amax and denominator to the param dtype (bf16) first, then the op's float32 math
`(E2M1 * block_scale) * (amax / den)`, then one cast to bf16. It is used by `write_expert_weights`,
`faulty_decoded`, the load check, the 03a audit, 03b and the deprecated 03, by default. The old decode
(`fp32_scales`: fp32 amax / denominator) is kept only behind an explicit `--decode fp32_scales` (or
`decode="fp32_scales"` in code). The codes are uint8 values that survive the bf16 cast exactly, and fp8 e4m3
scales are exact in bf16, so in practice only amax and the denominator round.

- Fault injection is unchanged: faults act on the 4-bit codes (`faulty_packed`, no decode input), before
  decoding; the decode variant only sets how (faulty) codes become bf16 weights. Pattern generation, seeds,
  checksums and the 9-check audit logic are untouched. The fault-change statistics use the scales as the
  decode uses them.
- Every run record has `expert_decode` (variant, whether it is the default, description); the load check, the
  03a pattern records (`record.json`), the 03b results and the 03 results have it too. 03b refuses, before the
  GPU, a `--decode` different from the one in its 03a record.
- `scripts/verify_inkling2_codec.py` (Part 2's check) now reports both: on the real layer-0 slice (run here on
  CPU) the default decode is bit-identical to the op on bf16-cast sources, and `fp32_scales` to the op on the
  stored tensors, for w13 and w2.
- **Note for the paper:** the expert weights are decoded as transformers 5.26.0 loads Inkling 2 Mini: the
  per-expert amax and the outer-scale denominator (and the fp8 block scales, which are exact) are rounded to
  bf16 before dequantization. Both fault-free and faulty weights use this decode.

### Task 1: decode diagnostic (`hpc/01b_decode_diag.sbatch`, not run here)

`scripts/diag_inkling2_decode.py` (1 H100, 64 GB RAM, 30 min, offline):

- **a.** loads the model with `H.load_model` (the same `from_pretrained` call as 01) and reports, for layers 0, 1
  and 19, every expert parameter and buffer: name, shape, dtype, device, tensor class, bf16 / fp32 / still
  quantized, |max|, finiteness, SHA-256, and whether it still equals the tensor the loader handed to the model;
- **b.** traces the loading path with read-only wrappers (`LoaderTrace` in
  `src/fault_lora/evaluation/inkling2_decode_diag.py`): the stored dtype and the materialized dtype of every
  expert checkpoint tensor, every `Inkling2LoopDequantizeExperts` / `Interleave` call (input and output dtypes,
  shapes, devices, torch default dtype), the expert-related missing / unexpected / mismatched keys and conversion
  errors; for the traced layers it keeps the op's received inputs and re-runs the op's statements on the first
  chunk, recording each intermediate's dtype (checked bit-identical to the op's own output). It prints file and
  line of each statement on the path in the installed transformers (5.26.0: `core_model_loading.py` 1919, 1924,
  1951 loader cast; 1466 `tensor.to(device, dtype)`; 794–815 the op; 250 `Interleave`;
  `conversion_mapping.py` 2860, 2870 the mapping);
- **c.** decodes the same tensors from the checkpoint with 11 math variants (ours on GPU and on CPU;
  transformers' order in fp32; every step in bf16; two other fp32 orders; no outer scale; all sources cast to the
  param dtype first; only amax cast; only the denominator cast; transformers' op on the checkpoint tensors), plus
  transformers' op on the inputs it actually received, times every layout (w13: concatenated gate/up = current,
  interleaved as stored, the inverse reorder, and the two transposes; w2: as stored, transposed). Per pair:
  bit-identical, fraction of differing elements, max |diff|, max ULPs of the runtime dtype, and 5 sample elements
  (the 5 largest ULP differences) with code, block scale, amax, denominator, fp32 outer factor, exact float64
  value, ours, theirs and both bit patterns;
- **d.** writes the closest variant (most tensors bit-identical, then fewest differing elements, then smallest
  max ULP; checkpoint-computable variants only) into all 20 NVFP4 layers and repeats the 20-prompt logit
  comparison; the same for our current decode as a same-job baseline;
- **e.** writes `$RESULTS_DIR/inkling2/diag/decode_diag.json` and prints a summary ending in `DIAG DONE`.

The variants are hypotheses to be measured, none is assumed. One measurement made here, on CPU, on a **tiny
synthetic** NVFP4 checkpoint (the tiny model's experts replaced by random codes, fp8 scales and non-bf16-exact
amax), through the real transformers 5.26.0 `from_pretrained` path (`tests/test_inkling2_decode_diag.py`): the
loader materialized every expert source tensor as bfloat16 (U8, F8_E4M3 and F32 → bf16); the runtime tensors were
**not** bit-identical to `ours_current`, and were bit-identical to `amax_cast_to_param_dtype_only`,
`sources_cast_to_param_dtype` and the op on its received inputs. This says nothing yet about the real
checkpoint; `01b` measures that.

### Task 2: pinned hub kernels

`from_pretrained` on CUDA needs three hub kernels. Pinned per kernel: repo, revision and build folder, as measured
with `ls` in the cluster's cache that job 01 (25883601) loaded them from:

| repo | revision | build folder | requested by transformers 5.26.0 |
|---|---|---|---|
| `kernels-community/activation` | `4f0a0db9ca95992e611290b1c22809ff9e261117` | `torch-stable-abi210-cu130-x86_64-linux` | version 2 (`SiLU`) |
| `kernels-community/einops` | `6e7a7a8cef4c5838c0048ed1e6d68159ffc21f62` | `torch-cuda` | dependency in mamba-ssm's build metadata |
| `kernels-community/mamba-ssm` | `e0af59c9cc2e04cf9510f9a99246c7ed2d7a0256` | `torch214-cu130-x86_64-linux` | version 7 (`causal_conv1d_fn`, `causal_conv1d_update`) |

The `kernels` package itself is pinned too: `kernels==0.19.1` in `requirements-inkling.txt` (the version in the
local `.venv-inkling`; confirm the cluster's with `pip show kernels`).

The first `00b` run (job 25885316) failed in `require_kernels`: the check assumed one build folder,
`torch214-cu130-x86_64-linux`, for all three kernels. Fixed by the per-kernel pins above.

- `hpc/00b_prefetch_kernels.sbatch` (GPU node **with internet**, after `00_setup.sh`): downloads exactly these
  revisions' pinned build folders into the kernels cache (`$KERNELS_CACHE`, else `$HF_HOME/hub`), points the `refs/vN`
  files that offline loading resolves (`kernels/_internals/_versions.py`) at them, checks files and refs, then
  imports each requested kernel in an offline subprocess and fails unless every loaded build (dependencies
  included) is a pinned (revision, build folder). It records the Hub's current `v*` branch heads for comparison and
  writes `$RESULTS_DIR/inkling2/setup/kernels.json`.
- Every job checks the cache before doing any work (`_common` in `scripts/hpc_inkling2.py`, and the diagnostic)
  and every `run_record` has a `kernels` field: the `kernels` package version, and per kernel repo, revision,
  pinned build folder, the build folder the `kernels` package selects on this node, SHA-256 over the build
  folder's files, refs, kernel dependencies. The selection is asked from the package (`get_variants_local` +
  `resolve_variant` on the snapshot, the calls its offline resolver `resolve_hub_cache_kernel` makes), not
  guessed; it must equal the pinned folder on any node with a visible GPU (and always in `00b`). On CPU-only
  nodes (03a) it is recorded, not enforced: those jobs load no kernel, and the choice depends on the node's CUDA
  runtime. A job stops with a message naming each problem (wrong `kernels` version, missing build folder with
  the folders actually present, selected build differs, `refs/vN -> <other>`, dependency at another revision, a
  requested kernel without a pin) and pointing to `00b`. Only `setup` and
  `prefetch_kernels` record without failing. The check reads files only; it imports nothing.
- Files: `src/fault_lora/evaluation/inkling2_kernels.py`, `hpc/00b_prefetch_kernels.sbatch`,
  `scripts/hpc_inkling2.py prefetch-kernels`.

### Tests

- `tests/test_inkling2_decode_diag.py`: a fake runtime tensor equal to each variant × layout is reported
  bit-identical and the closest pick is bit-identical; other variants are not; the global choice finds a
  planted variant; ULP distance (±0 differ in bits by 0 ULP); every layout's index map; sample provenance on
  planted 1/2/3-ULP changes; the loader trace on the tiny checkpoint (12 op calls, 6 `Interleave` calls, received
  inputs reproduce the runtime tensors, wrappers removed afterwards); the whole script end to end on CPU.
- `tests/test_inkling2_kernels.py`: a fake kernels cache with each kernel in its own build folder passes (one
  case per kernel); the right revision in another build folder fails (one case per kernel); a runtime selection
  different from the pin fails when enforced and is only recorded otherwise; `selected_build` returns what
  `kernels`' `resolve_variant` picks; a different `kernels` version fails; a missing kernel, another revision,
  a dependency at another revision and an unpinned requested kernel each fail with their message; the installed
  transformers requests activation v2 and mamba-ssm v7; `run_record` fails for jobs, records for setup, and
  carries repo, revision and build per kernel.
- `tests/test_inkling2_decode_default.py`: on the tiny NVFP4 checkpoint, the default `write_expert_weights`
  is bit-identical to transformers' `from_pretrained` for all 6 layers × w13/w2; `decode="fp32_scales"`
  reproduces the old arithmetic (written out independently) and differs from `from_pretrained`; for both
  decodes the faulty weight is the decode of the faulty codes and decoded values change only where a code
  changed; the `load-check` stage on the tiny checkpoint passes with logits max |diff| 0 by default and fails
  its bit-identical gate with `--decode fp32_scales`. `tests/test_nvfp4_codes.py`: default = op on bf16-cast
  sources, `fp32_scales` = op on stored sources. Stage smoke test: 03a records and 03b results name the decode;
  03b refuses a different `--decode` before the GPU.
- Results: `tests/test_inkling2*.py` + `tests/test_nvfp4_codes.py` 91 passed in `.venv-inkling` (shellcheck
  0.11.0 on PATH, so the shellcheck test ran); main `.venv` 264 tests OK, 38 skipped (the Inkling tests that need
  transformers). Hash-pinned files and the main `.venv` unchanged.

### Commands (on the cluster, after `git pull` on `inkling2-mini`)

```bash
source hpc/cluster.env
hpc/submit.sh hpc/00b_prefetch_kernels.sbatch                       # GPU node with internet
tail -n 8 "$RESULTS_DIR"/logs/ink2-00b-kernels-<jobid>.out          # must end with KERNELS OK
hpc/submit.sh hpc/01b_decode_diag.sbatch
tail -n 60 "$RESULTS_DIR"/logs/ink2-01b-diag-<jobid>.out            # summary, ends with DIAG DONE
# copy back: $RESULTS_DIR/inkling2/diag/decode_diag.json and $RESULTS_DIR/inkling2/setup/kernels.json
```

Rerun the load check with the new default decode; it must end with `LOAD CHECK PASSED` and logits max |diff| 0
(its gate still requires every expert tensor of layers 0-19 to be bit-identical):

```bash
cd /scratch/$USER/lora-fault-tolerance && git pull && source hpc/cluster.env
hpc/submit.sh hpc/01_load_check.sbatch
tail -n 6 "$RESULTS_DIR"/logs/ink2-01-load-<jobid>.out              # Decode variant: sources_cast_to_param_dtype ... LOAD CHECK PASSED
```

If `00b` cannot reach the Hub from a GPU node, it fails at the download; then the kernels must be prefetched
from a node that has both, or the GPU partition's internet access must be confirmed.

### Step 15c-fix: what we did / what happened

**The failure** (log `ink2-01-load-25883601.out`; job 25883601 on gh003, commit `019e2c6`). The first load check that
reached the comparison failed. It compares the model as transformers loads it with the model rebuilt by our code:
- over 20 prompts, max |logit diff| was **2.37465**, above the bf16 bound of 0.2206;
- the argmax still agreed on 20/20 prompts;
- the expert tensors were not bit-identical (`layer00.w13`, `layer00.w2`, `layer01.w13`, …);
- peak GPU memory was 54.66 GB.

The log ends `LOAD CHECK FAILED … Do not run later stages`, and nothing downstream was run.

**The diagnostic** (source: `docs/results/inkling2/diag/decode_diag.json`; job 25885846, commit `859235a`, layers 0, 1
and 19, 135 s, peak GPU memory 59.44 GB):
- **The loader casts first.** transformers casts every expert source tensor to bf16 before dequantizing: the U8
  codes, the F8_E4M3 block scales, the F32 `amax` and the F32 denominator. That covers 176 expert checkpoint keys,
  and the op received bf16 inputs in every traced call.
- **Which variants match.** Two variants were bit-identical to the live weights in all 6 traced tensors (0 differing
  elements, 0 ULP): `sources_cast_to_param_dtype` and `amax_cast_to_param_dtype_only`. So did transformers' op run on
  the inputs it actually received.
- **Our old decode was off by 1 bf16 step.** It kept `amax` and the denominator in fp32. It differed in 21.1–25.1% of
  elements per tensor (716,737,552 elements over the 6 tensors), by at most 1 bf16 ULP.
- **Why Step 15b missed it.** Transformers' op called directly on the stored (fp32) checkpoint tensors gives the same
  result as our old decode, and that is the comparison Step 15b made.
- **Logits on the 20 prompts:** the matching variant gives max |diff| **0.0**; the old decode 2.3746.

**Decision.** The default decode became `sources_cast_to_param_dtype` (commit `d7df67b`). It rounds the block scale,
`amax` and denominator to bf16 first, like `from_pretrained`. Clean and faulty weights both use it.

**The passing load check** (source: `docs/results/inkling2/load_check/load_check.json`; job 25887329 on gh015, commit
`d7df67b`):
- max |logit diff| **0.0** over 20 prompts (bound 0.2206; largest |logit| 28.24);
- argmax 20/20;
- all 40 expert tensors of layers 0–19 bit-identical;
- model load 9.6 s, peak GPU memory 54.59 GB allocated;
- the log ends `LOAD CHECK PASSED`.

Every later job records `expert_decode: sources_cast_to_param_dtype`.

## Step 15d: do the faults reach the evaluated Inkling 2 Mini? Positive controls and sensitive damage measures (code only)

**Why.** The 55-task 03a+03b sweep (HPC, commit `d7df67b`) reported no SST-2 accuracy loss at any setting. As
reported from `RESULTS_DIR/inkling2/summary/` (not in this checkout): clean 95.30 / 96.54% (val-872 / test-1820),
and every adjacent p = 0.0009–0.20 and CTT read-noise 0–1.76 µA setting within 0.35 pp of clean (SD 0.05–0.39 pp
over 5 patterns; corrected from "about 0.3 pp, SD 0.1–0.4" once the summary files were copied back). The pattern statistics are real: at p = 0.2, about 4.08e9 faults in 20.38e9 cells. Before reading
this as fault tolerance, Step 15d adds proof that the faults reach the evaluated model, positive controls, and damage
measures more sensitive than accuracy. **Nothing here was run on the real model.** Everything was checked on the
tiny model on CPU.

**Unchanged:**
- hash-pinned files: all 100 files recorded by run records still match;
- the main `.venv`, which still equals the lockfile. The main suite passes under `unittest`: 274 tests, 46 skipped.

### Task 1: "faults reached the model" check (`src/fault_lora/evaluation/inkling2_reach.py`)

Every job that builds faulty weights runs this check before it evaluates: 03b (`eval-task`, permanently) and the new
03c, 05 and 06. The deprecated single job 03 (`fault-task`) does not.

- **Expected count.** While the faulty weights are built, the `ExpectedChanges` hook sees every regenerated,
  checksum-verified fault. It computes the decoded value before and after, as
  (E2M1[level] × block scale) × (amax / denominator) in float32, cast to the live parameter dtype (bf16), exactly
  as `nvfp4_codes.decode_codes` does. It counts the faults whose two bf16 values differ. Not counted:
  - −0/+0 flips;
  - faults whose values round to the same bf16 number.

  `value_changes_lost_in_cast` records the second group.
- **Measured count.** The clean codes are decoded again on CPU, independent of the model. That decode is compared, by
  value (so −0 = +0), with the **live** `gate_up_proj` / `down_proj` of layers 0–19 of the model object that is then
  evaluated. Per tensor it records:
  - differing elements, which must equal the expected count, tensor by tensor (`all_tensors_match`, mismatches listed);
  - the qualified parameter name (proof of which tensor was read);
  - mean |w|, RMS, ‖W_faulty − W_clean‖, ‖W_clean‖ and the relative Frobenius error;
  - mean |change| per fault, and that over mean |w| (all in bf16 units, i.e. after the cast).
- **Logits.** Before the build, the same model object runs 5 fixed prompts (the first 5 sentences of
  sst2-validation-872 in the chosen prompt format, one at a time, no padding). It runs them again after the build.
  The check records max |logit diff| over the full vocabulary, per prompt and overall, and whether the argmax changed.
- **Failure rule.** The job exits with an error, and does not evaluate, when value-changing faults exist but
  0 elements differ. **One rule added beyond the request:** it also fails when elements differ but the logits are
  bit-for-bit unchanged. That is exactly what the tiny-model fixture showed (below).
- **Where the record goes.** 03b writes it to `result.json` under `"reach"`; on failure it writes
  `reach_failed.json`. 03c writes `faults/<task>/reach.json`, with `"passed": false` on failure.

**Measured on the tiny model (CPU).** The test fixture's synthetic NVFP4 codes used the real outer denominator
(2688). Its decoded expert weights are then about 2.4e-5 in mean |w|. A p = 0.2 pattern changed the live weights
(element counts matched) but **no logit changed** (max |diff| 0.0): the expert contribution vanished in float32
rounding against the residual stream. With denominator 1 (mean |w| 0.064) the same pattern moved the logits by
0.24. The weight check alone cannot tell these cases apart, so the logits rule exists. Task 3 measures the real
model's weight scale. The fixture now takes `outer_denominator` (`tests/test_inkling2_sst2_lora.py`), and the Step 15c
smoke tests use 1.0.

### Task 2: positive controls (`inkling2_controls.py`, `hpc/05a_control_patterns.sbatch`, `hpc/05_controls.sbatch`)

All controls use seed 0 and layers 0–19, one H100 each. Each records:
- the Task 1 check;
- both SST-2 accuracies, with per-example margins (`margins_*.json`) and the margin comparison with clean;
- the relative Frobenius error and mean |w| (Task 3);
- perplexity and hidden-state cosine come from 06.

| index | control | how |
|---:|---|---|
| 0 | adjacent p = 0.5, region all | 03a-style generation + 9-check audit + layer checksums in 05a (`patterns/adjacent-p0.5-all-seed0/`); verified like 03b |
| 1 | adjacent p = 1.0 (every cell) | same (`patterns/adjacent-p1-all-seed0/`) |
| 2 | random codes | every code replaced by a uniform 4-bit code; record (layer, tensor, expert) has its own generator, seed `sha256('fault_lora.inkling2.control.random_codes.v1|0|<record name>')` |
| 3 | zero codes | every code set to code 0 (+0); every expert weight of layers 0–19 decodes to +0 |

Controls 2 and 3 are deterministic transforms of the packed codes; scales are untouched. `controls/<name>/transform.json`
records, per (layer, tensor):
- the SHA-256 of the transformed packed bytes, and of the source bytes;
- changed codes and the code histogram;
- the expected value changes after the cast;
- a digest over all of these.

### Task 3: weight-scale context (`hpc/03d_weight_stats.sbatch`, CPU only, no GPU time)

`weight-stats` decodes the clean experts (bf16) and the 03a patterns adjacent p = 0.01 / 0.05 / 0.2 seed 0, from
regenerated, checksum-verified transitions. Per layer 0–19 and overall it reports:
- mean |w| and RMS;
- relative Frobenius error ‖W_faulty − W_clean‖ / ‖W_clean‖;
- mean |change| per fault ÷ mean |w|.

The same quantities are also measured from the live parameters in every GPU job's `reach` record, so the two can be
cross-checked.

### Task 4: sensitive damage measures

- **a. Margins** (`inkling2_damage.py`, standard library). 03b has saved per-example margins since Step 15c
  (`faults/<task>/margins_<set>.json`, the same writer as clean), so **no 03b rerun is needed for margins**.
  `07_collect_controls.py` lists every run whose margins files are missing. Against clean, per test set, it reports:
  - mean margin shift, and mean |shift|;
  - mean shift toward the correct label (negative = damage);
  - flips right→wrong and wrong→right.
- **b. Perplexity** (`hpc/06_ppl.sbatch`, 7 tasks: clean, adjacent p = 0.05 and 0.2 seed 0, the four controls).
  - Data: WikiText-2 raw test, `Salesforce/wikitext` at revision `b08601e04326c79dfdd32d625aee71d232d685c3`, file
    `wikitext-2-raw-v1/test-00000-of-00001.parquet`, SHA-256 `5f1bea06…6d91` (checked on every read).
  - Text: `"\n\n".join(rows)`, tokenized with the snapshot tokenizer, no special tokens.
  - Windows: the first 100 non-overlapping windows of 1024 tokens (stride 1024) = 102,400 tokens, 102,300 predicted.
  - Result: exp(mean NLL). `00c_setup_wikitext.sh` downloads the file on a login node and records the token-window
    SHA-256, which 06 re-checks.
- **c. Hidden-state drift** (in 06). Cosine similarity of the last hidden state vs clean on 20 fixed prompts (the
  first 20 of sst2-validation-872; the Task 1 prompts are the first 5 of these).
  - "Last hidden state" is the input of `lm_head` at the last prompt token: the text model's `last_hidden_state`
    after its final norm. A test checks that softcap(lm_head(state)) reproduces the logits bit for bit.
  - The clean reference comes from the same job, before the build. The clean task compares two clean passes, which
    gives the noise floor.

**One table** (`hpc/07_collect_controls.py`, standard library). Columns: setting, live elements differing and whether
that equals the expected count, relative Frobenius error, SST-2 val/test, flips, margin shift, shift toward the label,
WikiText-2 perplexity, hidden cosine.
- Grid rows average over the patterns found. Perplexity and cosine are seed 0 only.
- Output: `summary/controls_table.{md,csv,json}`, plus the Task 3 per-layer table when `weight_stats.json` exists.

### Files

| File | Role |
|---|---|
| `src/fault_lora/evaluation/inkling2_reach.py` | Task 1: `ExpectedChanges`, `reach_check`, `require_reached`, `forward_probe`, `compare_probe` |
| `src/fault_lora/evaluation/inkling2_controls.py` | control grid, `TransformedSource` (random / zero codes), `transform_record`, WikiText-2 + `perplexity`, `weight_stats` |
| `src/fault_lora/evaluation/inkling2_damage.py` | margins comparison and the controls table (standard library) |
| `scripts/hpc_inkling2.py` | 03b runs Task 1; new `reach-task`, `control-pattern-task`, `control-task`, `setup-wikitext`, `ppl-task`, `weight-stats` |
| `hpc/00c_setup_wikitext.sh`, `03c_reach.sbatch`, `03d_weight_stats.sbatch`, `05a_control_patterns.sbatch`, `05_controls.sbatch`, `06_ppl.sbatch`, `07_collect_controls.py` | the new jobs |
| `tests/test_inkling2_reach.py` | tiny model: check passes on a faulty model and its counts equal an independent decode; **a clean model passed as faulty is caught**; faults written into a copy are caught; unchanged logits are caught; random codes are exactly the recorded uniform codes; zero codes give +0 everywhere and reach the model; CPU smoke run of 03b/03c/03d/05a/05/06/07 |
| `tests/test_inkling2_damage.py` | flips, shifts, missing-margins listing (main `.venv`) |

The Inkling tests in `.venv-inkling` pass: 95, 1 skipped, including the 10 new ones and the updated job-resources test.

### Commands on the cluster, in order (after `git pull` on `inkling2-mini`)

```bash
source hpc/cluster.env
bash hpc/00c_setup_wikitext.sh                                   # login node, internet: WikiText-2 file + token windows
hpc/submit.sh hpc/03d_weight_stats.sbatch                        # CPU: Task 3 (needs the 03a records)
hpc/submit.sh hpc/05a_control_patterns.sbatch                    # CPU: p = 0.5 / 1.0 patterns + audit  -> <A>
hpc/submit.sh hpc/03c_reach.sbatch --array=5,10,20               # GPU: Task 1 on p = 0.01/0.05/0.2 seed 0 first
hpc/submit.sh hpc/05_controls.sbatch --dependency=afterok:<A>    # GPU: 4 controls
hpc/submit.sh hpc/06_ppl.sbatch --dependency=afterok:<A>         # GPU: 7 perplexity / drift tasks
hpc/submit.sh hpc/03c_reach.sbatch                               # GPU: the remaining 52 (finished ones are skipped)
python hpc/07_collect_controls.py                                # one table
```

Each job's log prints a `Task 1:` line, e.g. `Task 1: N live expert elements ... differ ... expected N ...`. If a
job instead exits with `FAULTS DID NOT REACH THE EVALUATED MODEL`, the 03b accuracies measure the clean model.

### Time estimate (not measured on the real model)

These use the Step 15c local timings (rebuild with checksum verification 2.9–4.6 min, clean decode 0.9 min) and its
**15 min** assumption for model load + both SST-2 sets. `02`/`03b` record the real `load_seconds` and `evaluate_seconds`
in `result.json`, which can replace the assumption.

| job | tasks | per task | total |
|---|---:|---|---|
| 03c reach | 55 (or 3 first) | load + rebuild 3–5 + reach check ~2 + val-872 rescore: ~12–22 min | 11–20 GPU-h (0.6–1.1 for 3) |
| 05 controls | 4 | 15 + rebuild/transform 3–10 + 2: ~20–30 min | 1.3–2 GPU-h |
| 06 perplexity | 7 | load + rebuild 0–10 + 102k-token forward + 20 probes: ~12–25 min | 1.4–3 GPU-h |
| **GPU total** | | | **~14–25 GPU-h** (≈ 3.5–6 if 03c runs only the 3 seed-0 tasks) |
| 05a patterns (CPU) | 2 | generation + audit; p = 1 selects all 20.4e9 cells (5× the faults of p = 0.2); not timed | ≤ 2 × 6 h limit |
| 03d weight stats (CPU) | 1 | clean decode + 3 regenerations | < 1 h |

Hard ceilings from the time limits: 03c 82.5, 05 8, 06 10.5 GPU-h.

### Step 15d: what we did / what happened

**What we did.** On 2026-12-08, at commit `81f214c`, we ran:
- the WikiText-2 setup (00c) on a login node;
- the weight statistics (03d, CPU, job 25976956, 1,556 s);
- the two control patterns (05a, CPU);
- the reach check (03c) for **seed 0 of p = 1%, 5% and 20% only** (tasks 5, 10, 20);
- the 4 controls (05) and the 7 perplexity tasks (06).

**The other 52 03c tasks were not run**, so the 03b results of those tasks have no reach record. Neither do any of
the CTT tasks. No job failed, and no log contains `FAULTS DID NOT REACH THE EVALUATED MODEL`.

The two control patterns from 05a:
- p = 0.5: 10,192,104,612 faults, generated in 605 s; audit passed all 9 checks in 4,028 s;
- p = 1.0: 20,384,317,440 faults, generated in 977 s; audit passed all 9 checks in 6,054 s.

The recorded stage times add up to 0.44 h for the three 03c tasks, 1.67 h for 05 and 1.32 h for 06.

**Task 1: the faults reach the evaluated model** (sources: `docs/results/inkling2/faults/<task>/reach.json`).
"Elements differing" counts the live bf16 expert elements of layers 0–19 (20,384,317,440 in all) that differ from a
separate clean decode on CPU. The expected count is the number of value-changing faults after the bf16 cast.

| setting (seed 0) | faults | ±0 flips | expected | elements differing | all 40 tensors match | rel. Frobenius error | max \|logit diff\|, 5 prompts | argmax unchanged | hidden cosine, 5 prompts (mean / min) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| adjacent p = 0.01 | 203,853,150 | 7,037,548 | 196,815,602 | **196,815,602** | yes | 0.0365 | 1.841 | 5/5 | 0.9954 / 0.9925 |
| adjacent p = 0.05 | 1,019,227,955 | 35,186,952 | 984,041,003 | **984,041,003** | yes | 0.0817 | 1.596 | 5/5 | 0.9951 / 0.9939 |
| adjacent p = 0.2 | 4,076,871,201 | 140,740,896 | 3,936,130,305 | **3,936,130,305** | yes | 0.1633 | 3.853 | 5/5 | 0.9839 / 0.9722 |

- **No change was lost in rounding.** In all three runs, no value change disappeared in the bf16 cast
  (`value_changes_lost_in_cast` 0), and no live weight was NaN or inf.
- **Logit scale.** The largest clean logit on these prompts is 27.61.
- **03b used these same weights.** 03c rebuilt each model from the 03a record and re-scored sst2-validation-872. It
  got the same accuracy as 03b (95.30%, 95.53%, 95.87%), 872/872 identical predictions, and a max |margin diff| of
  0.0 against the 03b margins. So these three 03b accuracies were measured on these faulty weights.

**Task 3: weight scale** (sources: `docs/results/inkling2/weight_stats/weight_stats.json` from CPU job 03d; the same
numbers appear in the live-model `reach.json`):
- **Clean expert weights, layers 0–19:** mean |w| **0.018721**, RMS **0.024051**.
  - Per layer, mean |w| ranges over 0.01859–0.01875.
  - Per tensor, `gate_up_proj` has mean |w| 0.01643–0.01649 and `down_proj` 0.02289–0.02332.
  - That is roughly 780 times the 2.4e-5 of the tiny test fixture that motivated the logits rule.
- **Size of one fault:** mean |change| per fault is **0.00724**, which is **0.387 × mean |w|**, at p = 0.01, 0.05
  and 0.2.
- **Relative Frobenius error:** 0.0365, 0.0817 and 0.1633 at those three rates. The per-layer values stay within
  0.0365–0.0366, 0.0816–0.0818 and 0.1632–0.1636.
- **The CPU and GPU measurements agree.** 03d (CPU) and 03c (live GPU parameters) report the same mean |w|, RMS,
  relative Frobenius error and change per fault.

**Task 2 + 4: controls and sensitive measures** (sources: `docs/results/inkling2/summary/controls_table.md`, built by
`hpc/07_collect_controls.py`; `results/hpc/inkling2/controls/*/result.json` and `ppl/*/result.json`). How to read
it:
- **Mixed sources in the p = 0.05 and 0.2 rows.** Their SST-2, flip and margin columns are means over 5 patterns.
  Their elements-differing, perplexity and cosine columns are seed 0 only. The p = 0.5 / 1.0 rows and the controls
  are seed 0.
- **Flips** are counted against the clean predictions: R→W = right to wrong, W→R = wrong to right.
- **Margin.** margin = logp(" positive") − logp(" negative"). A negative shift toward the label means damage.
- **Perplexity** is WikiText-2 over 102,300 predicted tokens. **Hidden cosine** is over 20 prompts. The clean run
  gives 1.0000 for both the mean and the minimum, and max |logit diff| 0.0, so the noise floor is zero.

| setting | elements differing (= expected) | rel. Frobenius | SST-2 val / test % | flips val (R→W / W→R) | flips test (R→W / W→R) | margin shift val / test | shift toward label val / test | WikiText-2 ppl | hidden cos mean / min |
|---|---:|---:|---|---|---|---|---|---:|---|
| clean | 0 | 0 | 95.30 / 96.54 | — | — | — | — | **7.449** | 1.0000 / 1.0000 |
| adjacent p = 0.05 | 984,041,003 (yes) | 0.0817 | 95.30 / 96.22 | 5.0 / 5.0 | 11.4 / 5.6 | −0.115 / −0.125 | −0.097 / −0.094 | 7.470 | 0.9927 / 0.9840 |
| adjacent p = 0.2 | 3,936,130,305 (yes) | 0.163 | 95.46 / 96.26 | 5.0 / 6.4 | 13.8 / 8.8 | −0.234 / −0.249 | −0.159 / −0.165 | 7.549 | 0.9834 / 0.9722 |
| adjacent p = 0.5 | 9,840,312,088 (yes) | 0.258 | 95.76 / 95.99 | 9 / 13 | 21 / 11 | 0.070 / 0.056 | 0.167 / 0.141 | 7.755 | 0.9716 / 0.9135 |
| adjacent p = 1.0 (every cell) | 19,680,744,484 (yes) | 0.365 | **94.38 / 95.49** | 22 / 14 | 38 / 19 | −0.321 / −0.332 | −0.959 / −0.986 | **8.596** | 0.9630 / 0.9184 |
| random 4-bit codes | 19,022,252,484 (yes) | 1.45 | **50.92 / 49.89** | 413 / 26 | 881 / 32 | 0.926 / 0.862 | −3.461 / −3.484 | **373.668** | 0.3976 / 0.3313 |
| all codes +0 | 18,977,061,259 (yes) | 1 | **50.92 / 49.89** | 413 / 26 | 881 / 32 | 1.120 / 1.068 | −3.466 / −3.497 | **277.380** | 0.4197 / 0.3377 |

More detail from the same files:
- **Changed codes in the controls** (`controls/*/transform.json`): random codes changed 19,110,215,015 of
  20,384,317,440 codes; zero codes changed 19,680,670,349. Both checksum digests are recorded (`acf67743…`,
  `b74ed1cd…`), and the scales were untouched.
- **Largest logit change on the 5 probe prompts:** p = 0.5 4.730, p = 1.0 4.561 (argmax unchanged 5/5); random
  codes 29.04, zero codes 26.56 (argmax unchanged 0/5).
- **Why the two destructive controls score identically** (from their `margins_*.json`): they predict "positive"
  almost always.
  - Zero codes: 872/872 validation and 1,820/1,820 test sentences.
  - Random codes: 868/872 and 1,818/1,820.

  The positive share of the labels is 444/872 = 50.92% and 908/1,820 = 49.89%. Those 50.92% / 49.89% are therefore
  the always-"positive" score, not a measure of partial damage.
- **Perplexity relative to clean:** +0.3% at p = 0.05, +1.3% at 0.2, +4.1% at 0.5, +15.4% at 1.0, ×50 for random
  codes, ×37 for zero codes.

**Comparison with ResNet-18 at 20% adjacent faults** (source:
`results/resnet18-cifar10-retrained-fault-sweep-seed42/aggregate.json`, Step 11b, git-ignored): ResNet-18 compared
with Inkling 2 Mini under adjacent faults with the same rule (each faulted cell moves one level, boundary levels
inward):

| | ResNet-18, retrained clustered (CIFAR-10 test) | Inkling 2 Mini (SST-2 test-1820) |
|---|---:|---:|
| fault-free | 91.09% | 96.54% |
| p = 0.20, 5 patterns | **60.07 ± 8.70%** (−31.02 pp) | **96.26 ± 0.31%** (−0.28 pp) |
| p = 1.0, seed 0 | not run | 95.49% (−1.05 pp) |

The setups differ in more than the model:
- **Scope.** ResNet-18 faults all 11,172,032 Conv2d/Linear weight cells, whose 16 levels are per-tensor k-means
  centroids. Inkling 2 Mini faults only the NVFP4 expert codes of layers 0–19, whose 16 levels are a fixed E2M1 grid
  times reliable scales. Its attention, router, MXFP8 experts (layers 20–23), embedding and lm_head stay
  fault-free.
- **Task.** CIFAR-10 is a 10-class image task; SST-2 here is 2-class, scored few-shot with 4 demonstrations.
- **Not measured for ResNet-18:** its relative Frobenius error and change per fault relative to mean |w|.

### Inkling 2 Mini: interpretation and open questions

**What is measured:**
- **The faults are in the model that was scored.** For the three seed-0 tasks checked (p = 1%, 5%, 20%), the live
  weight changes equal the expected value-changing faults element for element. Re-scoring reproduces the 03b
  predictions exactly.
- **The model is not insensitive to its experts.** Setting all expert codes of layers 0–19 to +0, or randomizing
  them, collapses SST-2 to a constant "positive" answer and raises perplexity from 7.45 to 277–374.
- **Adjacent faults are small per weight.** One fault moves a weight by 0.387 × mean |w| on average. The relative
  Frobenius error grows as 0.365·√p and reaches 0.365 when every cell is faulted, against 1.0 for zero codes and
  1.45 for random codes.
- **The damage is visible on measures more sensitive than accuracy, and grows with p:**
  - perplexity +1.3% at p = 0.2 and +15.4% at p = 1.0;
  - hidden-state cosine down to 0.97 (p = 0.2) and 0.92 (p = 1.0) on the worst prompt;
  - at p = 1.0, a mean margin shift toward the label of −0.96 / −0.99 and 36 / 57 changed predictions (val / test).

  SST-2 accuracy changes by at most 0.35 pp up to p = 0.2, and by −0.92 / −1.05 pp at p = 1.0 (one pattern).

**What is not yet tested** (so *why* the model is robust is open):
- **Untested explanations.** None of these has been measured on its own:
  - adjacent errors averaging out over the 8 active experts and 2304-wide dot products;
  - the fault-free attention, router, MXFP8 layers 20–23 and residual stream carrying the prediction;
  - SST-2 being too easy a probe.
- **No severity between adjacent and destructive.** Nothing yet sits between adjacent faults (relative error ≤ 0.365)
  and the destructive controls (≥ 1.0). Examples would be faults that jump more than one level, faults in the block
  scales or `amax`, or faults that flip signs.
- **Reach coverage is partial.** It is confirmed for 3 of the 55 sweep tasks, and for no CTT task. The other 52 03c
  tasks were not run.
- **Seed 0 only.** Perplexity, hidden drift and the p = 0.5 / 1.0 / random / zero controls use one pattern each.
- **ResNet-18 is not like-for-like.** The comparison does not separate scope, encoding (k-means vs E2M1 × scales)
  and task.

**Open decisions:**
- **Router and attention faults.** Should faults extend to what Step 15b kept reliable? That is attention
  (645,414,912 params), the router (7,077,888), the MXFP8 experts of layers 20–23, or the scales.
- **LoRA at p = 1.0.** This is the only adjacent setting with a measurable SST-2 loss (about 1 pp, one pattern).
  Step 15c measured the step cost: Option A 0.91 s/step at 57.1 GB, Option B 1.47 s/step at 60.4 GB. A LoRA run here
  would test recovery on a small loss. A harsher fault model may be needed for a LoRA test to be informative.
- **LLM memory budget.** The faulted scope alone is 20,384,317,440 four-bit cells and does not fit 2, 128 or
  1024 MB (Step 15a). What part of Inkling 2 Mini would actually sit in the dense memory, and at which budget, is
  still to be decided.


## Next steps

9. **Remaining ResNet-18 comparisons:** Step 9b covered matched clean and
   clustered bases, repeated patterns and seeds, and BatchNorm recalibration.
   Still open for ResNet-18: transfer to unseen patterns, rank and placement,
   combining BatchNorm recalibration with LoRA, and computation/storage overhead.
   Step 11b measured fault behavior of the retrained baseline and Step 11c ran
   the LoRA controls on it. Still open: why the retrained baseline is damaged
   more at 30–50%, LoRA at those rates, and transfer across patterns.
10. **Language-model extension:** Steps 10a–10b established the TinyBERT /
    SST-2 clean, clustered, and faulty baselines through sibling modules, and
    Step 10c added two harsher conditions. Step 10d added the recovery code,
    one pilot, and the [proposed Part 7 matrix](#proposed-part-7-matrix-not-run);
    Step 10e ran it with its transfer evaluations and the controls analysis.
    Step 12a retrained the TinyBERT codebooks with indices fixed, and Step 12b
    measured fault damage on the retrained Condition B baseline. Step 12c ran
    LoRA on that baseline with Linear and Linear + embedding adapters. Still
    open: other initializations or learning rates for embedding adapters, and
    why their training starts with a higher loss.
11. **Hardware-derived fault rates:** Step 13a turned an on-chip budget into a
    cell fault probability, conditional on σ / window, which the hardware team
    still has to supply.
    Step 13b added the level-dependent simulator and evaluated two
    cluster-to-level mappings on ResNet-18 with no repair and BN
    recalibration. Step 14a unified the fault path with Akshath's device
    model and evaluated four provisional CTT conditions on ResNet-18.
    Step 14b ran LoRA at the three read-noise conditions, with and without
    BN recalibration, plus transfer to unseen patterns.
    Still open: Akshath's sign-off on the CTT rebuild, minimum-distance
    mappings, and TinyBERT at these rates.

Training, validation, and test data will remain separate. Future experiments
must document assumptions and save configurations, seeds, fault patterns,
checkpoints, preprocessing, splits, and measurements sufficient for reproduction.
Results will only be reported after experiments are actually performed.

The possible language-model extension is Qwen3-0.6B-Base, using a tokenizer,
held-out language-model loss, and perplexity. Perplexity will not be labeled as
accuracy. The repository leaves room for integrating Arya's shared fault framework
and coordinating with Meera's TinyBERT benchmarking; no shared simulator is
assumed to exist locally.


## Experimental assumptions and open choices

- Steps 4–8 use 16 clusters per Conv2d/Linear weight tensor, sorted codebooks,
  identity index-to-level mappings, and one cell per index. These are initial
  experimental choices; group agreement and hardware calibration remain open.
- Faults use saved static patterns, uniform cell selection, equiprobable interior
  directions, and inward transitions at boundaries. Step 5 used p=0.01; Step 7
  completed the seven-rate sweep with five patterns per nonzero rate. A
  level-dependent hardware error model remains future work.
- Codebooks, mapping metadata, biases, and normalization state are treated as
  reliable. Step 8 treats float32 adapters as reliable and records
  their parameter/tensor/serialized overhead; hardware overhead remains unmeasured.
- CIFAR-10 splits, preprocessing, the eligible-cell denominator, and the initial
  sweep rates/repetition count are recorded. Step 8 records the first
  rank-4/all-layer/five-epoch recipe; wider rank/placement studies remain future work.
- TinyBERT (Step 10b) clusters and faults only its 26 Linear weights; its
  embedding tables (67.5% of parameters), LayerNorm parameters, and biases are
  reliable, so its fault-rate denominator is 4,650,672 cells. Step 10c's
  Condition B also clusters and faults the embedding tables (14,333,904 cells);
  only LayerNorm and biases stay reliable.
- Multithreaded k-means re-clustering reproduces codebooks only to about the
  last float32 bit. Saved encodings, not re-runs, are the authoritative
  representations.
- Recovery for a fixed pattern and transfer to unseen patterns are separate
  research questions. Step 8 measured recovery on one fixed pattern; transfer
  to unseen patterns remains untested.

## Reference

Donato, Reagen, Pentecost, Gupta, Brooks, and Wei (2018), DAC '18.

- [DOI: 10.1145/3195970.3196083](https://doi.org/10.1145/3195970.3196083)
- [Author-hosted PDF](https://www.eecs.tufts.edu/~mdonato/assets/papers/dac2018-envm.pdf)
