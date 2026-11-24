# Level-dependent fault models: comparison and proposed unification

Branch `device-fault-merge` (local only) = `origin/chip-partition` (Steps 1–13b, `0a0db99`)
merged with `origin/level-dependent-faults` (`d1c39e4`, Akshath's device fault model).
Nothing has been refactored yet. This note records what was checked, how the two
level-dependent models differ, and a proposal for making them one pipeline.

**Status (2026-11-24): implemented**, with the decisions on section 7:

- The unification in section 5 is in place.
  - The 13b runner was not rewritten around a `fault_model` block (item 7). Instead it uses the
    shared path, and the new sibling runner `evaluation/device_fault_sweep.py` takes device
    conditions (Step 14a).
- One set of accepted-change entries, from the old to the final hashes, covers the four shared
  files and the three Step 13a/13b files the refactor touched.
- Everything is recorded in the README, Step 14a.

## 1. Merge and verification

- **Merge:** clean. Only `README.md` auto-merged, and it reads sensibly: Akshath's notes are
  their own subsection, "Optional: level-dependent device fault model", at the end of Step 5,
  separate from Steps 13a/13b.
- **Tests:** the full offline suite passes **161 / 161**. That is the 149 from `0a0db99` plus
  the 12 in `tests/test_device_models.py`. The individual modules all pass: `test_device_models` 12,
  `test_level_faults` 8, `test_fault_rate_estimate` 6, `test_faults` 7, `test_fault_checks` 7.
- **The uniform (old) fault path is unchanged.**
  - The Step 5 pattern (`results/resnet18-cifar10-faults-p001-seed42`, p = 0.01, seed 42) was
    regenerated through the merged `fault_simulation.make_pattern`. The Step 7 pattern
    `rate01-seed42` was regenerated with `generate_fault_pattern`. Every tensor, all metadata, and
    the summary counts are equal to the saved files.
  - Saved under the same file name, both regenerated files are **byte-for-byte identical**
    (same SHA-256). `torch.save` embeds the file's base name in the archive, so a different file
    name gives different bytes for identical content.
  - All eight Step 6 checks were rerun on the Step 5 pattern with the merged code: source
    integrity, zero-fault identity, saved pattern and checkpoint, replay without accumulation,
    same-seed reproducibility, different-seed validity, all-cell selection and boundaries, and
    source preservation. All passed, and each check's details are identical to the original Step 6
    `report.json`. Nothing was written under `results/`; scratch output stayed outside the repo.
- **Provenance gates that now refuse:**
  - `run_fault_checks` itself stops before its checks. Step 6 requires the current Step 5 source
    files to match their recorded SHA-256 exactly, with no accepted-changes mechanism. This was
    already true before the merge, because `requirements.txt` and the lock file changed after
    Step 5. The merge adds `fault_simulation.py`, `clustering.py` and `faults.py`.
  - `compare_source_hashes` now refuses the source records of the Step 11b sweep, the Step 12b
    sweep and the Step 13b run, starting with `fault_checks.py`. Every later run that builds on
    those bases goes through these gates, so re-verification and any new run on them (including
    Part B) will stop until the changes are accepted.
  - Each of the four shared files has exactly one old hash across all saved runs, so four
    entries in `configs/accepted_source_changes.json` would cover them. A draft is in section 6;
    it has not been added.

## 2. What each model assumes

| | Step 13a/13b model (`fault_rate_estimate.py`, `level_faults.py`) | Akshath's model (`device_models.py`, `faults.generate_device_fault_pattern`) |
| --- | --- | --- |
| Signal model | One Gaussian per level, the **same σ for every level** | One distribution per level from **measured chip data** (Gaussian for CTT and RRAM, gamma for FeFET) |
| Level placement | L levels **evenly spaced across one read window**, including the level 0–1 gap | CTT: L0 as measured (unprogrammed, highest current, widest spread); L1 the measured L0–L1 gap below it; the remaining levels evenly spaced down to the chip's lowest measured level |
| Thresholds | Midpoints between level means | CTT: equal number of σ from both neighbors (the midpoint when σs match). RRAM: Gaussian density crossing. FeFET: midpoint of medians (msxFI rules) |
| Free parameter | `sigma_over_window`; the paper gives no value, so it is swept or inverted from a target rate | `chip`, `l0_gap_ua`, `sigma_prog_ua`, `sigma_mode` (`flat` or `interpolated`), `read_noise_ua` (read circuit, added in quadrature) |
| Level-0 protection | `level0_safe` flag: level 0 never faults; level 1 → 0 keeps its nominal rate | Physical: the large measured L0 gap makes both L0 → L1 and L1 → L0 negligible (6.6 × 10⁻¹³ at the defaults) |
| Two-level jumps | Probability reported, then folded into the ±1 move | Not modeled; ±1 only |
| Level counts | Any power of two (b = 1–4); multi-cell configurations reported but flagged not runnable | CTT: any count 2–256, rebuilt in the measured window. RRAM/FeFET: 2, 4 and 8 only |
| Output | `{"down": [...], "up": [...]}` lists, plus budget/cell/occupancy reports (13a) | `LevelFaultModel(name, p_down, p_up, parameters)` with `validate`, `to_dict` and `from_dict` |
| Pattern kind | `static_level_dependent_adjacent_levels_v1` | `static_adjacent_physical_levels_device_v1` |
| Validate/apply | `level_faults.summarize_level_fault_pattern` / `apply_level_fault_pattern` | `faults.summarize_fault_pattern` / `apply_fault_pattern` (also accept the uniform kind) |
| Audit | Step 13b `audit_pattern`: regeneration, round trip, independent oracle, protected level 0, per-level z-scores, binding to its mapping | Step 6 audit explicitly refuses device patterns ("uniform fault patterns only") |
| Mapping | `level_faults.remap_encoding(encoding, "frequent-at-0")` using `frequent_at_zero_mapping` | `clustering.with_level_order(record, most_common_at_level0(record))` |
| Wired into a run | Step 13b sweep: ResNet-18, retrained baseline, no repair and BN recalibration, 45 patterns | Step 5 (`"fault_model": "device"`, `configs/resnet18_cifar10_faults_ctt16.json`); not run |

### Where Akshath's CTT data come from

- **`maxnvm2019`:** an 8-level 16 nm FinFET CTT test chip, 128 cells per level, read current at
  0.8 V. Read from the vector data of Fig. 2b of Pentecost, Donato, Reagen et al., *MaxNVM*,
  MICRO 2019. The level (mean, σ) pairs are hard-coded in `CTT_CHIPS`.
- **`dac2018`:** the 5-level chip of Fig. 1 of the DAC 2018 paper. This is the figure Step 13a
  declined to read off the plot.

**Rebuilding 16 levels from the 8 measured ones** (`ctt_levels`):

- L0 is kept as measured: 144.70 µA, σ 5.80.
- L1 sits the measured L0–L1 gap below it: 94.39 µA.
- L2 to L15 are evenly spaced down to the lowest measured level, 4.91 µA, giving a spacing of
  6.39 µA.
- Every programmed level gets one σ: the mean measured programmed σ above 10 µA, which is
  **1.29 µA**. Measured L7 (0.57 µA, near turn-on) is excluded.

**Confirmed: only CTT data feed CTT.** `ctt_levels` reads only `CTT_CHIPS`. The RRAM/FeFET msxFI
tables are used only by `msxfi_model`, which refuses any level count other than 2, 4 or 8, so no
8-level non-CTT data are extrapolated to CTT.

The model covers the cell spread only. The read circuit is not in the chip data, and
`read_noise_ua` adds it explicitly.

## 3. Numeric comparison, 16 levels (per-level probability of reading one level down / up)

- **(a)** `ctt_model(16, chip="maxnvm2019")` with defaults: the measured L0 gap of 50.31 µA and
  flat programmed σ = 1.293 µA.
- **(b)** The same with `l0_gap_ua=30`. The code has no separate default L0 gap: `None` *is*
  the measured gap, so (a) already uses it. 30 µA is the example in Akshath's README. A
  *smaller* L0 gap widens the programmed spacing, so the average rate falls.
- **(c)** My Gaussian at the σ/window that gives the same mean fault probability as (a) with
  levels used equally: **σ/window = 0.01336**. Over (a)'s 139.79 µA window that is σ ≈ 1.87 µA
  with a 9.32 µA spacing.

In Akshath's CTT convention, a higher level index means less current, so "up" means one level
index higher.

| Level | (a) down | (a) up | (b) down | (b) up | (c) down | (c) up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 6.6e-13 | 0 | 1.2e-5 | 0 | 6.3e-3 |
| 1 | 6.6e-13 | 6.7e-3 | 1.2e-5 | 1.2e-3 | 6.3e-3 | 6.3e-3 |
| 2–14 | 6.7e-3 | 6.7e-3 | 1.2e-3 | 1.2e-3 | 6.3e-3 | 6.3e-3 |
| 15 | 6.7e-3 | 0 | 1.2e-3 | 0 | 6.3e-3 | 0 |
| **Mean, levels used equally** | | **1.179%** | | **0.213%** | | **1.179%** |
| Mean, ResNet-18 retrained level use | | 1.335% | | — | | 1.255% |

**Where they differ:**

- **Level 0:** in (a) it is essentially fault-free (6.6 × 10⁻¹³) because of the measured
  50 µA L0 gap and L0's wider σ. (c) gives level 0 half the interior rate. (c) only matches (a)
  with `level0_safe=True`, and even then not fully, because of the next point.
- **The level 1 → 0 direction:** negligible in (a), but at the full interior rate in (c), even
  with `level0_safe`. The CTT gap protects both sides of the L0 boundary; my flag protects only
  level 0.
- **Asymmetry:** level 1 in (a) is one-sided (it can effectively only move up). Interior levels
  are symmetric in all three models.
- **Edge level 15:** one-sided in all three, at the same rate as an interior direction.
- **Interior rate:** at equal *means*, (c) has slightly lower interior rates than (a): 6.29e-3
  vs 6.74e-3 per direction. (c) spreads the faults over all 16 levels, including level 0.
- **Level use matters:** on the retrained ResNet-18 level histogram, (a) gives 1.33%. A sampled
  (a) pattern (seed 1300) realized 1.329% against 1.335% expected. That is close to Step 13b's
  σ/window = 0.013 condition (1.03% sorted).

## 4. Overlaps (measured on the retrained ResNet-18 encoding)

- **The generators are the same algorithm.** Both draw one float64 uniform per cell from a seeded
  CPU generator in sorted tensor order: down if u < p_down, up if p_down ≤ u < p_down + p_up.
  Given the same per-level probabilities and seed (1300), `generate_level_fault_pattern` and
  `generate_device_fault_pattern` produced **identical transitions** and identical applied
  states. The one difference: Akshath's skips K = 1 tensors, while mine requires every tensor to
  have L levels. For our k = 16 encodings there is no difference.
- **The pattern formats are not interchangeable.** `faults.summarize_fault_pattern` rejects my
  kind, and `level_faults.summarize_level_fault_pattern` rejects his. The independent decoding
  oracle `inspect_transitions` accepts both.
- **The mappings are the same.** `frequent_at_zero_mapping` and `most_common_at_level0` +
  `with_level_order` give identical `index_to_level` / `level_to_index` on all 21 tensors, and
  identical encoding fingerprints. The one difference in definition: his keeps the other indices
  in their *current* level order, mine always re-sorts them. They differ only if applied to an
  encoding that is already non-sorted.
- **The Step 13a estimator already accepts his tables.** `table_level_errors` takes
  `ctt_model(16)`'s `p_down`/`p_up` directly. The CLI with `--level-error-table` gives an
  occupancy-weighted 1.33% and a uniform 1.18% for ResNet-18. One small bug found: the final
  "Wrote …" print fails when `results_root` lies outside the repo. The report itself is written.

## 5. Proposed unification (not implemented)

The goal is one way to produce a level-dependent pattern, with Akshath's `device_models.py` as the
source of per-level probabilities and the existing 13a/13b pipeline consuming them.

1. **One probability object: `LevelFaultModel`.**
   - Add a `gaussian_window` model to `device_models.py`: my Step 13a Gaussian, built from
     `sigma_over_window`, the number of levels and an optional `level0_safe`, so
     `device_model("gaussian_window", 16, sigma_over_window=0.013)` returns a `LevelFaultModel`.
   - `fault_rate_estimate.gaussian_level_errors` and `level_faults.gaussian_level_probabilities`
     stay as thin wrappers over it.
   - `level0_safe` becomes a transform on any `LevelFaultModel` (zero L0's probabilities, keep
     the rest), documented as weaker than a physical L0 gap.
2. **One generator and one pattern kind for new runs:** `faults.generate_device_fault_pattern`
   and `static_adjacent_physical_levels_device_v1`.
   - `level_faults.generate_level_fault_pattern` becomes a wrapper that builds the
     `LevelFaultModel` and calls it.
   - A test asserts that, for the same model and seed, it reproduces the saved 13b transitions.
     They are already identical.
3. **One validator/apply path:** `faults.summarize_fault_pattern` / `apply_fault_pattern`.
   - My kind stays readable, as a legacy kind converted to a `LevelFaultModel` on load, so the
     45 saved Step 13b patterns still verify. No new patterns of that kind are written.
4. **One audit:** generalize my Step 13b `audit_pattern` to `DEVICE_KIND`. It covers seeded
   regeneration, round trip, the independent oracle, zero-probability transitions, per-level
   z-scores, protected-level checks and mapping binding. Use it in the 13b sweep and for Step 5
   device runs.
5. **The 13a estimator:** add `--device` with the CTT options (`--read-noise-ua`, `--l0-gap-ua`,
   `--sigma-prog-ua`, `--sigma-mode`). They build the table with `device_model` and use the
   existing `table_level_errors` path. Keep `--sigma-over-window` and `--level-error-table`. Fix
   the out-of-repo print.
6. **One mapping implementation:** `clustering.with_level_order` + `most_common_at_level0`.
   `level_faults.remap_encoding(…, "frequent-at-0")` calls them; it is proven identical. Future
   minimum-distance orderings go through `with_level_order` too.
7. **The 13b sweep** takes a `fault_model` block (`device`, options, or `gaussian_window` with
   σ/window) instead of a bare `sigmas` list. The existing 13b config stays loadable and maps to
   `gaussian_window`.
8. **Both old entry points keep working:**
   - uniform Step 5–7 (unchanged, byte-identical);
   - Step 5 `fault_model: "device"`;
   - the 13a CLI;
   - the 13b config and saved run.

## 6. Draft accepted-source-change entries (not added)

All four old versions are from commit `3362f7b` and are the only old hashes recorded by any saved
run.

| path | old_sha256 | new_sha256 |
| --- | --- | --- |
| `src/fault_lora/memory/faults.py` | `c567dceae282826ec65514fd98efe2ad51e5a3c591b3854fa6877033cbbd4ea2` | `d2a164d4e793cfb7e0b0546d71ee414f575006e847dd63c545937b11c294531c` |
| `src/fault_lora/memory/clustering.py` | `44708fafd9e3a8a9601eb7cb3c33c1cbc734f19a7a76d299596fb4b7a3a2e22c` | `994c04efdd80939e3a77dc89f4fe336c4cf31690b7316bf59ab34f606bca9ec4` |
| `src/fault_lora/evaluation/fault_simulation.py` | `aa9779abfdc8f49b71daeb809e12a090d920be564a18078d5672625233ef071e` | `ed25c72fbab560383087ec4541c3975c9f9898133e842c5f7e7d602c4250692d` |
| `src/fault_lora/evaluation/fault_checks.py` | `310395bd92d2bba5d940e8d6c4576d545921b83f7cdc8d7392d9815ae15f0372` | `0782a01ec2dc34b8172710282cea55c96c5b1ecfe2a3b7674f92a2f0d740bea9` |

**Proposed reason:** "Merge of `level-dependent-faults` (`d1c39e4`, Akshath). Adds the device
pattern kind and model selection (`fault_model`); the uniform kind, its sampling and its
summaries are unchanged. Verified on 2026-11-24: the Step 5 and Step 7 uniform patterns
regenerate byte-identically, and all eight Step 6 checks reproduce the original report."

If the unification in section 5 is implemented, these files change again and the entries
change with them.

## 7. Decisions needed

1. **Accepted-change entries.** Add the four entries above now, or after the refactor (one set
   of entries)? Until they exist, Step 11b, 12b and 13b re-verification and any new run on those
   bases will stop.
2. **Default device numbers for Part B.** Choose among:
   - CTT MaxNVM cell spread only: 1.18% with uniform level use, 1.33% on the ResNet level use;
   - the read-noise variants: 3.9%, 7.0% and 12.5%;
   - the σ/window grid, kept as a sensitivity axis.
3. **Level-0 protection semantics.**
   - With the CTT model, the measured L0 gap already protects L0 and the L1 → L0 direction, so
     the `level0_safe` flag is redundant there.
   - Step 13b's frequent-at-0 result should be rechecked under CTT. The neighbor-skipping cost
     remains, but the rare 6–8-cluster L1 → L0 jumps would almost vanish.
   - Keep the flag only for the Gaussian model?
4. **The Step 6 audit gate.** It requires exact equality with Step 5's source hashes, and it has
   refused since the requirements changed. Should it switch to `compare_source_hashes` with
   accepted changes (a refactor), or stay frozen with a separate device-pattern audit?
5. **The CTT 16-level rebuild assumptions.** Is Akshath happy with them, and do they need his
   sign-off before Part B uses them?
   - a flat σ = 1.29 µA taken from the programmed levels above 10 µA;
   - the window ending at the measured lowest level (4.91 µA);
   - equal spacing below L1.
6. **Mapping definition.** For any future non-sorted base ordering, keep Akshath's "rest in
   current order" or my "rest sorted"? They are identical today.
