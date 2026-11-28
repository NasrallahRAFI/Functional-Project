# CNN V5.1 Training and Optimization: Colab Implementation Plan

**Prepared:** 2026-11-28  
**Owner approval:** O-T1 received in writing in the Codex conversation on 2026-11-28.  
**Scope:** Train CNN variants on the frozen V5.1 train split, score on the frozen validation split, and select one candidate. Training is CPU-only on Google Colab using cached P5 power features from corpus-007/split-008.

## 0. Status and boundaries

This plan authorizes only its listed training and validation-selection work. It does not authorize access to test or OOD waveforms/caches, threshold selection or new-model stream replay, runtime activation, local recording, downloads, rerunning P0-P7 on Colab, M1 reservoir mining, or changing frozen membership, weights, normalizer, or contract files.

If a rule is missing, an input cannot be found, or a blocking gate fails, stop, write a stop record, and report it. Do not work around a rule, retry with a different seed/order/grid, or edit this plan to make the same attempt pass. Gate states are PASS, FAIL, NOT_RUN, and NOT_IMPLEMENTED.

## 1. Frozen inputs

Use corpus-007/split-008, membership SHA-256 `81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa`, approved preparation plan snapshot `a9b0f30d7ea3c93a780fe97cbd1dc0a8a2d510439d61e75a0b11b28d540ddfbf`, and contract `b4626fbff73437418e4a3185ffb1a6d2460cc23e6b1aa9bf5e868a77ac7568a4`.

| Split | Rows | Class 0 | Class 1 |
|---|---:|---:|---:|
| Train | 12,406 | 8,010 | 4,396 |
| Validation | 2,443 | 1,581 | 862 |

Stage only the exact train and validation power caches and fitted normalizer, `train.csv`, `val.csv`, final fitted P4 sampling weights and `weight_reference.json`, bound train crop-band lookup, augmentation template and hash, and P5/P7 summaries. Paths and SHA-256 values must be read from `p5_summary.json` and the P7 handoff. Never stage test/OOD CSVs or derivatives, raw audio, reservoir, or quarantined files. Keep the Drive folder private because the Al-Emadi licence restricts redistribution. The old `CNN_V5_1_P5` folder is untouched.

## 2. Fixed training decisions

- Frontend: unchanged V5.1 frontend, 64 mel bands, 28 frames, tensor `(1,64,28)`, P5 train-fitted normalizer.
- Precision/device: float32, CPU, one Torch thread, deterministic algorithms enabled, no DataLoader workers.
- Loss: mean `BCEWithLogitsLoss`, no `pos_weight` and no label smoothing; the weighted sampler enforces class balance `.35/.65`.
- Optimizer: AdamW, lr `0.001`, weight decay `0.01`, betas `(0.9,0.999)`, eps `1e-8`, no gradient clipping.
- Scheduler: `ReduceLROnPlateau` on validation `L_bal`, mode min, factor `.5`, patience 3, relative threshold `1e-4`, cooldown 0, min_lr 0.
- Batch size 64. An epoch is exactly 12,406 weighted draws with replacement: 194 batches, last batch 22 draws.
- Sampler: final fitted P4 weights, rows sorted by ascending `clip_id`, purpose `sampler`, key `[epoch, draw_index]`, contract categorical rule.
- Augmentation: reuse the repository function exercised by A-chk; apply A1-A5 in the fixed P5 interface/order to training draws only. Do not reimplement it. Stop if no trainer-ready function exists.
- Validation: fixed centre 28-frame window per clip (V4 fix-length semantics), normalized and unaugmented.
- Monitor: `L_bal = .35 * mean positive BCE + .65 * mean negative BCE`, eval mode.
- Checkpoint: keep strictly lowest `L_bal`, restore it at end. Max 100 epochs; stop after 8 consecutive epochs without strict improvement.
- Stage 1 seed 42; call `torch.manual_seed(seed)` immediately before model construction; no other global RNG.
- Retain the historical frontend gain field at its V4 value for identity compatibility; trainer consumes only the new augmentation block.

## 3. Architectures

All blocks use 3x3 padded convolutions with bias, BatchNorm and ReLU. Use 2x2 max-pooling at the listed points, global average pooling, dropout, and one linear logit. Default dropout is `.3` before the linear layer.

| ID | Channels | Pool after blocks | Expected parameters |
|---|---|---|---:|
| A0 | 16, 32, 64 | 1, 2 | 23,585 |
| D4 | 16, 32, 64, 64 | 1, 2, 3 | 60,641 |
| WIDE | 32, 64, 128 | 1, 2 | 93,249 |

Any parameter-count mismatch is a blocking failure.

## 4. Experiment design and selection

### Stage 1 (seed 42)

| ID | Change from C0 | Selectable |
|---|---|---|
| C0 | A0, dropout .3, lr .001, full augmentation | Yes |
| D4 | Architecture D4 | Yes |
| WIDE | Architecture WIDE | Yes |
| DO5 | Dropout .5 | Yes |
| LR3 | lr .0003 | Yes |
| NOAUG | A1-A4 off, A5 crop retained | No; diagnostic |

A factor improves if `L_bal` is at least `.005` lower than C0. Run at most one COMB if two or more factors improve: choose the better improved D4/WIDE (if either improves) and add every improved DO5/LR3 factor. Skip if it duplicates an existing Stage 1 run.

### Stage 2 and run cap

Finalists are C0 and the two best eligible non-control configurations by `L_bal`; ties use fewer parameters, then ID. Rerun each finalist with seeds 43 and 44, yielding seeds 42/43/44 per finalist. Maximum 13 full runs (6 Stage 1, 1 Stage 1b, 6 Stage 2); no other runs. Smoke runs are separate.

Stage 1/1b eligibility requires finite completed training ending by early stop or 100 epochs; overall validation ROC-AUC at least C0 minus `.02`; and each AE, DD, ITU per-source validation AUC (when both classes exist) at least C0 minus `.05`.

Rank finalists by mean `L_bal` across seeds 42/43/44. A non-control wins only if its mean beats C0's mean by more than C0's sample standard deviation (`ddof=1`) and by at least `.005`; otherwise C0 wins. Remaining ties use fewer parameters. Deployed-candidate checkpoint is the winner's seed-42 best-epoch checkpoint; report all seeds.

## 5. Metrics

At restored best epoch record `L_bal`, positive/negative mean BCE, ROC-AUC and average precision overall and by source where both classes exist, parameter count, best epoch, total epochs, and seconds/epoch. Per epoch record mean training loss over draws, `L_bal`, and learning rate.

Informational only: negative raw-logit quantiles (50, 90, 99, 99.9, max) by AE, DD, ITU background, MUSAN; positive quantiles (1, 5, 10, 50) by source; and fractions of validation negatives above logits -3 and 0. The V4 browser value -3 is not directly comparable with its different five-crop protocol (581/1,406). No stream replay or threshold sweep.

## 6. Colab and storage

Use standard CPU, no GPU. Private Drive layout `MyDrive/CNN_V5_1_TRAIN/` contains read-only staged `package/` (code zip, allowed data, package manifest), `runs/<run_id>/` (config, history, best/last checkpoints, metrics, validation predictions, environment, resume log, completion record), and reports. Run IDs use reserved `cnn-v51-006-<config>-s<seed>`.

Copy package to `/content/work` before training and hash after copying. Save `last.pt` to Drive after every epoch with model, optimizer, scheduler, epoch, best state, patience counter and Torch RNG state. Log each resume. Never overwrite a run with `COMPLETE.json` or rerun its ID. Pin snapshot dependencies; record pip freeze, Python/NumPy/Torch versions and CPU model. Stop if Colab cannot match the snapshot.

## 7. Hash integrity

Use the recorded hashes; never regenerate a manifest/hash on Colab to make a check pass. Transfer bytes unchanged. If a CSV hash mismatches, suspect line-ending conversion and recopy; do not normalize. `cache_content_hash` is a processing identity, not a file hash. Cross-hardware floating-point differences at final digits are expected. Informational only: T4 smoke loss versus the same local smoke run should agree within `1e-4`.

## 8. Phases and stop conditions

| Phase | Work | Stop condition |
|---|---|---|
| T0 | Copy approved plan into workspace; record hash in STUDY; reserve run IDs; define config schema. | Missing O-T1, dirty or unregistered repo state. |
| T1 | Implement locally: model A0/D4/WIDE, trainer, config loader, unit tests; alter no frozen file/hash. | Unit test or parameter-count failure. |
| T2 | `stage_training_package.py`: copy only allowed files, create manifest, reject test/OOD/raw/reservoir paths, record code-zip SHA. | Forbidden or missing source file. |
| T3 | Colab preflight: copy to local disk, verify hashes, train/val clip IDs across CSV/cache/weights/normalizer, scan forbidden files, record environment. | Any mismatch. |
| T4 | Smoke: two epochs of 512 draws twice with identical checkpoint hash; interrupt after epoch 1 and resume to match uninterrupted run. Measure A0/D4/WIDE seconds/epoch. | Determinism/resume failure. |
| T4b | Report measured times and worst-case `13 x 100` epochs. Owner confirms or shrinks grid before T5; no changes mid-run. | No owner confirmation. |
| T5 | Stage 1 and 1b. | Blocking gate failure. |
| T6 | Stage 2. | Blocking gate failure. |
| T7 | Apply frozen selection rule, write selection record, freeze checkpoint and SHA-256. | Rule not computable. |
| T8 | Training report, gate ledger, handoff. | None. |

## 9. Gates

- TR-I1: every staged file hash equals its recorded value after Drive copy.
- TR-I2: no test/OOD/raw-audio/reservoir/quarantined file on Drive or work directory.
- TR-M1: train and validation clip IDs match across CSVs, caches, weights and normalizer.
- TR-W: final weights nonnegative; class sums `.35` and `.65` within `1e-6`.
- TR-N1: parameter counts exactly 23,585 / 60,641 / 93,249.
- TR-A: augmentation deterministic for fixed key, shape `(1,64,28)`, finite output.
- TR-D: repeated smoke checkpoint hashes match; resumed run equals uninterrupted.
- TR-R: every run finite, has `COMPLETE.json`, and restored best checkpoint.
- TR-S: fixed selection rule and guards applied.
- TR-F: frozen checkpoint SHA bound to config and package manifest.
- TR-T: no test/OOD access; threshold stage remains NOT_RUN.

## 10. Notebook cells

One cell per step, with no decisions: (1) mount Drive and set paths; (2) unzip code at recorded hash/install pinned dependencies; (3) copy data and run TR-I1/I2/M1/W preflight; (4) run one run ID, resuming from `last.pt`; (5) summarize completed runs and apply selection rule after each stage.

## 11. Deliverables

Per-run folders, summary table including failures, selection record, frozen checkpoint (local/private Drive only, never Git), `CNN_V5_1_TRAINING_REPORT.md`, gate ledger and environment snapshots. Git contains code, configs, plan and reports only.

## 12. Owner decisions and approvals

O-T1 (approve this plan, loss without `pos_weight`, `L_bal`, draw epoch and 13-run cap), O-T2 (approve the Section 4.1 grid), and O-T3 (Colab platform and free/paid tier) were requested before T0. The owner's 2026-11-28 written authorization approves the plan and its specified training decisions/grid and Colab platform. Free/paid tier is not specified; resolve it before Colab execution. T4b runtime-budget confirmation remains required before T5.

## 13. Separate future authorizations

Threshold stage: validation ambient exposure is about 18 minutes (14 streams, 2,153 windows); about 3 hours of zero-alarm exposure is needed even for roughly 1/hour. Validation has no positive event curve because ITU has no segment times. Any current threshold would be rough and uncertified. More validation ambient would be needed, but owner-confirmed recordings conflict with the no-own-recordings rule. Final test occurs once, only after a frozen threshold; failure remains failure. M1 mining requires a new written specification.
