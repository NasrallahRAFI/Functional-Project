CNN V5.1 Training and Optimization: Colab Implementation Plan
Draft for owner approval. Prepared 28 November 2026. Written for Luna to follow to the letter: every decision is stated, and Luna decides nothing.
0. Status and boundaries
The owner has approved this plan as written, and Luna starts immediately at T0 with no further sign-off. It authorizes only this: train CNN variants on the frozen V5.1 train split, score them on the frozen validation split, and pick one, all on Google Colab CPU, using the cached power features produced by P5 on corpus-007 / split-008.
Not authorized by this plan: reading any test or OOD waveform or cache; threshold selection or stream replay of a new model; runtime activation; local recording; downloads; rerunning P0 to P7 on Colab; M1 reservoir mining; changing any frozen membership, weight, normalizer or contract file.
Work rule. Luna works without waiting for the owner. When a rule is missing, Luna takes the most conservative choice that follows the V4 recipe, records it in the run log, and continues. When a check fails, Luna fixes the cause, records what happened, and continues. Luna never changes a frozen file, a seed or the selection rule to make a result look better.
Only two hard stops: any access to test, OOD, raw-audio or quarantined material (TR-I2, TR-T), and a hash mismatch on a staged input that a fresh binary recopy does not fix. Gate states are exactly PASS, FAIL, NOT_RUN, NOT_IMPLEMENTED; a FAIL goes into the report, never hidden.
1. Inputs
All inputs come from the completed preparation. Frozen identity: corpus-007 / split-008, membership SHA-256 81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa; approved plan snapshot a9b0f30d7ea3c93a780fe97cbd1dc0a8a2d510439d61e75a0b11b28d540ddfbf; contract b4626fbff73437418e4a3185ffb1a6d2460cc23e6b1aa9bf5e868a77ac7568a4.
Split
Rows
Class 0
Class 1
Train
12,406
8,010
4,396
Validation
2,443
1,581
862
Files that go to Drive (exact paths and SHA-256 values are read from p5_summary.json and the P7 handoff, never guessed):
• train and validation power caches and the fitted normalizer;
• train.csv, val.csv;
• the final fitted sampling weights and weight_reference.json;
• the bound train crop-band lookup, the augmentation template and its hash;
• the P5 and P7 summaries.
Never placed on Drive for this plan: test.csv, ood.csv, any test or OOD derivative, raw audio, the reservoir, quarantined files. The Al-Emadi licence restricts redistribution, so the Drive folder stays private.
2. Fixed training decisions
Item
Decision
Frontend and input
Unchanged V5.1 frontend: 64 mel bands, 28 frames, input tensor shape (1, 64, 28), train-fitted normalizer from P5.
Precision and device
float32, CPU, one torch thread, torch.use_deterministic_algorithms(True), no DataLoader workers.
Loss
BCEWithLogitsLoss, mean reduction, no pos_weight, no label smoothing. The weighted sampler already enforces the .35 / .65 class balance.
Optimizer
AdamW, lr 0.001, weight decay 0.01, betas (0.9, 0.999), eps 1e-8, no gradient clipping.
Scheduler
ReduceLROnPlateau on the validation monitor: mode min, factor 0.5, patience 3, relative threshold 1e-4, cooldown 0, min_lr 0.
Batch
64.
Epoch
Exactly 12,406 weighted draws with replacement (the train row count), so 194 batches, the last holding 22 draws.
Sampler
Draw probabilities are the final fitted P4 weights, rows in ascending clip_id order. Draw purpose sampler, key [epoch, draw_index], categorical rule of the V5.1 contract.
Augmentation
The P5 augmentation interface A1 to A5, in its fixed order, applied to training draws only. Luna reuses the repository function that A-chk exercised and does not reimplement it. If no trainer-ready function exists, Luna wraps the A-chk code path in a thin function and tests it for determinism.
Validation input
Fixed centre 28-frame window per validation clip (V4 fix-length semantics), normalized, no augmentation.
Validation monitor (L_bal)
0.35 * (mean BCE over validation positives) + 0.65 * (mean BCE over validation negatives), evaluated in eval mode.
Checkpoint rule
Keep the state with the strictly lowest L_bal. Restore it at the end.
Stopping
Maximum 100 epochs; stop after 8 consecutive epochs without strict L_bal improvement.
Seeds
Stage 1 uses seed 42. torch.manual_seed(seed) is called immediately before the model is built. No other global RNG is used.
The historical frontend gain field stays at its V4 value for identity compatibility. The trainer consumes only the new augmentation block.
3. Architectures
All use 3x3 convolutions with padding 1 and bias, BatchNorm, ReLU, global average pooling, dropout, then one linear logit. Max-pool is 2x2.
ID
Blocks (channels)
Pooling
Parameters (asserted in a unit test)
A0
16, 32, 64
after blocks 1 and 2
23,585
D4
16, 32, 64, 64
after blocks 1, 2 and 3
60,641
WIDE
32, 64, 128
after blocks 1 and 2
93,249
Default dropout is 0.3, applied before the linear layer. A parameter count that differs from the table is a bug: Luna fixes the model and continues.
4. Experiment design
The search is small, pre-written and capped so validation cannot be overfit by open-ended tuning. Every run is logged, including bad ones.
4.1 Stage 1: single changes from the control (seed 42)
ID
Change from C0
Selectable
C0
Control: A0, dropout 0.3, lr 0.001, full augmentation
yes
D4
Architecture D4
yes
WIDE
Architecture WIDE
yes
DO5
Dropout 0.5
yes
LR3
lr 0.0003
yes
NOAUG
A1 to A4 off (A5 crop kept)
no, diagnostic only
A factor counts as improved if its L_bal is lower than C0's by at least 0.005 absolute.
4.2 Stage 1b: at most one combination
Run COMB only if at least two factors improved. COMB is the better of D4 and WIDE (if either improved) plus every improved factor among DO5 and LR3. Skip it if it equals a stage 1 run.
4.3 Stage 2: seed variance for finalists
Finalists are C0 and the two best eligible non-control configurations by L_bal (ties: fewer parameters, then ID). Each finalist is rerun with seeds 43 and 44. That gives three seeds (42, 43, 44) per finalist.
Run cap: 13 full runs (6 in stage 1, 1 in stage 1b, 6 in stage 2). Smoke runs are separate and do not count. No run outside this list.
4.4 Eligibility guards (stage 1 and 1b)
A configuration is eligible only if all hold:
1.  Training finished without NaN or Inf and ended by early stop or the 100-epoch cap.
2.  Validation ROC-AUC (all rows) is at least C0's AUC minus 0.02.
3.  Per-source validation AUC for each of AE, DD and ITU (sources with both classes) is at least C0's minus 0.05.
4.5 Final selection rule (frozen before any run)
1.  Rank finalists by the mean L_bal across seeds 42, 43, 44.
2.  A non-control finalist wins only if its mean beats C0's mean by more than C0's sample standard deviation over its three seeds (ddof 1) and by at least 0.005. Otherwise C0 wins.
3.  Remaining ties: fewer parameters.
4.  The deployed candidate checkpoint is the winner's seed 42 best-epoch checkpoint (fixed in advance, not the luckiest seed). All seeds are reported.
Validation is also what a later threshold stage will use, so this selection is deliberately conservative.
5. Metrics recorded for each run
At the restored best epoch, on validation: L_bal, positive and negative mean BCE, ROC-AUC and average precision (overall and per source with both classes), parameter count, best epoch, total epochs, seconds per epoch. Per epoch: mean training loss over the epoch's draws, L_bal, learning rate.
Informational only (never a threshold): raw-logit quantiles (50, 90, 99, 99.9, max) for each negative source (AE, DD, ITU background, MUSAN); raw-logit quantiles (1, 5, 10, 50) for positives per source; fraction of validation negatives above raw logit -3.00 and above 0.00 (V4's browser value was -3.00; its five-crop summary had 581 of 1,406 negatives above it, a different protocol, so do not compare the numbers as equals).
No stream replay and no threshold sweep are run in this plan.
6. Colab environment and Drive layout
Runtime: standard CPU, no GPU. The model is tiny, and a GPU only complicates reproducibility.
MyDrive/CNN_V5_1_TRAIN/
  package/            read-only after staging
    code.zip          repository snapshot at a recorded commit
    data/             allowed inputs only (section 1)
    package_manifest.json   SHA-256 and byte size of every file
  runs/<run_id>/      config.json, history.csv, best.pt, last.pt, metrics.json,
                      val_predictions.csv, env.json, resume_log.csv, COMPLETE.json
  reports/
The old CNN_V5_1_P5 folder is not touched. Run IDs are cnn-v51-006-<config>-s<seed>, under the reserved cnn-v51-006 identity.
Practical rules:
• Copy package/ to the local Colab disk (/content/work) before training, because Drive is slow for many small reads. Hash after copying.
• Write last.pt (model, optimizer, scheduler, epoch, best state, patience counter, torch RNG state) to Drive at the end of every epoch. A disconnected session resumes from it. Each resume is logged in resume_log.csv.
• A run with COMPLETE.json is immutable and never overwritten or rerun under the same ID.
• Pin the dependency versions to the V5.1 implementation snapshot. Write pip freeze, Python, NumPy and torch versions and the CPU model to env.json. If Colab cannot match the snapshot, Luna records the differences in the environment file and continues.
7. Integrity and hashes
SHA-256 of the same bytes is identical on Windows and Colab. A mismatch means the bytes differ.
• Luna never regenerates a manifest or a hash on Colab to make a check pass. It recopies the file as binary.
• If a .csv mismatches, suspect line-ending conversion by a transfer tool. Recopy; do not normalize.
• The cache_content_hash is a feature-processing identity, not a file hash. File hashes come from p5_summary.json.
• Cross-hardware floating-point differences are expected at the last digits. Informational check: the T4 smoke loss on Colab versus the same smoke run locally should agree within 1e-4. This is non-blocking.
8. Phases
Phase
Work
If something fails
T0
Copy this plan into workspaces/study-v5-1, record its hash in STUDY.md, reserve run IDs, define the config schema.
Fix and continue.
T1
Implement locally, with no Colab: model.py (A0, D4, WIDE), trainer, config loader, unit tests. Do not change any frozen file or protected hash.
Fix the code and rerun the tests.
T2
stage_training_package.py copies only allowed files, writes package_manifest.json, excludes any test, OOD, raw-audio or reservoir path, and records the code zip's SHA-256.
Exclude the path and continue.
T3
Colab preflight: mount Drive, copy to local disk, verify every hash, verify that train and validation clip-ID sets equal those in the weights, normalizer and caches, scan for forbidden files, record the environment.
Recopy as binary and recheck. A mismatch that survives a recopy is a hard stop.
T4
Smoke test: 2 epochs of 512 draws, run twice (identical checkpoint hash expected); interrupt after epoch 1 and resume (must match the uninterrupted run). Record seconds per epoch for A0, D4, WIDE, then go straight on.
Fix the cause and repeat the smoke test.
T5
Stage 1 and 1b.
A failed run is logged, counts toward the cap, and the next run starts.
T6
Stage 2.
Same as T5.
T7
Apply the section 4.5 rule, write the selection record, freeze the checkpoint and compute its SHA-256.
If a run is missing, apply the rule to the completed runs and record this.
T8
CNN_V5_1_TRAINING_REPORT.md, gate ledger, handoff.
None.
9. Gates
Every gate is recorded in the report. A failed gate is fixed and rerun, except TR-I2 and TR-T, which are hard stops.
Gate
Pass condition
TR-I1
Every staged file's SHA-256 equals its recorded value after the Drive copy.
TR-I2
No test, OOD, raw-audio, reservoir or quarantined file is on Drive or in the work directory.
TR-M1
Train and validation clip-ID sets match across CSVs, caches, weights and normalizer.
TR-W
Final weights are nonnegative, with class sums .35 and .65 within 1e-6.
TR-N1
Parameter counts equal 23,585, 60,641 and 93,249.
TR-A
The augmentation function is deterministic for a fixed key, and its outputs have shape (1, 64, 28) and are finite.
TR-D
Smoke twice: identical checkpoint SHA-256; resume equals uninterrupted.
TR-R
Each run finishes with finite losses, a COMPLETE.json, and a restored best checkpoint.
TR-S
Selection is computed by the fixed rule, with the guards of section 4.4.
TR-F
The frozen checkpoint's SHA-256 is recorded and bound to its config and package manifest.
TR-T
No test or OOD access anywhere; threshold stage NOT_RUN.
10. Colab notebook structure
One cell per step. Cells contain no decisions.
1.  Mount Drive and set the package and run paths.
2.  Unzip the code at the recorded hash and install the pinned dependencies.
3.  Copy data to /content/work and run the preflight (TR-I1, TR-I2, TR-M1, TR-W).
4.  Run one training run by run_id (resumes automatically if last.pt exists).
5.  Summarize completed runs and apply the selection rule once the stage ends.
11. Deliverables
Per-run folders; a summary table of all runs including failures; the selection record; the frozen checkpoint (local and private Drive only, never in Git); CNN_V5_1_TRAINING_REPORT.md; the gate ledger; the environment snapshots. Git holds code, configs, the plan and the reports only.
12. Defaults taken without asking
• The loss without pos_weight, the L_bal monitor, the draw-based epoch, the grid of section 4.1 and the 13-run cap are taken as written.
• The platform is Colab CPU. Luna records the measured epoch times and does not reduce the grid.
• The owner can amend any of these later; an amendment applies to runs not yet started.
13. After this plan (separate authorizations)
1.  Threshold stage. Validation ambient exposure is about 18 minutes (14 streams, 2,153 windows). The contract needs about 3 hours of zero-alarm exposure for even a roughly 1-per-hour claim, and no validation positive events exist because ITU has no segment times. Any threshold from the current data is a rough, uncertified guess. A real fix needs more validation ambient: more admitted negative sources, or owner-confirmed recordings (which conflicts with your no-own-recordings rule).
2.  Final test. Once, after a frozen threshold. A failed test stays a failure.
3.  M1 mining. Only with a new written specification.