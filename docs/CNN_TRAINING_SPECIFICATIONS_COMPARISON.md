# CNN training specifications across project versions

**Prepared:** 28 November 2026
**Scope:** CNN model architecture and training recipes documented or executed in V1, V2, V3, V4 and V5.1. This report separates planned settings from completed runs. It does not authorize training, threshold selection, runtime changes or test evaluation.

## Executive summary

The project has moved through three different training approaches:

1. **V1** explored frontends, augmentation and architecture, then used a selected depth-four CNN for its historical benchmark. It is a broad exploratory study, not a clean single-run baseline.
2. **V2** froze the depth-four architecture and recipe, trained one fresh seed-42 model, and became the validated project baseline. It reused the V1 split and therefore did not create an independent test benchmark.
3. **V3** held the V2 depth-four architecture fixed and tested channel augmentation. It produced A0 controls, A1, and ONE_CHANNEL runs, all with seed 42; the final ONE_CHANNEL candidate failed two clean-validation eligibility guards and was activated only as an explicitly experimental local model.
4. **V4** returned to a compact three-block CNN, trained one seed-42 A0 model with no search. It is currently activated for raw-score monitoring only; it has no selected threshold.
5. **V5.1** has completed data preparation through P7, but has **not trained a model**. Its architecture, loss, optimizer and training schedule still need a separately authorized training specification.

## Comparison at a glance

| Version | CNN specification | Training and selection design | Executed status |
|---|---|---|---|
| **V1** | Stage A A0: 3 Conv–BN–ReLU blocks, 16/32/64 channels, global average pool, dropout 0.3, one logit (23,585 parameters). Stage C selected depth_4: 16/32/64/64, 60,641 parameters. | Staged frontend/augmentation/architecture experiments. CNN record describes batch 64, Adam at 0.001, weight decay 0.01, max 100 epochs and patience 8. Stage D reports three validation seeds; Stage C seed 44 is a separate test-scored artifact. | Exploratory study completed. The original report page and decision history disagree on some recipe details; see “V1 source discrepancy”. |
| **V2** | Fixed depth_4: 4 Conv–BN–ReLU blocks, 16/32/64/64, 3×3 kernels, 2×2 pooling after first three, global average pool, dropout 0.3, one logit (60,641 parameters). | One fresh run, seed 42; batch 64; weighted BCE (`pos_weight=6640/967`); AdamW, lr 0.001, weight decay 0.01; ReduceLROnPlateau factor 0.5/patience 3; max 100 epochs; validation-loss early-stop patience 8; best checkpoint restored. Random frame crop and training-only power gain ±12 dB. | One run; stopped after 31 epochs and restored epoch 23. Frozen threshold was selected from validation before one test scoring pass. Validated baseline, but test membership was reused from V1. |
| **V3** | Same depth_4 architecture and frontend as V2. | A0a/A0b reproduction controls; A0c changes the monitor to weighted validation loss; A1 introduces wider gain augmentation; later ONE_CHANNEL uses one fixed combined channel-augmentation distribution. Seed 42; AdamW recipe and step/epoch limits from V2. A0a/A0b use clean validation loss; A0c onward use fixed weighted validation loss (clean 1/2, mild/moderate/severe 1/6 each). | A0a and corrected A0b reproduce V2; A0c and A1 are ineligible controls/candidates. ONE_CHANNEL ran 31 epochs, best epoch 23; it failed clean recall and false-positive guards. It was locally activated only as experimental. No V3 test run occurred. |
| **V4** | D048 A0: 3 Conv–BN–ReLU blocks, 16/32/64 channels, 2×2 pooling after first two blocks, global average pool, dropout 0.3, one logit (23,585 parameters). | One run, seed 42, CPU/one Torch thread; batch 64; weighted BCE (`pos_weight=7059/1187`); AdamW lr 0.001, weight decay 0.01; ReduceLROnPlateau factor 0.5/patience 3; max 100 epochs; validation-loss patience 8; best checkpoint restored. One fresh random frame-aligned 0.5-second window per training clip per epoch and gain ±12 dB. | One run; 61 epochs, best epoch 53. Frozen before test; no threshold selection or test scoring. Later raw-score-only runtime activation was separately authorized. |
| **V5.1** | **Not specified.** The preparation contract fixes the frontend and data/augmentation interface, not the CNN architecture or training recipe. | No V5.1 architecture, loss, optimizer, schedule, seed plan or checkpoint-selection rule has been approved. M1 train-reservoir mining is a possible future branch but requires a training specification and separate authorization. | P0–P7 preparation complete on split-008. No V5.1 model was trained; no new-model threshold selection or test/OOD evaluation occurred. |

## Version-by-version record

### V1 — staged CNN exploration

V1’s CNN work has two architectures that should not be conflated:

- **Stage A A0 baseline:** three 3×3 convolution/BatchNorm/ReLU blocks with 16, 32 and 64 channels, pooling between blocks, global average pooling, dropout 0.3 and one output logit; 23,585 parameters for the `(1,64,28)` input.
- **Stage C selected architecture:** depth_4 with 16, 32, 64 and 64 channels, 60,641 parameters. The one-factor depth_4 variant was selected under the registered validation rule. Its Stage C seed-44 artifact is the historical test-scored CNN (test F1 0.9314 in the archived HTML summary).
- **Stage D retraining:** a separate validation seed-spread exercise on the selected depth_4 architecture, with seeds 42/43/44. The archived report gives best epochs 26/28/13 and validation F1 0.9123/0.9382/0.9153; seed 43 was designated for the clean control. The HTML summary says Stage D used centered windows and no augmentation.

The staged study also evaluated frontend and input variants and a separate mel-equalization control. The report records 13 planned Stage C variants, seven run and six skipped at the compute stop. The accepted-change combination scored below depth_4 under the registered rule and was rejected. Those exploratory runs are historical selection evidence; they are not all members of one final fixed recipe.

**V1 source discrepancy:** the archived CNN report page summarizes Stage A with batch 64, Adam lr 0.001, weight decay 0.01, up to 100 epochs and patience 8. The original decision-history record D049 instead specifies AdamW, the same lr/decay, scheduler settings, weighted BCE and three seeds. Stage D’s HTML summary says “no augmentation,” while D049 describes training-only gain augmentation. Treat the page as the source for its stated stage outcomes and D049 as the contemporaneous planned recipe; do not claim that every V1 phase used one uniform optimizer/augmentation configuration without inspecting the original run-level freeze records.

### V2 — frozen single-run baseline

V2 intentionally stopped the V1 model search. It froze the depth_4 architecture, trained from fresh weights with seed 42 and ran one real-data fit. Its input remains the 16 kHz mono, 64-band HTK area-normalized log-mel representation, 50–7,500 Hz, 1,024-sample FFT/window, 256-sample hop, no centering; one model window is 7,936 samples / 28 frames. Train examples use a fresh random frame-aligned window per epoch; validation uses a fixed center window. Global per-band normalization is fit on statistics-eligible training rows, while statistics-ineligible rows remain in training.

The recipe uses `BCEWithLogitsLoss(pos_weight=6640/967)`, AdamW (`lr=1e-3`, `weight_decay=1e-2`), batch 64 and ReduceLROnPlateau (factor 0.5, patience 3). Training stops at max 100 epochs or eight epochs without validation-loss improvement and restores the lowest-validation-loss checkpoint. Power-domain gain is drawn uniformly from −12 to +12 dB for training only. The one completed run lasted 31 epochs and restored epoch 23. The validation threshold was selected after training; the checkpoint was frozen before one test pass.

This is the project’s validated CNN baseline. Its test benchmark is nevertheless reused: V1 had already scored the same frozen split. V2’s test result is not evidence from previously unseen membership.

### V3 — channel-robust augmentation on the V2 architecture

V3 retained the V2 depth_4 architecture and the 16 kHz frontend. Its original design proposed a multi-rung channel-augmentation study and repeated seeds, but the final owner amendment limited the study to one architecture and one seed-42 combined run after A1. The final model is ONE_CHANNEL_seed42.

The common fixed training core is batch 64, AdamW (`lr=1e-3`, `weight_decay=1e-2`), weighted BCE with positive weight `6640/967`, ReduceLROnPlateau (factor 0.5, patience 3), max 100 epochs, early-stop patience 8 and an optimizer-step cap of 12,000. A0a/A0b use the original clean validation-loss monitor. A0c and subsequent candidates use a fixed weighted validation loss (clean 1/2; each of mild, moderate and severe 1/6). Completed runs all used seed 42.

| Run | Change | Record |
|---|---|---|
| A0a | Cached-power V2 reproduction; clean-validation monitor | 31 epochs, best epoch 23; reproduces V2 validation history/decisions. |
| A0b raw waveform attempt | Crop-first raw-feature path | A 33-epoch attempt drifted and failed the registered reproduction gate; preserved as ineligible. |
| A0b corrected raw-cache | Full-clip raw-derived cache, bitwise parity to V2 cache; otherwise A0a recipe | 31 epochs; checkpoint and history exactly match A0a. |
| A0c | Same model/cache/seed, changed only to weighted validation-loss monitor; no channel augmentation | Stopped at epoch 9, restored epoch 1; failed clean false-positive and severe FAR candidate guards. |
| A1 | Wider gain branch with V2-style clean branch | Resumed from an epoch-2 checkpoint; completed through epoch 10, best epoch 2; failed clean recall/false-positive and moderate/severe FAR guards. |
| ONE_CHANNEL_seed42 | One fixed combined channel recipe, one seed, no architecture/search variants | 31 epochs; best epoch 23; failed clean recall by one positive and exceeded the clean FP limit by two. The final test was not opened. |

For ONE_CHANNEL, each example chooses a V2 crop/±12 dB gain branch with probability 0.2 or the combined channel branch with probability 0.8. The latter uses gain −30 to +6 dB; band limiting p=0.7; EQ p=0.5; soft clipping p=0.3; procedural reverb p=0.5; training-negative background mix p=0.6 at 0–30 dB SNR; and a microphone floor between −75 and −45 dBFS. The minimum added-noise SNR is 0 dB. DC, hard-clip, codec, compressor, pitch/time stretch and SpecAugment are disabled. Nuisance transforms are class-independent; mix donors are eligible training negatives only. The substantial simulated-validation recall gain did not override the failed clean guards or establish performance on real devices.

V3’s current local A1 runtime activation is explicitly experimental and validation-ineligible. V2 remains the validated baseline. No V3 test scoring was performed.

### V4 — compact A0 CNN, one run

V4 changed from the V2/V3 depth_4 model to the D048 three-block A0 architecture (16/32/64 channels, 23,585 parameters). It used the same 16 kHz/64-band frontend family, one seed (42), one CPU run, no architecture search and no additional seed. The completed training used one random frame-aligned 0.5-second input window per training clip per epoch with training-only ±12 dB gain. The split-derived positive weight was `7059/1187`; optimizer/scheduler/early-stop settings otherwise matched the compact project recipe: AdamW, lr 0.001, weight decay 0.01, batch 64, ReduceLROnPlateau factor 0.5/patience 3, max 100 epochs, validation-loss patience 8.

The recorded run completed 61 epochs, restored epoch 53 and reached best weighted validation loss 0.202157. It used CPU float32 and one Torch thread. It was frozen before test and had no selected threshold. A later, separate runtime authorization exposed raw scores only; V5.1 P6’s permitted V4 replay likewise used raw-score-only behavior. The V4 raw score candidate is not a V4 training threshold or a validation-selected operating point.

### V5.1 — preparation only; training specification outstanding

V5.1 preparation uses corpus-007/split-008 and passed P4–P7 after the O0-A6 P5 amendment. P5 froze caches, train-only normalization, crop-band lookup, the augmentation interface and its A-chk/B6 checks. These are preparation artifacts, **not a model-training specification**.

The O0 plan explicitly excludes V5.1 architecture, loss, optimizer, training schedule, new-model threshold selection and held-out evaluation. Its augmentation interface is detailed, but the final trainer’s architecture, objective/weight use, sampler semantics, epoch/step budget, checkpoint rule and seed/repeat policy have not been approved. The P5 weights and augmentation contract should not be converted into implicit training decisions. M1 mining is a separately authorized future path, not part of the completed base preparation. Training requires a new written specification and owner authorization; any threshold selection or test/OOD evaluation requires its respective separate scope approval.

## Cross-version observations

1. **Architecture changed by purpose.** V1/V2/V3 use the selected depth_4 60,641-parameter CNN; V4’s single run uses the smaller three-block 23,585-parameter A0 network. V5.1 has not selected an architecture.
2. **V2 is the only version here with a clean “one frozen recipe, one trained seed, one validation-selected threshold, one test pass” contract.** It still uses a reused historical test split. V4 has one frozen run but no test score or threshold. V3’s final model is a one-seed simulated-robustness candidate that failed eligibility.
3. **Validation monitor is part of the training recipe.** V3 A0a/A0b use clean validation loss; A0c/A1/ONE_CHANNEL use a frozen condition-weighted loss. Their stopping epochs and resulting thresholds are not directly interchangeable without identifying the monitor.
4. **Training augmentation and evaluation augmentation are distinct.** V3’s procedural mild/moderate/severe views support a paired robustness experiment, not measured real-world device performance. V5.1 P5 similarly specifies an augmentation interface but does not authorize fitting a model.
5. **Historical protocol and executed run records sometimes differ.** V1 has the optimizer/augmentation discrepancy noted above. For reproducibility, prefer a run’s frozen config/history/checkpoint provenance over a compact report summary, and preserve both if they disagree.

## Source records

- V1 archived CNN stage summary: [`reports/study-v1/original-model-report/cnn.html`](../../reports/study-v1/original-model-report/cnn.html). Historical decisions: [`PROJECT_CONTEXT_V8.md`](../../workspaces/study-v5-1/docs/history/original_context/PROJECT_CONTEXT_V8.md), especially D048–D050.
- V2 frozen training protocol and output: [`CNN_V2_0_IMPLEMENTATION_PLAN.md`](CNN_V2_0_IMPLEMENTATION_PLAN.md) and [`CNN_V2_0_IMPLEMENTATION_REPORT.md`](CNN_V2_0_IMPLEMENTATION_REPORT.md).
- V3 actual plan/config/results: [`CNN_V3_0_IMPLEMENTATION_PLAN.md`](../../workspaces/study-v3/docs/CNN_V3_0_IMPLEMENTATION_PLAN.md), [`CNN_V3_0_DECISION_LOG.md`](../../workspaces/study-v3/docs/CNN_V3_0_DECISION_LOG.md), [`cnn_v3_one_channel.yaml`](../../workspaces/study-v3/config/cnn_v3_one_channel.yaml), and [`CNN_V3_ONE_CHANNEL_REPORT.md`](../../workspaces/study-v3/docs/CNN_V3_ONE_CHANNEL_REPORT.md).
- V4 fixed decision and actual run: [`V4-TRAIN-001.md`](../../workspaces/study-v4/docs/v4/decisions/V4-TRAIN-001.md), [`V4_CNN_TRAINING_REPORT.md`](../../workspaces/study-v4/reports/V4_CNN_TRAINING_REPORT.md), and [`cnn_a0_seed42.json`](../registry/runs/cnn_a0_seed42.json).
- V5.1 authorization and completed preparation: [`DATA_PREPARATION_CNN_V5_1_FINAL.md`](../../workspaces/study-v5-1/docs/v5.1/DATA_PREPARATION_CNN_V5_1_FINAL.md), [`STUDY.md`](../../workspaces/study-v5-1/STUDY.md), and [`DATA_PREPARATION_CNN_V5_1_REPORT.md`](../../workspaces/study-v5-1/reports/v5.1/DATA_PREPARATION_CNN_V5_1_REPORT.md).
