# Study V5.1

Status: O0-A2 corpus-005/split-005 and O0-A3/O0-A4 capped failures remain immutable history. O0-A5 retains the exact 1 GiB byte ceiling and full AE/DD/ITU inputs, and raises the B0 reference-median clip cap from 20x to 105x for one new attempt.

The O0-A5 target corpus-007/split-008 reuses byte-identical P1/P2/P3 artifacts from O0-A4 and binds them to the amended contract. P4 passed R-LED, B0, B1, B2, B3/B4, and B5. O0-A6's single P5 attempt on the unchanged split-008 passed both amended gates: A-chk mean error 0.617732 dB over 200 pairs; exact B6 expected-mass shares meet the 5% floor in all six bins for both classes. P6 passed T1/T2 and the permitted raw-score-only V4 validation replay; it produced no positive event curve and selected no threshold. P7 recorded the final hash-only handoff and phase ledger. A0/P0-P7 are complete. The 105x cap is confirmed feasible for this membership but is a documented relaxation of the clip-level concentration limit.
Preparation phases A0 and P0–P7 are complete. On 2026-11-28 the owner
authorized the separate training plan O-T1. Its scope is limited to training
on frozen corpus-007/split-008 train rows, scoring on validation rows, and
selecting one candidate as specified in
[`CNN_V5_1_TRAINING_OPTIMIZATION.md`](docs/v5.1/CNN_V5_1_TRAINING_OPTIMIZATION.md).
Training execution followed the T0–T4 stages in the latest Colab plan. Test/OOD access, stream replay for model selection, local recording for model selection, preparation reruns, M1 mining, and held-out evaluation remain unauthorized. O-T1a authorizes a provisional validation-F1 threshold in the frontend candidate bundle and downloading it locally. On 2026-11-29 the owner directed local frontend use of BASIC C0/A0; this activates the candidate experimentally in the local monitor only. It does not authorize test/OOD access or a certified deployment claim.

O-T1 training plan SHA-256:
`0544ecb1219d3b18f41c35624aab1e8e0449d13423105f9c1d4a5c6c457a9057`
Reserved run IDs: `cnn-v51-006-{c0,d4,wide,do5,lr3,noaug,comb}-s42` for
Stage 1/1b, and `cnn-v51-006-<finalist>-s{43,44}` for at most three
Stage-2 finalists. Maximum 13 full runs. Config schema:
`config/training_v51.schema.json`.

Latest owner-supplied Colab implementation plan copied on 2026-11-28 to `docs/v5.1/CNN_V5_1_TRAINING_OPTIMIZATION_COLAB.md`; SHA-256: `08db1b25f034baf91c8d0382735d507a995c4ffe56b1c9adf59712a58c095e93`. It authorizes the same train/validation-only scope with the updated operational rules in that document.

The owner’s O-T1a amendment (2026-11-28) adds a `BASIC` C0/A0-only notebook path and a `FULL` frozen optimization path. Either path may export a local frontend candidate with a provisional validation-F1 threshold. O-T1b (2026-11-29, direct owner instruction “use it”) authorizes experimental local activation of the BASIC candidate on the existing monitor. The activation is recorded in `registry/runtime-selections/study-v5-1-basic-candidate.json`; the model bundle stays outside Git.

Training implementation status: T0 PASS; T1 PASS (12 model and selection
unit checks). T2 PASS locally; the 15-member package and code archive from
clean source commit `116b92f` are hashed and staged in the private Drive folder.
The P5/P7 records omit CSV and P4 weight paths; the stage manifest documents
the split registry and P4 PASS summary as the explicit provenance links and
cross-checks their hashes against P5/P7. Local T4 repeat and resume checks
passed for A0; the A0/D4/WIDE smoke measurements are recorded. The notebook
and current progress report are also in the private Drive reports folder.
Colab T3 and T4 now pass. T4 repeat/resume hashes match and timings are in the
private Drive record. BASIC C0/A0 (`cnn-v51-006-c0-s42`) completed PASS in 43
epochs; best epoch 35, ROC-AUC 0.98362, average precision 0.97578 and 304.10
seconds per epoch. Its candidate bundle is installed privately under
`../../local/study-v5-1/frontend-candidates/cnn-v51-006-c0-s42` and selected by
the local monitor. The client-side raw-logit threshold is −0.1326289773,
selected by clip-level validation F1 (0.92458); it remains provisional because
validation was reused and does not establish streaming false-alarm performance.
The candidate is experimental; no test/OOD data were accessed. FULL optimization
has not run. See
[`CNN_V5_1_TRAINING_PROGRESS_REPORT.md`](reports/v5.1/CNN_V5_1_TRAINING_PROGRESS_REPORT.md)
and machine-local `local/study-v5-1/training_t2_staging_progress.json`.
The original T2 stop record remains historical evidence.

The authoritative execution plan is
[`DATA_PREPARATION_CNN_V5_1_FINAL.md`](docs/v5.1/DATA_PREPARATION_CNN_V5_1_FINAL.md).
Its companion contract is
[`DATA_PREPARATION_CNN_V5_1_CONTRACT.json`](docs/v5.1/DATA_PREPARATION_CNN_V5_1_CONTRACT.json).
The O0 request was recorded on 27 November 2026. SHA-256:

- Plan: `6a27c99f960e4e0520709216cf204e5890eca6e30ebbb438d7934f300af9f5a1`
- Contract: `6911c92b34696f351e4033b21af9ff74f0e6c49627b4987ebae87431d8fe0de4`

O0-A4 MUSAN group-coverage amendment SHA-256: `99eba1993b32ccddb6649ac6e73b4878b58131014807c4371aea8550189dba39`. O0-A5 authorizes one 105x B0 clip-cap attempt while retaining the 1 GiB cap. O0-A6 binds only the two approved P5 changes to the immutable O0-A5 split.

O0-A6 plan SHA-256: `a9b0f30d7ea3c93a780fe97cbd1dc0a8a2d510439d61e75a0b11b28d540ddfbf`
O0-A6 contract SHA-256: `b4626fbff73437418e4a3185ffb1a6d2460cc23e6b1aa9bf5e868a77ac7568a4`

The training plan and reservation above do not change any preparation hash,
membership, cache, normalizer, weight, or contract identity.

Historical frozen identity: corpus-007/split-007 under O0-A4 remains P4-failed and ineligible for P5. The current frozen identity is corpus-007/split-008 under O0-A5 with P4 PASS and P5 PASS under O0-A6; no upstream artifact was rebuilt. Its selection retains all AE/DD/ITU files and 70 complete
MUSAN groups under the exact 1 GiB byte cap. O0-A3 corpus-006/split-006 and
all earlier attempts remain immutable history. O0-A4 cache identities
derived-build-v51-005 and cnn-v51-005 remain planned/unbuilt. MIC and Wang
remain OOD by default; optional Cochl and local recordings are absent.
See reports/v5.1/DATA_PREPARATION_CNN_V5_1_REPORT.md for execution evidence.

Implementation is isolated on branch `gpu-port`, based on the V4 code snapshot
for reuse of unchanged numerical primitives. No V3 compatibility mounts are
connected. V4 artifacts and runtime remain out of scope.

The 2026-11-29 donor-selection index amendment is recorded in
[`CNN_V5_1_DONOR_INDEX_AMENDMENT.md`](docs/v5.1/CNN_V5_1_DONOR_INDEX_AMENDMENT.md).
SHA-256: `3c92e4698e2bd4fa45e5207c05dc7d6062b13e4623af9710a120f9797aa53a62`.
It authorizes only a prebuilt training-side donor index with exact parity to
the unchanged P5 reference selector. T3/T4 must be repeated with its new package
identity before C0 or FULL training; both remain stopped under this amendment.
