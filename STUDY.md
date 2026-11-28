# Study V5.1

Status: O0-A2 corpus-005/split-005 and O0-A3/O0-A4 capped failures remain immutable history. O0-A5 retains the exact 1 GiB byte ceiling and full AE/DD/ITU inputs, and raises the B0 reference-median clip cap from 20x to 105x for one new attempt.

The O0-A5 target corpus-007/split-008 reuses byte-identical P1/P2/P3 artifacts from O0-A4 and binds them to the amended contract. P4 passed R-LED, B0, B1, B2, B3/B4, and B5. O0-A6's single P5 attempt on the unchanged split-008 passed both amended gates: A-chk mean error 0.617732 dB over 200 pairs; exact B6 expected-mass shares meet the 5% floor in all six bins for both classes. P6 passed T1/T2 and the permitted raw-score-only V4 validation replay; it produced no positive event curve and selected no threshold. P7 recorded the final hash-only handoff and phase ledger. A0/P0-P7 are complete. The 105x cap is confirmed feasible for this membership but is a documented relaxation of the clip-level concentration limit.
Preparation phases A0 and P0–P7 are complete. On 2026-11-28 the owner
authorized the separate training plan O-T1. Its scope is limited to training
on frozen corpus-007/split-008 train rows, scoring on validation rows, and
selecting one candidate as specified in
[`CNN_V5_1_TRAINING_OPTIMIZATION.md`](docs/v5.1/CNN_V5_1_TRAINING_OPTIMIZATION.md).
Training execution remains gated by T0–T4b. Test/OOD access, threshold
selection or replay, runtime activation, local recording, downloads,
preparation reruns, M1 mining, and held-out evaluation remain unauthorized.
V4 runtime selection remains active and unchanged.

O-T1 training plan SHA-256:
`0544ecb1219d3b18f41c35624aab1e8e0449d13423105f9c1d4a5c6c457a9057`
Reserved run IDs: `cnn-v51-006-{c0,d4,wide,do5,lr3,noaug,comb}-s42` for
Stage 1/1b, and `cnn-v51-006-<finalist>-s{43,44}` for at most three
Stage-2 finalists. Maximum 13 full runs. Config schema:
`config/training_v51.schema.json`.

Latest owner-supplied Colab implementation plan copied on 2026-11-28 to `docs/v5.1/CNN_V5_1_TRAINING_OPTIMIZATION_COLAB.md`; SHA-256: `08db1b25f034baf91c8d0382735d507a995c4ffe56b1c9adf59712a58c095e93`. It authorizes the same train/validation-only scope with the updated operational rules in that document. Existing T0/T1 work is retained. T2 is in progress: allow-listed data bytes are staged locally and hash-verified; code archive and Colab preflight remain pending, with no training started.

Training implementation status: T0 PASS; T1 PASS (8 architecture/config
and trainer primitive checks). T2 is IN_PROGRESS. The data-only package staging
script verified and copied 14 allow-listed inputs to the machine-local package;
TR-I1 source-to-copy hashes passed. P5/P7 omit CSV and P4 weight paths, so the
script records the split registry and P4 PASS summary as explicit provenance
links and cross-checks them against P5/P7. Code archive and full package validation
remain pending; no Drive upload, Colab session, or training run has started.
Progress evidence: `local/study-v5-1/training_t2_staging_progress.json`. The
original stop record remains as historical evidence.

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

Implementation is isolated on branch `study-v5-1`, based on the V4 code
snapshot for reuse of unchanged numerical primitives. No V3 compatibility
mounts are connected. V4 artifacts and runtime remain out of scope.
