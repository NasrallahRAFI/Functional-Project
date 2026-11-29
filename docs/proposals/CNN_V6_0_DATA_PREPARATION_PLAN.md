# CNN V6.0 Data Preparation Plan

**Status:** Attempt `v6-0-a007` passed P0-P5. The local training-ready package is registered as `cnn-v6-007` with corpus-014/split-015. It contains train and validation features, training-only normalization/weights, and a hashed package manifest; the test manifest remains sealed separately and has no feature cache. Training, threshold selection, runtime activation, test/OOD scoring, ambient evaluation, and release were not run or authorized. Attempts a001-a006 and their failed/superseded evidence remain preserved under `local/study-v6-0/attempts/`. The only raw-data root remains `C:\Users\Nasrallah\Desktop\CNN Project`.

**Scope:** Source admission, label and provenance registration, audio validation and standardization, split creation, feature preparation, and publication of a local training package. CNN architecture, model training, threshold selection, runtime activation, and held-out evaluation are outside this plan.

**Raw-source boundary (owner instruction, 2026-11-29):** The only permitted raw-data source for V6.0 is `C:\Users\Nasrallah\Desktop\CNN Project`. No WAV/audio payload may be read, decoded, hashed, copied, or ingested from any other location, including project-local source stores, historical study workspaces, caches, or recordings. Local registries, manifests, license records, and checksum inventories may be consulted as metadata only; they are not raw-data sources. The ignored V6.0 configuration must contain only the Desktop raw-source root, and the runner must reject any different or additional raw-source root. Derived V6.0 artifacts may be written under the ignored local attempt directory.

## 1. Objective and output

Turn the owner-curated audio into a reproducible V6.0 corpus that the CNN trainer can consume directly, without reading the original source files during training. Preserve the owner's binary labels, record source lineage and every cleaning decision, standardize audio, prevent examples from one original recording crossing splits, and freeze identities before training.

The final training package is local and contains:

- `train.csv` and `val.csv`, with one row per prepared model input and its binary label, source and group identities, and feature-cache offset.
- Memory-mapped float32 feature arrays with shape `(N, 1, 64, 28)` and matching row order for train and validation.
- The training-only fitted normalizer, deterministic training weights, CNN frontend configuration, and a package manifest with hashes.
- A frozen test manifest and membership identity, held separately from the training package. Test audio is not transformed, cached, or scored during preparation.

The trainer must be able to validate the package hashes and row counts, open the feature arrays and labels, and begin training without decoding raw audio. The original WAVs remain read-only.

## 2. Input scope and source admission

The sole raw input is the manually classified tree at `C:\Users\Nasrallah\Desktop\CNN Project`. The initial inventory found 1,733 WAVs: 319 in `Drone` and 1,414 in `Non drone`. Visible negative subfolders are Background, Helicopter, Music, random noise, and Speech. The audio has heterogeneous WAV formats: 1,356 files are 16 kHz mono 16-bit; 377 are 44.1 kHz and include mono/stereo, 16-bit/32-bit audio. These counts are scouting values only; P1 will revalidate the authoritative Desktop snapshot. No other raw source is permitted, even if it exists in the local project.

The owner-recorded room ambient WAV saved on 29 November 2026 is registered as a separate owner-ambient holdout (`owner-ambient-room-r001`), not as a V6.0 training, validation, or ordinary test source. The current file is 30:56, 48 kHz, mono, 16-bit PCM. Resolve it by its local source ID and SHA-256 in the ignored machine configuration and P1 inventory; do not put its machine path or audio in Git. Keep the complete session indivisible and sealed: record its metadata and hash during preparation, but do not decode it into windows or features for the training package. After a V6.0 candidate and its threshold are frozen, a separately authorized local ambient check may use it to inspect false alarms in this one room/session. Record that use and its limitations; it is not a substitute for the frozen test set or a broad false-alarm-rate estimate. The V5.1 frontend replay is prior exposure to a different model and should remain in the local data-use ledger; it does not make the recording V6.0 training data. Each later ambient session requires a new inventory and corpus attempt, retains its own group identity, and may be considered for training or validation only through a separately recorded decision. To train for room variation, collect multiple independent sessions and assign whole sessions by split; preserve this session as the owner-ambient holdout.

Resolve the single permitted raw input root through the ignored machine-local configuration file. That configuration must not define any secondary raw-data root. Register each admitted Desktop file with an immutable source ID, revision, root-relative path, file hash, byte count, and available source/category metadata. Provenance, license, and checksum registries outside the Desktop folder may be read only as text metadata; do not open or decode the underlying audio they describe. Keep source audio, derived audio, caches, private ambient recordings, and machine paths outside Git.

The existing V6.0 decision excludes Al-Emadi (`al-emadi-r001`), ITU ARIS (`itu-aris-r001`), and the retired Svanström dataset (`thesis-r001`). No file with lineage to those sources may enter V6.0. The desktop folder includes a Svanström dataset README, so resolve file-level provenance before admission. A README or filename alone does not establish which WAVs came from that source. Any file with unresolved lineage, duplicate source identity, unreadable provenance, or unresolved usage status stays out of the admitted corpus until resolved under a recorded decision. Do not change these exclusions through data-preparation code.

### 2.1 Fail-closed source allowlist and quarantine

V6.0 has a dedicated, reviewable governance area at `docs/data-governance/v6.0/`. Its `source_allowlist.csv` is the sole source-admission list; it was empty at plan approval and now contains only reviewed, exact file tuples from the registered owner-curated snapshot. The corresponding `quarantine/` directory contains a `DO_NOT_INGEST.md` marker and `quarantine_manifest.csv`. The manifest records every file in the three registered excluded source snapshots by source ID, source-relative path, SHA-256, and exclusion reason, along with owner-snapshot files denied for retired/OOD-only lineage, unresolved provenance or usage, and non-audio documentation. It points to the preserved originals in their existing locations; it does not copy, move, rename, or delete source folders. The machine-readable paths are relative to each registered source root so the register is portable and does not disclose a machine-specific path.

The P1 implementation must resolve each configured source to a registered immutable source ID and revision, then admit a file only when its `(source_id, revision, source_relative_path, sha256)` tuple appears in the reviewed allowlist. Directory discovery, glob patterns, folder labels, environment variables, and the legacy `DRONE_AUDIO_DATASET_ROOT` are never sufficient for admission. Any file missing from the allowlist, with a hash mismatch, or with excluded/unresolved lineage is quarantined and cannot be passed to standardization. Unknown files are deny-by-default. No source may be added to the allowlist until its exact snapshot, labels, lineage, rights/usage status, and owner decision are reviewed and registered; an allowlist update starts a new corpus attempt. Before P1 can run, resolve the owner-curated `CNN Project` source to a new registered snapshot if it is not already represented by an eligible source ID. The current local legacy input setting resolves to excluded Al-Emadi and must be rejected by the V6.0 preflight.

The quarantine manifest is an audit pointer, not a relocation destination. Source payloads stay in their registered original folders, read-only. The preparation process may read a quarantined file only to inventory/hash it or resolve provenance; it must never decode it for candidate generation, feature extraction, or training. A file is released from quarantine only by a reviewed, versioned source decision and a new source registration/allowlist snapshot, never by editing a reason in place.

The Desktop snapshot contains 1,733 WAVs and two README files. Seventy-seven WAVs exactly match retired Svanström material; 23 positive WAVs exactly match Wang, which remains OOD-only. A reviewed metadata fingerprint attributes 245 further positive Desktop WAVs to NEAPTIDE: five drone configurations, each with seven manoeuvres and seven numbered recordings; the observed 44.1 kHz mono PCM32 headers and 2-second flight/10-second hover-yaw intervals match the official dataset description. The official record states CC BY-NC 4.0; V6.0 use is local, noncommercial coursework with attribution and no raw-audio redistribution. This attribution used Desktop file names/hashes/headers and public text metadata only; it did not download or read any NEAPTIDE audio or establish byte-exact identity against the source archives. Twenty-eight `mountain_run_chunk` positives and four other positive files remain quarantined with unresolved lineage/usage. Of the 1,414 negatives, 1,356 match MUSAN PCM excerpts and seven have no applicable license entry. The reviewed allowlist snapshot contains 1,594 files: 1,349 licensed negatives plus 245 attributed NEAPTIDE positives. The owner-ambient holdout remains `NOT_FOUND`, with no hash, decode, or use.

## 3. Labels and grouping

The owner's manual binary classifications are authoritative. Read labels from an explicit, reviewed label register; folder names are a cross-check, not the only machine input. Map `Drone` to label `1` and `Non drone` to label `0`. Preserve source subcategory separately so reports can describe coverage by background, helicopter, music, noise, and speech without changing the binary target. The owner ambient holdout is negative after the owner confirms the session's label; retain it in a separate evaluation inventory and do not add its examples to the corpus split manifests or training cache.

Create one stable group per original recording or source audio asset. The current owner ambient WAV is one indivisible holdout session, outside the training, validation, and ordinary test split manifests. If multiple files are known to be excerpts of the same original recording, assign them the same group. All windows from a group stay in one split. This plan does not require matching or grouping different files by shared background music/noise components.

## 4. Audio standardization and validation

Keep the source WAVs immutable. Before decoding each WAV, inspect its container subtype, sample rate, channel count, duration, and encoding. In particular, distinguish 32-bit PCM integer from 32-bit IEEE float and apply the correct numeric scaling. Reject unsupported encodings rather than guessing. Decode to finite float32 without per-file peak normalization.

Convert to mono using channel 0, matching the established V5.1 input convention. Resample to 16,000 Hz using pinned high-quality resampling settings. Preserve actual amplitude; do not loudness-normalize individual files. Record source and standardized sample counts, resampling settings, sample hashes, and every mechanical flag.

Run deterministic checks for decode errors, non-finite samples, exact silence, near-silence, clipping, DC offset, duration, and duplicate content. Empty or mechanically invalid inputs are excluded by a recorded reason. Validate every manually labeled drone file against the mechanical silence checks so an empty file cannot become a positive training example. Mechanical checks do not infer drone presence or change the owner's semantic label.

For this initial V6.0 contract, use the established V5.1 mechanical thresholds: exact silence means every standardized sample is zero; near-silence means whole-recording RMS below -80 dBFS; partial-zero means a non-silent recording has a zero-sample fraction greater than 0.5; clipping is flagged when the fraction of samples with absolute amplitude at least 0.999 exceeds 0.01; DC offset is flagged when the absolute whole-recording mean exceeds 0.01. Clipping and DC are recorded flags and do not alone remove a file. Exclude exact-silent, near-silent, non-finite, unsupported, and too-short inputs with a fixed reason. The initial dependency versions and thresholds are frozen in the V6.0 preparation contract before P2.

Use the V5.1 frontend settings for the initial V6.0 data build: 16 kHz mono; 1,024-point Hann FFT and window; 256-sample hop; no centering; 64 HTK mel bands from 50 to 7,500 Hz with area normalization; power 2; `amin=1e-12`; no top-dB clipping; power-to-dB with reference 1.0; and per-band global train-fitted normalization. The CNN input is 28 frames, or 7,936 samples (0.496 seconds); the configured interval is 0.5 seconds. Enumerate a deterministic non-overlapping 7,936-sample grid within each standardized recording, dropping a final incomplete window. Each row inherits its original recording's manual binary label. This defines the V6.0 input length explicitly; the 28-frame tensor shape does not depend on the original WAV sample rate.

## 5. Split and feature preparation

Freeze source admission, labels, processing settings, candidate enumeration, and split seed before assigning splits. Use deterministic group-aware stratification to target 70% train, 15% validation, and 15% test by rows while keeping each source group intact. Include binary class and source category in the stratification objective where group counts permit. If a valid split cannot place both binary classes and the represented source categories into train and validation without breaking groups, stop and report the infeasibility; do not split groups to force the requested fractions.

Before freezing membership, compare exact standardized-sample hashes across all admitted files. Exact duplicates form one split group and cannot appear across partitions. Record candidate counts, retained counts, source/category/class counts, group counts, exclusions, and class duration by split. Freeze canonical manifests, split identity, source inventory, and implementation/dependency hashes together.

For train and validation only, generate the model-ready 64-by-28 log-mel input and persist it as contiguous float32 arrays in deterministic manifest order. Fit per-band mean and standard deviation on eligible training rows only, then normalize train and validation with those frozen statistics. Store the normalizer and its training membership hash. Do not fit any preprocessing parameter on validation or test data. Compute deterministic class weights from training rows only and store them with the package.

The test manifest is frozen with the split, but test audio remains unopened after split freeze. Do not create test feature caches during preparation. The separate owner-ambient session also remains unopened and uncached. Test preprocessing/scoring and the owner-ambient check each require their own authorized evaluation stage after the model and threshold are frozen, and must verify the relevant source and membership identities first. Report owner-ambient results separately from ordinary test results.

## 6. Phases and required artifacts

| Phase | Work | Required output |
|---|---|---|
| P0 — Register | Create the isolated V6.0 workspace, local path config, plan/contract hashes, source/corpus/split/cache identities, and attempt record. Bind only source IDs present in the reviewed allowlist; reject the current legacy Al-Emadi path. | Planned identities; no artifacts presented as prepared. |
| P1 — Inventory | Hash files; read headers and source metadata; reconcile the manual label register and source lineage; enforce the exact source allowlist; quarantine excluded, unlisted, hash-mismatched, or unresolved sources. | `inventory.csv`, `label_register.csv`, allowlist snapshot/hash, `quarantine_manifest.csv` with one path/hash/reason row per excluded file. |
| P2 — Standardize and screen | Decode/resample approved files; enumerate 7,936-sample candidates; compute mechanical flags and sample hashes; apply fixed exclusions and duplicate rules. | `mechanical_ledger.csv`, retained sample index, deterministic exclusion report. |
| P3 — Split and freeze | Assign admitted corpus source groups to train/validation/test; keep the owner ambient session outside those splits as a separately registered sealed holdout; run leakage and class-coverage gates; independently reproduce manifests; freeze membership. | `train.csv`, `val.csv`, sealed `test.csv`, owner-ambient holdout record, `FROZEN.json`, split reproduction report. |
| P4 — Build training data | Write train/validation mel feature arrays, fit and save training-only normalizer, calculate training-only class weights, and verify row-to-cache alignment. | `train_features.f32`, `val_features.f32`, normalizer, weights, cache index. |
| P5 — Package and hand off | Verify all artifact hashes and shapes; produce local trainer configuration and a concise preparation report. | `training_package/` manifest, gate ledger, final report, training-ready handoff. |

Any changed source file, label, dependency, transformation setting, split rule, or code snapshot starts a new attempt. Never overwrite a completed corpus or split. The test manifest and all frozen hashes remain immutable.

## 7. Local resource profile

Run preparation locally on four CPU cores with bounded memory. Use at most four worker processes for independent file decode/resampling; use smaller batches for feature generation and write arrays incrementally. Estimate cache sizes from the P1 inventory before P2 and stop before writing if available disk space is insufficient. Keep intermediate arrays out of RAM by using memory-mapped outputs.

Use Windows `AboveNormal` process priority and, where practical, affinity to four logical CPUs. Do not use `High` or `Realtime` priority. Set a configurable memory ceiling from available RAM and ensure workers respect it. The preparation pipeline is CPU-based; it does not require a GPU. Leave the GPU available for later model training, with CPU fallback if unavailable. Record the CPU model, available RAM, process settings, Python/library versions, and elapsed time in the local run report.

## 8. Blocking gates

Preparation may be reported `PASS` only when all applicable gates pass:

- Every admitted audio file has a stable ID, SHA-256, readable header, resolved source identity, and registered binary label.
- Every decoded file exactly matches the reviewed V6.0 source allowlist tuple and hash; an empty, missing, stale, or mismatched allowlist causes preflight to stop before decoding.
- The quarantine manifest is preserved with one source-relative path, SHA-256, and reason per excluded file; quarantine entries are absent from all candidate, corpus, split, and cache manifests.
- No admitted file descends from an excluded V6.0 source; unresolved lineage and usage status are quarantined.
- All admitted WAV subtypes decode under the pinned decoder; no unsupported or silently reinterpreted encoding remains.
- Standardized audio is finite float32 at 16 kHz mono; the channel, resampler, and amplitude policies match the plan.
- No exact-silent or near-silent retained positive remains; all cleaning/exclusion reasons are recorded.
- Exact duplicate standardized windows and source groups do not cross splits.
- Split manifests reproduce byte-for-byte from the frozen seed, code, inputs, and contract; every label maps to the owner's register.
- Normalization and class weights use training rows only; feature shapes are exactly `(N, 1, 64, 28)` and match manifest order.
- Test audio was not decoded or feature-cached during preparation.
- The training package is self-contained except for the sealed test material and raw sources, and the trainer preflight accepts its hashes, tensor shapes, and label counts.

Use gate states `PASS`, `FAIL`, `NOT_RUN`, and `NOT_IMPLEMENTED`. A failed gate ends the attempt with a stop record. Do not relax a gate or change membership within the same attempt.

## 9. Storage, privacy, and authorization boundary

Keep this proposal and non-sensitive code/configuration in the project catalog. Keep all local path mappings, private recordings, source audio, derived audio, feature arrays, local reports containing machine paths, and training checkpoints under ignored `local/` or registered `storage/` locations. Never commit audio, caches, labels that expose private recording details, credentials, or machine-specific paths.

This plan prepares data only. It does not authorize CNN training, selection or activation of a threshold, runtime updates, test/OOD scoring, or release. Those stages require their own recorded V6.0 decisions after the training-ready package passes P0-P5.
