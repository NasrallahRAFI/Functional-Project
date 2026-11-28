# CNN V5.1 Training Progress Report

Date: 2026-11-28 (Africa/Casablanca)

Plan: `docs/v5.1/CNN_V5_1_TRAINING_OPTIMIZATION_COLAB.md`  
Plan SHA-256: `08db1b25f034baf91c8d0382735d507a995c4ffe56b1c9adf59712a58c095e93`  
Frozen identity: corpus-007 / split-008  
Membership SHA-256: `81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa`

## Phase status

| Phase | State | Evidence |
|---|---|---|
| T0 | PASS | Plan copied and hashed in `STUDY.md`; run IDs and schema recorded. |
| T1 | PASS | Model, config loader, trainer, keyed data loader, runner and tests. Model and selection unit checks: 12 passed. |
| T2 | PASS | Allow-listed package staged locally; 15 manifest entries, all source and staged-byte hashes verified. Code snapshot is pinned to commit `116b92f713a29e6af1d5c9b365f01da281c0777a`; nine private Drive chunks were replaced from these staged parts and their sizes match the local parts manifest. Per-part and archive hashes still require Colab reassembly verification. |
| T3 | FAIL (first attempt) | Colab Step 3 rejected extra files under `package/code`; Step 2 had extracted `code.zip` inside the integrity-checked package. The notebook now removes that stale extraction and unpacks source to `/content/work/code`. Rerun Steps 2–3 to close T3. |
| T4 local | PASS | Repeat and resume smokes described below; A0/D4/WIDE timings measured on the local Windows CPU. |
| T4 Colab | NOT_RUN | Requires a Colab CPU runtime. |
| T5–T8 | NOT_RUN | No full run or candidate selection has started. |

## Staged package

The private Drive folder is [CNN_V5_1_TRAIN](https://drive.google.com/drive/folders/1H2p0DUVM7URLvWg4fW7WwmUv_C-27l2b). The `package/` subfolder contains nine transport chunks and `parts_manifest.json` (SHA-256 `d7c071eed535ce2a25ad50c7e71ab31bf4f8de037074384f077fa93a7bcf24c1`). Drive lists every item as `shared: false` and `source_visibility_status: not_shared`; uploaded part sizes match the local manifest, and Colab must verify content hashes after reassembly. The notebook pins the transport manifest, runs the fixed T4 repeat/resume/timing suite before training, and requires matching T3 and T4 records before launching a training path. Its `BASIC` option (default) trains C0/A0 only; `FULL` follows the frozen Stage 1, conditional COMB and Stage 2 rules and resumes incomplete runs after a disconnect. Either path exports a frontend candidate bundle with its checkpoint, P5 normalizer, frontend configuration, inference helper, and a provisional validation-F1 raw-logit threshold; a Colab download prompt saves it locally. Runtime activation remains separate. The runnable notebook is [train_cnn_v51_colab.ipynb](../../notebooks/train_cnn_v51_colab.ipynb).

The current package archive SHA-256 is `a1b049eba33aec3f3106301db2cec43196d5166b2a948a6d7b3988ee124f6927`; size is 225,221,396 bytes. The package manifest SHA-256 is `b97c70422070c9082aec8b6dea392a53b2fcb595330dd06b6dbe74c5b92323a0`. It records 14 allowed data and preparation files plus `code.zip`. The archive contains no forbidden file paths. The Drive folder is private; the original `CNN_V5_1_P5` folder was not touched.

Provenance resolution: the P5 summary supplies cache and normalizer hashes plus the exact train/validation CSV hashes. Its index rows bind each cached clip to its sample hash. The frozen split registry supplies the registered CSV paths, and P4's PASS summary supplies the fitted weight and reference hashes and their attempt paths. P7 binds the current plan, contract and membership but does not enumerate training data files. The staging script records these sources explicitly and cross-checks them; it does not glob for inputs or alter frozen files.

## Local T4 smoke evidence

Each smoke used seed 42, 512 weighted draws per epoch, two epochs, and the full deterministic augmentation path. The local environment used CPU only and one Torch thread.

| Architecture | Parameters | Seconds/epoch (local) | Best-checkpoint SHA-256 |
|---|---:|---:|---|
| A0 | 23,585 | 15.998 (repeat 1); 13.883 (repeat 2); 15.302 (resumed) | `e24151e6d146547fd9bd28b466992f84f417720903bde689a968f389aa44b142` |
| D4 | 60,641 | 14.034 | `943311b0cba01faa4cc405d9b969438d83360414e74c6604a18945cf7f031011` |
| WIDE | 93,249 | 18.860 | `8989e65fcde24fda81b559f8305b9fdc691506607293a34e837cd0b96c62cecc` |

The two independent A0 runs had identical best-checkpoint hashes and matching validation metrics. A third A0 run was intentionally interrupted after epoch 1, then resumed from `last.pt`; its final best checkpoint hash and metrics matched the uninterrupted run. Loaded final model, optimizer, scheduler, Torch RNG state and history were equal to the uninterrupted checkpoint payload. PyTorch's container bytes for the two `last.pt` files differed even though their loaded state was equal; best-checkpoint serialization is stable and byte-identical.

The A0, D4 and WIDE parameter counts matched their fixed values. The data loader verified 12,406 train IDs and 2,443 validation IDs across manifests and cache indexes, P4 weights aligned in ascending clip-ID order, `.65/.35` class weight totals, finite `(1,64,28)` tensors, and repeatable keyed augmentation output. These local checks do not substitute for Colab's post-copy checks.

## Gate ledger

| Gate | State | Evidence / outstanding work |
|---|---|---|
| TR-I1 | FAIL (first Colab preflight) | `_verify_package` found unrecorded extracted code under `package/code`. The staged archive itself reassembled in the prior cells; rerun package verification after the corrected sibling extraction. |
| TR-I2 | NOT_RUN | The preflight stopped at `_verify_package` before the Colab work-directory forbidden-path scan. |
| TR-M1 | PASS local | Train/validation manifests match P5 cache indexes; P4 IDs/weights match train rows; normalizer is P5 train-fitted. Colab repeat remains pending. |
| TR-W | PASS local | Nonnegative P4 weights; class sums 0.6500000016 and 0.3500000001. |
| TR-N1 | PASS | All three architectures assert exact parameter counts; 8 unit tests passed. |
| TR-A | PASS local | Fixed-key full-augmentation batches repeat exactly, are finite, and have the required tensor shape. |
| TR-D | PASS local | Repeated A0 best checkpoint hashes match; resumed best checkpoint equals uninterrupted output and loaded last-state components compare equal. Colab smoke remains pending. |
| TR-R | PASS for smoke runs only | Each completed smoke has finite metrics, `COMPLETE.json`, and restored best checkpoint. No full run exists yet. |
| TR-S | NOT_RUN | Frozen selection rule awaits completed full runs. |
| TR-F | NOT_RUN | No selected checkpoint exists. |
| TR-T | PASS to date | No test/OOD inputs were accessed; threshold stage remains NOT_RUN. |

Next required action is to refresh the Colab notebook from Drive, rerun Step 2 so it removes the stale `package/code` folder and extracts to `/content/work/code`, then rerun Step 3. T3 must pass before T4 or any full training run starts.
