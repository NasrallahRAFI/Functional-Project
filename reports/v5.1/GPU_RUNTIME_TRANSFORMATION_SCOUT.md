# V5.1 CPU-to-GPU Runtime Transformation Scout

**Date:** 2026-11-29  
**Scope:** Read-only scout for moving V5.1 training, validation scoring, and the authorized optimization schedule from CPU execution to deterministic CUDA execution. No source, plan, run identity, or Drive artifact was modified during this scout.

## Executive assessment

The current implementation is explicitly CPU-only. A GPU port is feasible without changing the model, float32 precision, batch size, sampling, augmentation, epoch definition, stopping rule, or selection rule. It is a runtime and protocol change that must be bound to a new package manifest and a separate GPU run root. The existing CPU run and its experimental BASIC C0/A0 frontend candidate remain historical CPU results and must not be resumed or overwritten as GPU runs.

The existing V5.1 plan fixes float32, one Torch thread, deterministic algorithms, 64-row batches, 12,406 weighted draws per full epoch, and its training/validation selection rules. The cited GPU expert recommendations preserve these scientific settings. FULL optimization has not run; BASIC C0/A0 has completed on CPU. Local status at scouting time was `study-v5-1` tracking `origin/study-v5-1`; unrelated UI files were already modified and must be preserved.

## Evidence reviewed

- Project index and V5.1 study authority: `START_HERE.md`, `repository/docs/PROJECT.md`, `workspaces/study-v5-1/STUDY.md`.
- Preparation authority and frozen handoff: `workspaces/study-v5-1/docs/v5.1/DATA_PREPARATION_CNN_V5_1_FINAL.md` and the P7/P5 results recorded there.
- Training authority: `CNN_V5_1_TRAINING_OPTIMIZATION.md` and latest Colab operational plan `CNN_V5_1_TRAINING_OPTIMIZATION_COLAB.md`.
- Local notebook, `src/dronedet/cnn_v51/runner.py`, `trainer.py`, and `training_config.py`.
- Private Drive `CNN_V5_1_TRAIN`: package parts/manifest, `runs`, `reports`, notebook, T4 smoke, environment, and run folders; plus the `CNN_V5_1_P5` folder structure. Drive folders were listed only; files were not changed.

The frozen training inputs remain corpus-007/split-008, membership SHA-256 `81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa`, preparation plan `a9b0f30d7ea3c93a780fe97cbd1dc0a8a2d510439d61e75a0b11b28d540ddfbf`, contract `b4626fbff73437418e4a3185ffb1a6d2460cc23e6b1aa9bf5e868a77ac7568a4`.

## Code and protocol delta

| Area | Current observed behavior | GPU transformation needed |
|---|---|---|
| Notebook bootstrap | CPU runtime asserted; imports Torch before any CUDA determinism environment setup | Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before any Torch import; require CUDA device and record GPU name/CUDA runtime. |
| `runner.py` | `model` stays on CPU; optimizer follows CPU model; validation directly calls `model(features)`; records CPU only | Select device; set cuDNN deterministic flags and seed; move model before optimizer construction; move validation features only; keep labels/results on CPU. Record device metadata in `env.json`. |
| `trainer.py` | `fit` forces deterministic mode but training and evaluation explicitly move tensors to CPU | Add device as an explicit parameter; transfer features and labels per batch; evaluate on device; return detached CPU arrays for metrics. Preserve float32 and current batch order. |
| Checkpoint/resume | Model checkpoint tensors are copied to CPU; `torch.load(..., map_location='cpu')`; only CPU Torch RNG state is saved/restored | CPU checkpoint storage can remain. Save and restore CUDA RNG state as well for exact same-GPU resume. Ensure model/optimizer states are valid after load onto the selected device. |
| Run isolation | Notebook uses `MyDrive/CNN_V5_1_TRAIN`; existing CPU runs and `COMPLETE.json` live there | Use a new, clearly named private `DRIVE_ROOT` for GPU runs so reservation, completion, and resume checks cannot collide with CPU evidence. Preserve existing folder and candidate. |
| Environment and evidence | `env.json` captures CPU, software versions; T3/T4 records characterize CPU runtime | Capture CUDA availability, GPU model/name, CUDA and cuDNN versions, deterministic settings, and package manifest. Repeat T3 preflight and T4 smoke on GPU. |
| Package integrity | package manifest pins exact files/code | Re-stage only approved files under the authorized train/validation boundary; create a new manifest for changed code. Do not alter or recompute frozen data hashes. |

## Risks and checks

1. **Deterministic kernels:** Configure CUBLAS before Torch import. `torch.use_deterministic_algorithms(True)` may reject unsupported CUDA kernels. Test the exact forward/backward path in T4. If adaptive average-pooling backward fails, use an equivalent deterministic implementation only if parity is demonstrated; otherwise explicitly choose `warn_only=True` and document the reduced guarantee before training. Do not silently relax determinism.
2. **Resume determinism:** CPU Torch RNG is currently checkpointed, but CUDA RNG is not. A CUDA resume needs `torch.cuda.get_rng_state_all()` persisted and restored before further stochastic operations. Compare resumed and uninterrupted smoke checkpoint hashes on the same GPU model.
3. **Hardware identity:** All configs and seeds in one GPU schedule must use the same GPU model. Record the model in each run. A different GPU model is a separate runtime identity and should not be mixed into the same selection cohort.
4. **No numerical-dynamics changes:** Do not add AMP/fp16, increase batch size, alter draw count, sampler, augmentation, optimizer, training schedule, or selection thresholds as part of this port.
5. **Throughput:** GPU acceleration may expose CPU-side feature materialization/augmentation as the bottleneck. Begin with conservative batch transfer. Consider `pin_memory` and `non_blocking=True` only after measuring; any prefetch/background worker change needs determinism and order verification. Keep `torch.set_num_threads(1)` unless a separately justified protocol change is approved.
6. **Validation parity:** Validation labels and metric calculation remain CPU-side. Confirm validation prediction ordering and values are aligned with existing CSV IDs; expect small floating-point differences across devices, so exact CPU/GPU metric equality is not a required gate unless the plan is amended to define a tolerance.

## Recommended transformation sequence

1. Record a written GPU-runtime amendment to the training operational plan, including the chosen GPU runtime/model requirement, new private Drive root, deterministic behavior if an unsupported op appears, and permitted numerical tolerance. Do not change frozen preparation identities.
2. Update notebook bootstrap so environment variables are set before Torch import; add CUDA preflight and GPU/CUDA/cuDNN environment capture.
3. Add device-aware behavior to runner/trainer and CUDA RNG checkpoint/resume while preserving CPU checkpoint portability and current scientific settings.
4. Build a new package snapshot and manifest. Keep prior CPU package, run IDs, and Drive records immutable.
5. Run GPU T3 preflight, then T4 twice and interrupt/resume test on the selected GPU. Record `seconds_per_epoch`, GPU utilization if available, and host CPU/RAM observations. Compare with the CPU smoke baseline.
6. If T3/T4 pass, authorize/execute C0 alone as the GPU baseline; report its result separately from the CPU C0. Confirm the runtime budget before starting the FULL schedule, consistent with the plan's T4b budget gate.
7. Only after the GPU C0 baseline and applicable budget decision, run the frozen FULL grid. Do not mix CPU and GPU runs in one selection calculation.

## Drive observations

The private `CNN_V5_1_TRAIN` Drive root currently contains `package/`, `runs/`, and `reports/`. Its package directory contains a multipart package archive and parts manifest. The runs directory contains `_t4_smokes`, `cnn-v51-006-c0-s42`, `cnn-v51-006-d4-s42`, and `cnn-v51-006-wide-s42`; the reports directory contains the current notebook, CPU preflight environment, CPU T4 smoke record, completed-runs and selection summaries, training report, and frontend candidate/threshold artifacts. These are existing CPU evidence and should remain untouched. The separate `CNN_V5_1_P5` folder has preparation notebook, sources, outputs, P4, and frozen subfolders; it is preparation evidence, not a GPU run destination.

## Scout conclusion

Proceeding requires a GPU-specific plan amendment and code/notebook/package changes, followed by fresh GPU T3/T4 gates. The user's requested target is compatible with the existing train/validation-only scope and frozen dataset, but existing approvals explicitly describe CPU execution. This report does not treat that CPU-only approval as authorization to launch GPU training or the FULL schedule. No training, optimization, validation scoring, test/OOD access, or Drive writes were performed by this scout.
