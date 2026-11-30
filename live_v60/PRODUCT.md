# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The project owner or reviewer who wants to inspect a complete WAV clip using the selected CNN V6.0 checkpoint.

## Product Purpose

Provide a local browser interface for submitting one WAV clip and viewing the CNN V6.0 score and threshold-based label.

## Positioning

The interface runs as a local service and verifies a specific Drive-trained checkpoint and run record before accepting audio.

## Operating Context

The operator starts the Windows launcher, opens the local page, selects a WAV clip, and reads the resulting probability and label. Inference runs on CPU by default.

## Capabilities and Constraints

- Accepts WAV files up to 50 MB and scores one complete clip at a time.
- Audio is decoded and scored in memory; it is not saved to a project data folder.
- Uses run `cnn_v60_run_20261130T082246Z`, winner D4, feature shape 64 × 128, and stored threshold 0.5717684480953791.
- This is an experimental clip-scoring interface. The reported holdout result was scored once in the training run and is not a live-use guarantee.
- The interface does not use the separate local V6 preparation package and does not ingest raw training data.

## Evidence on Hand

- Drive run record downloaded to ignored local storage and bound to checkpoint SHA-256 `747c9c22d38d69f8220111c15241a21d391b733fcc6c9cf5e5d37e8b5ac0090c`.
- Run record reports holdout F1 0.8926, false-alarm rate 0.00360, miss rate 0.1818, and ROC AUC 0.9799.

## Product Principles

- Keep model identity and inference threshold visible.
- Keep selected audio on the local machine.
- State the limits of the recorded evaluation wherever scores are shown.
