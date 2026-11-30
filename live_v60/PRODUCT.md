# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

The project owner monitoring nearby sound locally and reviewers inspecting the selected CNN V6.0 model state.

## Product Purpose

Provide a local browser microphone monitor that displays a live waveform, a recent frequency view, and rolling CNN V6.0 drone scores.

## Positioning

The interface processes live microphone audio on the same computer using a verified Drive-trained checkpoint and run record. Audio remains in memory and is discarded.

## Operating Context

The operator starts the Windows launcher, allows browser microphone access, and watches the local monitor. It scores each fresh 0.496-second microphone window at the same cadence. The three-second spectrogram is visualization only. Inference runs on CPU by default.

## Capabilities and Constraints

- Captures mono microphone audio in the browser and sends short float32 chunks only to the local loopback service.
- Scores each fresh 0.496-second microphone window; the three-second frequency view is visualization only.
- The waveform and frequency display are visualization aids; the frequency display is separate from model input.
- Audio is processed locally in memory. It is saved only after the operator explicitly starts local recording in Session tools; ambient score logs contain scores and metadata, never audio.
- Optional monitor recordings and score logs live outside Git under the ignored local monitor-recordings folder. They are not part of the V6 source allowlist or training pipeline.
- Uses run `cnn_v60_run_20261130T082246Z`, winner D4, feature shape 64 × 128, and stored threshold 0.5717684480953791.
- The probability threshold was selected on clip-level validation predictions; applying it to short live windows is experimental and has no established live false-alarm performance. A threshold crossing is a candidate, not a confirmed drone detection.
- Windows below -80 dBFS RMS are reported as quiet and are not scored by the CNN.
- The reported holdout was scored once in the training run and is not a live-use guarantee.
- The interface does not use or ingest the separate local V6 preparation package.

## Evidence on Hand

- Drive run record downloaded to ignored local storage and bound to checkpoint SHA-256 `747c9c22d38d69f8220111c15241a21d391b733fcc6c9cf5e5d37e8b5ac0090c`.
- Run record reports holdout F1 0.8926, false-alarm rate 0.00360, miss rate 0.1818, and ROC AUC 0.9799.

## Product Principles

- Keep model identity and inference threshold visible.
- Keep microphone audio on the local machine and do not retain it.
- Make capture, warmup, inference, error, and stopped states clear.
- State the limits of clip-selected evidence wherever live scores are shown.
