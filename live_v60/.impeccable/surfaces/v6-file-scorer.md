---
version: 1
slug: "v6-file-scorer"
primary_target: "index.html"
related_targets: ["styles.css", "app.js"]
---

Scope: Local browser live microphone monitor using CNN V6.0 D4 from run `cnn_v60_run_20261130T082246Z`. Show a waveform, a recent three-second frequency display, current status, model identity, clip-level threshold, and evaluation limits. No training-data ingestion or audio recording.
Audience and task: The project owner starts local monitoring and watches nearby audio scores while understanding that the live interpretation is experimental.
Proof: SHA-256-verified checkpoint and matching run record under ignored local storage. The model uses 16 kHz mono audio, 64 mel bands, 128 time bins, and scalar log-mel normalization.
Constraints: Local loopback service only. Microphone audio is processed in memory, never saved or logged. The backend scores rolling three-second windows at a 0.496-second cadence after warmup. The clip-level threshold has not been calibrated for rolling live windows; the holdout was scored once and is not a live-use guarantee. No raw training data access.
Direction: Restore the current monitor's pale blue-gray surface, blue signal accent, compact telemetry labels, full-width monitor panel, waveform and frequency display beside the live result, and familiar start/stop controls. Keep the interface calm and readable at desktop and mobile widths.
Memorable moment: The first complete rolling window resolves into a clear provisional label without interrupting the live signal display.
Unresolved: None.
