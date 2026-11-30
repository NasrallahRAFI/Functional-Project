---
version: 1
slug: "v6-file-scorer"
primary_target: "index.html"
related_targets: ["styles.css", "app.js"]
---

Scope: Local browser live microphone monitor restoring the V5.1 interface and capture behavior, using CNN V6.0 D4 from run `cnn_v60_run_20261130T082246Z`. Show a waveform, a recent three-second frequency display, current status, model identity, per-window raw logit and equivalent clip-level threshold, and evaluation limits. Optional recordings and score logs are local-only diagnostics and are never training inputs.
Audience and task: The project owner starts local monitoring and watches nearby audio scores while understanding that the live interpretation is experimental.
Proof: SHA-256-verified checkpoint and matching run record under ignored local storage. The model uses 16 kHz mono audio, 64 mel bands, 128 time bins, and scalar log-mel normalization.
Constraints: Local loopback service only. The backend scores independent 0.496-second windows and updates at that cadence. A -80 dBFS RMS gate marks quiet windows as unscored. The clip-level threshold has not been calibrated for short live windows; threshold crossings are provisional candidates. The holdout was scored once and is not a live-use guarantee. No raw training data access.
Direction: Restore the current monitor's pale blue-gray surface, blue signal accent, compact telemetry labels, full-width monitor panel, waveform and frequency display beside the live result, and familiar start/stop controls. Keep the interface calm and readable at desktop and mobile widths.
Memorable moment: The first 0.496-second window resolves into a provisional per-window status while the live signal display continues.
Unresolved: None.
