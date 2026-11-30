---
version: 1
slug: "v6-file-scorer"
primary_target: "index.html"
related_targets: ["styles.css", "app.js"]
---

Scope: Local browser tool for one complete WAV clip per request. The selected artifact is CNN V6.0 D4 from run `cnn_v60_run_20261130T082246Z`. Show its 0.571768 probability threshold, checkpoint identity, and the reported holdout figures with clear evaluation limits. No live microphone mode or training-data ingestion.
Audience and task: The project owner selects a WAV file and reads a probability and threshold-based label.
Proof: SHA-256-verified checkpoint and matching run record stored under ignored local storage. The checkpoint uses 16 kHz mono audio, 64 mel bands, 128 time bins, and scalar log-mel normalization.
Constraints: WAV only, maximum 50 MB, local service bound to loopback, audio held in memory only, no remote requests, no clip retention, no raw training data access. The training holdout was already scored once and cannot be presented as a live-use guarantee.
Direction: Brand surface in the required Designs of Desire studio lane. Operate mode, local acoustic research context, mineral-green ink and open editorial spacing. Make score, threshold, local processing, and provenance easy to scan.
Memorable moment: A selected clip resolves into one clear label against the same visible score threshold used by the model.
Unresolved: None.
