# CNN V6.0 local live monitor

This is the V6-specific frontend. The interface and live capture controls are restored from the V5.1 monitor; its active model is the selected V6.0 Drive checkpoint. It does not read the local V6 training package or any training data. `Functional Project\live` resolves to this V6 frontend.

## Start on Windows

Run `Functional Project\start_detector.bat` from the project folder, or launch `run_v60_local.bat` from this directory. On first run, the launcher creates the isolated ignored environment at `local\environments\study-v6-0` and installs `requirements.txt`. It then opens `http://127.0.0.1:8770`.

The monitor requires the downloaded checkpoint and its run record under `local\study-v6-0\drive-run-cnn_v60_run_20261130T082246Z`. It verifies the checkpoint SHA-256 and run identity at startup. Browser microphone audio is sent in short chunks to the loopback service and scored in independent 0.496-second windows. A three-second spectrogram is visualization only. Audio is held in memory and discarded unless you explicitly start a local recording in Session tools.

The monitor applies the checkpoint’s 16 kHz, 64-band log-mel frontend, resizes the mel map to 128 time bins, and normalizes with checkpoint scalars. The stored 0.571768 probability threshold is converted to its equivalent raw-logit threshold for the familiar V5.1 score display. The threshold was selected using clip-level validation predictions; short live-window behavior and live false-alarm rates have not been validated. Threshold crossings are provisional candidates, not confirmed drone detections. The holdout was scored once and is not a live-use guarantee. Windows below -80 dBFS RMS are marked quiet and not scored.

Optional recordings and score traces stay under the ignored `local\study-v6-0\monitor-recordings` directory. They are not part of the training source allowlist and must not be ingested as V6 training data. The monitor does not score or ingest the registered local V6 preparation package.
