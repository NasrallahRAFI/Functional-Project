# CNN V6.0 local live monitor

This is the V6-specific frontend. It uses the selected Drive checkpoint and does not read the local V6 training package or any training data. `Functional Project\live` resolves to this V6 frontend.

## Start on Windows

Run `Functional Project\start_detector.bat` from the project folder, or launch `run_v60_local.bat` from this directory. On first run, the launcher creates the isolated ignored environment at `local\environments\study-v6-0` and installs `requirements.txt`. It then opens `http://127.0.0.1:8770`.

The monitor requires the downloaded checkpoint and its run record under `local\study-v6-0\drive-run-cnn_v60_run_20261130T082246Z`. It verifies the checkpoint SHA-256 and run identity at startup. Browser microphone audio is sent in short chunks to the loopback service, held in memory, and discarded; it is not saved or logged.

The monitor builds a three-second rolling audio window and requests a score every 0.496 seconds after warmup. It applies the checkpoint’s 16 kHz, 64-band log-mel frontend, resizes the mel map to 128 time bins, normalizes with checkpoint scalars, and compares probability with the stored 0.571768 threshold. That threshold was selected using clip-level validation predictions; rolling-window behavior and live false-alarm rates have not been validated. The holdout was scored once and is not a live-use guarantee.

This app is an experimental local live monitor. It does not score or ingest the registered local V6 preparation package. No microphone recording is made.
