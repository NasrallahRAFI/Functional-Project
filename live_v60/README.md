# CNN V6.0 local clip scorer

This is the V6-specific frontend. It does not modify the V3 compatibility frontend or read training data. The only model inputs are WAV clips selected by the operator in the browser.

## Start on Windows

Run `Functional Project\start_detector.bat` from the project folder, or launch `run_v60_local.bat` from this directory. On first run, the launcher creates the isolated ignored environment at `local\environments\study-v6-0` and installs `requirements.txt`. It then opens `http://127.0.0.1:8770`.

The scorer requires the downloaded checkpoint and its run record under `local\study-v6-0\drive-run-cnn_v60_run_20261130T082246Z`. It verifies the checkpoint SHA-256 and run identity at startup. Uploaded audio is held in memory only and is not written to disk.

The UI scores one complete WAV clip at a time. It applies the checkpoint’s 16 kHz, 64-band log-mel frontend, stretches the mel map to 128 time bins, normalizes with the checkpoint scalars, and compares the output probability with the stored 0.571768 threshold. The recorded holdout metrics are shown as training-run evidence; they are not a live-use guarantee.

This app is an experimental local scoring interface. It does not perform live microphone monitoring and does not score or ingest the registered local V6 preparation package.
