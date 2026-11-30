# CNN V6.0 Drive model runtime

This record documents the owner-requested local integration of `final_model.pt` from Drive run `cnn_v60_run_20261130T082246Z`. The selected model is D4. The checkpoint is stored outside Git in ignored `local/study-v6-0/drive-run-cnn_v60_run_20261130T082246Z/` and verified against SHA-256 `747c9c22d38d69f8220111c15241a21d391b733fcc6c9cf5e5d37e8b5ac0090c`.

## Keep the two V6 data identities separate

The registered local preparation result remains `corpus-014` / `split-015` / `cnn-v6-007`. The Drive model reports dataset ID `cnn-v60-local-source-001`; it is registered separately as `corpus-015` / `split-016`. The Drive run record reports the sole raw input path as `C:\Users\Nasrallah\Desktop\CNN Project`, but does not contain an allowlist digest, corpus membership digest, or split fingerprint. Those missing identities are recorded as unknown. No project-local raw audio or other source was accessed to fill the gap.

The Drive record reports a five-fold grouped development comparison, an F1-selected out-of-fold probability threshold of `0.5717684480953791`, and a one-time holdout F1 of `0.89256`, false-alarm rate `0.00360`, miss rate `0.18182`, ROC AUC `0.97994`, and balanced BCE `0.34567`. The holdout result is historical run evidence and is not a live-use guarantee. It is not the frozen local `split-015` holdout.

## Runtime contract

The local-only scorer loads the checkpoint with a strict D4 architecture and hash check. It accepts one full WAV at a time, resamples to 16 kHz mono, computes 64-band power mel features (`n_fft=1024`, hop 256), converts to dB relative to the clip maximum, bilinearly resizes to 64 × 128, applies checkpoint scalar normalization, and reports sigmoid probability against the stored threshold. Audio is processed in memory and not saved. No feature cache is created, and the Drive training cache identity is not available in the saved record.

The runtime is experimental and uses a separate V6 page. It does not change the V3/V4 detector contracts, load the local V6 training package, access test/OOD audio, or package the checkpoint for distribution. The only integration authorization is the user's explicit request in this task.

## Registry records

- `registry/sources/cnn-v60-drive-source-r001.json`
- `registry/corpora/corpus-015.json`
- `registry/splits/split-016.json`
- `registry/runs/cnn_v60_run_20261130T082246Z.json`
- `registry/releases/v6-drive-d4-local-experimental.json`
- `registry/runtime-selections/study-v6-drive-d4-local.json`

No cache identity is registered because this runtime computes features for the selected clip in memory and the Drive training cache key is absent from the saved run record.
