# Investigation A: V6 live frontend and inference adapter

Date: 2026-11-30. Scope: hypothesis A only. Baseline: study-v6.0 commit
8294df8, run cnn_v60_run_20261130T082246Z, checkpoint SHA-256
747c9c22d38d69f8220111c15241a21d391b733fcc6c9cf5e5d37e8b5ac0090c.

## Decision

A is **not cleared**. The checked numerical path is internally consistent, but the
live integration has confirmed input-contract weaknesses and an untested acoustic
feedback risk. None of the checks proves which mechanism caused the owner's ambient
false positive. Hypotheses B–E remain open; this report does not inspect corpus audio,
split quality, training correctness, or threshold suitability.

The screenshot shows a real microphone signal at about -36 dB peak, not digital
silence. Its logit 3.233 converts correctly to sigmoid 0.962. This is a neural-network
score, not evidence that the event has a calibrated 96.2% chance of being a drone.
The user's separately reported 99.5% was not captured as a numerical trace here.

No deployed files, model weights, threshold, quiet gate, microphone settings, or
recordings were changed by this investigation. Checks use generated samples only.
No raw source, frozen holdout, OOD audio, private ambient recording, or training cache
was opened. The desktop-only training source boundary remains in force.

## Findings

| ID | Finding | Evidence | Interpretation |
|---|---|---|---|
| A1 | Live duration is not bound to the training input contract | server.py sets LIVE_WINDOW_SECONDS=0.496. The available notebook loads each whole file and resizes its log-mel map to 128 bins without fixing duration. | Confirmed deployment-contract gap. Equal feature shape does not establish equal time scale. The exact historical run's duration distribution and notebook revision are not bound, so the correct replacement duration cannot be inferred from this investigation. |
| A2 | Transport and decision windows disagree | app.js sends 0.5 s chunks. server.py keeps only the last 0.496 s of each full chunk. | Confirmed 4 ms omission per ordinary upload: 192 samples at 48 kHz, 0.8% of captured time. Actual requests arrive about every 0.5 s, despite metadata saying 0.496 s. This alone does not explain a sustained 99% score. |
| A3 | Audio output can feed back into the microphone | Speak labels is checked by default. Speech synthesis speaks scored labels; microphone constraints disable echo cancellation, noise suppression, and auto gain control. The worklet output itself is zeroed. | Confirmed feedback opportunity, unproven acoustic effect. Browser speech can enter the physical microphone through speakers; the browser is not digitally looping raw microphone samples to output. |
| A4 | Quiet audio retains spectral shape above the gate | power_to_db uses ref=np.max before checkpoint normalization. Gain experiment below produces practically identical scores. | Confirmed model-input behavior, consistent with available notebook code. A low level meter does not suppress a score unless window RMS is below -80 dBFS. This is not evidence of corrupt capture. |
| A5 | Exact historical training source is unbound | Current Drive notebook and local notebook copies save ensemble/trial checkpoints. Deployed artifact has single state_dict/config_id/mean/std. Drive revision history contains run-era revisions, but revision text fetch returned unsupported MIME. | Current code cannot be represented as the exact producer of this older artifact. Feature parity below is against available notebook math, not a proof of historical training parity. Model keys load strictly into the runtime model. |
| A6 | Hardware/source selection remains unverified | getUserMedia requests mono with processing disabled; app stores actual track settings. No owner-device capture settings or waveform trace were supplied for this investigation. | Wrong input device, driver processing, clipping, hardware gain, or source-specific interference remain possible. Browser constraints are requests; actual settings need inspection. |

The previous integration work established basic operation, but did not establish
training-to-live temporal compatibility. Restoring the V5.1 interface did not make
its half-second decision policy a validated V6 deployment policy.

## Controlled checks

Scripts are scripts/diagnose_v6_frontend_a.py and scripts/diagnose_v6_capture_a.cjs.
Machine evidence is kept outside Git in the local frontend-diagnosis-a directory.

| Check | Result | Limit |
|---|---|---|
| Checkpoint and run-record identity | Runtime verifies both existing SHA-256 identities; running health reports expected D4 hash. Model is in eval mode. | Identity is not proof of scientific quality. |
| Mono/stereo worklet capture | 10,240 generated samples match the expected stereo average bit for bit; source frame counters remain contiguous; no drops in controlled run. | Does not exercise real audio drivers, browser scheduling or acoustic conditions. |
| Feature parity at 16/44.1/48 kHz | Independent float WAV decode via librosa.load, mel construction, bilinear resize and checkpoint normalization match runtime features exactly for tested synthetic noise; maximum absolute feature/logit difference 0.0. | Same installed library versions and available notebook formula; exact historical environment/source not reproduced. |
| HTTP versus direct model | A 0.5 s generated noise upload gives logit -6.166930676, sigmoid 0.002093274, identical to direct scoring of its last 0.496 s. | Checks bytes-to-score and confirms truncation for a controlled signal, not owner ambient audio. |
| Digital silence | HTTP returns standby/quiet, no score and no drone decision. | A quiet room generally supplies nonzero signal. |
| Score display | Actual render function maps logit 3.233 to displayed 96.2%, and quiet state clears the previous score. | Executed with DOM stubs, not a new real-device browser session. |
| Threshold units | Stored probability 0.5717684481 corresponds to logit 0.2890700400. API compares in probability space; frontend displays corresponding logit. | Arithmetic consistency only; threshold fitness belongs to E. |

Runtime versions: Python 3.12.10, PyTorch 2.15.0+cpu, NumPy 2.5.5,
librosa 0.11.0. The run record reports PyTorch 2.14.1+cu130 on Tesla T4;
CPU/CUDA numerical equivalence has not been measured. Runtime dependency ranges are
not pinned to that historical environment.

## Sensitivity experiments

These are artificial diagnostic signals, not labeled drone/ambient examples and
not an evaluation of false-alarm performance.

| Signal | 0.496 s sigmoid score | 3 s sigmoid score | 10 s sigmoid score |
|---|---:|---:|---:|
| Generated white noise | 0.12362% | 0.004350% | 0.004172% |
| Generated 120 Hz sine | 0.21135% | 0.20140% | 0.16034% |
| Generated 120 Hz harmonic stack | 22.8921% | 16.6397% | 13.7217% |

Longer white-noise examples share the same seeded prefix but include more generated
samples. These results demonstrate duration sensitivity; they do not isolate duration
from sample content or identify a correct window for deployment.

The same generated noise shape scaled by -20, -40, -60 and -79 dB gave logits
-6.1936960, -6.1936955, -6.1936975 and -6.1936970 respectively. The total logit
spread is about 0.0000019. Relative spectral normalization largely removes gain for
this signal above the gate. These scales are gain factors relative to unit-variance
noise, not measured hardware level calibration.

## Next diagnostic actions for A

1. Bind the historical run's exact preprocessing code and clip-duration contract.
   Recover the run-era notebook revision or a recorded source snapshot; do not treat
   the newer ensemble notebook as its producer. Inspect duration metadata, without
   opening protected audio, before choosing live context length.
2. Run a controlled owner-device session with Speak labels off or headphones,
   then on, holding the input device and environment fixed. Compare signal RMS,
   capture settings, drop/reset counters and raw logits. This isolates acoustic
   contamination. No training or threshold tuning is needed.
3. Correct capture/decision cadence with an explicit continuous window builder,
   preserving all samples and recording source ranges for each decision. Do not
   choose window duration by minimizing scores on the owner's environment.
4. Compare the exact same authorized diagnostic waveform offline and through live
   replay, including feature hashes, input sample ranges and logits. Existing
   private recordings were not opened; a new recording requires the owner to start
   it explicitly. Until such a paired check, owner ambient behavior is unresolved.
5. Keep the numeric output described as a model score. Calibrating probability or
   changing thresholds belongs to later analysis, not this frontend diagnosis.

## Evidence locations

- Runtime: live_v60/server.py, app.js, audio-capture-worklet.js, run_v60_local.bat.
- Run identity: registry record cnn_v60_run_20261130T082246Z in project catalog.
- Available Drive notebook: https://drive.google.com/file/d/1MLOeXCofE-cjR_6T3R7Sn1n_mtUq8PXH/view
  (current revision modified 2026-11-30 09:59:28 UTC, after the deployed 08:22:46 run).
- Run-era revision identified in history: 2026-11-30 08:23:03 UTC,
  revision 0B7fX8w5pe6ArSnhheFlhc2xUK1R2RG82clQxOCtQTlExTTFrPQ.
  Its text could not be retrieved by the connector; it is not treated as verified code.

## Reproduction

Run the Python script with the existing V6 environment while its loopback service
is active, providing --output to an ignored local JSON file. It imports the runtime
and checks generated samples only. Run the JavaScript script with Node. No dependency
installation, data download, training or holdout access is performed by either script.
