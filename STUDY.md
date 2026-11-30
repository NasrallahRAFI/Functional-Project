# CNN Study V6.0

**Status:** Attempt `v6-0-a007` passed P0-P5. The local training-ready package is `cnn-v6-007` (corpus-014/split-015); local training, threshold selection, test/OOD scoring, and owner-ambient evaluation remain not run. A separate owner-authorized Drive run (`cnn_v60_run_20261130T082246Z`) powers the local experimental live monitor in `live_v60/`. It is registered separately as corpus-015/split-016; source membership and split fingerprints are missing, and it is not a reproducible release.

## Authority and boundaries

- Data preparation authority: `repository/docs/proposals/CNN_V6_0_DATA_PREPARATION_PLAN.md`.
- Source decision: `repository/docs/V6_0_DECISIONS.md`, decision V6.0-001.
- Workspace branch: `study-v6.0`.
- Local paths, source audio, derived waveforms, and run evidence stay in ignored `local/study-v6-0/`.
- Only exact file tuples in the V6.0 source allowlist may be decoded.
- Al-Emadi, ITU ARIS, and Svanström remain excluded. Wang remains OOD-only unless separately authorized.
- The Drive D4 checkpoint may be used only by the experimental local scorer/live microphone monitor under the owner authorization recorded in `repository/registry/runtime-selections/study-v6-drive-d4-local.json`. The owner requested restoration of the V5.1 monitor interface with V6.0 inference on 2026-11-30. It scores independent 0.496-second windows; optional recordings and score logs are explicit local diagnostics only and are never training inputs. The clip-level threshold is not validated for short live windows.
- Do not train another model, score the local frozen test/OOD partitions, use live outputs for ambient evaluation/model selection, activate another checkpoint, or distribute/release the Drive artifact without a new recorded authorization.

## Preparation state

The only raw input root for preparation remains `C:\Users\Nasrallah\Desktop\CNN Project`, resolved by ignored local configuration. No raw audio from project-local storage, the NEAPTIDE archive, or any other location may be read, decoded, hashed, copied, or ingested. Source/license/checksum records may be consulted as text metadata only. The runner enforces the exact Desktop path and rejects additional raw-source roots. V6.0-S003 attributes 245 Desktop WAVs to NEAPTIDE based on a complete filename/model/manoeuvre/repetition matrix plus matching format and durations; it records the CC BY-NC 4.0 noncommercial coursework condition and no byte-exact archive comparison. Attempt `v6-0-a007` revalidated the Desktop snapshot, decoded only exact allowlist entries from that root, and passed P0-P5. Attempts a001-a006 remain recorded failed/superseded history. The test manifest is frozen separately; its audio was not opened after split freeze and it has no feature cache. The separate Drive run reports the same allowed root but does not include source membership hashes or a reproducible split fingerprint. Its checkpoint is used only for owner-started local microphone monitoring in `live_v60/`; microphone diagnostics are saved only by an explicit user action, remain outside Git under ignored local storage, and are not training data. The frontend reads no training data.
