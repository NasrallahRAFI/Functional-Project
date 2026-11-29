# CNN Study V6.0

**Status:** Attempt `v6-0-a007` passed P0-P5. The local training-ready package is `cnn-v6-007` (corpus-014/split-015). Training, threshold selection, runtime activation, test/OOD scoring, owner-ambient evaluation, and release remain unauthorized and not run.

## Authority and boundaries

- Data preparation authority: `repository/docs/proposals/CNN_V6_0_DATA_PREPARATION_PLAN.md`.
- Source decision: `repository/docs/V6_0_DECISIONS.md`, decision V6.0-001.
- Workspace branch: `study-v6.0`.
- Local paths, source audio, derived waveforms, and run evidence stay in ignored `local/study-v6-0/`.
- Only exact file tuples in the V6.0 source allowlist may be decoded.
- Al-Emadi, ITU ARIS, and Svanström remain excluded. Wang remains OOD-only unless separately authorized.
- Training, threshold selection, runtime activation, test/OOD scoring, and release are outside scope.

## Preparation state

The only raw input root is `C:\Users\Nasrallah\Desktop\CNN Project`, resolved by ignored local configuration. No raw audio from project-local storage, the NEAPTIDE archive, or any other location may be read, decoded, hashed, copied, or ingested. Source/license/checksum records may be consulted as text metadata only. The runner enforces the exact Desktop path and rejects additional raw-source roots. V6.0-S003 attributes 245 Desktop WAVs to NEAPTIDE based on a complete filename/model/manoeuvre/repetition matrix plus matching format and durations; it records the CC BY-NC 4.0 noncommercial coursework condition and no byte-exact archive comparison. Attempt `v6-0-a007` revalidated the Desktop snapshot, decoded only exact allowlist entries from that root, and passed P0-P5. Attempts a001-a006 remain recorded failed/superseded history. The test manifest is frozen separately; its audio was not opened after split freeze and it has no feature cache. Training and evaluation remain unauthorized.
