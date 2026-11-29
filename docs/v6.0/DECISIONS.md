# V6.0 study decisions

## V6.0-S001 — Apply the catalog source boundary

**Date:** 2026-11-29
**Decision:** Carry catalog decision V6.0-001 into this study. Al-Emadi (`al-emadi-r001`), ITU ARIS (`itu-aris-r001`), and retired Svanström (`thesis-r001`) are excluded. Wang (`wang-r001`) remains OOD-only under its existing source registration and is not admitted to this preparation attempt.

**Scope:** This decision does not change any historical corpus, split, evaluation, or hash. A new owner decision is required to change source scope.

## V6.0-S002 — Use a closed file allowlist

**Date:** 2026-11-29
**Decision:** Bind the owner-curated `CNN Project` snapshot as `cnn-project-r001` for inventory and provenance resolution. Admit only per-file entries in the reviewed V6.0 allowlist. Files traced exactly to registered MUSAN source assets may be considered within scope after license and label checks. Retired, OOD-only, and unresolved files remain quarantined. The manual folder label is recorded as the owner-curated label; no audio-derived process may change it.

**Scope:** This decision does not authorize CNN training, threshold selection, runtime activation, test/OOD scoring, or release. The allowlist is an exact-file gate, not a directory-wide admission.


## V6.0-S003 — Attribute Desktop NEAPTIDE copies

**Date:** 2026-11-29
**Decision:** Attribute 245 exact Desktop file path/hash tuples to NEAPTIDE for lineage and license tracking. Their complete five-configuration × seven-manoeuvre × seven-number matrix, PCM32 mono headers, and 2-second/10-second lengths match the official dataset description. This is a high-confidence metadata fingerprint, not a byte-exact source-archive comparison.

**Usage:** Record CC BY-NC 4.0. Use only for local noncommercial coursework with attribution; do not redistribute raw audio. No NEAPTIDE source audio was accessed. The only raw input is still `C:\\Users\\Nasrallah\\Desktop\\CNN Project`; the NEAPTIDE registration is metadata only.

**Scope:** Admit only those exact Desktop tuples in a new allowlist snapshot. Group by drone/propeller configuration. Keep the 28 `mountain_run_chunk` files, four other positive files, Svanström matches, and Wang matches quarantined. This does not authorize training or evaluation.
