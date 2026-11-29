# V6.0 quarantine — do not ingest

This is a do-not-ingest register for V6.0. The originals remain in place under their registered source roots. This directory stores audit metadata only; it is not a destination for copying or moving source payloads.

Every row in `quarantine_manifest.csv` is denied from V6.0 ingestion. The source-relative path and SHA-256 identify the exact file; `reason_code` and `reason` explain the exclusion. Current reason codes are:

- `V6.0-001_OWNER_EXCLUDED`: Al-Emadi and ITU ARIS are explicitly excluded from all V6.0 use by owner decision V6.0-001.
- `PROJECT_RETIRED`: Svanström Drone Detection (`thesis-r001`) is retired from future project use and remains excluded from V6.0.
- `V6.0-001_RETIRED_SVANSTROM`: an owner-snapshot file has an exact SHA-256 match to `thesis-r001`.
- `WANG_OOD_ONLY`: an owner-snapshot file exactly matches the Wang drone-signatures inventory; Wang remains OOD-only without a V6.0 training admission decision.
- `UNRESOLVED_LINEAGE`: a positive owner-snapshot file has no resolved source identity and remains denied.
- `UNRESOLVED_USAGE_STATUS`: a MUSAN excerpt is identified, but its applicable source license record is absent.
- `NON_AUDIO_DOCUMENT`: source documentation is retained for review and is not a model input.

Do not decode, transform, window, cache, split, or train on these files. Inventory/hash and provenance review are permitted. A quarantined file can only be reconsidered through a new recorded owner decision, immutable source registration, and a new reviewed allowlist snapshot. Historical artifacts using these sources remain unchanged.
