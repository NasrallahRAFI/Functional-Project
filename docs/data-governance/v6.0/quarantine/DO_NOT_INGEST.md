# V6.0 quarantine — do not ingest

This is a do-not-ingest register for V6.0. The originals remain in place under their registered source roots. This directory stores audit metadata only; it is not a destination for copying or moving source payloads.

Every row in `quarantine_manifest.csv` is denied from V6.0 ingestion. The source-relative path and SHA-256 identify the exact file; `reason_code` and `reason` explain the exclusion. Current reason codes are:

- `V6.0-001_OWNER_EXCLUDED`: Al-Emadi and ITU ARIS are explicitly excluded from all V6.0 use by owner decision V6.0-001.
- `PROJECT_RETIRED`: Svanström Drone Detection (`thesis-r001`) is retired from future project use and remains excluded from V6.0.

Do not decode, transform, window, cache, split, or train on these files. Inventory/hash and provenance review are permitted. A quarantined file can only be reconsidered through a new recorded owner decision, immutable source registration, and a new reviewed allowlist snapshot. Historical artifacts using these sources remain unchanged.
