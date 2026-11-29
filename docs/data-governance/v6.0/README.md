# V6.0 source admission records

This directory is the V6.0 source gate. The source allowlist is intentionally empty, so no source is authorized for V6.0 ingestion yet. A future source must be registered by immutable ID/revision and added as exact per-file path and SHA-256 entries only after review of its snapshot, labels, lineage, usage status, and owner decision.

The V6.0 preflight must fail before decoding when the allowlist is absent, empty, stale, or does not exactly match the source file's registered ID, revision, relative path, and hash. No directory scan or legacy path configuration can grant admission. Any file that is not explicitly allowlisted is denied and recorded in the attempt's quarantine ledger.

The `quarantine/` directory contains a manifest and marker for excluded files. Entries refer to originals in their registered source locations; no original folder or payload was moved or deleted. Paths are relative to the source ID's registered root. The manifest includes the source inventory and documentation files as well as audio payload files so every file in each excluded snapshot is accounted for.

## Current records

- `source_allowlist.csv`: schema only; zero admitted files.
- `quarantine/quarantine_manifest.csv`: per-file SHA-256 and reason for every file currently present under the registered Al-Emadi, ITU ARIS, and retired Svanström source snapshots.
- `quarantine/DO_NOT_INGEST.md`: human-readable quarantine boundary.

The quarantine manifest is a point-in-time record. Recompute and compare it against the registered source inventory before any preparation attempt. Do not overwrite this snapshot; source changes require a new dated quarantine snapshot and a new preparation attempt.
