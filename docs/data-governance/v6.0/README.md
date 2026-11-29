**Raw-source boundary:** The only permitted V6.0 raw-data source is `C:\Users\Nasrallah\Desktop\CNN Project`. Other local project audio is never an input. Registries and checksum/license documents may be consulted as text metadata only. The runner enforces this boundary. Attempt `v6-0-a007` passed P0-P5; the local training package is registered as `cnn-v6-007`.

# V6.0 source admission records

This directory is the V6.0 source gate. The allowlist was empty at plan approval. The current reviewed allowlist has 1,594 exact files from the owner-authorized Desktop snapshot: 1,349 negative files with MUSAN excerpt/license evidence and 245 positive files attributed to NEAPTIDE through a complete model/manoeuvre/repetition, encoding, and duration fingerprint. The NEAPTIDE attribution is metadata-based, not byte-exact; no external audio was accessed. All admitted rows retain owner labels, source lineage, group identity, and license references. NEAPTIDE use is local noncommercial coursework with attribution under CC BY-NC 4.0; do not redistribute the raw audio.

The V6.0 preflight must fail before decoding when the allowlist is absent, stale, or does not exactly match the source file's registered ID, revision, relative path, and hash. No directory scan or legacy path configuration can grant admission. Any file that is not explicitly allowlisted is denied and recorded in the attempt's quarantine ledger.

The `quarantine/` directory contains a manifest and marker for excluded files. Entries refer to originals in their registered source locations; no original folder or payload was moved or deleted. Paths are relative to the source ID's registered root. The manifest includes the source inventory and documentation files as well as audio payload files so every file in each excluded snapshot is accounted for.

## Current records

- `source_allowlist.csv`: 1,594 exact admitted owner-snapshot files: 1,349 MUSAN negative excerpts and 245 NEAPTIDE-attributed positive files, each with a Desktop path/hash, lineage, group, usage reference, and decision ID.
- `quarantine/quarantine_manifest.csv`: per-file SHA-256 and reason for every file currently present under the registered Al-Emadi, ITU ARIS, and retired Svanström snapshots, plus owner-snapshot entries excluded for retired lineage, Wang OOD-only lineage, 32 remaining unresolved positives, seven unresolved MUSAN usage records, and non-audio documentation. The 245 files admitted by V6.0-S003 were removed from quarantine only after the metadata fingerprint review; the prior quarantine snapshot is preserved alongside it.
- `quarantine/DO_NOT_INGEST.md`: human-readable quarantine boundary.

The quarantine manifest is a point-in-time record. Recompute and compare it against the registered source inventory before any preparation attempt. Do not overwrite this snapshot; source changes require a new dated quarantine snapshot and a new preparation attempt.
