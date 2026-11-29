# V6.0 study workspace

This is the isolated CNN V6.0 preparation workspace. The authoritative preparation plan is in `repository/docs/proposals/CNN_V6_0_DATA_PREPARATION_PLAN.md`; the catalog records V6.0 source decisions and global registry identities. Read both before changing this workspace.

Only V6.0 preparation work belongs here. Do not connect V3/V4/V5.1 outputs, compatibility mounts, model checkpoints, or runtime selections. The V6.0 plan excludes Al-Emadi, ITU ARIS, and retired Svanström; the allowlist is the only ingestion authority. Keep machine paths, audio, derived audio, caches, local reports, and checkpoints outside Git under `local/study-v6-0/` or registered ignored storage. Preserve source folders in place.

Preparation may not proceed past a failed gate. Never relax a fixed contract, overwrite a completed attempt, decode unlisted files, access test audio after split freeze, train, select/activate a threshold, score test/OOD data, or release a package without a separate recorded authorization.
