# Drone acoustic detection project

This repository uses independent study branches and a shared external artifact store.

Start with STUDY.md when working in a study checkout. The project catalog is docs/PROJECT.md in the repository/ checkout. That catalog registers historical V1 and V2 studies, active V3, and the V4 scope scaffold.

Code and documents are versioned by Git. Large sources, prepared data, runs, releases, and private runtime state are stored outside Git under the enclosing project folder. See docs/governance/STORAGE.md and docs/governance/VERSIONING.md.

## Source status

The Svanström Drone Detection dataset (`drone-detection-thesis`, `thesis-r001`) is retired from future project use by owner decision dated 2026-11-29. Do not select it for new corpus preparation, training, validation, evaluation, or releases.

Al-Emadi (`al-emadi-r001`) and ITU ARIS (`itu-aris-r001`) are excluded from V6.0 by owner decision dated 2026-11-29. Do not use them in V6.0 corpus preparation, training, validation, evaluation, or releases. Existing frozen corpus, split, model, and report histories using any of these sources remain historical and must not be rewritten. See `docs/V6_0_DECISIONS.md`.
