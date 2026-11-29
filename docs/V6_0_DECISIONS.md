# V6.0 decisions

## V6.0-001 — Source exclusions

**Date:** 2026-11-29
**Decision:** By direct owner instruction, exclude Al-Emadi (`al-emadi-r001`) and ITU ARIS (`itu-aris-r001`) from V6.0. Continue the existing project-wide retirement of the Svanström Drone Detection dataset (`drone-detection-thesis`, `thesis-r001`).

**Scope:** None of these three sources may be used for V6.0 corpus preparation, training, validation, evaluation, threshold selection, or releases. Any future V6.0 corpus and split must be newly registered and contain no membership from these sources.

**Historical boundary:** Existing V3, V4, and V5.1 artifacts, frozen identities, reports, and results that already include these sources remain historical evidence. This decision does not rewrite their membership or claims.

**Reason:** Owner-directed V6.0 source selection. No broader claim is made about the sources' quality or their validity in historical studies. The Svanström dataset remains retired under the separate project-wide decision recorded in the V5.1 decision log.

**Workspace status:** This decision is copied into `workspaces/study-v6.0/docs/v6.0/DECISIONS.md` as V6.0-S001. The independent V6.0 preparation workspace preserves these exclusions.

## V6.0-002 — Attribute the Desktop NEAPTIDE file set

**Date:** 2026-11-29
**Decision:** Attribute 245 exact files already present under the owner-authorized Desktop `CNN Project` tree to the NEAPTIDE dataset for provenance and licensing. The Desktop files form the complete matrix of five drone configurations × seven manoeuvres × seven numbered recordings. Their names, 44.1 kHz mono PCM32 headers, and 2-second flight / 10-second Hover-Yaw lengths match the official dataset description. This is a metadata fingerprint attribution; no source archive audio was downloaded or read, and no byte-exact source-file comparison is claimed.

**Usage:** The official dataset record identifies CC BY-NC 4.0. Use is limited to this local, noncommercial course project with attribution; do not redistribute the source audio. The only raw-data root remains `C:\Users\Nasrallah\Desktop\CNN Project`. `neaptide-r001` is lineage/license metadata, not an additional raw input root.

**Scope:** Admit only the 245 reviewed Desktop path/hash tuples in the versioned allowlist, with one source group per drone/propeller configuration to keep all related manoeuvres together. Other unresolved positives, the retired Svanström files, and Wang OOD files remain quarantined. This decision does not authorize model training, threshold selection, runtime activation, test/OOD scoring, or release.
