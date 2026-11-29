# V6.0 preparation status

**State:** Attempt `v6-0-a007` passed P0–P5. Training and evaluation remain unauthorized and have not run.
**Raw-data source:** `C:\Users\Nasrallah\Desktop\CNN Project` only. The runner rejects any other raw-data root.
**Registered identities:** corpus-014, split-015, cache `cnn-v6-007`.

P1 inventoried 1,733 WAVs and two README files. The exact allowlist contains 1,594 files: 1,349 licensed negative MUSAN excerpts and 245 positive Desktop files attributed to NEAPTIDE by metadata fingerprint. No NEAPTIDE archive audio was accessed. Svanström and Wang matches, 32 unresolved positives, seven unresolved negative usage records, and two documentation files remain quarantined. The original source folders and files remain in place.

P2 standardized the 1,594 admitted files and retained 15,450 windows (13,350 negative and 2,100 positive). P3 froze a group-aware 70/15/15 split with both labels in every partition. An independent reproduction produced byte-identical manifests and found no cross-split group or exact-window overlap. P4 created train and validation feature caches only. P5 passed independent package verification; the local package contains no raw or test audio. The test manifest remains sealed outside the package, and no test audio was opened after freeze.

The owner-ambient holdout remains `NOT_FOUND`, sealed and unread. Earlier failed and superseded attempt artifacts remain preserved under `local/study-v6-0/attempts/` and are not reused as the successful package. The authoritative report and gates are in `local/study-v6-0/attempts/v6-0-a007/`.
