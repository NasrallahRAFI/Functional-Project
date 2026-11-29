"""Parity-preserving speedups for the V5.1 P5 runner.

Place next to run_cnn_v51_p5.py in scripts/.  Do NOT put this under src/dronedet:
code.zip archives that whole tree, so any edit there changes the packaged code identity.

Nothing here edits phase_p5.py.  Contents:

  1. fast_a_check_pairs   exact re-implementation of phase_p5._a_check_pairs
                          (pre-encoded ID bytes, raw digests, top-200 merge) + memoisation,
                          so the second ranking call in a_check_mix_approximation is free.
  2. crop_band_powers     batched FFT per clip, per-row 1D np.sum (a 2D axis sum is NOT bit-safe).
  3. build_p5_cache_fast  fork of build_p5_cache using (2) and optional per-file worker processes.
  4. rerun_gates          gate-only rerun (A-chk + B6) from a verified existing P5 attempt.
"""
from __future__ import annotations

import csv
import hashlib
import heapq
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import periodogram

from dronedet.cnn_v51 import phase_p5 as p5
from dronedet.cnn_v51.artifacts import canonical_json_bytes
from dronedet.cnn_v51.identity import standardized_sample_sha256
from dronedet.cnn_v51.randomness import canonical_key, integer
from dronedet.config import cache_content_hash, transform_hash
from dronedet.features import fix_length, load_wave, mel_power
from dronedet.normalization import Normalizer

ORIGINAL_A_CHECK_PAIRS = p5._a_check_pairs          # captured before any patching
_DONOR_STRATA = {"N1", "N5", "N6", "N7"}
_PARALLEL_THRESHOLD = 1_000_000
_PREFIX = b"51:mix_check:["
_pair_memo: dict[str, list[tuple[str, str]]] = {}
LOOKUP_NAME = "train_window_band_power.csv"
CACHED_FILES = ("power_train.npy", "power_train_index.json", "power_val.npy", "power_val_index.json",
                LOOKUP_NAME, "normalizer.json", "augmentation_noise_template.npz")


# --------------------------------------------------------------------------- 1. pair ranking
def _id_bytes(clip_id: str) -> bytes:
    canonical_key([clip_id])                               # same NFC validation as the original
    return json.dumps(clip_id, ensure_ascii=False).encode("utf-8")


def _top_pairs_chunk(args):
    """Best 200 (digest, base_idx, donor_idx) for one chunk of bases. Top-level => picklable."""
    base_ids, base_groups, offset, donor_tails, donor_groups = args

    def gen():
        for i, (jb, gb) in enumerate(zip(base_ids, base_groups)):
            head = _PREFIX + jb + b","
            for j, (tail, gd) in enumerate(zip(donor_tails, donor_groups)):
                if gb != gd:
                    yield hashlib.sha1(head + tail).digest(), offset + i, j

    return heapq.nsmallest(200, gen())


def fast_a_check_pairs(train_rows: Iterable[dict[str, Any]], *, workers: int | None = None):
    rows = sorted((dict(row) for row in train_rows
                   if row.get("split") == "train" and row.get("kept") is True
                   and float(row.get("a_chk_band_100_4000_power", 1.0)) > 0.0),
                  key=lambda r: str(r["clip_id"]))
    donors = sorted((row for row in rows if int(row["label"]) == 0
                     and row.get("negative_stratum") in _DONOR_STRATA),
                    key=lambda r: str(r["clip_id"]))
    if not rows or not donors:
        return []
    memo_key = hashlib.sha256(repr((tuple((str(r["clip_id"]), str(r["group_key"])) for r in rows),
                                    tuple(str(r["clip_id"]) for r in donors))).encode()).hexdigest()
    by_id = {str(r["clip_id"]): r for r in rows}
    if memo_key in _pair_memo:                              # second call in a_check_mix_approximation
        return [(by_id[b], by_id[d]) for b, d in _pair_memo[memo_key]]

    base_ids = [_id_bytes(str(r["clip_id"])) for r in rows]
    base_groups = [str(r["group_key"]) for r in rows]
    donor_tails = [_id_bytes(str(r["clip_id"])) + b",0]" for r in donors]
    donor_groups = [str(r["group_key"]) for r in donors]

    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1, len(rows))
    if n_workers <= 1 or p5._eligible_a_check_pair_count(rows) < _PARALLEL_THRESHOLD:
        local = [_top_pairs_chunk((base_ids, base_groups, 0, donor_tails, donor_groups))]
    else:
        size = (len(rows) + n_workers - 1) // n_workers
        chunks = [(base_ids[s:s + size], base_groups[s:s + size], s, donor_tails, donor_groups)
                  for s in range(0, len(rows), size)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            local = list(pool.map(_top_pairs_chunk, chunks))
    best = heapq.nsmallest(200, (c for part in local for c in part))
    pairs = [(rows[i], donors[j]) for _, i, j in best]
    _pair_memo[memo_key] = [(str(b["clip_id"]), str(d["clip_id"])) for b, d in pairs]
    return pairs


def install_fast_pairs(workers: int | None = None) -> None:
    """Both call sites resolve _a_check_pairs as a module global at call time."""
    p5._a_check_pairs = lambda rows: fast_a_check_pairs(rows, workers=workers)


# --------------------------------------------------------------------------- 2. band power
def crop_band_powers(fixed: np.ndarray, config, n_crops: int, block: int = 128) -> list[float]:
    """Same values as p5._band_power(window) per crop: batched FFT, per-row 1D sums."""
    win, hop, sr = int(config.win_samples), int(config.hop), int(config.sr)
    if fixed.size < win:
        return []
    n_valid = min(n_crops, (fixed.size - win) // hop + 1)
    views = sliding_window_view(fixed, win)[::hop][:n_valid]
    scale = sr / win
    out: list[float] = []
    for s in range(0, len(views), block):
        w = np.asarray(views[s:s + block], dtype=np.float64)
        f, d = periodogram(w, fs=sr, window="boxcar", detrend=False, return_onesided=True,
                           scaling="density", axis=-1)
        mask = (f >= 100.0) & (f <= 4000.0)
        out.extend(float(np.sum(d[i][mask] * scale, dtype=np.float64)) for i in range(len(w)))
    return out


# --------------------------------------------------------------------------- 3. full rebuild
def _process_file(task):
    source_id, path, file_sha, config, rows, manifest_hash, loader = task
    path = Path(path)
    if p5._hash_file(path) != file_sha:
        raise ValueError(f"P5 raw file hash mismatch: {source_id}")
    audio = np.asarray(loader(path, config), dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"P5 loader returned invalid waveform: {source_id}")
    outs, lookup = [], []
    for row in sorted(rows, key=lambda r: str(r["clip_id"])):
        start, count = int(row["start_sample_16k"]), int(row["n_samples"])
        if row["sample_rate"] != config.sr or start < 0 or count <= 0 or start + count > audio.size:
            raise ValueError(f"P5 waveform coordinates invalid: {row['clip_id']}")
        waveform = np.ascontiguousarray(audio[start:start + count], dtype=np.float32)
        if standardized_sample_sha256(waveform) != row["sample_sha256"]:
            raise ValueError(f"P5 frozen sample hash mismatch: {row['clip_id']}")
        fixed, _ = fix_length(waveform, config)
        if not fixed.size:
            raise ValueError(f"P5 frozen clip is below frontend minimum: {row['clip_id']}")
        crop_power = mel_power(fixed, config)
        split_name = str(row["split"])
        outs.append({"clip_id": str(row["clip_id"]), "split": split_name,
                     "manifest_sha256": manifest_hash[split_name],
                     "sample_sha256": str(row["sample_sha256"]), "power": crop_power,
                     "rms_window_full_dbfs": p5._rms_dbfs(fixed)})
        if split_name == "train":
            frames = crop_power.shape[1]
            if frames < config.n_win:
                raise ValueError("P5 feature cache has fewer than n_win frames")
            crop_len = int(config.win_samples)
            bands = crop_band_powers(fixed, config, frames - config.n_win + 1)
            for frame, band in enumerate(bands):
                sample_start = frame * config.hop
                window = fixed[sample_start:sample_start + crop_len]
                lookup.append({"clip_id": str(row["clip_id"]), "manifest_sha256": manifest_hash["train"],
                               "sample_sha256": str(row["sample_sha256"]), "crop_start_frame": frame,
                               "crop_start_sample_fixed_waveform": sample_start,
                               "band_100_4000_power": band,
                               "rms_window_full_dbfs": p5._rms_dbfs(window)})
    return outs, lookup


def build_a_check_rows(train_manifests, lookup):
    by_clip: dict[str, list[dict]] = {}
    for item in lookup:
        by_clip.setdefault(str(item["clip_id"]), []).append(item)
    rows = []
    for row in train_manifests:
        items = sorted(by_clip.get(str(row["clip_id"]), []), key=lambda it: int(it["crop_start_frame"]))
        if not items:
            raise ValueError(f"A-chk crop lookup missing for {row['clip_id']}")
        crop = items[integer("crop_base", p5._aug_key(0, 0, str(row["clip_id"]), "a_chk"), len(items))]
        rows.append(dict(row) | {"a_chk_crop_start_frame": int(crop["crop_start_frame"]),
                                 "a_chk_band_100_4000_power": float(crop["band_100_4000_power"])})
    return rows


def load_a_waveforms(a_check_rows, a_pairs, inventory, path_resolver, config, loader=load_wave):
    a_ids = {str(r["clip_id"]) for pair in a_pairs for r in pair}
    by_file: dict[str, list[dict]] = {}
    for row in a_check_rows:
        if str(row["clip_id"]) in a_ids:
            by_file.setdefault(str(row["source_file_id"]), []).append(row)
    waves: dict[str, np.ndarray] = {}
    for source_id in sorted(by_file):
        source = inventory[source_id]
        path = Path(path_resolver(source))
        if p5._hash_file(path) != str(source["file_sha256"]):
            raise ValueError(f"A-chk source hash mismatch on deterministic reload: {source_id}")
        audio = np.asarray(loader(path, config), dtype=np.float32)
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError(f"A-chk loader returned invalid waveform: {source_id}")
        for row in by_file[source_id]:
            start, count = int(row["start_sample_16k"]), int(row["n_samples"])
            sample = np.ascontiguousarray(audio[start:start + count], dtype=np.float32)
            if len(sample) != count or standardized_sample_sha256(sample) != row["sample_sha256"]:
                raise ValueError(f"A-chk frozen sample identity mismatch: {row['clip_id']}")
            waves[str(row["clip_id"])], _ = fix_length(sample, config)
    return waves


def build_p5_cache_fast(train_rows, val_rows, source_inventory_rows, *, sealed_source_file_ids,
                        train_manifest_sha256, val_manifest_sha256, frozen_membership_sha256,
                        config, path_resolver, loader=load_wave, workers: int = 1):
    manifests = [dict(r) for r in train_rows] + [dict(r) for r in val_rows]
    if not manifests or any(r.get("split") not in {"train", "val"} or r.get("kept") is not True for r in manifests):
        raise ValueError("P5 requires retained frozen train and validation rows")
    if len({str(r["clip_id"]) for r in manifests}) != len(manifests):
        raise ValueError("P5 manifest clip IDs must be unique")
    sealed = {str(v) for v in sealed_source_file_ids}
    inv_rows = [dict(r) for r in source_inventory_rows]
    inventory = {str(r["source_file_id"]): r for r in inv_rows}
    if len(inventory) != len(inv_rows):
        raise ValueError("P5 source inventory contains duplicate files")
    by_file: dict[str, list[dict]] = {}
    for row in manifests:
        sid = str(row["source_file_id"])
        if sid in sealed:
            raise PermissionError("P5 refuses to open a source represented in frozen test/OOD")
        src = inventory.get(sid)
        if src is None or any(row.get(k) != src.get(k) for k in ("source", "source_revision", "file_sha256")):
            raise ValueError(f"P5 manifest/inventory mismatch: {row['clip_id']}")
        by_file.setdefault(sid, []).append(row)
    manifest_hash = {"train": train_manifest_sha256, "val": val_manifest_sha256}
    for split in ("train", "val"):
        if len(manifest_hash[split]) != 64 or any(c not in "0123456789abcdef" for c in manifest_hash[split]):
            raise ValueError(f"P5 {split} manifest hash must be lowercase SHA-256")
    train_manifests = [dict(r) for r in manifests if r["split"] == "train"]
    val_manifests = [dict(r) for r in manifests if r["split"] == "val"]

    tasks = [(sid, str(Path(path_resolver(inventory[sid]))), str(inventory[sid]["file_sha256"]),
              config, by_file[sid], manifest_hash, loader) for sid in sorted(by_file)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_process_file, tasks, chunksize=4))
    else:
        results = [_process_file(t) for t in tasks]
    outputs: dict[str, list[dict]] = {"train": [], "val": []}
    lookup: list[dict] = []
    for outs, look in results:
        for o in outs:
            outputs[o["split"]].append(o)
        lookup.extend(look)
    del results

    a_check_rows = build_a_check_rows(train_manifests, lookup)
    a_pairs = p5._a_check_pairs(a_check_rows)
    a_waveforms = load_a_waveforms(a_check_rows, a_pairs, inventory, path_resolver, config, loader)
    caches = {}
    for split in ("train", "val"):
        outputs[split].sort(key=lambda r: r["clip_id"])
        caches[split] = p5.pack_power_cache(outputs[split], config.n_mels)
    train_items = {i["clip_id"]: i["power"] for i in outputs["train"]}
    norm = Normalizer.fit(train_manifests, config, train_items)
    lookup.sort(key=lambda r: (r["clip_id"], r["crop_start_frame"]))
    a_check = p5.a_check_mix_approximation(a_check_rows, a_waveforms, config=config)   # memoised pairs
    noise_template = p5.generate_noise_template(config)
    return {"caches": caches, "normalizer": norm, "band_lookup": lookup,
            "train_rows": train_manifests, "val_rows": val_manifests, "a_check": a_check,
            "noise_template": noise_template,
            "bindings": {"frozen_membership_sha256": frozen_membership_sha256,
                         "train_manifest_sha256": train_manifest_sha256,
                         "val_manifest_sha256": val_manifest_sha256,
                         "transform_sha256": transform_hash(config),
                         "cache_content_sha256": cache_content_hash(config)}}


# --------------------------------------------------------------------------- 4. gate-only rerun
def _sha256(path: Path) -> str:
    return p5._hash_file(path)


def _read_lookup(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            rows.append({"clip_id": r["clip_id"], "manifest_sha256": r["manifest_sha256"],
                         "sample_sha256": r["sample_sha256"], "crop_start_frame": int(r["crop_start_frame"]),
                         "crop_start_sample_fixed_waveform": int(r["crop_start_sample_fixed_waveform"]),
                         "band_100_4000_power": float(r["band_100_4000_power"]),       # .17g => exact
                         "rms_window_full_dbfs": float(r["rms_window_full_dbfs"])})
    return rows


def rerun_gates(reuse_dir: Path, output: Path, *, train_rows, frozen, p4_weights, inventory_rows,
                config, path_resolver) -> dict[str, Any]:
    """Re-execute A-chk and B6 only. Caches are byte-copied after hash verification."""
    old = json.loads((reuse_dir / "p5_summary.json").read_text(encoding="utf-8"))
    frozen_art = frozen["artifact_sha256"]
    current_contract_hash = hashlib.sha256(p5.CONTRACT_PATH.read_bytes()).hexdigest()
    if old.get("contract_sha256") != current_contract_hash:
        raise SystemExit("reused P5 attempt is bound to a different preparation contract")
    for key, expected in (("frozen_membership_sha256", frozen["membership_sha256"]),
                          ("train_manifest_sha256", frozen_art["train.csv"]),
                          ("val_manifest_sha256", frozen_art["val.csv"]),
                          ("transform_sha256", transform_hash(config)),
                          ("cache_content_sha256", cache_content_hash(config))):
        if old.get(key) != expected:
            raise SystemExit(f"reused P5 attempt is bound to a different {key}")
    for name in CACHED_FILES:
        if _sha256(reuse_dir / name) != old["artifact_sha256"][name]:
            raise SystemExit(f"reused P5 artifact hash mismatch: {name}")

    lookup = _read_lookup(reuse_dir / LOOKUP_NAME)
    if len(lookup) != old["train_crop_rows"]:
        raise SystemExit("reused crop lookup row count differs from its summary")
    train = [dict(r) for r in train_rows]
    ident = {str(r["clip_id"]): str(r["sample_sha256"]) for r in train}
    if {i["clip_id"] for i in lookup} != set(ident) or any(
            i["manifest_sha256"] != frozen_art["train.csv"] or i["sample_sha256"] != ident[i["clip_id"]]
            for i in lookup):
        raise SystemExit("reused crop lookup identities differ from the frozen train manifest")

    inventory = {str(r["source_file_id"]): r for r in inventory_rows}
    a_check_rows = build_a_check_rows(train, lookup)
    a_pairs = p5._a_check_pairs(a_check_rows)
    waves = load_a_waveforms(a_check_rows, a_pairs, inventory, path_resolver, config)
    a_check = p5.a_check_mix_approximation(a_check_rows, waves, config=config)
    weights = {c: float(w) for c, w in zip(p4_weights["clip_ids"], p4_weights["w_train"])}
    b6 = p5.b6_level_gate(train, lookup, weights)

    output.mkdir(parents=True, exist_ok=False)
    hashes: dict[str, str] = {}
    for name in CACHED_FILES:
        shutil.copyfile(reuse_dir / name, output / name)
        hashes[name] = _sha256(output / name)
        if hashes[name] != old["artifact_sha256"][name]:
            raise SystemExit(f"copied artifact hash differs: {name}")
    contract = json.loads(p5.CONTRACT_PATH.read_text(encoding="utf-8"))
    summary = dict(old)
    summary.update({"contract_sha256": hashlib.sha256(p5.CONTRACT_PATH.read_bytes()).hexdigest(),
                    "amendment": contract.get("amendment"), "A_chk": a_check, "B6": b6,
                    "artifact_sha256": hashes})
    body = canonical_json_bytes(summary) + b"\n"
    (output / "p5_summary.json").write_bytes(body)
    hashes["p5_summary.json"] = hashlib.sha256(body).hexdigest()
    states = {str(a_check.get("state", "NOT_RUN")), str(b6.get("state", "NOT_RUN"))}
    state = "PASS" if states == {"PASS"} else "FAIL" if "FAIL" in states else "NOT_RUN"
    return {"state": state, "artifact_sha256": hashes, "summary": summary}
