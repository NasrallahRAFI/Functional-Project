"""Fail-closed execution for the CNN V6.0 data-preparation plan.

All mutable audio and attempt artifacts are written below the ignored
``local/study-v6-0/`` root. The source allowlist is checked before any audio
decoder is opened. P4 and P5 require a frozen, valid P3 split.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import hashlib
from importlib.metadata import version
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import soundfile as sf
import soxr

REPO = Path(__file__).resolve().parents[3]
STUDY = REPO / "workspaces" / "study-v6.0"
LOCAL = REPO / "local" / "study-v6-0"
ONLY_RAW_SOURCE_ROOT = Path(r"C:\Users\Nasrallah\Desktop\CNN Project")
ATTEMPT_ID = "v6-0-a007"
CORPUS_ID = "corpus-014"
SPLIT_ID = "split-015"
CACHE_ID = "cnn-v6-007"
ATTEMPT = LOCAL / "attempts" / ATTEMPT_ID
ALLOWLIST = REPO / "repository" / "docs" / "data-governance" / "v6.0" / "source_allowlist.csv"
QUARANTINE = REPO / "repository" / "docs" / "data-governance" / "v6.0" / "quarantine" / "quarantine_manifest.csv"
NEAPTIDE_REGISTRY = REPO / "repository" / "registry" / "sources" / "neaptide-r001.json"
NEAPTIDE_REVIEW = LOCAL / "source-reviews" / "neaptide_metadata_review.json"
NEAPTIDE_FINGERPRINT = LOCAL / "source-reviews" / "neaptide_candidate_fingerprint.csv"
NEAPTIDE_METHOD = "neaptide_metadata_fingerprint_complete_matrix+PCM32+duration;not_byte_hash_verified"
STUDY_DECISIONS = STUDY / "docs" / "v6.0" / "DECISIONS.md"
ALLOW_FIELDS = (
    "source_id", "revision", "source_relative_path", "sha256", "source_file_id",
    "label", "category", "lineage_source_id", "lineage_revision",
    "lineage_relative_path", "lineage_sha256", "lineage_sample_offset",
    "lineage_method", "group_id", "license_ref", "license_sha256",
    "usage_status", "approval_decision",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def safe_relpath(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or not value:
        raise ValueError(f"unsafe source-relative path: {value!r}")
    if path.as_posix() != value:
        raise ValueError(f"noncanonical source-relative path: {value!r}")
    return value


def load_local_config() -> tuple[dict[str, Any], dict[str, Any]]:
    contract = json.loads((STUDY / "config" / "v6_0_preparation.json").read_text(encoding="utf-8"))
    local = json.loads((LOCAL / "config.local.json").read_text(encoding="utf-8-sig"))
    if contract["study_id"] != "study-v6-0" or contract["attempt_id"] != ATTEMPT_ID:
        raise RuntimeError("V6.0 contract identity does not match this attempt")
    root = Path(local["owner_curated_source_root"])
    if root.resolve() != ONLY_RAW_SOURCE_ROOT.resolve():
        raise RuntimeError("V6.0 raw audio may be read only from C:\\Users\\Nasrallah\\Desktop\\CNN Project")
    forbidden_roots = {"musan_source_root", "private_ambient_holdout_path", "additional_source_roots"}
    if forbidden_roots.intersection(local):
        raise RuntimeError("local configuration contains a forbidden secondary raw-source path")
    if not root.is_dir():
        raise FileNotFoundError("configured owner-curated source root is unavailable")
    return contract, local


def verify_p0() -> dict[str, Any]:
    contract_path = STUDY / "config" / "v6_0_preparation.json"
    plan_path = REPO / "repository" / "docs" / "proposals" / "CNN_V6_0_DATA_PREPARATION_PLAN.md"
    p0_path = ATTEMPT / "p0_registration.json"
    p0 = json.loads(p0_path.read_text(encoding="utf-8"))
    actual = {
        "plan_sha256": sha256_file(plan_path),
        "contract_sha256": sha256_file(contract_path),
        "allowlist_sha256": sha256_file(ALLOWLIST),
        "implementation_sha256": sha256_file(Path(__file__)),
        "neaptide_registry_sha256": sha256_file(NEAPTIDE_REGISTRY),
        "neaptide_review_sha256": sha256_file(NEAPTIDE_REVIEW),
        "neaptide_fingerprint_sha256": sha256_file(NEAPTIDE_FINGERPRINT),
        "study_decisions_sha256": sha256_file(STUDY_DECISIONS),
        "quarantine_sha256": sha256_file(QUARANTINE),
    }
    for key, digest in actual.items():
        if p0.get(key) != digest:
            raise RuntimeError(f"P0 identity mismatch: {key}")
    return p0


def phase_p1() -> dict[str, Any]:
    """Revalidate Desktop bytes and metadata-only lineage evidence."""
    p0=verify_p0()
    contract,local=load_local_config()
    prior=LOCAL/"attempts"/"v6-0-a001"
    source_registration=json.loads((LOCAL/"source_registration.json").read_text(encoding="utf-8"))
    inventory=read_csv(prior/"inventory.csv")
    labels=read_csv(prior/"label_register.csv")
    lineage=read_csv(prior/"lineage_evidence.csv")
    review=json.loads(NEAPTIDE_REVIEW.read_text(encoding="utf-8"))
    fingerprint=read_csv(NEAPTIDE_FINGERPRINT)
    neaptide_registry=json.loads(NEAPTIDE_REGISTRY.read_text(encoding="utf-8"))
    root=Path(local["owner_curated_source_root"]).resolve()
    rows_by_path={r["source_relative_path"]:r for r in inventory}
    observed=[]; errors=[]
    for p in sorted(x for x in root.rglob('*') if x.is_file()):
        rel=p.relative_to(root).as_posix(); digest=sha256_file(p); size=p.stat().st_size
        row=rows_by_path.get(rel)
        if row is None or row["sha256"]!=digest or int(row["bytes"])!=size:
            errors.append({"path":rel,"reason":"source file missing from or changed since P1 inventory"})
            continue
        if p.suffix.lower()==".wav":
            info=sf.info(str(p))
            expected=(row["format"],row["subtype"],str(info.samplerate),str(info.channels),str(info.frames))
            actual=(info.format,info.subtype,row["sample_rate"],row["channels"],row["frames"])
            if expected!=actual: errors.append({"path":rel,"reason":"WAV header changed since P1 inventory"})
        observed.append((rel,size,digest))
    if len(observed)!=len(inventory): errors.append({"path":"","reason":"P1 inventory row count changed"})
    snapshot=hashlib.sha256()
    for rel,size,digest in sorted(observed): snapshot.update(f"{rel}\0{size}\0{digest}\n".encode())
    if snapshot.hexdigest()!=source_registration["snapshot_sha256"] or snapshot.hexdigest()!=p0["source_snapshot_sha256"]:
        errors.append({"path":"","reason":"owner snapshot identity mismatch"})
    musan_registry=json.loads((REPO/"repository"/"registry"/"sources"/"musan-r001.json").read_text(encoding="utf-8"))
    musan_inventory=REPO/musan_registry["inventory"]
    if sha256_file(musan_inventory)!=musan_registry["inventory_sha256"]:
        errors.append({"path":"","reason":"registered MUSAN checksum inventory changed"})
    musan_hash={r["path"]:r["sha256"] for r in read_csv(musan_inventory)}
    if review.get("candidate_inventory_sha256")!=sha256_file(NEAPTIDE_FINGERPRINT) or review.get("candidate_count")!=245:
        errors.append({"path":"","reason":"NEAPTIDE metadata review or Desktop fingerprint inventory changed"})
    if p0.get("neaptide_registry_sha256")!=sha256_file(NEAPTIDE_REGISTRY):
        errors.append({"path":"","reason":"NEAPTIDE lineage/license registry changed after P0"})
    if neaptide_registry.get("id")!="neaptide-r001" or not neaptide_registry.get("license_record_sha256"):
        errors.append({"path":"","reason":"NEAPTIDE lineage/license metadata is incomplete"})
    fingerprint_by_path={r["source_relative_path"]:r for r in fingerprint}
    archive_by_model={"DJIMatrice300RTK":"SegmentedAudio_Matrice.zip","DJIMavic2Enterprise":"SegmentedAudio_Mavic.zip","HolybroS500":"SegmentedAudio_HolybroS500.zip","TarotX6_B1":"SegmentedAudio_TarotX6_B1.zip","TarotX6_B2":"SegmentedAudio_TarotX6_B2.zip"}
    pattern=re.compile(r"^Drone/(DJIMatrice300RTK|DJIMavic2Enterprise|HolybroS500|TarotX6_B1|TarotX6_B2)_(Hover|Yaw|Ascent|Descent|Front|Back|Lateral)_([1-7])\.wav$")
    matrix=Counter(); fingerprint_cells=set(); fingerprint_paths=set()
    neaptide_rows=[]
    for candidate in fingerprint:
        rel=candidate["source_relative_path"]; desktop=rows_by_path.get(rel); match=pattern.fullmatch(rel)
        if desktop is None or desktop["sha256"]!=candidate["sha256"] or desktop["label"]!="1" or desktop["category"]!="Drone" or not match:
            errors.append({"path":rel,"reason":"NEAPTIDE candidate does not match current Desktop inventory/label or filename matrix"}); continue
        model,maneuver,repetition=match.groups()
        frames=(440997,440998) if maneuver in {"Hover","Yaw"} else (88197,88198)
        archive=archive_by_model[model]
        if candidate["model_key"]!=model or candidate["maneuver"]!=maneuver or int(candidate["repetition"])!=int(repetition) or candidate["archive"]!=archive or candidate["source_group"]!=model or candidate["expected_archive_member"]!=rel.split("/",1)[1]:
            errors.append({"path":rel,"reason":"NEAPTIDE fingerprint row does not match the expected filename fields"}); continue
        if (desktop["format"],desktop["subtype"],desktop["sample_rate"],desktop["channels"],int(desktop["frames"]))!=(candidate["format"],candidate["subtype"],candidate["sample_rate"],candidate["channels"],int(candidate["frames"])) or (desktop["format"],desktop["subtype"],desktop["sample_rate"],desktop["channels"])!=("WAV","PCM_32","44100","1") or int(desktop["frames"]) not in frames:
            errors.append({"path":rel,"reason":"NEAPTIDE candidate no longer matches the documented Desktop header/duration fingerprint"}); continue
        fingerprint_paths.add(rel); fingerprint_cells.add((model,maneuver,int(repetition)))
        matrix[(model,maneuver)]+=1
        neaptide_rows.append({
            "source_file_id":desktop["source_file_id"],"source_relative_path":rel,"sha256":desktop["sha256"],
            "lineage_source_id":"neaptide-r001","lineage_relative_path":f"{archive}::{candidate['expected_archive_member']}",
            "lineage_sha256":"","sample_offset":"","method":NEAPTIDE_METHOD,"group_id":f"neaptide:{model}",
            "license_ref":neaptide_registry["license"]["url"],"license_status":"resolved_CC_BY_NC_4.0_local_noncommercial_coursework",
        })
    if len(neaptide_rows)!=245 or len(fingerprint_paths)!=245 or len(fingerprint_cells)!=245 or len(matrix)!=35 or any(count!=7 for count in matrix.values()):
        errors.append({"path":"","reason":"NEAPTIDE fingerprint is not the reviewed complete 5 x 7 x 7 matrix"})
    lineage.extend(neaptide_rows)
    for r in lineage:
        if r["lineage_source_id"]=="musan-r001":
            if musan_hash.get(r["lineage_relative_path"])!=r["lineage_sha256"]:
                errors.append({"path":r["source_relative_path"],"reason":"MUSAN lineage row does not resolve to registered checksum metadata"})
        elif r["lineage_source_id"]=="neaptide-r001":
            if r["method"]!=NEAPTIDE_METHOD or r["license_status"]!="resolved_CC_BY_NC_4.0_local_noncommercial_coursework":
                errors.append({"path":r["source_relative_path"],"reason":"NEAPTIDE lineage/license review is incomplete"})
        else:
            errors.append({"path":r["source_relative_path"],"reason":"unregistered lineage source in P1 evidence"})
    allow=read_csv(ALLOWLIST)
    if any(r["source_relative_path"] not in rows_by_path or rows_by_path[r["source_relative_path"]]["sha256"]!=r["sha256"] for r in allow):
        errors.append({"path":"","reason":"allowlist does not match source snapshot inventory"})
    quarantine_rows=read_csv(QUARANTINE)
    if sha256_file(QUARANTINE)!=p0.get("quarantine_sha256"):
        errors.append({"path":"","reason":"quarantine snapshot changed after P0"})
    admitted_paths={r["source_relative_path"] for r in allow if r["source_id"]=="cnn-project-r001"}
    quarantined_desktop={r["source_relative_path"]:r["sha256"] for r in quarantine_rows if r["source_id"]=="cnn-project-r001"}
    expected_denied={rel:r["sha256"] for rel,r in rows_by_path.items() if rel not in admitted_paths}
    if quarantined_desktop!=expected_denied:
        errors.append({"path":"","reason":"Desktop allowlist/quarantine partition does not cover every snapshot file exactly once"})
    if len(admitted_paths)+len(quarantined_desktop)!=len(inventory):
        errors.append({"path":"","reason":"Desktop source disposition row count does not match the full P1 inventory"})
    # The ambient recording was not present in the configured/local recording roots during P1.
    ambient={"source_id":"owner-ambient-room-r001","state":"NOT_FOUND","hash":None,"decoded":False,"used_for_training":False,"note":"No matching 48 kHz mono PCM16 30:56 WAV was found in the configured owner profile or project-local recording roots; location must be supplied before the holdout record can be sealed."}
    write_json(ATTEMPT/"owner_ambient_holdout.json",ambient)
    for name in ("inventory.csv","label_register.csv"):
        shutil.copy2(prior/name,ATTEMPT/name)
    shutil.copy2(ALLOWLIST,ATTEMPT/"source_allowlist_snapshot.csv")
    shutil.copy2(QUARANTINE,ATTEMPT/"quarantine_snapshot.csv")
    lineage_fields=["source_file_id","source_relative_path","sha256","lineage_source_id","lineage_relative_path","lineage_sha256","sample_offset","method","group_id","license_ref","license_status"]
    write_csv(ATTEMPT/"lineage_evidence.csv",lineage,lineage_fields)
    summary={
        "attempt_id":ATTEMPT_ID,"phase":"P1","state":"PASS" if not errors else "FAIL",
        "source_id":source_registration["id"],"revision":source_registration["revision"],
        "source_snapshot_sha256":snapshot.hexdigest(),"inventory_rows":len(inventory),"audio_rows":len(labels),
        "allowlist_rows":len(allow),"lineage_proof_rows":len(lineage),"hash_or_header_errors":errors,
        "ambient_holdout_state":"NOT_FOUND","ambient_holdout_gate":"NOT_RUN",
        "p1_evidence_reused_from_attempt":"v6-0-a001","lineage_source_inventory_sha256":musan_registry["inventory_sha256"],
        "neaptide_fingerprint_rows":len(neaptide_rows),"neaptide_review_sha256":sha256_file(NEAPTIDE_REVIEW),
        "desktop_quarantine_rows":len(quarantined_desktop),"quarantine_snapshot_sha256":sha256_file(QUARANTINE),
    }
    write_json(ATTEMPT/"p1_summary.json",summary)
    if errors: raise RuntimeError("P1 snapshot revalidation failed")
    return summary


def check_allowlist() -> tuple[list[dict[str, str]], dict[str, dict[str, str]], dict[str, Any]]:
    """Validate exact source tuples and hashes before any decode call."""
    contract, local = load_local_config()
    p0 = verify_p0()
    rows = read_csv(ALLOWLIST)
    if not rows or tuple(rows[0].keys()) != ALLOW_FIELDS:
        raise RuntimeError("allowlist is empty or its schema/order is invalid")
    if sha256_file(ALLOWLIST) != p0["allowlist_sha256"]:
        raise RuntimeError("allowlist changed after P0; start a new attempt")
    root = Path(local["owner_curated_source_root"]).resolve()
    musan_registry=json.loads((REPO/"repository"/"registry"/"sources"/"musan-r001.json").read_text(encoding="utf-8"))
    musan_inventory=REPO/musan_registry["inventory"]
    if sha256_file(musan_inventory)!=musan_registry["inventory_sha256"]:
        raise RuntimeError("registered MUSAN checksum metadata changed after P0")
    musan_hash={r["path"]:r["sha256"] for r in read_csv(musan_inventory)}
    neaptide_registry=json.loads(NEAPTIDE_REGISTRY.read_text(encoding="utf-8"))
    review=json.loads(NEAPTIDE_REVIEW.read_text(encoding="utf-8"))
    fingerprint={r["source_relative_path"]:r for r in read_csv(NEAPTIDE_FINGERPRINT)}
    if review.get("candidate_inventory_sha256")!=sha256_file(NEAPTIDE_FINGERPRINT):
        raise RuntimeError("NEAPTIDE candidate fingerprint metadata changed after P0")
    seen: set[str] = set()
    validated: dict[str, dict[str, str]] = {}
    for row in rows:
        rel = safe_relpath(row["source_relative_path"])
        if row["source_id"] != "cnn-project-r001" or row["revision"] != p0["source_revision"]:
            raise RuntimeError("allowlist source ID or revision does not match P0")
        if rel in seen:
            raise RuntimeError(f"duplicate allowlist path: {rel}")
        seen.add(rel)
        if row["lineage_source_id"]=="musan-r001":
            if row["lineage_revision"]!="r001" or musan_hash.get(row["lineage_relative_path"])!=row["lineage_sha256"]:
                raise RuntimeError(f"MUSAN lineage does not resolve to registered checksum metadata: {rel}")
            if row["usage_status"]!="resolved_in_registered_MUSAN_LICENSE" or row["label"]!="0":
                raise RuntimeError(f"invalid MUSAN usage status or label: {rel}")
        elif row["lineage_source_id"]=="neaptide-r001":
            candidate=fingerprint.get(rel)
            expected_path=f"{candidate['archive']}::{candidate['expected_archive_member']}" if candidate else None
            if row["lineage_revision"]!="r001" or candidate is None or row["sha256"]!=candidate["sha256"]:
                raise RuntimeError(f"NEAPTIDE Desktop path/hash is not in the reviewed fingerprint: {rel}")
            if row["lineage_relative_path"]!=expected_path or row["lineage_sha256"] or row["lineage_method"]!=NEAPTIDE_METHOD:
                raise RuntimeError(f"NEAPTIDE metadata attribution differs from reviewed evidence: {rel}")
            if row["license_sha256"]!=neaptide_registry["license_record_sha256"] or row["license_ref"]!=neaptide_registry["license"]["url"]:
                raise RuntimeError(f"NEAPTIDE license reference/hash differs from registered metadata: {rel}")
            if row["usage_status"]!="resolved_CC_BY_NC_4.0_local_noncommercial_coursework" or row["approval_decision"]!="V6.0-S003":
                raise RuntimeError(f"NEAPTIDE use decision is unresolved or changed: {rel}")
            if row["label"]!="1" or row["category"]!="Drone" or row["group_id"]!=f"neaptide:{candidate['model_key']}":
                raise RuntimeError(f"NEAPTIDE label/category/group differs from owner inventory: {rel}")
        else:
            raise RuntimeError(f"unregistered lineage source in allowlist: {rel}")
        if row["label"] not in {"0", "1"}:
            raise RuntimeError(f"unsupported label in allowlist: {rel}")
        path = (root / Path(*PurePosixPath(rel).parts)).resolve()
        if root not in path.parents or not path.is_file():
            raise RuntimeError(f"allowlisted file is missing or outside source root: {rel}")
        if sha256_file(path) != row["sha256"]:
            raise RuntimeError(f"allowlisted file hash mismatch: {rel}")
        validated[rel] = row
    quarantine_rows = read_csv(QUARANTINE)
    denied = {(r["source_id"], r["source_relative_path"]) for r in quarantine_rows}
    if any(("cnn-project-r001", rel) in denied for rel in seen):
        raise RuntimeError("a quarantined owner-snapshot file appears in the allowlist")
    return rows, validated, {"contract": contract, "local": local, "p0": p0, "root": root}


def _apply_windows_resource_profile() -> dict[str, Any]:
    """Set AboveNormal priority and at most four logical CPUs on Windows."""
    result: dict[str, Any] = {"priority": "NOT_SET", "affinity": "NOT_SET", "cpu_count": os.cpu_count()}
    if os.name != "nt":
        return result
    try:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.argtypes=[]
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        kernel.SetPriorityClass.restype=wintypes.BOOL
        kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
        kernel.GetProcessAffinityMask.restype=wintypes.BOOL
        kernel.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
        kernel.SetProcessAffinityMask.restype=wintypes.BOOL
        handle = kernel.GetCurrentProcess()
        if kernel.SetPriorityClass(handle, 0x00008000):
            result["priority"] = "AboveNormal"
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(handle, ctypes.byref(process_mask), ctypes.byref(system_mask)):
            available = [i for i in range(process_mask.value.bit_length()) if process_mask.value & (1 << i)]
            selected = available[:4]
            mask = sum(1 << i for i in selected)
            if selected and kernel.SetProcessAffinityMask(handle, ctypes.c_size_t(mask)):
                result["affinity"] = selected
    except Exception as exc:  # resource logging must retain the reason
        result["resource_setting_error"] = type(exc).__name__
    return result


def _system_facts() -> dict[str, Any]:
    facts: dict[str, Any] = {"cpu_model": platform.processor(), "logical_cpus": os.cpu_count(), "available_ram_bytes": None}
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),
                        ("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),
                        ("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),
                        ("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
        status=MEMORYSTATUSEX(); status.dwLength=ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                facts["available_ram_bytes"]=int(status.ullAvailPhys)
                facts["total_ram_bytes"]=int(status.ullTotalPhys)
        except Exception:
            pass
    return facts


def _audio_metrics(x: np.ndarray, contract: dict[str, Any]) -> dict[str, Any]:
    t = contract["mechanical_thresholds"]
    y = np.asarray(x, dtype=np.float32)
    finite = bool(np.isfinite(y).all())
    if not finite or y.size == 0:
        return {"finite": finite, "sample_count": int(y.size), "rms_dbfs": None,
                "exact_silence": None, "near_silence": None, "zero_fraction": None,
                "partial_zero": None, "peak": None, "clipped_fraction": None,
                "clipped": None, "dc_mean": None, "dc_offset": None}
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    dbfs = 20.0 * math.log10(max(rms, 1e-15))
    zero_fraction = float(np.mean(y == 0.0))
    peak = float(np.max(np.abs(y)))
    clipped_fraction = float(np.mean(np.abs(y) >= t["clipped_peak"]))
    dc = float(np.mean(y.astype(np.float64)))
    silent = bool(np.all(y == 0.0))
    near = bool(not silent and dbfs < t["near_silent_dbfs"])
    return {
        "finite": finite, "sample_count": int(y.size), "rms_dbfs": dbfs,
        "exact_silence": silent, "near_silence": near,
        "zero_fraction": zero_fraction,
        "partial_zero": bool(not silent and zero_fraction > t["partial_zero_fraction"]),
        "peak": peak, "clipped_fraction": clipped_fraction,
        "clipped": bool(clipped_fraction > t["clipped_fraction"]),
        "dc_mean": dc, "dc_offset": bool(abs(dc) > t["dc_abs_mean"]),
    }


def _decode_one(payload: tuple[str, str, str, str, dict[str, Any]]) -> dict[str, Any]:
    """Worker: decode only an allowlisted file and write standardized float32."""
    rel, path_text, output_text, expected_hash, contract = payload
    path, output = Path(path_text), Path(output_text)
    if sha256_file(path) != expected_hash:
        raise RuntimeError(f"source hash changed before decode: {rel}")
    info = sf.info(str(path))
    supported = {"PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}
    if info.format != "WAV" or info.subtype not in supported:
        raise ValueError(f"unsupported encoding {info.format}/{info.subtype}")
    frames_channels, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sha256_file(path) != expected_hash:
        raise RuntimeError(f"source changed while decoding: {rel}")
    if frames_channels.ndim != 2 or frames_channels.shape[0] != info.frames or frames_channels.shape[1] < 1:
        raise ValueError("decoded sample dimensions do not match WAV header")
    x = np.asarray(frames_channels[:, 0], dtype=np.float32)
    del frames_channels
    source_samples = int(x.size)
    if sr != contract["sample_rate"]:
        x = soxr.resample(x, sr, contract["sample_rate"], quality=contract["resampler_quality"])
    x = np.ascontiguousarray(x, dtype="<f4")
    metrics = _audio_metrics(x, contract)
    output.parent.mkdir(parents=True, exist_ok=True)
    x.tofile(output)
    return {
        "source_relative_path": rel,
        "format": info.format,
        "subtype": info.subtype,
        "source_sample_rate": int(sr),
        "source_channels": int(info.channels),
        "source_frames": int(info.frames),
        "source_samples_channel_0": source_samples,
        "standardized_samples": int(x.size),
        "standardized_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
        "standardized_file_sha256": sha256_file(output),
        "standardized_relpath": str(output.relative_to(LOCAL).as_posix()),
        "resampler": contract["resampler"] if sr != contract["sample_rate"] else "identity",
        "resampler_quality": contract["resampler_quality"] if sr != contract["sample_rate"] else "not_applicable",
        **metrics,
    }


def _groups_after_duplicate_union(rows: list[dict[str, Any]]) -> None:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo

    seen: dict[str, str] = {}
    for row in rows:
        group = str(row["group_id"])
        h = str(row["window_sha256"])
        if h in seen:
            union(group, seen[h])
        else:
            seen[h] = group
        find(group)
    members: dict[str, list[str]] = defaultdict(list)
    for group in list(parent):
        members[find(group)].append(group)
    stable_names = {
        root: hashlib.sha256("\0".join(sorted(values)).encode()).hexdigest()
        for root, values in members.items()
    }
    for row in rows:
        row["original_group_id"] = row["group_id"]
        row["group_id"] = stable_names[find(str(row["group_id"]))]


def phase_p2() -> dict[str, Any]:
    started = time.monotonic()
    allow_rows, by_path, context = check_allowlist()
    contract = context["contract"]
    resource = _apply_windows_resource_profile()
    if resource.get("priority")!="AboveNormal":
        raise RuntimeError("Windows AboveNormal process priority could not be applied")
    if not isinstance(resource.get("affinity"),list) or not resource["affinity"] or len(resource["affinity"])>4:
        raise RuntimeError("CPU affinity could not be constrained to at most four logical CPUs")
    actual_versions={name:version(name) for name in contract["dependencies"] if name!="python"}
    actual_versions["python"]=platform.python_version()
    if actual_versions!=contract["dependencies"]:
        raise RuntimeError(f"dependency versions do not match frozen contract: {actual_versions}")
    source_bytes = sum((context["root"] / Path(*PurePosixPath(r["source_relative_path"]).parts)).stat().st_size for r in allow_rows)
    estimated = source_bytes * 3 + 128 * 1024 * 1024
    free = shutil.disk_usage(ATTEMPT).free
    if free < estimated:
        raise RuntimeError(f"insufficient disk for P2: need approximately {estimated} bytes")
    memory_limit = int(contract["resource_profile"]["memory_limit_mb"]) * 1024 * 1024
    if memory_limit > 4 * 1024 * 1024 * 1024:
        raise RuntimeError("configured memory ceiling exceeds the plan's 4 GiB limit")
    system_facts=_system_facts()
    if system_facts.get("available_ram_bytes") and memory_limit>int(system_facts["available_ram_bytes"]*0.6):
        raise RuntimeError("configured memory ceiling exceeds 60% of currently available RAM")
    inventory={r["source_relative_path"]:r for r in read_csv(ATTEMPT/"inventory.csv")}
    max_frames=max(int(inventory[r["source_relative_path"]]["frames"]) for r in allow_rows)
    worker_count=min(4,int(contract["resource_profile"]["max_workers"]))
    peak_estimate=worker_count*((max_frames*4*3)+(64*1024*1024))+(128*1024*1024)
    if peak_estimate>memory_limit:
        raise RuntimeError(f"estimated worker memory {peak_estimate} exceeds configured ceiling {memory_limit}")
    std_dir = ATTEMPT / "standardized"
    std_dir.mkdir(parents=True, exist_ok=True)
    payloads=[]
    for row in allow_rows:
        rel=row["source_relative_path"]
        output=std_dir / f"{row['source_file_id']}.f32"
        payloads.append((rel,str(context["root"] / Path(*PurePosixPath(rel).parts)),str(output),row["sha256"],contract))
    # Workers decode independent allowlisted files; results are persisted in canonical allowlist order.
    with ProcessPoolExecutor(max_workers=min(4,int(contract["resource_profile"]["max_workers"]))) as pool:
        results=list(pool.map(_decode_one,payloads,chunksize=4))
    by_std={r["source_relative_path"]:r for r in results}
    file_ledger=[]; candidates=[]; exclusions=[]
    window_n=int(contract["window_samples"])
    for row in allow_rows:
        rel=row["source_relative_path"]; record=by_std[rel]
        reason=[]
        if not record["finite"]: reason.append("non_finite_samples")
        if record["exact_silence"]: reason.append("exact_silence")
        if record["near_silence"]: reason.append("near_silence")
        if record["standardized_samples"] < window_n: reason.append("duration_below_one_window")
        frow={**row,**record,"cleaning_status":"REJECT" if reason else "RETAIN","cleaning_reason":";".join(reason)}
        file_ledger.append(frow)
        if reason:
            exclusions.append({"source_file_id":row["source_file_id"],"source_relative_path":rel,"sha256":row["sha256"],"reason":";".join(reason)})
            continue
        std_path=LOCAL / record["standardized_relpath"]
        wave=np.memmap(std_path,dtype="<f4",mode="r",shape=(record["standardized_samples"],))
        for start in range(0,len(wave)-window_n+1,window_n):
            window=np.asarray(wave[start:start+window_n],dtype="<f4")
            whash=hashlib.sha256(window.tobytes()).hexdigest()
            metrics=_audio_metrics(window,contract)
            wreason=[]
            if metrics["exact_silence"]: wreason.append("exact_silence")
            if metrics["near_silence"]: wreason.append("near_silence")
            candidates.append({
                "clip_id":f"{row['source_file_id']}__s{start:012d}__n{window_n:08d}",
                "source_id":row["source_id"],"revision":row["revision"],
                "source_file_id":row["source_file_id"],"source_relative_path":rel,
                "source_sha256":row["sha256"],"lineage_source_id":row["lineage_source_id"],
                "lineage_relative_path":row["lineage_relative_path"],
                "lineage_sample_offset":int(row["lineage_sample_offset"]) if row["lineage_sample_offset"] else "",
                "group_id":row["group_id"],"label":int(row["label"]),"category":row["category"],
                "start_sample_16k":start,"n_samples":window_n,"window_sha256":whash,
                "standardized_relpath":record["standardized_relpath"],"standardized_samples":record["standardized_samples"],
                "window_silent":metrics["exact_silence"],"window_near_silent":metrics["near_silence"],
                "window_clipped":metrics["clipped"],"window_dc_offset":metrics["dc_offset"],
                "candidate_status":"REJECT" if wreason else "RETAIN",
                "cleaning_reason":";".join(wreason),
            })
        del wave
    _groups_after_duplicate_union(candidates)
    # Duplicate hashes are deterministically represented; all exact duplicates share one group.
    counts=Counter(r["window_sha256"] for r in candidates)
    for row in candidates:
        row["duplicate_count"]=counts[row["window_sha256"]]
    file_fields=list(file_ledger[0]) if file_ledger else []
    candidate_fields=list(candidates[0]) if candidates else []
    write_csv(ATTEMPT/"mechanical_ledger.csv",file_ledger,file_fields)
    write_csv(ATTEMPT/"candidate_ledger.csv",candidates,candidate_fields)
    retained=[r for r in candidates if r["candidate_status"]=="RETAIN"]
    write_csv(ATTEMPT/"retained_sample_index.csv",retained,candidate_fields)
    write_csv(ATTEMPT/"p2_exclusions.csv",exclusions,["source_file_id","source_relative_path","sha256","reason"])
    summary={
        "attempt_id":ATTEMPT_ID,"phase":"P2","state":"PASS",
        "allowlist_sha256":sha256_file(ALLOWLIST),"allowlisted_files":len(allow_rows),
        "standardized_files":len(results),"candidate_rows":len(candidates),"retained_rows":len(retained),
        "excluded_files":len(exclusions),"candidate_labels":dict(Counter(str(r["label"]) for r in retained)),
        "candidate_categories":dict(Counter(r["category"] for r in retained)),
        "unique_source_groups":len({r["group_id"] for r in retained}),
        "exact_duplicate_candidate_rows":sum(n-1 for n in counts.values() if n>1),
        "excluded_reasons":dict(Counter(x["reason"] for x in exclusions)),
        "mechanical_ledger_sha256":sha256_file(ATTEMPT/"mechanical_ledger.csv"),
        "candidate_ledger_sha256":sha256_file(ATTEMPT/"candidate_ledger.csv"),
        "retained_index_sha256":sha256_file(ATTEMPT/"retained_sample_index.csv"),
        "bytes_estimate":estimated,"free_bytes_before":free,"resource_settings":resource,
        "resource_profile":contract["resource_profile"],"estimated_peak_memory_bytes":peak_estimate,"python":sys.version.split()[0],
        "platform":platform.platform(),"system_facts":_system_facts(),"library_versions":{
            "numpy":np.__version__,"soundfile":sf.__version__,"libsndfile":sf.__libsndfile_version__,"soxr":soxr.__version__,
        },"elapsed_seconds":round(time.monotonic()-started,3),
    }
    write_json(ATTEMPT/"p2_summary.json",summary)
    return summary


def _split_groups(rows: list[dict[str, str]], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Deterministic group assignment minimizing row, class and category imbalance."""
    names=list(fractions)
    strata=sorted({f"{r['label']}::{r['category']}" for r in rows})
    stratum_index={s:i for i,s in enumerate(strata)}
    groups: dict[str,np.ndarray]={}
    for r in rows:
        key=r["group_id"]
        groups.setdefault(key,np.zeros(len(strata),dtype=np.float64))[stratum_index[f"{r['label']}::{r['category']}"]]+=1
    vectors=list(groups.values()); keys=list(groups)
    total=np.sum(vectors,axis=0); targets=np.array([fractions[n] for n in names])[:,None]*total[None,:]
    scales=np.maximum(targets,1.0)
    rng=np.random.default_rng(seed)
    best=None; best_cost=float("inf")
    for restart in range(64):
        tie=rng.random(len(keys))
        order=sorted(range(len(keys)),key=lambda i:(-float(vectors[i].sum()),tie[i],keys[i]))
        counts=np.zeros_like(targets); assignment={}
        for idx in order:
            vector=vectors[idx]; choices=[]
            for part,name in enumerate(names):
                trial=counts.copy(); trial[part]+=vector
                cost=float(np.sum(((trial-targets)/scales)**2))
                cost+=sum(0.0001 for other in range(len(names)) if other!=part and counts[other].sum()==0)
                choices.append((cost,part))
            _,part=min(choices)
            assignment[keys[idx]]=names[part]; counts[part]+=vector
        # Pairwise whole-group moves improve row fractions without splitting groups.
        improved=True
        while improved:
            improved=False
            base_cost=float(np.sum(((counts-targets)/scales)**2))
            for key in sorted(keys):
                src=names.index(assignment[key]); vector=groups[key]
                if any(counts[src,j]-vector[j] <= 0 for j,s in enumerate(strata) if s.startswith("1::")):
                    continue
                for dst in range(len(names)):
                    if dst==src: continue
                    trial=counts.copy(); trial[src]-=vector; trial[dst]+=vector
                    cost=float(np.sum(((trial-targets)/scales)**2))
                    if cost+1e-12<base_cost:
                        assignment[key]=names[dst]; counts=trial; improved=True; base_cost=cost; break
                if improved: break
        # train and validation must each retain every class where class groups permit.
        required_labels={r["label"] for r in rows}
        valid=True
        for part in ("train","val"):
            assigned={r["label"] for r in rows if assignment[r["group_id"]]==part}
            if assigned!=required_labels: valid=False; break
        if valid:
            cost=float(np.sum(((counts-targets)/scales)**2))
            if cost<best_cost: best,best_cost=assignment,cost
    if best is None:
        raise RuntimeError("no group-preserving assignment satisfies train/validation class coverage")
    return best


def phase_p3() -> dict[str, Any]:
    verify_p0()
    contract,_=load_local_config()
    p2=json.loads((ATTEMPT/"p2_summary.json").read_text(encoding="utf-8"))
    if p2.get("state")!="PASS" or sha256_file(ATTEMPT/"retained_sample_index.csv")!=p2.get("retained_index_sha256"):
        raise RuntimeError("P3 is blocked: P2 evidence is missing, failed, or changed")
    rows=read_csv(ATTEMPT/"retained_sample_index.csv")
    if not rows:
        result={"attempt_id":ATTEMPT_ID,"phase":"P3","state":"FAIL","reason":"no retained candidates"}
        write_json(ATTEMPT/"p3_stop.json",result); return result
    labels=Counter(r["label"] for r in rows)
    if set(labels)!={"0","1"}:
        result={"attempt_id":ATTEMPT_ID,"phase":"P3","state":"FAIL","reason":"binary class coverage infeasible before group assignment","candidate_rows":len(rows),"label_rows":dict(labels),"groups":len({r['group_id'] for r in rows}),"test_audio_opened":False,"split_manifests_written":False}
        write_json(ATTEMPT/"p3_stop.json",result)
        return result
    contract,_=load_local_config()
    assignment=_split_groups(rows,contract["split_fractions"],int(contract["seed"]))
    partitions={name:[] for name in contract["split_fractions"]}
    for row in rows:
        partitions[assignment[row["group_id"]]].append({**row,"split":assignment[row["group_id"]]})
    for name in ("train","val","test"):
        part=partitions[name]
        if not part:
            raise RuntimeError(f"empty {name} split")
        write_csv(ATTEMPT/f"{name}.csv",part,list(part[0]))
    manifest_hashes={n:sha256_file(ATTEMPT/f"{n}.csv") for n in partitions}
    frozen={"attempt_id":ATTEMPT_ID,"corpus_id":CORPUS_ID,"split_id":SPLIT_ID,"seed":contract["seed"],"fractions":contract["split_fractions"],"manifest_sha256":manifest_hashes,"test_feature_cache_created":False,"test_audio_opened_after_freeze":False}
    write_json(ATTEMPT/"FROZEN.json",frozen)
    return {"attempt_id":ATTEMPT_ID,"phase":"P3","state":"PASS","frozen":frozen}


def _mel_db(window: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    import librosa
    x=np.asarray(window,dtype=np.float32)
    power=librosa.feature.melspectrogram(
        y=x,sr=cfg["sample_rate"],n_fft=cfg["frontend"]["n_fft"],
        hop_length=cfg["frontend"]["hop_length"],win_length=cfg["frontend"]["win_length"],
        window=cfg["frontend"]["window"],center=cfg["frontend"]["center"],
        power=cfg["frontend"]["power"],n_mels=cfg["frontend"]["n_mels"],
        fmin=cfg["frontend"]["fmin"],fmax=cfg["frontend"]["fmax"],htk=True,norm="slaney",dtype=np.float32)
    if power.shape!=(64,28): raise ValueError(f"unexpected feature shape: {power.shape}")
    return np.asarray(librosa.power_to_db(power,ref=cfg["frontend"]["db_reference"],amin=cfg["frontend"]["amin"],top_db=None),dtype=np.float32)


def phase_p4() -> dict[str, Any]:
    verify_p0()
    frozen_path=ATTEMPT/"FROZEN.json"
    if not frozen_path.is_file(): raise RuntimeError("P4 is blocked: P3 split is not frozen")
    frozen=json.loads(frozen_path.read_text(encoding="utf-8"))
    cfg,_=load_local_config()
    if not frozen.get("manifest_sha256") or frozen.get("split_id")!=SPLIT_ID: raise RuntimeError("invalid P3 freeze")
    for name,digest in frozen["manifest_sha256"].items():
        if sha256_file(ATTEMPT/f"{name}.csv")!=digest: raise RuntimeError(f"frozen split manifest changed: {name}")
    cfg,_=load_local_config(); out=ATTEMPT/"training_package"; out.mkdir(parents=True,exist_ok=True)
    train=read_csv(ATTEMPT/"train.csv"); val=read_csv(ATTEMPT/"val.csv")
    ntrain,nval=len(train),len(val)
    train_raw=np.memmap(ATTEMPT/"train_features.unscaled.f32",dtype="<f4",mode="w+",shape=(ntrain,1,64,28))
    val_raw=np.memmap(ATTEMPT/"val_features.unscaled.f32",dtype="<f4",mode="w+",shape=(nval,1,64,28))
    def write_rows(rows: list[dict[str,str]], target: np.memmap) -> None:
        for i,row in enumerate(rows):
            wave=np.memmap(LOCAL/row["standardized_relpath"],dtype="<f4",mode="r",shape=(int(row["standardized_samples"]),))
            start=int(row["start_sample_16k"]); db=_mel_db(wave[start:start+7936],cfg)
            target[i,0]=db; del wave
    write_rows(train,train_raw); write_rows(val,val_raw); train_raw.flush(); val_raw.flush()
    sums=np.zeros(64,dtype=np.float64); sums2=np.zeros(64,dtype=np.float64); cells=0
    for i in range(ntrain):
        x=np.asarray(train_raw[i,0],dtype=np.float64); sums+=x.sum(axis=1); sums2+=(x*x).sum(axis=1); cells+=x.shape[1]
    mean=sums/cells; var=np.maximum(sums2/cells-mean*mean,0.0); std=np.sqrt(var)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0): raise RuntimeError("invalid training-only normalizer")
    train_ids=[r["clip_id"] for r in train]; train_hash=hashlib.sha256("\n".join(train_ids).encode()).hexdigest()
    np.savez(out/"normalizer.npz",mean=mean.astype(np.float32),std=std.astype(np.float32),training_membership_sha256=train_hash,feature_cells_per_band=cells)
    train_features=np.memmap(out/"train_features.f32",dtype="<f4",mode="w+",shape=(ntrain,1,64,28))
    val_features=np.memmap(out/"val_features.f32",dtype="<f4",mode="w+",shape=(nval,1,64,28))
    for i in range(ntrain): train_features[i,0]=(np.asarray(train_raw[i,0],dtype=np.float32)-mean[:,None])/std[:,None]
    for i in range(nval): val_features[i,0]=(np.asarray(val_raw[i,0],dtype=np.float32)-mean[:,None])/std[:,None]
    train_features.flush(); val_features.flush()
    label_counts=Counter(int(r["label"]) for r in train); total=len(train)
    if set(label_counts)!={0,1}: raise RuntimeError("training rows do not contain both classes")
    weights={str(label):total/(2*count) for label,count in sorted(label_counts.items())}
    write_json(out/"class_weights.json",{"weights":weights,"training_membership_sha256":train_hash,"label_counts":dict(label_counts)})
    train_package=[{**r,"feature_cache_file":"train_features.f32","feature_cache_offset":i} for i,r in enumerate(train)]
    val_package=[{**r,"feature_cache_file":"val_features.f32","feature_cache_offset":i} for i,r in enumerate(val)]
    write_csv(out/"train.csv",train_package,list(train_package[0])); write_csv(out/"val.csv",val_package,list(val_package[0]))
    write_json(out/"frontend.json",{"sample_rate":cfg["sample_rate"],**cfg["frontend"]})
    del train_raw,val_raw,train_features,val_features
    for p in (ATTEMPT/"train_features.unscaled.f32",ATTEMPT/"val_features.unscaled.f32"): p.unlink(missing_ok=True)
    for name,shape in (("train_features.f32",[ntrain,1,64,28]),("val_features.f32",[nval,1,64,28])):
        if (out/name).stat().st_size!=int(np.prod(shape))*4: raise RuntimeError(f"feature byte-size mismatch: {name}")
    return {"attempt_id":ATTEMPT_ID,"phase":"P4","state":"PASS","train_rows":ntrain,"val_rows":nval,"train_shape":[ntrain,1,64,28],"val_shape":[nval,1,64,28],"training_membership_sha256":train_hash}


def phase_p5() -> dict[str, Any]:
    verify_p0()
    out=ATTEMPT/"training_package"
    if not (out/"train_features.f32").is_file() or not (out/"val_features.f32").is_file(): raise RuntimeError("P5 is blocked: P4 package artifacts are missing")
    cfg,_=load_local_config()
    train_rows=read_csv(out/"train.csv"); val_rows=read_csv(out/"val.csv")
    if not train_rows or not val_rows: raise RuntimeError("P5 package requires nonempty train and validation manifests")
    if any(int(r["feature_cache_offset"])!=i or r["feature_cache_file"]!="train_features.f32" for i,r in enumerate(train_rows)):
        raise RuntimeError("train manifest/cache offsets do not align")
    if any(int(r["feature_cache_offset"])!=i or r["feature_cache_file"]!="val_features.f32" for i,r in enumerate(val_rows)):
        raise RuntimeError("validation manifest/cache offsets do not align")
    if {r["label"] for r in train_rows}!={"0","1"} or {r["label"] for r in val_rows}!={"0","1"}:
        raise RuntimeError("train and validation manifests must contain both labels")
    for name,rows in (("train_features.f32",train_rows),("val_features.f32",val_rows)):
        expected=len(rows)*64*28*4
        if (out/name).stat().st_size!=expected: raise RuntimeError(f"feature shape/byte count mismatch: {name}")
    entries=[]
    for p in sorted(x for x in out.rglob('*') if x.is_file() and x.name!="manifest.json"):
        entries.append({"path":p.relative_to(out).as_posix(),"bytes":p.stat().st_size,"sha256":sha256_file(p)})
    manifest={"schema_version":1,"study_id":"study-v6-0","attempt_id":ATTEMPT_ID,"corpus_id":CORPUS_ID,"split_id":SPLIT_ID,"cache_id":CACHE_ID,"files":entries,"test_audio_in_package":False,"source_audio_in_package":False}
    manifest["package_sha256"]=canonical_json_hash(manifest)
    write_json(out/"manifest.json",manifest)
    # Read-only preflight: verify every declared package member and every row/cache alignment.
    for item in entries:
        p=out/Path(*PurePosixPath(item["path"]).parts)
        if p.stat().st_size!=item["bytes"] or sha256_file(p)!=item["sha256"]: raise RuntimeError(f"package integrity failed: {item['path']}")
    return {"attempt_id":ATTEMPT_ID,"phase":"P5","state":"PASS","package_sha256":manifest["package_sha256"],"file_count":len(entries)}


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("preflight","p1","p2","p3","p4","p5"))
    args=parser.parse_args()
    try:
        if args.phase=="preflight":
            rows,_,_=check_allowlist(); print(json.dumps({"state":"PASS","allowlist_rows":len(rows)})); return 0
        result={"p1":phase_p1,"p2":phase_p2,"p3":phase_p3,"p4":phase_p4,"p5":phase_p5}[args.phase]()
        print(json.dumps(result,ensure_ascii=False,allow_nan=False))
        return 0 if result.get("state")=="PASS" else 2
    except Exception as exc:
        fail={"attempt_id":ATTEMPT_ID,"phase":args.phase.upper(),"state":"FAIL","error":type(exc).__name__,"message":str(exc)}
        write_json(ATTEMPT/f"{args.phase}_stop.json",fail)
        print(json.dumps(fail,ensure_ascii=False))
        return 2


if __name__=="__main__":
    raise SystemExit(main())
