"""Fast V5.1 P5: same artifacts as run_cnn_v51_p5.py, built with parity-preserving speedups.

  --selftest                      synthetic parity checks vs the original functions (no data needed)
  --mode gates --reuse-p5 DIR     re-run A-chk + B6 only from a verified existing P5 attempt
  --mode full  [--workers N]      full rebuild with fast pair ranking + batched band power
  --verify-against ORACLE_DIR     compare resulting artifact hashes / p5_summary.json to the oracle

Place next to run_cnn_v51_p5.py in scripts/.
"""

from __future__ import annotations

import os
import sys

if "--workers" in sys.argv:          # thread pinning must happen before numpy is imported
    try:
        if int(sys.argv[sys.argv.index("--workers") + 1]) > 1:
            for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[_v] = "1"
    except (ValueError, IndexError):
        pass

import argparse
import hashlib
import json
import time
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STUDY_ROOT.parents[1]
sys.path.insert(0, str(STUDY_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _p5_fast as fast  # noqa: E402
from dronedet.cnn_v51.artifacts import read_csv  # noqa: E402
from dronedet.cnn_v51.config import load_v51_config  # noqa: E402
from dronedet.cnn_v51 import phase_p5 as p5  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selftest() -> int:
    import numpy as np
    rng = np.random.default_rng(7)
    rows = []
    for i in range(400):
        label = int(i % 3 == 0)
        rows.append({"clip_id": f"clip_{i:05d}", "split": "train", "kept": True, "label": label,
                     "group_key": f"g{i % 37}", "negative_stratum": None if label else f"N{1 + i % 5}",
                     "a_chk_band_100_4000_power": 1.0})
    ref = fast.ORIGINAL_A_CHECK_PAIRS
    want = [(b["clip_id"], d["clip_id"]) for b, d in ref(rows)]
    for workers in (1, 3):
        fast._pair_memo.clear()
        fast._PARALLEL_THRESHOLD = 0
        got = [(b["clip_id"], d["clip_id"]) for b, d in fast.fast_a_check_pairs(rows, workers=workers)]
        print(f"pair ranking workers={workers}: {'IDENTICAL' if got == want else 'MISMATCH'} ({len(got)} pairs)")
        if got != want:
            return 1
    class Cfg:  # minimal stand-in with the V5.1 window geometry
        win_samples, hop, sr = 7936, 256, 16000
    for length in (16000, 16000 + 777, 48000):
        x = (rng.standard_normal(length) * 0.05).astype(np.float32)
        frames = 1 + (length - 1024) // 256
        n = frames - 28 + 1
        a = fast.crop_band_powers(x, Cfg, n, block=7)
        b = [p5._band_power(x[k * 256:k * 256 + 7936], 16000) for k in range(n)]
        print(f"band power length={length}: {'BIT-IDENTICAL' if a == b else 'MISMATCH'} ({n} crops)")
        if a != b:
            return 1
    print("selftest PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--mode", choices=("full", "gates"), default="full")
    parser.add_argument("--frozen-attempt", type=Path)
    parser.add_argument("--source-inventory", type=Path)
    parser.add_argument("--p4-attempt", type=Path)
    parser.add_argument("--config", type=Path, default=STUDY_ROOT / "config" / "v51.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reuse-p5", type=Path)
    parser.add_argument("--workers", type=int, default=1, help="file-loop processes (full mode); parity-test before use")
    parser.add_argument("--pair-workers", type=int, default=None)
    parser.add_argument("--verify-against", type=Path)
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    for name in ("frozen_attempt", "source_inventory", "p4_attempt", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    if args.mode == "gates" and args.reuse_p5 is None:
        parser.error("--mode gates requires --reuse-p5")

    attempts_root = (PROJECT_ROOT / "local" / "study-v5-1" / "attempts").resolve()
    frozen_attempt, p4_attempt, output = (p.resolve() for p in (args.frozen_attempt, args.p4_attempt, args.output))
    checked = [("frozen attempt", frozen_attempt), ("P4 attempt", p4_attempt), ("P5 output", output)]
    if args.reuse_p5:
        checked.append(("reused P5 attempt", args.reuse_p5.resolve()))
    for label, path in checked:
        try:
            path.relative_to(attempts_root)
        except ValueError as exc:
            raise SystemExit(f"{label} must stay under ignored attempt directory {attempts_root}") from exc
    if output.exists():
        raise SystemExit(f"refusing to overwrite P5 attempt: {output}")

    frozen = json.loads((frozen_attempt / "FROZEN.json").read_text(encoding="utf-8"))
    p5.validate_p5_authorization(frozen)
    for filename in ("train.csv", "val.csv", "test.csv", "ood.csv"):
        if _sha256(frozen_attempt / filename) != frozen["artifact_sha256"][filename]:
            raise SystemExit(f"frozen membership artifact hash mismatch: {filename}")
    p4_summary = json.loads((p4_attempt / "p4_summary.json").read_text(encoding="utf-8"))
    p4_weights = json.loads((p4_attempt / "weight_fit.json").read_text(encoding="utf-8"))
    expected_weights_hash = p4_summary.get("files_sha256", {}).get("weight_fit.json")
    if not expected_weights_hash or _sha256(p4_attempt / "weight_fit.json") != expected_weights_hash:
        raise SystemExit("P4 weight-fit artifact hash differs from its passing P4 summary")
    if p4_weights.get("frozen_membership_sha256") != frozen["membership_sha256"]:
        raise SystemExit("P4 artifact is bound to a different frozen membership")
    if p4_weights.get("train_manifest_sha256") != frozen["artifact_sha256"]["train.csv"]:
        raise SystemExit("P4 artifact is bound to a different train manifest")
    required_p4 = {"R-LED", "B0", "B1", "B2", "B3_B4"}
    if required_p4 - set(p4_summary["gates"]) or any(p4_summary["gates"][g] != "PASS" for g in required_p4):
        raise SystemExit("P5 requires passing P4 identity, reference and weight gates")

    train = read_csv(frozen_attempt / "train.csv", "train.csv")
    val = read_csv(frozen_attempt / "val.csv", "val.csv")
    test = read_csv(frozen_attempt / "test.csv", "test.csv")
    ood = read_csv(frozen_attempt / "ood.csv", "ood.csv")
    inventory = read_csv(args.source_inventory, "inventory_v51.csv")
    config = load_v51_config(args.config)
    local_paths = json.loads((PROJECT_ROOT / "local" / "study-v5-1" / "paths.json").read_text(encoding="utf-8"))
    roots: dict[str, Path] = {}
    for source in {row["source"] for row in train + val}:
        source_input = config.inputs.get(source)
        if not source_input or not source_input.get("path_key") or source_input["path_key"] not in local_paths:
            raise SystemExit(f"missing registered local root binding for source {source}")
        root = Path(local_paths[source_input["path_key"]])
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        root = root.resolve()
        registry = json.loads((PROJECT_ROOT / "repository" / "registry" / "sources"
                               / f"{source_input['source_revision']}.json").read_text(encoding="utf-8"))
        registered = Path(registry["original"])
        if not registered.is_absolute():
            registered = PROJECT_ROOT / registered
        if root != registered.resolve():
            raise SystemExit(f"configured {source} root differs from registered source root")
        roots[source] = root

    def resolve_source(source_row: dict) -> Path:
        root = roots[str(source_row["source"])]
        path = root.joinpath(*str(source_row["relative_path"]).split("/")).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise SystemExit("inventory path escapes its registered source root") from exc
        return path

    fast.install_fast_pairs(args.pair_workers)
    started = time.perf_counter()
    if args.mode == "gates":
        written = fast.rerun_gates(args.reuse_p5.resolve(), output, train_rows=train, frozen=frozen,
                                   p4_weights=p4_weights, inventory_rows=inventory,
                                   config=config.frontend, path_resolver=resolve_source)
    else:
        result = fast.build_p5_cache_fast(
            train, val, inventory,
            sealed_source_file_ids={row["source_file_id"] for row in test + ood},
            train_manifest_sha256=frozen["artifact_sha256"]["train.csv"],
            val_manifest_sha256=frozen["artifact_sha256"]["val.csv"],
            frozen_membership_sha256=frozen["membership_sha256"],
            config=config.frontend, path_resolver=resolve_source, workers=args.workers)
        weights = {c: float(w) for c, w in zip(p4_weights["clip_ids"], p4_weights["w_train"])}
        result["b6"] = p5.b6_level_gate(train, result["band_lookup"], weights)
        written = p5.write_p5_artifacts(output, result, config=config.frontend)
    elapsed = time.perf_counter() - started

    parity = None
    if args.verify_against:
        oracle = json.loads((args.verify_against / "p5_summary.json").read_text(encoding="utf-8"))
        diff = sorted(name for name, digest in oracle["artifact_sha256"].items()
                      if written["artifact_sha256"].get(name) != digest)
        parity = {"oracle": str(args.verify_against), "mismatched_artifacts": diff,
                  "p5_summary_identical": _sha256(args.verify_against / "p5_summary.json")
                  == written["artifact_sha256"]["p5_summary.json"]}
    print(json.dumps({"state": written["state"], "mode": args.mode, "elapsed_s": round(elapsed, 1),
                      "parity": parity, "artifact_sha256": written["artifact_sha256"]},
                     sort_keys=True, separators=(",", ":")))
    if parity and (parity["mismatched_artifacts"] or not parity["p5_summary_identical"]):
        return 3
    return 0 if written["state"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
