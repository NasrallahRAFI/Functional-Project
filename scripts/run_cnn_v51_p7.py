"""Write the current V5.1 phase gate ledger and hash-only handoff attempt."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys

STUDY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STUDY_ROOT.parents[1]
sys.path.insert(0, str(STUDY_ROOT / "src"))

from dronedet.cnn_v51.phase_p7 import write_p7_handoff  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-membership", type=Path, required=True)
    parser.add_argument("--p5-summary", type=Path, required=True)
    parser.add_argument("--p6-summary", type=Path, required=True)
    args = parser.parse_args()
    attempts_root = PROJECT_ROOT / "local" / "study-v5-1" / "attempts"
    output = args.output.resolve()
    try:
        output.relative_to(attempts_root.resolve())
    except ValueError as exc:
        raise SystemExit(f"P7 output must stay under ignored attempt directory {attempts_root}") from exc
    registry = json.loads((PROJECT_ROOT / "repository" / "registry" / "studies" / "study-v5-1.json").read_text(encoding="utf-8"))
    phase_states = {key: value for key, value in registry["preparation_gates"].items()
                    if key in {"A0", "P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"}}
    p5 = json.loads(args.p5_summary.read_text(encoding="utf-8"))
    p6 = json.loads(args.p6_summary.read_text(encoding="utf-8"))
    p5_state = "PASS" if p5.get("A_chk", {}).get("state") == "PASS" and p5.get("B6", {}).get("state") == "PASS" else "FAIL"
    phase_states["P5"] = p5_state
    phase_states["P6"] = "PASS" if p6.get("state") == "PASS" else p6.get("state", "NOT_RUN")
    phase_states["P7"] = "NOT_RUN"
    implementation = sorted((STUDY_ROOT / "src" / "dronedet" / "cnn_v51").glob("*.py"))
    implementation += sorted(path for path in (STUDY_ROOT / "scripts").glob("run_cnn_v51_*.py"))
    implementation += [STUDY_ROOT / "config" / "v51.yaml", STUDY_ROOT / "requirements-v51.txt"]
    environment_snapshot = args.p6_summary.resolve().parent / "environment_snapshot.json"
    if not environment_snapshot.exists():
        packages = {}
        for distribution in ("numpy", "pandas", "scipy", "soundfile", "soxr", "librosa",
                             "scikit-learn", "PyYAML", "OSQP", "joblib", "tqdm", "torch"):
            try:
                packages[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                packages[distribution] = None
        snapshot = {"python": sys.version, "implementation": platform.python_implementation(),
                    "platform": platform.platform(), "executable": sys.executable,
                    "packages": packages, "p6_summary_sha256": _sha256(args.p6_summary)}
        environment_snapshot.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8", newline="\n")
    implementation.append(environment_snapshot)
    result = write_p7_handoff(
        output, phase_states=phase_states,
        plan_path=STUDY_ROOT / "docs" / "v5.1" / "DATA_PREPARATION_CNN_V5_1_FINAL.md",
        contract_path=STUDY_ROOT / "docs" / "v5.1" / "DATA_PREPARATION_CNN_V5_1_CONTRACT.json",
        implementation_files=implementation,
        report_path=STUDY_ROOT / "reports" / "v5.1" / "DATA_PREPARATION_CNN_V5_1_REPORT.md",
        frozen_membership_path=args.frozen_membership,
        evidence={"P5": {"state": phase_states["P5"], "summary_sha256": _sha256(args.p5_summary)},
                  "P6": {"state": phase_states["P6"], "summary_sha256": _sha256(args.p6_summary),
                         "gates": p6.get("gates"), "stream_files": p6.get("stream_files"),
                         "scored_windows": p6.get("scored_windows"),
                         "sealed_access": p6.get("sealed_access")}},
    )
    if result["state"] == "PASS":
        registry["preparation_gates"]["P5"] = phase_states["P5"]
        registry["preparation_gates"]["P6"] = phase_states["P6"]
        registry["preparation_gates"]["P7"] = "PASS"
        registry["preparation_status"] = "COMPLETE"
        registry["status"] = "preparation-complete"
        registry["plan_status"] = "O0-A6 preparation phases A0/P0-P7 complete; future training, threshold activation, runtime changes and held-out evaluation remain unauthorized and NOT_RUN."
        registry["attempt_id"] = output.name
        registry_path = PROJECT_ROOT / "repository" / "registry" / "studies" / "study-v5-1.json"
        registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["state"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
