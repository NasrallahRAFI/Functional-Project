"""Stage the allow-listed V5.1 training inputs with provenance checks.

This tool never discovers inputs by globbing. Each file is resolved from a
bound P5/P4 summary or the frozen split registry and checked before copying.
Outputs belong under the machine-local local/study-v5-1 tree, never Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT / "workspaces" / "study-v5-1"
ATTEMPT = ROOT / "local/study-v5-1/attempts/v51-budget-1g-a5"
P5_DIR = ATTEMPT / "p5-o0-a6-20261128T144500Z"
P4_DIR = ATTEMPT / "p4"
P7_DIR = ATTEMPT / "p7-o0-a6-20261128T134906Z"
SPLIT_REGISTRY = ROOT / "repository/registry/splits/split-008.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_name(name: str) -> None:
    lowered = name.lower().replace("\\", "/")
    forbidden = ("test", "ood", "raw", "reservoir", "quarantin")
    if any(token in lowered for token in forbidden):
        raise ValueError(f"forbidden staged path: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "local/study-v5-1/package")
    args = parser.parse_args()
    output = args.output.resolve()
    local_root = (ROOT / "local/study-v5-1").resolve()
    if local_root not in output.parents:
        raise ValueError("package output must remain under local/study-v5-1")
    if output.exists() and any(output.iterdir()):
        prior_manifest = output / "package_manifest.json"
        if not prior_manifest.is_file():
            raise FileExistsError(f"refusing to overwrite unmanaged package directory: {output}")
        prior = read_json(prior_manifest)
        for item in prior.get("files", []):
            prior_file = output / item["path"]
            if not prior_file.is_file() or sha256(prior_file) != item["sha256"]:
                raise ValueError(f"existing package member failed integrity check: {item['path']}")
        recorded = {"package_manifest.json", *(item["path"] for item in prior.get("files", []))}
        actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
        if actual != recorded:
            raise ValueError("existing package contains unrecorded files; refusing to continue")

    p5_path = P5_DIR / "p5_summary.json"
    p4_path = P4_DIR / "p4_summary.json"
    p7_path = P7_DIR / "handoff_manifest.json"
    p5, p4, p7 = read_json(p5_path), read_json(p4_path), read_json(p7_path)
    split = read_json(SPLIT_REGISTRY)

    expected_identity = "81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa"
    expected_plan = "a9b0f30d7ea3c93a780fe97cbd1dc0a8a2d510439d61e75a0b11b28d540ddfbf"
    expected_contract = "b4626fbff73437418e4a3185ffb1a6d2460cc23e6b1aa9bf5e868a77ac7568a4"
    checks = {
        "P5 A-chk": p5.get("A_chk", {}).get("state") == "PASS",
        "P5 B6": p5.get("B6", {}).get("state") == "PASS",
        "P5 split identity": p5.get("frozen_membership_sha256") == expected_identity,
        "P5 amendment parent plan": p5.get("amendment", {}).get("parent_plan_sha256")
        == "6a27c99f960e4e0520709216cf204e5890eca6e30ebbb438d7934f300af9f5a1",
        "P5 contract binding": p5.get("contract_sha256") == expected_contract,
        "P4 state": p4.get("state") == "PASS",
        "P7 state": p7.get("state") == "PASS" and p7.get("phase") == "P7",
        "P7 plan binding": p7.get("plan_sha256") == expected_plan,
        "P7 contract binding": p7.get("contract_sha256") == expected_contract,
        "P7 split identity": p7.get("frozen_membership_sha256") == expected_identity,
        "split identity": split.get("full_manifest_sha256") == expected_identity,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("identity checks failed: " + ", ".join(failed))

    split_files = {item["path"]: item for item in split["files"]}
    entries: list[dict] = []

    def add(source: Path, relative: str, expected_hash: str, provenance: str) -> None:
        safe_name(relative)
        if not source.is_file():
            raise FileNotFoundError(source)
        actual = sha256(source)
        if actual != expected_hash:
            raise ValueError(f"hash mismatch for {source}: expected {expected_hash}, got {actual}")
        destination = output / "data" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file():
            if sha256(destination) != expected_hash:
                raise ValueError(f"existing staged bytes differ for {relative}")
        else:
            shutil.copyfile(source, destination)
        if sha256(destination) != expected_hash:
            raise ValueError(f"copied bytes differ for {relative}")
        entries.append({"path": f"data/{relative}", "bytes": destination.stat().st_size,
                        "sha256": expected_hash, "source": str(source.relative_to(ROOT)),
                        "provenance": provenance})

    # P5 emits content hashes for each sibling artifact; the summary's own
    # directory is the attempt output directory, recorded by the preparation report.
    for name, digest in p5["artifact_sha256"].items():
        add(P5_DIR / name, name, digest, "p5_summary.json:artifact_sha256")

    # P5 binds the exact manifest bytes; the split registry supplies their
    # registered paths and independently recorded hashes.
    for split_name, p5_field in (("train.csv", "train_manifest_sha256"),
                                 ("val.csv", "val_manifest_sha256")):
        record = split_files[split_name]
        digest = p5[p5_field]
        if record["sha256"] != digest:
            raise ValueError(f"P5 and split registry disagree for {split_name}")
        add(ROOT / split["root"] / split_name, split_name, digest,
            f"p5_summary.json:{p5_field}; split registry:{split_name}")

    # P4's PASS summary is the frozen authority for weight bytes; P5 B6 records
    # the resulting class totals and P7 binds the same preparation identity.
    weight_hashes = p4["files_sha256"]
    for name in ("weight_fit.json", "weight_reference.json"):
        digest = weight_hashes[name]
        add(P4_DIR / name, name, digest, "p4_summary.json:files_sha256")

    for source, name, digest in (
        (p5_path, "p5_summary.json", sha256(p5_path)),
        (p4_path, "p4_summary.json", sha256(p4_path)),
        (p7_path, "p7_handoff_manifest.json", sha256(p7_path)),
    ):
        add(source, name, digest, "preparation handoff record")

    output.mkdir(parents=True, exist_ok=True)
    source_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=WORKSPACE, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], cwd=WORKSPACE, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError("code.zip requires a clean recorded repository commit")
    archive_path = output / "code.zip"
    code_paths = ["src/dronedet", "src/drone_audio", "config/v51.yaml",
                  "config/training_v51.schema.json", "requirements-v51.txt"]
    archive = subprocess.run(
        ["git", "archive", "--format=zip", f"--output={archive_path}", source_commit, *code_paths],
        cwd=WORKSPACE, capture_output=True, text=True,
    )
    if archive.returncode:
        raise RuntimeError(f"git archive failed: {archive.stderr.strip()}")
    with zipfile.ZipFile(archive_path) as bundle:
        members = bundle.namelist()
        if not members or any(any(token in name.lower() for token in ("test", "ood", "raw", "reservoir", "quarantin"))
                              for name in members):
            raise ValueError("code.zip is empty or contains a forbidden path")
    entries.append({"path": "code.zip", "bytes": archive_path.stat().st_size,
                    "sha256": sha256(archive_path), "source": source_commit,
                    "provenance": "git archive of allow-listed code paths at source_commit"})
    manifest = {
        "schema_version": 1,
        "study": "study-v5-1",
        "package_id": "cnn-v51-006",
        "corpus": "corpus-007",
        "split": "split-008",
        "membership_sha256": expected_identity,
        "preparation_plan_sha256": expected_plan,
        "contract_sha256": expected_contract,
        "p5_summary_sha256": sha256(p5_path),
        "p4_summary_sha256": sha256(p4_path),
        "p7_handoff_sha256": sha256(p7_path),
        "code_source_commit": source_commit,
        "code_paths": code_paths,
        "files": sorted(entries, key=lambda item: item["path"]),
        "provenance_note": (
            "P5/P7 do not list train/validation CSV paths or P4 weight hashes. "
            "CSV paths/hashes were resolved through the frozen split registry "
            "and cross-checked against P5; weight paths/hashes through the P4 "
            "PASS summary. No input path was inferred from a glob."
        ),
    }
    (output / "package_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "files": len(entries),
                      "manifest_sha256": sha256(output / "package_manifest.json"),
                      "all_identity_checks": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
