"""Run one fixed-grid V5.1 experiment from an integrity-checked package."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from dronedet.config import config_from_mapping

from .model import V51CNN
from .training_config import build_config, write_config
from .training_data import V51TrainingData
from .trainer import fit, make_checkpoint, restore_checkpoint, save_checkpoint


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _verify_package(package: Path) -> dict:
    manifest_path = package / "package_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = {item["path"]: item for item in manifest.get("files", [])}
    if not recorded:
        raise ValueError("package manifest is empty")
    actual = {path.relative_to(package).as_posix(): path
              for path in package.rglob("*") if path.is_file() and path != manifest_path}
    if set(actual) != set(recorded):
        raise ValueError("package contains missing or unrecorded files")
    forbidden = ("test", "ood", "raw", "reservoir", "quarantin")
    for name, path in actual.items():
        if any(token in name.lower() for token in forbidden):
            raise ValueError(f"package contains forbidden file path: {name}")
        item = recorded[name]
        if path.stat().st_size != int(item["bytes"]) or _sha(path) != item["sha256"]:
            raise ValueError(f"package member integrity check failed: {name}")
    return manifest


def _append_resume(path: Path, record: dict) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["time_utc", "resume_from_epoch", "checkpoint_sha256"])
        if new:
            writer.writeheader()
        writer.writerow(record)


def _gpu_identity_path(run_root: Path) -> Path:
    """Find the T3 cohort identity above either a run root or tagged smoke root."""
    resolved = run_root.resolve()
    parents = (resolved.parent, *resolved.parents[1:])
    for parent in parents:
        identity = parent / "reports" / "gpu_identity.json"
        if identity.is_file():
            return identity
    raise RuntimeError("GPU cohort identity is missing above the run root")


def _validation_predictions(model, data: V51TrainingData, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        offset = 0
        for features, truth in data.validation_batches():
            logits.extend(model(features.to(device)).cpu().numpy().astype(np.float64).tolist())
            labels.extend(truth.numpy().astype(np.int64).tolist())
            offset += len(truth)
    return np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _metrics(logits: np.ndarray, labels: np.ndarray, rows: list[dict]) -> dict:
    sources = np.asarray([row["source"] for row in rows], dtype=object)
    quantiles = {}
    for source in sorted(set(sources.tolist())):
        source_mask = sources == source
        for label, key, q in ((0, "negative", [50, 90, 99, 99.9, 100]),
                              (1, "positive", [1, 5, 10, 50])):
            mask = source_mask & (labels == label)
            if mask.any():
                quantiles[f"{source}_{key}"] = {
                    str(percentile): float(value)
                    for percentile, value in zip(q, np.percentile(logits[mask], q))
                }
    source_metrics = {}
    for source in sorted(set(sources.tolist())):
        mask = sources == source
        if len(np.unique(labels[mask])) == 2:
            source_metrics[source] = {
                "roc_auc": float(roc_auc_score(labels[mask], logits[mask])),
                "average_precision": float(average_precision_score(labels[mask], logits[mask])),
            }
    negative = labels == 0
    return {
        "positive_bce": float(np.logaddexp(0.0, -logits[labels == 1]).mean()),
        "negative_bce": float(np.logaddexp(0.0, logits[negative]).mean()),
        "L_bal": float(0.35 * np.logaddexp(0.0, -logits[labels == 1]).mean()
                       + 0.65 * np.logaddexp(0.0, logits[negative]).mean()),
        "roc_auc": float(roc_auc_score(labels, logits)),
        "average_precision": float(average_precision_score(labels, logits)),
        "per_source": source_metrics,
        "raw_logit_quantiles": quantiles,
        "negative_fraction_above_-3": float((logits[negative] > -3.0).mean()),
        "negative_fraction_above_0": float((logits[negative] > 0.0).mean()),
    }


def run(package: Path, run_root: Path, config_id: str, *, seed: int,
        stage: str, components: list[str] | None = None,
        max_epochs: int = 100, draws_per_epoch: int = 12406,
        interrupt_after_epoch: int | None = None) -> dict:
    run_config = build_config(config_id, seed=seed, stage=stage, components=components)
    if stage != "smoke" and (max_epochs != 100 or draws_per_epoch != 12406):
        raise ValueError("full runs must use exactly 100 maximum epochs and 12,406 draws")
    if stage == "smoke" and (max_epochs != 2 or draws_per_epoch != 512):
        raise ValueError("T4 smoke runs are fixed at two epochs and 512 draws")
    if interrupt_after_epoch is not None and (stage != "smoke" or interrupt_after_epoch != 1):
        raise ValueError("only the fixed after-epoch-1 smoke interruption is supported")
    package = package.resolve()
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG must be set before torch import")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    identity = _gpu_identity_path(run_root)
    if json.loads(identity.read_text(encoding="utf-8")).get("gpu_name") != gpu_name:
        raise RuntimeError("GPU model differs from cohort GPU")
    package_manifest = _verify_package(package)
    if (package_manifest.get("membership_sha256")
            != "81abc1824fec44b9744ec25caaadc3a064602897e3f7d754b2526e768eed92fa"):
        raise ValueError("package split identity differs from frozen split-008")
    run_id = run_config["run_id"]
    run_dir = run_root / run_id
    if (run_dir / "COMPLETE.json").exists():
        raise FileExistsError(f"completed run is immutable: {run_id}")
    run_dir.mkdir(parents=True, exist_ok=True)
    _json(run_dir / "config.json", run_config)
    write_config(run_config, run_dir / "config.validated.json")
    import yaml
    frontend_path = Path(__file__).resolve().parents[3] / "config" / "v51.yaml"
    raw_frontend_config = yaml.safe_load(frontend_path.read_text(encoding="utf-8"))
    frontend = config_from_mapping({
        "frontend": raw_frontend_config["frontend"],
        "decision": raw_frontend_config.get("decision", {}),
    })
    data = V51TrainingData(package, frontend, batch_size=64)

    # Required RNG boundary: seed directly before constructing the network.
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = V51CNN(run_config["architecture"], run_config["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=run_config["learning_rate"],
                                  weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, threshold=1e-4,
        threshold_mode="rel", cooldown=0, min_lr=0.0)

    start_epoch, best_loss, best_state, patience_count, history = 0, float("inf"), None, 0, []
    last = run_dir / "last.pt"
    if last.exists():
        payload = torch.load(last, map_location="cpu", weights_only=False)
        start_epoch, best_loss, best_state, patience_count, history = restore_checkpoint(
            payload, model=model, optimizer=optimizer, scheduler=scheduler)
        _append_resume(run_dir / "resume_log.csv", {
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "resume_from_epoch": start_epoch, "checkpoint_sha256": _sha(last)})

    epoch_seconds = []

    def save_epoch(payload: dict) -> None:
        save_checkpoint(last, payload)
        if interrupt_after_epoch == int(payload["epoch"]):
            raise KeyboardInterrupt("intentional T4 resume smoke interruption after epoch 1")

    started = time.perf_counter()
    result = fit(
        model, optimizer=optimizer,
        train_batches_for_epoch=lambda epoch: data.train_batches(
            epoch, draws=draws_per_epoch, augmentation=run_config["augmentation"]),
        validation_batches=data.validation_batches(), device=device, max_epochs=max_epochs,
        patience=8, start_epoch=start_epoch, best_loss=best_loss,
        best_state=best_state, patience_count=patience_count, history=history,
        scheduler=scheduler, epoch_callback=save_epoch)
    elapsed = time.perf_counter() - started
    if result["epochs_run"] <= start_epoch:
        raise RuntimeError("resume checkpoint already reached configured maximum epoch")

    save_checkpoint(run_dir / "best.pt", {
        "model": {key: value.detach().cpu().clone() for key, value in result["best_state"].items()},
        "best_loss": float(result["best_loss"]), "best_epoch": int(result["best_epoch"]),
        "architecture": run_config["architecture"], "dropout": run_config["dropout"],
    })
    logits, labels = _validation_predictions(model, data, device)
    metric = _metrics(logits, labels, data.val_rows)
    metric.update({
        "run_id": run_id, "config_id": config_id, "seed": seed,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": result["best_epoch"], "total_epochs": result["epochs_run"],
        "seconds_per_epoch": elapsed / max(1, result["epochs_run"] - start_epoch),
        "seconds_per_epoch_in_this_session": elapsed / max(1, result["epochs_run"] - start_epoch),
        "package_manifest_sha256": _sha(package / "package_manifest.json"),
        "best_checkpoint_sha256": _sha(run_dir / "best.pt"),
        "state": "PASS",
    })
    _json(run_dir / "metrics.json", metric)
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["history"][0]))
        writer.writeheader()
        writer.writerows(result["history"])
    with (run_dir / "val_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clip_id", "label", "source", "logit"])
        writer.writerows((row["clip_id"], int(row["label"]), row["source"], float(logit))
                         for row, logit in zip(data.val_rows, logits))
    try:
        freeze = subprocess.run(["python", "-m", "pip", "freeze"], check=True,
                                capture_output=True, text=True).stdout.splitlines()
    except subprocess.CalledProcessError:
        freeze = []
    env = {
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": torch.__version__, "scikit_learn": sklearn.__version__,
        "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
        "gpu_name": gpu_name,
        "torch_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "pip_freeze": freeze,
    }
    _json(run_dir / "env.json", env)
    complete = {"run_id": run_id, "state": "COMPLETE", "config_sha256": _sha(run_dir / "config.json"),
                "best_checkpoint_sha256": metric["best_checkpoint_sha256"],
                "package_manifest_sha256": metric["package_manifest_sha256"]}
    _json(run_dir / "COMPLETE.json", complete)
    return metric


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--config-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", choices=["stage1", "stage1b", "stage2", "smoke"], default="stage1")
    parser.add_argument("--component", action="append", default=[])
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--draws-per-epoch", type=int, default=12406)
    parser.add_argument("--interrupt-after-epoch", type=int)
    args = parser.parse_args()
    result = run(args.package, args.run_root, args.config_id, seed=args.seed,
                 stage=args.stage, components=args.component,
                 max_epochs=args.max_epochs, draws_per_epoch=args.draws_per_epoch,
                 interrupt_after_epoch=args.interrupt_after_epoch)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
