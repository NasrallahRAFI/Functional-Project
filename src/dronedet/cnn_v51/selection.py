"""Frozen Stage 1 and final selection rules for CNN V5.1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


SELECTABLE = ("c0", "d4", "wide", "do5", "lr3", "comb")
FACTORS = ("d4", "wide", "do5", "lr3")
PARAMETERS = {"c0": 23585, "d4": 60641, "wide": 93249,
              "do5": 23585, "lr3": 23585, "comb": 23585}


def _run_dir(root: Path, config_id: str, seed: int = 42,
             components: list[str] | None = None) -> Path:
    suffix = "-".join([config_id, *(components or [])]) if config_id == "comb" else config_id
    return root / f"cnn-v51-006-{suffix}-s{seed}"


def _read_run(root: Path, config_id: str, seed: int = 42,
              components: list[str] | None = None) -> dict | None:
    path = _run_dir(root, config_id, seed, components)
    if not (path / "COMPLETE.json").is_file() or not (path / "metrics.json").is_file():
        return None
    return json.loads((path / "metrics.json").read_text(encoding="utf-8"))


def _eligibility(metrics: dict, control: dict) -> tuple[bool, list[str]]:
    reasons = []
    if metrics.get("state") != "PASS" or not np.isfinite(metrics.get("L_bal", np.nan)):
        reasons.append("training incomplete or non-finite")
    if metrics.get("roc_auc", float("-inf")) < control["roc_auc"] - 0.02:
        reasons.append("overall ROC-AUC guard")
    for source in ("ae", "dd", "itu"):
        value = metrics.get("per_source", {}).get(source, {}).get("roc_auc")
        baseline = control.get("per_source", {}).get(source, {}).get("roc_auc")
        if value is None or baseline is None or value < baseline - 0.05:
            reasons.append(f"{source.upper()} per-source ROC-AUC guard")
    return not reasons, reasons


def stage1_decision(run_root: str | Path) -> dict:
    """Return eligibility, factor improvements and the sole allowed COMB."""
    root = Path(run_root)
    control = _read_run(root, "c0")
    if control is None:
        return {"state": "NOT_COMPUTABLE", "reason": "C0 seed-42 run is incomplete"}
    rows = {}
    for config_id in ("c0", "d4", "wide", "do5", "lr3", "noaug"):
        metrics = _read_run(root, config_id)
        if metrics is None:
            rows[config_id] = {"state": "NOT_RUN"}
            continue
        if config_id == "c0":
            eligible, reasons = True, []
        elif config_id == "noaug":
            eligible, reasons = False, ["diagnostic only by plan"]
        else:
            eligible, reasons = _eligibility(metrics, control)
        rows[config_id] = {"state": "PASS" if eligible else "INELIGIBLE",
                           "L_bal": metrics["L_bal"], "reasons": reasons}
    improved = [config_id for config_id in FACTORS
                if rows.get(config_id, {}).get("state") == "PASS"
                and rows[config_id]["L_bal"] <= control["L_bal"] - 0.005]
    components = []
    architectures = [key for key in ("d4", "wide") if key in improved]
    if architectures:
        components.append(min(architectures, key=lambda key: (
            rows[key]["L_bal"], PARAMETERS[key], key)))
    components.extend(key for key in ("do5", "lr3") if key in improved)
    # COMB is valid only when at least two factors improved; skip a duplicate
    # configuration if its architecture/dropout/rate tuple already appeared.
    combination = components if len(improved) >= 2 else []
    control_factors = {
        "architecture": "A0", "dropout": 0.3, "learning_rate": 0.001,
        "augmentation": "full_a1_a5",
    }
    comb_factors = {
        "architecture": "D4" if "d4" in combination else "WIDE" if "wide" in combination else "A0",
        "dropout": 0.5 if "do5" in combination else 0.3,
        "learning_rate": 0.0003 if "lr3" in combination else 0.001,
        "augmentation": "full_a1_a5",
    }
    duplicate = bool(combination) and comb_factors == control_factors
    return {
        "state": "PASS" if all(rows.get(key, {}).get("state") != "NOT_RUN" for key in ("c0", "d4", "wide", "do5", "lr3", "noaug")) else "PARTIAL",
        "runs": rows, "improved_factors": improved,
        "comb_components": [] if duplicate else combination,
        "run_comb": bool(combination) and not duplicate,
        "control_L_bal": control["L_bal"],
    }


def stage2_finalists(run_root: str | Path, *, comb_components: list[str] | None = None) -> dict:
    """Select C0 and the two best eligible seed-42 non-controls."""
    root = Path(run_root)
    control = _read_run(root, "c0")
    if control is None:
        return {"state": "NOT_COMPUTABLE", "reason": "C0 seed-42 run is incomplete"}
    candidates = []
    for config_id in ("d4", "wide", "do5", "lr3"):
        metrics = _read_run(root, config_id)
        if metrics is not None:
            eligible, reasons = _eligibility(metrics, control)
            if eligible:
                candidates.append({"config_id": config_id, "L_bal": metrics["L_bal"],
                                   "parameters": metrics["parameter_count"], "reasons": []})
            else:
                candidates.append({"config_id": config_id, "L_bal": metrics["L_bal"],
                                   "parameters": metrics["parameter_count"], "reasons": reasons})
    if comb_components:
        metrics = _read_run(root, "comb", components=comb_components)
        if metrics is not None:
            eligible, reasons = _eligibility(metrics, control)
            candidates.append({"config_id": "comb", "components": comb_components,
                               "L_bal": metrics["L_bal"], "parameters": metrics["parameter_count"],
                               "reasons": [] if eligible else reasons, "eligible": eligible})
    eligible_rows = [row for row in candidates if not row.get("reasons")]
    eligible_rows.sort(key=lambda row: (row["L_bal"], row["parameters"], row["config_id"]))
    finalists = [{"config_id": "c0", "components": [], "parameters": control["parameter_count"]}]
    finalists.extend({"config_id": row["config_id"], "components": row.get("components", []),
                      "parameters": row["parameters"]} for row in eligible_rows[:2])
    return {"state": "PASS", "finalists": finalists, "eligible_noncontrols": eligible_rows,
            "missing_stage1_runs": [key for key in ("d4", "wide", "do5", "lr3")
                                    if _read_run(root, key) is None]}


def final_selection(run_root: str | Path, finalists: list[dict]) -> dict:
    """Apply three-seed rule; return NOT_COMPUTABLE if C0 lacks required seeds."""
    root = Path(run_root)
    results = []
    missing = []
    for finalist in finalists:
        config_id, components = finalist["config_id"], finalist.get("components", [])
        metrics = [_read_run(root, config_id, seed, components) for seed in (42, 43, 44)]
        if any(item is None for item in metrics):
            missing.extend([_run_dir(root, config_id, seed, components).name
                            for seed, item in zip((42, 43, 44), metrics) if item is None])
            if config_id == "c0":
                return {"state": "NOT_COMPUTABLE", "reason": "C0 lacks one or more seeds",
                        "missing_runs": missing}
            continue
        values = [float(item["L_bal"]) for item in metrics]
        results.append({"config_id": config_id, "components": components,
                        "mean_L_bal": float(np.mean(values)), "sample_sd_L_bal": float(np.std(values, ddof=1)),
                        "parameters": int(metrics[0]["parameter_count"]),
                        "seed_42_checkpoint_sha256": metrics[0]["best_checkpoint_sha256"],
                        "seed_42_best_epoch": metrics[0]["best_epoch"]})
    control = next((item for item in results if item["config_id"] == "c0"), None)
    if control is None:
        return {"state": "NOT_COMPUTABLE", "reason": "C0 three-seed summary is missing", "missing_runs": missing}
    noncontrols = [item for item in results if item["config_id"] != "c0"]
    noncontrols.sort(key=lambda item: (item["mean_L_bal"], item["parameters"], item["config_id"]))
    winners = [item for item in noncontrols
               if control["mean_L_bal"] - item["mean_L_bal"] > control["sample_sd_L_bal"]
               and control["mean_L_bal"] - item["mean_L_bal"] >= 0.005]
    winner = winners[0] if winners else control
    return {"state": "PASS", "winner": winner["config_id"], "winner_components": winner["components"],
            "deployed_seed": 42, "deployed_checkpoint_sha256": winner["seed_42_checkpoint_sha256"],
            "results": results, "missing_runs": missing,
            "selection_rule": "mean L_bal; non-control must beat C0 by > C0 sample SD and >= 0.005"}
