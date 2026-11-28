"""Closed configuration builder/loader for the O-T1 run grid."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .model import ARCHITECTURES


SCHEMA_PATH = Path(__file__).resolve().parents[3] / "config" / "training_v51.schema.json"
CONFIG_IDS = ("c0", "d4", "wide", "do5", "lr3", "noaug", "comb")
_RUN_ID = re.compile(r"^cnn-v51-006-[a-z0-9-]+-s(42|43|44)$")


def build_config(config_id: str, *, seed: int, stage: str, components: list[str] | None = None) -> dict:
    if config_id not in CONFIG_IDS or seed not in (42, 43, 44):
        raise ValueError("run configuration or seed is outside the frozen grid")
    if stage not in ("stage1", "stage1b", "stage2", "smoke"):
        raise ValueError("unknown training stage")
    parts = set(components or [])
    if config_id == "comb" and (not parts or parts - {"d4", "wide", "do5", "lr3"}):
        raise ValueError("COMB requires its explicitly selected eligible factor IDs")
    if config_id != "comb" and parts:
        raise ValueError("components are only valid for COMB")
    architecture = "D4" if config_id == "d4" or (config_id == "comb" and "d4" in parts) else \
        "WIDE" if config_id == "wide" or (config_id == "comb" and "wide" in parts) else "A0"
    if config_id == "comb" and {"d4", "wide"} <= parts:
        raise ValueError("COMB can contain only the single better D4/WIDE architecture")
    dropout = 0.5 if config_id == "do5" or (config_id == "comb" and "do5" in parts) else 0.3
    learning_rate = 0.0003 if config_id == "lr3" or (config_id == "comb" and "lr3" in parts) else 0.001
    augmentation = "a5_crop_only" if config_id == "noaug" else "full_a1_a5"
    suffix = "-".join([config_id, *sorted(parts)]) if config_id == "comb" else config_id
    architecture_spec = ARCHITECTURES[architecture]
    run_prefix = f"cnn-v51-006-smoke-{suffix}" if stage == "smoke" else f"cnn-v51-006-{suffix}"
    config = {
        "run_id": f"{run_prefix}-s{seed}", "config_id": config_id,
        "stage": stage, "seed": seed, "architecture": architecture,
        "channels": list(architecture_spec.channels), "pool_after_blocks": list(architecture_spec.pool_after),
        "dropout": dropout, "learning_rate": learning_rate, "augmentation": augmentation,
        "draws_per_epoch": 12_406, "batch_size": 64, "max_epochs": 100,
        "early_stop_patience": 8, "monitor": "L_bal", "optimizer": "AdamW",
        "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
        "sampler": "contract_categorical_p4_weighted_replacement",
        "sampler_row_order": "ascending_clip_id", "sampler_key": ["epoch", "draw_index"],
        "device": "cpu", "precision": "float32", "torch_threads": 1,
        "deterministic_algorithms": True, "validation_window": "fixed_center_28_frames",
        "validation_augmentation": False, "loss": "BCEWithLogitsLoss_mean", "pos_weight": None,
        "scheduler": "ReduceLROnPlateau", "scheduler_mode": "min", "scheduler_factor": 0.5,
        "scheduler_patience": 3, "scheduler_threshold": 1e-4,
        "expected_parameters": architecture_spec.expected_parameters,
        "components": sorted(parts),
    }
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    required = set(schema["required"])
    if set(config) - set(schema["properties"]) or required - set(config):
        raise ValueError("run config has missing or unknown fields")
    if not _RUN_ID.fullmatch(config["run_id"]):
        raise ValueError("run_id does not match reserved cnn-v51-006 pattern")
    if config["config_id"] not in CONFIG_IDS or config["seed"] not in (42, 43, 44):
        raise ValueError("run config is outside the reserved grid/seeds")
    if config["architecture"] not in ARCHITECTURES:
        raise ValueError("run architecture is not registered")
    spec = ARCHITECTURES[config["architecture"]]
    if config["channels"] != list(spec.channels) or config["expected_parameters"] != spec.expected_parameters:
        raise ValueError("run architecture does not match its registered parameters")
    for key, schema_value in schema["properties"].items():
        if "const" in schema_value and config.get(key) != schema_value["const"]:
            raise ValueError(f"{key} differs from the fixed training plan")
        if "enum" in schema_value and config.get(key) not in schema_value["enum"]:
            raise ValueError(f"{key} is outside its fixed choices")


def write_config(config: dict, path: str | Path) -> None:
    validate_config(config)
    Path(path).write_text(json.dumps(config, sort_keys=True, indent=2) + "\n", encoding="utf-8")
