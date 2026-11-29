"""Load the allow-listed V5.1 caches and build keyed CPU training batches."""

from __future__ import annotations

import bisect
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from dronedet.config import FrontEndConfig
from dronedet.features import transform
from dronedet.normalization import Normalizer

from .phase_p5 import augment_power
from .donor_index import DonorIndex
from .randomness import categorical, integer


def _csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("kept", "stats_eligible", "silent", "near_silent", "crop_all_zero"):
            if key in row:
                row[key] = row[key].lower() == "true"
        for key in ("label", "n_samples", "sample_rate"):
            if key in row:
                row[key] = int(row[key])
    return rows


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class V51TrainingData:
    """Memory-mapped cached powers with deterministic contract sampling."""

    def __init__(self, package: str | Path, config: FrontEndConfig, *, batch_size: int = 64) -> None:
        self.root = Path(package)
        self.data = self.root / "data"
        self.config = config
        self.batch_size = int(batch_size)
        if self.batch_size != 64:
            raise ValueError("the fixed V5.1 training batch size is 64")
        self.train_rows = _csv_rows(self.data / "train.csv")
        self.val_rows = _csv_rows(self.data / "val.csv")
        if len(self.train_rows) != 12406 or len(self.val_rows) != 2443:
            raise ValueError("train/validation manifest row counts differ from split-008")
        self.train_rows.sort(key=lambda row: row["clip_id"])
        self.val_rows.sort(key=lambda row: row["clip_id"])
        p5 = _json(self.data / "p5_summary.json")
        self.manifest_hashes = {
            "train": p5["train_manifest_sha256"],
            "val": p5["val_manifest_sha256"],
        }
        for row in self.train_rows:
            row["manifest_sha256"] = self.manifest_hashes["train"]
        for row in self.val_rows:
            row["manifest_sha256"] = self.manifest_hashes["val"]
        self.powers = {
            "train": np.load(self.data / "power_train.npy", mmap_mode="r"),
            "val": np.load(self.data / "power_val.npy", mmap_mode="r"),
        }
        self.indices = {
            "train": {item["clip_id"]: item for item in _json(self.data / "power_train_index.json")},
            "val": {item["clip_id"]: item for item in _json(self.data / "power_val_index.json")},
        }
        self._check_membership("train", self.train_rows)
        self._check_membership("val", self.val_rows)
        fitted = _json(self.data / "weight_fit.json")
        if fitted["clip_ids"] != [row["clip_id"] for row in self.train_rows]:
            raise ValueError("P4 weight IDs must match ascending train clip_id order")
        self.weights = np.asarray(fitted["w_train"], dtype=np.float64)
        if self.weights.shape != (len(self.train_rows),) or not np.isfinite(self.weights).all() or np.any(self.weights < 0):
            raise ValueError("P4 weights must be aligned, finite and nonnegative")
        class_sums = [float(self.weights[[row["label"] == label for row in self.train_rows]].sum())
                      for label in (0, 1)]
        if abs(class_sums[0] - 0.65) > 1e-6 or abs(class_sums[1] - 0.35) > 1e-6:
            raise ValueError(f"P4 class weight totals differ from .65/.35: {class_sums}")
        total = math.fsum(float(value) for value in self.weights)
        cumulative = []
        acc = 0.0
        for idx, value in enumerate(self.weights):
            acc = 1.0 if idx == len(self.weights) - 1 else acc + float(value) / total
            cumulative.append(acc)
        self.cumulative = cumulative
        self.sample_candidates = [(row["clip_id"], float(weight))
                                  for row, weight in zip(self.train_rows, self.weights)]

        normal = _json(self.data / "normalizer.json")
        self.normalizer = Normalizer(normal["mode"], normal["mean"], normal["std"],
                                     int(normal.get("excluded_silent_near_silent", 0)),
                                     fit_record=normal.get("fit_record", {}))
        self.crop_lookup = {}
        with (self.data / "train_window_band_power.csv").open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["clip_id"], int(row["crop_start_frame"]))
                if key in self.crop_lookup:
                    raise ValueError(f"duplicate crop-band lookup key: {key}")
                self.crop_lookup[key] = (row["manifest_sha256"], row["sample_sha256"],
                                         float(row["band_100_4000_power"]))
        with np.load(self.data / "augmentation_noise_template.npz") as archive:
            if "power" not in archive.files:
                raise ValueError("P5 noise template is missing its power array")
            self.noise_template = np.asarray(archive["power"], dtype=np.float32)
        if self.noise_template.shape != (64,) or not np.isfinite(self.noise_template).all():
            raise ValueError("P5 noise template must be finite with 64 mel values")
        self.rows_by_id = {row["clip_id"]: row for row in self.train_rows}
        self.donor_index = DonorIndex(self.train_rows)

    def _check_membership(self, split: str, rows: list[dict]) -> None:
        if set(self.indices[split]) != {row["clip_id"] for row in rows}:
            raise ValueError(f"{split} clip IDs differ between manifest and P5 cache index")
        for row in rows:
            index = self.indices[split][row["clip_id"]]
            if (index["manifest_sha256"] != self.manifest_hashes[split]
                    or index["sample_sha256"] != row["sample_sha256"]):
                raise ValueError(f"{split} P5 cache index identity mismatch for {row['clip_id']}")

    def _power(self, row: dict, split: str) -> np.ndarray:
        index = self.indices[split][row["clip_id"]]
        start, count = int(index["start_frame"]), int(index["n_frames"])
        return self.powers[split][:, start:start + count]

    def _band_power(self, row: dict, crop_frame: int) -> float:
        key = (row["clip_id"], int(crop_frame))
        try:
            manifest_hash, sample_hash, value = self.crop_lookup[key]
        except KeyError as exc:
            raise ValueError(f"missing bound crop-band value for {key}") from exc
        if manifest_hash != row["manifest_sha256"] or sample_hash != row["sample_sha256"]:
            raise ValueError(f"crop-band identity mismatch for {key}")
        return value

    def _tensor(self, row: dict, split: str, *, epoch: int = 0, draw_index: int = 0,
                augmentation: str = "full_a1_a5") -> np.ndarray:
        power = self._power(row, split)
        if split == "val":
            window = augment_power(power, row=row, epoch=epoch, draw_index=draw_index,
                                   config=self.config, training=False)["power"]
        else:
            max_start = power.shape[1] - self.config.n_win
            base_crop = integer("crop_base", [epoch, draw_index, row["clip_id"], "start", 0], max_start + 1)
            base_band = self._band_power(row, base_crop)
            donor = self.donor_index.choose(base_row=row, epoch=epoch,
                                            draw_index=draw_index) if augmentation == "full_a1_a5" else None
            donor_power = donor_band = donor_crop = None
            if donor is not None:
                donor_power = self._power(donor, "train")
                donor_crop = integer("crop_donor", [epoch, draw_index, row["clip_id"], "start", 0],
                                     donor_power.shape[1] - self.config.n_win + 1)
                donor_band = self._band_power(donor, donor_crop)
            result = augment_power(
                power, row=row, epoch=epoch, draw_index=draw_index, config=self.config,
                training=True, base_crop_frame=base_crop, base_band_power=base_band,
                donor_power=donor_power, donor_row=donor, donor_crop_frame=donor_crop,
                donor_band_power=donor_band, noise_template=self.noise_template,
                enable_a2=augmentation == "full_a1_a5",
                enable_a1=augmentation == "full_a1_a5",
                enable_a3=augmentation == "full_a1_a5",
                enable_a4=augmentation == "full_a1_a5",
            )
            window = result["power"]
        return transform(window, self.config, stats=self.normalizer.state_dict())

    def validation_batches(self) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        for start in range(0, len(self.val_rows), self.batch_size):
            rows = self.val_rows[start:start + self.batch_size]
            values = np.stack([self._tensor(row, "val") for row in rows])
            labels = np.asarray([row["label"] for row in rows], dtype=np.float32)
            yield torch.from_numpy(values), torch.from_numpy(labels)

    def train_batches(self, epoch: int, *, draws: int = 12406,
                      augmentation: str = "full_a1_a5") -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        if draws < 1:
            raise ValueError("draw count must be positive")
        for start in range(0, draws, self.batch_size):
            stop = min(start + self.batch_size, draws)
            features, labels = [], []
            for draw_index in range(start, stop):
                u_index = bisect.bisect_right(self.cumulative, self._uniform(epoch, draw_index))
                # This is the O(log N) equivalent of the contract's ordered
                # categorical loop over a precomputed identical cumulative sum.
                if u_index >= len(self.train_rows):
                    u_index = len(self.train_rows) - 1
                row = self.train_rows[u_index]
                features.append(self._tensor(row, "train", epoch=epoch,
                                             draw_index=draw_index, augmentation=augmentation))
                labels.append(row["label"])
            yield torch.from_numpy(np.stack(features)), torch.as_tensor(labels, dtype=torch.float32)

    @staticmethod
    def _uniform(epoch: int, draw_index: int) -> float:
        from .randomness import uniform
        return uniform("sampler", [int(epoch), int(draw_index)])

