"""Prebuilt, parity-preserving lookup for keyed V5.1 mix donors."""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Iterable

from .phase_p5 import _aug_key
from .randomness import integer


_POSITIVE_STRATA = {"N1", "N5", "N6", "N7"}


class DonorIndex:
    """Index eligible negative clips by sorted file group and stratum pool."""

    def __init__(self, train_rows: Iterable[dict[str, Any]]) -> None:
        rows = list(train_rows)
        for row in rows:
            if row.get("group_key") is None or row.get("clip_id") is None:
                raise ValueError("every training row must have group_key and clip_id")
        self._pools = {
            True: self._build(rows, _POSITIVE_STRATA),
            False: self._build(rows, None),
        }

    @staticmethod
    def _build(rows: list[dict[str, Any]], allowed: set[str] | None):
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if (row.get("split") == "train" and row.get("kept") is True
                    and int(row.get("label", -1)) == 0
                    and row.get("negative_stratum") is not None
                    and (allowed is None or row.get("negative_stratum") in allowed)):
                groups.setdefault(str(row["group_key"]), []).append(row)
        ids = sorted(groups)
        return ids, {
            group_id: sorted(groups[group_id], key=lambda row: str(row["clip_id"]))
            for group_id in ids
        }

    def choose(self, *, base_row: dict[str, Any], epoch: int, draw_index: int) -> dict[str, Any] | None:
        ids, clips = self._pools[int(base_row.get("label", -1)) == 1]
        base_group = str(base_row.get("group_key"))
        position = bisect_left(ids, base_group)
        present = position < len(ids) and ids[position] == base_group
        candidate_count = len(ids) - int(present)
        if candidate_count == 0:
            return None

        key = _aug_key(int(epoch), int(draw_index), str(base_row["clip_id"]), "donor")
        selected = integer("aug_donor_group", key, candidate_count)
        if present and selected >= position:
            selected += 1
        group_clips = clips[ids[selected]]
        clip_index = integer("aug_donor_clip", key, len(group_clips))
        return dict(group_clips[clip_index])
