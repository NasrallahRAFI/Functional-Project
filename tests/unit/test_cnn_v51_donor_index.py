import bisect
import itertools
import os
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from dronedet.config import config_from_mapping
from dronedet.cnn_v51.donor_index import DonorIndex
from dronedet.cnn_v51.phase_p5 import choose_mix_donor
from dronedet.cnn_v51.training_data import V51TrainingData


def _row(clip_id, group_key, *, label=0, stratum="N1", split="train", kept=True):
    return {
        "clip_id": clip_id,
        "group_key": group_key,
        "label": label,
        "negative_stratum": stratum,
        "split": split,
        "kept": kept,
    }


def test_donor_index_synthetic_parity_and_edge_cases():
    rows = [
        _row("a-02", "a", stratum="N1"),
        _row("a-01", "a", stratum="N5"),
        _row("m-01", "m", stratum="N2"),
        _row("q-01", "q", stratum="N3"),
        _row("z-01", "z", stratum="N7"),
        _row("base-first", "a", label=1),
        _row("base-middle", "m", label=0),
        _row("base-last", "z", label=1),
        _row("base-absent", "x", label=0),
        _row("ignored-not-kept", "ignored-a", stratum="N1", kept=False),
        _row("ignored-null-stratum", "ignored-b", stratum=None),
        _row("ignored-validation", "ignored-c", stratum="N1", split="val"),
        _row("ignored-positive", "ignored-d", label=1, stratum="N1"),
    ]
    index = DonorIndex(rows)
    scenarios = [
        (rows[5], "first sorted group"),
        (rows[6], "middle sorted group"),
        (rows[7], "last sorted group"),
        (rows[8], "base group absent from donor pool"),
    ]
    before_ids = [id(row) for row in rows]
    before_rows = [row.copy() for row in rows]
    for base, _case in scenarios:
        for epoch in range(50):
            for draw_index in range(200):
                old = choose_mix_donor(rows, base_row=base, epoch=epoch, draw_index=draw_index)
                new = index.choose(base_row=base, epoch=epoch, draw_index=draw_index)
                assert new == old
    assert len(rows) == len(before_ids)
    assert [id(row) for row in rows] == before_ids
    assert rows == before_rows

    positive_base = _row("positive-base", "m", label=1)
    negative_base = _row("negative-base", "m", label=0)
    positive_donors = {
        index.choose(base_row=positive_base, epoch=2, draw_index=i)["group_key"]
        for i in range(200)
    }
    negative_donors = {
        index.choose(base_row=negative_base, epoch=2, draw_index=i)["group_key"]
        for i in range(200)
    }
    assert "q" not in positive_donors  # N3 is excluded for a positive base.
    assert "q" in negative_donors    # Negative bases may use any negative stratum.
    assert "m" not in positive_donors | negative_donors

    only_own_group = [_row("only", "solo")]
    own_index = DonorIndex(only_own_group)
    assert own_index.choose(base_row=only_own_group[0], epoch=0, draw_index=0) is None

    empty_pool = [
        _row("empty-base", "base", label=1),
        _row("empty-not-kept", "other", stratum="N1", kept=False),
        _row("empty-null", "other-2", stratum=None),
    ]
    assert DonorIndex(empty_pool).choose(base_row=empty_pool[0], epoch=0, draw_index=0) is None

    with pytest.raises(ValueError, match="group_key and clip_id"):
        DonorIndex([{"clip_id": "missing-group"}])
    with pytest.raises(ValueError, match="group_key and clip_id"):
        DonorIndex([{"group_key": "missing-clip"}])


@pytest.fixture(scope="module")
def real_training_data():
    package_value = os.environ.get("CNN_V51_TRAINING_PACKAGE")
    if not package_value:
        pytest.skip("set CNN_V51_TRAINING_PACKAGE to the staged split-008 package")
    package = Path(package_value)
    yaml_path = Path(__file__).resolve().parents[2] / "config" / "v51.yaml"
    frontend_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    frontend = config_from_mapping({
        "frontend": frontend_yaml["frontend"],
        "decision": frontend_yaml.get("decision", {}),
    })
    return V51TrainingData(package, frontend, batch_size=64)


def test_donor_index_matches_reference_for_every_real_base(real_training_data):
    data = real_training_data
    assert len(data.train_rows) == 12406
    for draw_index, base in enumerate(data.train_rows):
        old = choose_mix_donor(data.train_rows, base_row=base, epoch=0, draw_index=draw_index)
        new = data.donor_index.choose(base_row=base, epoch=0, draw_index=draw_index)
        assert new == old, f"donor differs for clip={base['clip_id']} draw={draw_index}"


def test_donor_index_matches_reference_for_seeded_real_samples(real_training_data):
    data = real_training_data
    rng = random.Random(51)
    epochs = (1, 2, 3, 10, 53, 99)
    for sample_index in range(5000):
        epoch = rng.choice(epochs)
        draw_index = rng.randrange(12406)
        base = rng.choice(data.train_rows)
        old = choose_mix_donor(data.train_rows, base_row=base, epoch=epoch, draw_index=draw_index)
        new = data.donor_index.choose(base_row=base, epoch=epoch, draw_index=draw_index)
        assert new == old, f"donor differs for sampled triple {sample_index}"


def test_donor_index_preserves_real_rows_and_tensor_parity(real_training_data):
    data = real_training_data
    train_rows = data.train_rows
    before_ids = [id(row) for row in train_rows]
    before_rows = [row.copy() for row in train_rows]
    index = DonorIndex(train_rows)
    assert len(train_rows) == len(before_ids) == 12406
    assert [id(row) for row in train_rows] == before_ids
    assert train_rows == before_rows

    class ReferenceDonorIndex:
        def choose(self, *, base_row, epoch, draw_index):
            return choose_mix_donor(train_rows, base_row=base_row,
                                    epoch=epoch, draw_index=draw_index)

    def sampler_rows(epoch, count):
        for draw_index in range(count):
            sample_index = bisect.bisect_right(data.cumulative, data._uniform(epoch, draw_index))
            if sample_index >= len(train_rows):
                sample_index = len(train_rows) - 1
            yield draw_index, train_rows[sample_index]

    data.donor_index = ReferenceDonorIndex()
    old_tensors = {}
    for epoch in (0, 1):
        for draw_index, row in sampler_rows(epoch, 2000):
            old_tensors[(epoch, draw_index)] = data._tensor(
                row, "train", epoch=epoch, draw_index=draw_index,
                augmentation="full_a1_a5")

    data.donor_index = index
    for epoch in (0, 1):
        for draw_index, row in sampler_rows(epoch, 2000):
            new = data._tensor(row, "train", epoch=epoch, draw_index=draw_index,
                               augmentation="full_a1_a5")
            assert np.array_equal(old_tensors[(epoch, draw_index)], new), (
                f"tensor differs at epoch={epoch}, draw={draw_index}")

    for epoch in (0, 1):
        data.donor_index = ReferenceDonorIndex()
        old_batches = list(itertools.islice(
            data.train_batches(epoch, draws=12406, augmentation="full_a1_a5"), 3))
        data.donor_index = index
        new_batches = list(itertools.islice(
            data.train_batches(epoch, draws=12406, augmentation="full_a1_a5"), 3))
        for batch_index, ((old_x, old_y), (new_x, new_y)) in enumerate(zip(old_batches, new_batches)):
            assert np.array_equal(old_x.numpy(), new_x.numpy()), (
                f"batch features differ at epoch={epoch}, batch={batch_index}")
            assert np.array_equal(old_y.numpy(), new_y.numpy()), (
                f"batch labels differ at epoch={epoch}, batch={batch_index}")
