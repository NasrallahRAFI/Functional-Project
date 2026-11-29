import json

import pytest

from dronedet.cnn_v51.runner import _gpu_identity_path


def test_gpu_identity_lookup_from_normal_run_root(tmp_path):
    root = tmp_path / "CNN_V5_1_TRAIN_GPU"
    identity = root / "reports" / "gpu_identity.json"
    identity.parent.mkdir(parents=True)
    identity.write_text(json.dumps({"gpu_name": "Tesla T4"}), encoding="utf-8")

    assert _gpu_identity_path(root / "runs") == identity


def test_gpu_identity_lookup_from_nested_smoke_run_root(tmp_path):
    root = tmp_path / "CNN_V5_1_TRAIN_GPU"
    identity = root / "reports" / "gpu_identity.json"
    identity.parent.mkdir(parents=True)
    identity.write_text(json.dumps({"gpu_name": "Tesla T4"}), encoding="utf-8")

    assert _gpu_identity_path(root / "runs" / "_t4_smokes" / "a0") == identity


def test_gpu_identity_lookup_requires_t3_record(tmp_path):
    with pytest.raises(RuntimeError, match="identity is missing"):
        _gpu_identity_path(tmp_path / "runs" / "_t4_smokes" / "a0")
