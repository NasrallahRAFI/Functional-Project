import json

from dronedet.cnn_v51.selection import final_selection, stage1_decision, stage2_finalists


def _write_run(root, config_id, seed, *, loss, auc=0.8, source_auc=0.8,
               parameters=23585, components=None):
    suffix = "-".join([config_id, *(components or [])]) if config_id == "comb" else config_id
    run_id = f"cnn-v51-006-{suffix}-s{seed}"
    folder = root / run_id
    folder.mkdir(parents=True, exist_ok=True)
    per_source = {source: {"roc_auc": source_auc, "average_precision": 0.5}
                  for source in ("ae", "dd", "itu")}
    metrics = {
        "run_id": run_id, "config_id": config_id, "seed": seed,
        "state": "PASS", "L_bal": loss, "roc_auc": auc,
        "per_source": per_source, "parameter_count": parameters,
        "best_checkpoint_sha256": f"hash-{config_id}-{seed}", "best_epoch": 2,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (folder / "COMPLETE.json").write_text("{}", encoding="utf-8")


def test_stage1_comb_uses_only_improved_eligible_factors(tmp_path):
    _write_run(tmp_path, "c0", 42, loss=0.50)
    _write_run(tmp_path, "d4", 42, loss=0.49, parameters=60641)
    _write_run(tmp_path, "wide", 42, loss=0.40, auc=0.70, parameters=93249)
    _write_run(tmp_path, "do5", 42, loss=0.49)
    _write_run(tmp_path, "lr3", 42, loss=0.497)
    _write_run(tmp_path, "noaug", 42, loss=0.45)
    result = stage1_decision(tmp_path)
    assert result["state"] == "PASS"
    assert result["improved_factors"] == ["d4", "do5"]
    assert result["comb_components"] == ["d4", "do5"]
    assert result["run_comb"] is True


def test_stage2_finalists_rank_by_loss_then_size_and_id(tmp_path):
    _write_run(tmp_path, "c0", 42, loss=0.5)
    _write_run(tmp_path, "d4", 42, loss=0.49, parameters=60641)
    _write_run(tmp_path, "do5", 42, loss=0.49, parameters=23585)
    _write_run(tmp_path, "lr3", 42, loss=0.49, parameters=23585)
    result = stage2_finalists(tmp_path)
    assert [row["config_id"] for row in result["finalists"]] == ["c0", "do5", "lr3"]


def test_final_selection_uses_c0_sample_sd_and_seed42_checkpoint(tmp_path):
    finalists = [
        {"config_id": "c0", "components": [], "parameters": 23585},
        {"config_id": "d4", "components": [], "parameters": 60641},
    ]
    for seed, loss in ((42, .50), (43, .52), (44, .48)):
        _write_run(tmp_path, "c0", seed, loss=loss)
    for seed, loss in ((42, .46), (43, .45), (44, .47)):
        _write_run(tmp_path, "d4", seed, loss=loss, parameters=60641)
    result = final_selection(tmp_path, finalists)
    assert result["state"] == "PASS"
    assert result["winner"] == "d4"
    assert result["deployed_seed"] == 42
    assert result["deployed_checkpoint_sha256"] == "hash-d4-42"


def test_final_selection_falls_back_to_control_when_margin_is_too_small(tmp_path):
    finalists = [
        {"config_id": "c0", "components": [], "parameters": 23585},
        {"config_id": "do5", "components": [], "parameters": 23585},
    ]
    for seed, loss in ((42, .50), (43, .52), (44, .48)):
        _write_run(tmp_path, "c0", seed, loss=loss)
    for seed, loss in ((42, .499), (43, .50), (44, .50)):
        _write_run(tmp_path, "do5", seed, loss=loss)
    result = final_selection(tmp_path, finalists)
    assert result["winner"] == "c0"

