import pytest
import torch

from dronedet.cnn_v51.model import ARCHITECTURES, V51CNN, parameter_count
from dronedet.cnn_v51.training_config import build_config
from dronedet.cnn_v51.trainer import balanced_validation_loss, fit


@pytest.mark.parametrize("name", ["A0", "D4", "WIDE"])
def test_v51_architecture_parameter_count_and_shape(name):
    model = V51CNN(name)
    assert parameter_count(name) == ARCHITECTURES[name].expected_parameters
    assert model(torch.zeros((2, 1, 64, 28), dtype=torch.float32)).shape == (2,)


def test_v51_dropout_does_not_change_parameter_count():
    for name, architecture in ARCHITECTURES.items():
        assert parameter_count(name, dropout=0.5) == architecture.expected_parameters


def test_v51_model_rejects_wrong_input_dimensions():
    model = V51CNN("A0")
    with pytest.raises(ValueError, match=r"shape \(batch, 1, 64, 28\)"):
        model(torch.zeros((1, 1, 64, 29)))


def test_fixed_stage_one_configs_follow_reserved_values():
    c0 = build_config("c0", seed=42, stage="stage1")
    d4 = build_config("d4", seed=42, stage="stage1")
    do5 = build_config("do5", seed=42, stage="stage1")
    lr3 = build_config("lr3", seed=42, stage="stage1")
    assert c0["run_id"] == "cnn-v51-006-c0-s42"
    assert (d4["architecture"], d4["expected_parameters"]) == ("D4", 60_641)
    assert do5["dropout"] == 0.5
    assert lr3["learning_rate"] == 0.0003


def test_balanced_validation_loss_uses_fixed_class_prior():
    loss, positive, negative = balanced_validation_loss(
        torch.tensor([0.0, 1.0, 0.0, -1.0]).numpy(),
        torch.tensor([1, 1, 0, 0]).numpy(),
    )
    assert loss == pytest.approx(0.35 * positive + 0.65 * negative)


def test_trainer_restores_strict_best_state_and_tracks_epochs():
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Flatten(start_dim=0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    features = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    result = fit(
        model, device=torch.device("cpu"), optimizer=optimizer,
        train_batches_for_epoch=lambda _epoch: [(features, labels)],
        validation_batches=[(features, labels)], max_epochs=3, patience=8,
    )
    assert result["best_epoch"] <= result["epochs_run"] == 3
    assert len(result["history"]) == 3
    assert result["model"].training is False
