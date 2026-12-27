"""Training, accumulation, checkpoint, resume, evaluation, and inference evidence."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset

from image_colorizer.inference import run_inference
from image_colorizer.training import (
    PRIMARY_SELECTION_METRIC,
    CheckpointError,
    TrainingHistory,
    build_model,
    create_checkpoint,
    evaluate_model,
    get_dataloaders,
    load_checkpoint,
    read_checkpoint,
    save_checkpoint,
    setup_optimizer_scheduler,
    train_model,
    train_one_epoch,
)
from model_parts.unet import GrayToColorUNet
from tests.helpers import build_config


def _tensor_dataset(sample_count: int = 4) -> TensorDataset:
    grayscale = torch.linspace(0.0, 1.0, sample_count * 8 * 8).reshape(
        sample_count,
        1,
        8,
        8,
    )
    target = torch.cat((grayscale, 1.0 - grayscale, 0.5 * grayscale), dim=1)
    return TensorDataset(grayscale, target)


def _assert_model_parameters_close(
    expected: GrayToColorUNet,
    actual: GrayToColorUNet,
) -> None:
    for expected_parameter, actual_parameter in zip(
        expected.parameters(),
        actual.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(
            expected_parameter,
            actual_parameter,
            rtol=1e-5,
            atol=1e-6,
        )


def test_unequal_microbatches_match_one_full_batch(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    full_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        accumulation_steps=1,
        batch_size=3,
    )
    accumulated_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        accumulation_steps=2,
        batch_size=2,
    )

    torch.manual_seed(77)
    full_model = GrayToColorUNet(base_features=2)
    accumulated_model = GrayToColorUNet(base_features=2)
    accumulated_model.load_state_dict(full_model.state_dict())
    full_optimizer = torch.optim.SGD(full_model.parameters(), lr=0.01)
    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.01)

    train_one_epoch(
        full_model,
        torch.device("cpu"),
        DataLoader(_tensor_dataset(3), batch_size=3, shuffle=False),
        full_optimizer,
        full_config,
    )
    train_one_epoch(
        accumulated_model,
        torch.device("cpu"),
        DataLoader(_tensor_dataset(3), batch_size=2, shuffle=False),
        accumulated_optimizer,
        accumulated_config,
    )

    _assert_model_parameters_close(full_model, accumulated_model)


def test_final_partial_accumulation_group_matches_reference_updates(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    reference_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        accumulation_steps=1,
        batch_size=4,
    )
    accumulated_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        accumulation_steps=2,
        batch_size=2,
    )

    torch.manual_seed(91)
    reference_model = GrayToColorUNet(base_features=2)
    accumulated_model = GrayToColorUNet(base_features=2)
    accumulated_model.load_state_dict(reference_model.state_dict())
    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.01)
    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.01)

    reference_result = train_one_epoch(
        reference_model,
        torch.device("cpu"),
        DataLoader(_tensor_dataset(5), batch_size=4, shuffle=False),
        reference_optimizer,
        reference_config,
    )
    accumulated_result = train_one_epoch(
        accumulated_model,
        torch.device("cpu"),
        DataLoader(_tensor_dataset(5), batch_size=2, shuffle=False),
        accumulated_optimizer,
        accumulated_config,
    )

    assert reference_result.optimizer_steps == 2
    assert accumulated_result.optimizer_steps == 2
    assert accumulated_result.sample_count == 5
    _assert_model_parameters_close(reference_model, accumulated_model)


def _full_history(epoch_count: int) -> TrainingHistory:
    values = [float(index + 1) for index in range(epoch_count)]
    return TrainingHistory(
        train_losses=values.copy(),
        val_losses=values.copy(),
        train_psnrs=values.copy(),
        val_psnrs=values.copy(),
        train_ssims=values.copy(),
        val_ssims=values.copy(),
    )


def _checkpoint_generator(seed: int = 123) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_checkpoint_roundtrip_restores_optimizer_scheduler_and_epoch(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    config = build_config(
        tmp_path,
        data_root=synthetic_data,
        optimizer_type="adam",
    )
    model = build_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    train_one_epoch(
        model,
        torch.device("cpu"),
        DataLoader(_tensor_dataset(), batch_size=2),
        optimizer,
        config,
    )
    scheduler.step()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        completed_epoch=1,
        global_optimizer_step=2,
        best_metric=0.25,
        best_metric_epoch=1,
        best_val_psnr=6.0,
        epochs_since_improvement=0,
        history=_full_history(1),
        config=config,
        train_loader_generator=_checkpoint_generator(),
    )
    path = tmp_path / "roundtrip.pt"
    save_checkpoint(checkpoint, path)

    restored_model = build_model(config)
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=0.01)
    restored_scheduler = torch.optim.lr_scheduler.StepLR(
        restored_optimizer,
        step_size=1,
        gamma=0.8,
    )
    restored = load_checkpoint(
        restored_model,
        path,
        torch.device("cpu"),
        optimizer=restored_optimizer,
        scheduler=restored_scheduler,
        config=config,
    )

    assert restored["format_version"] == 3
    assert restored["completed_epoch"] == 1
    assert restored["global_optimizer_step"] == 2
    assert restored["best_metric_name"] == PRIMARY_SELECTION_METRIC
    assert restored_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert restored_scheduler.state_dict() == scheduler.state_dict()
    assert restored_optimizer.state_dict()["state"]
    for expected, actual in zip(
        model.parameters(),
        restored_model.parameters(),
        strict=True,
    ):
        torch.testing.assert_close(expected, actual, rtol=0.0, atol=0.0)


def _write_valid_checkpoint(
    tmp_path: Path,
    synthetic_data: Path,
) -> tuple[Path, dict[str, Any]]:
    config = build_config(tmp_path, data_root=synthetic_data)
    model = build_model(config)
    optimizer, scheduler = setup_optimizer_scheduler(model, config)
    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=None,
        completed_epoch=0,
        global_optimizer_step=0,
        best_metric=1.0,
        best_metric_epoch=0,
        best_val_psnr=0.0,
        epochs_since_improvement=0,
        history=TrainingHistory(),
        config=config,
        train_loader_generator=_checkpoint_generator(),
    )
    path = tmp_path / "valid.pt"
    save_checkpoint(checkpoint, path)
    return path, checkpoint


def test_checkpoint_persists_versioned_resume_critical_configuration(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    resume_config = checkpoint["resume_critical_config"]

    assert resume_config["schema_version"] == 2
    assert set(resume_config) == {
        "schema_version",
        "model",
        "output_contract",
        "preprocessing",
        "loss",
        "optimizer",
        "scheduler",
        "training",
        "runtime",
        "metrics",
        "dataset",
    }
    assert resume_config["preprocessing"] == {"resize_policy": "stretch-bilinear-v1"}
    assert set(resume_config["training"]) == {
        "batch_size",
        "accumulation_steps",
        "shuffle",
        "augmentations",
        "img_height",
        "img_width",
        "num_workers",
        "mixed_precision",
        "early_stopping",
        "early_stopping_patience",
        "step_decrease_interval",
    }


def test_legacy_resume_critical_v1_reads_and_allows_only_stretch(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    legacy = dict(checkpoint["resume_critical_config"])
    legacy["schema_version"] = 1
    del legacy["preprocessing"]
    checkpoint["resume_critical_config"] = legacy
    checkpoint["effective_config"].pop("preprocessing", None)
    path = tmp_path / "legacy-v1.pt"
    torch.save(checkpoint, path)

    read_checkpoint(path, torch.device("cpu"))
    stretch_config = build_config(tmp_path, data_root=synthetic_data)
    load_checkpoint(
        build_model(stretch_config),
        path,
        torch.device("cpu"),
        config=stretch_config,
    )
    crop_config = stretch_config.model_copy(deep=True)
    crop_config.preprocessing.resize_policy = "aspect-fill-center-crop-v1"
    with pytest.raises(CheckpointError, match=r"preprocessing\.resize_policy"):
        load_checkpoint(
            build_model(crop_config),
            path,
            torch.device("cpu"),
            config=crop_config,
        )


def test_unsupported_resume_critical_version_is_rejected(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    checkpoint["resume_critical_config"]["schema_version"] = 99
    path = tmp_path / "resume-v99.pt"
    torch.save(checkpoint, path)

    with pytest.raises(
        CheckpointError,
        match="Unsupported resume-critical configuration schema version 99",
    ):
        read_checkpoint(path, torch.device("cpu"))


def _write_checkpoint_for_config(
    tmp_path: Path,
    config: Any,
    *,
    name: str,
    completed_epoch: int = 0,
    with_scaler: bool = False,
) -> tuple[Path, dict[str, Any]]:
    model = build_model(config)
    optimizer, scheduler = setup_optimizer_scheduler(model, config)
    scaler = torch.amp.GradScaler("cpu", enabled=True) if with_scaler else None
    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        completed_epoch=completed_epoch,
        global_optimizer_step=completed_epoch,
        best_metric=1.0,
        best_metric_epoch=completed_epoch,
        best_val_psnr=0.0,
        epochs_since_improvement=0,
        history=_full_history(completed_epoch),
        config=config,
        train_loader_generator=_checkpoint_generator(),
    )
    path = tmp_path / f"{name}.pt"
    save_checkpoint(checkpoint, path)
    return path, checkpoint


def _build_live_runtime(
    config: Any,
    *,
    with_scaler: bool = False,
) -> tuple[
    GrayToColorUNet,
    torch.optim.Optimizer,
    Any,
    torch.amp.GradScaler | None,
    torch.Generator,
]:
    model = build_model(config)
    optimizer, scheduler = setup_optimizer_scheduler(model, config)
    scaler = torch.amp.GradScaler("cpu", enabled=True) if with_scaler else None
    generator = torch.Generator().manual_seed(987)
    return model, optimizer, scheduler, scaler, generator


def _assert_nested_state_equal(expected: Any, actual: Any) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(expected, actual, rtol=0.0, atol=0.0)
        return
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping)
        assert set(expected) == set(actual)
        for key in expected:
            _assert_nested_state_equal(expected[key], actual[key])
        return
    if isinstance(expected, (list, tuple)):
        assert isinstance(actual, type(expected))
        assert len(expected) == len(actual)
        for expected_item, actual_item in zip(expected, actual, strict=True):
            _assert_nested_state_equal(expected_item, actual_item)
        return
    assert actual == expected


def _snapshot_live_runtime(
    model: GrayToColorUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler | None,
    generator: torch.Generator,
) -> dict[str, Any]:
    return {
        "model": deepcopy(model.state_dict()),
        "optimizer": deepcopy(optimizer.state_dict()),
        "scheduler": deepcopy(scheduler.state_dict()),
        "scaler": deepcopy(scaler.state_dict()) if scaler is not None else None,
        "loader_generator": generator.get_state().clone(),
        "torch_rng": torch.get_rng_state().clone(),
        "cuda_rng": (
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def _assert_live_runtime_unchanged(
    expected: dict[str, Any],
    model: GrayToColorUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler | None,
    generator: torch.Generator,
) -> None:
    _assert_nested_state_equal(expected["model"], model.state_dict())
    _assert_nested_state_equal(expected["optimizer"], optimizer.state_dict())
    _assert_nested_state_equal(expected["scheduler"], scheduler.state_dict())
    _assert_nested_state_equal(
        expected["scaler"],
        scaler.state_dict() if scaler is not None else None,
    )
    _assert_nested_state_equal(expected["loader_generator"], generator.get_state())
    _assert_nested_state_equal(expected["torch_rng"], torch.get_rng_state())
    if torch.cuda.is_available():
        _assert_nested_state_equal(expected["cuda_rng"], torch.cuda.get_rng_state_all())


def _assert_rejected_load_is_atomic(
    path: Path,
    active_config: Any,
    *,
    match: str,
    with_scaler: bool = False,
) -> None:
    model, optimizer, scheduler, scaler, generator = _build_live_runtime(
        active_config,
        with_scaler=with_scaler,
    )
    torch.manual_seed(404)
    before = _snapshot_live_runtime(model, optimizer, scheduler, scaler, generator)

    with pytest.raises(CheckpointError, match=match):
        load_checkpoint(
            model,
            path,
            torch.device("cpu"),
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=True,
            train_loader_generator=generator,
            config=active_config,
        )

    _assert_live_runtime_unchanged(
        before,
        model,
        optimizer,
        scheduler,
        scaler,
        generator,
    )


@pytest.mark.parametrize(
    "case",
    [
        "adam-to-sgd",
        "sgd-to-adam",
        "optimizer-params",
        "step-to-plateau",
        "plateau-to-step",
        "scheduler-params",
        "loss-weights",
        "accumulation",
        "batch-size",
        "shuffle",
        "augmentations",
        "image-size",
        "worker-count",
        "mixed-precision",
        "runtime-seed",
        "deterministic-runtime",
        "metric-config",
        "dataset-identifier",
    ],
)
def test_resume_critical_configuration_mismatch_is_atomic(
    tmp_path: Path,
    synthetic_data: Path,
    case: str,
) -> None:
    common: dict[str, Any] = {"data_root": synthetic_data, "epochs": 2}
    if case == "adam-to-sgd":
        checkpoint_config = build_config(tmp_path, optimizer_type="adam", **common)
        active_config = build_config(tmp_path, optimizer_type="sgd", **common)
    elif case == "sgd-to-adam":
        checkpoint_config = build_config(tmp_path, optimizer_type="sgd", **common)
        active_config = build_config(tmp_path, optimizer_type="adam", **common)
    elif case == "optimizer-params":
        checkpoint_config = build_config(tmp_path, **common)
        active_config = build_config(tmp_path, **common)
        active_config.optimizer.params.lr = 0.02
    elif case == "step-to-plateau":
        checkpoint_config = build_config(tmp_path, scheduler_type="StepLR", **common)
        active_config = build_config(tmp_path, scheduler_type="ReduceLROnPlateau", **common)
    elif case == "plateau-to-step":
        checkpoint_config = build_config(
            tmp_path,
            scheduler_type="ReduceLROnPlateau",
            **common,
        )
        active_config = build_config(tmp_path, scheduler_type="StepLR", **common)
    elif case == "scheduler-params":
        checkpoint_config = build_config(tmp_path, **common)
        active_config = build_config(tmp_path, **common)
        active_scheduler_params: Any = active_config.scheduler.params
        active_scheduler_params.gamma = 0.5
    elif case == "loss-weights":
        checkpoint_config = build_config(tmp_path, l1_weight=1.0, **common)
        active_config = build_config(tmp_path, l1_weight=0.5, **common)
    elif case == "accumulation":
        checkpoint_config = build_config(tmp_path, accumulation_steps=1, **common)
        active_config = build_config(tmp_path, accumulation_steps=2, **common)
    elif case == "batch-size":
        checkpoint_config = build_config(tmp_path, batch_size=2, **common)
        active_config = build_config(tmp_path, batch_size=3, **common)
    elif case == "shuffle":
        checkpoint_config = build_config(tmp_path, shuffle=False, **common)
        active_config = build_config(tmp_path, shuffle=True, **common)
    elif case == "augmentations":
        checkpoint_config = build_config(tmp_path, augmentations=[], **common)
        active_config = build_config(
            tmp_path,
            augmentations=["horizontal_flip"],
            **common,
        )
    elif case == "image-size":
        checkpoint_config = build_config(tmp_path, img_width=8, **common)
        active_config = build_config(tmp_path, img_width=16, **common)
    elif case == "worker-count":
        checkpoint_config = build_config(tmp_path, num_workers=0, **common)
        active_config = build_config(tmp_path, num_workers=1, **common)
    elif case == "mixed-precision":
        checkpoint_config = build_config(tmp_path, mixed_precision=False, **common)
        active_config = build_config(tmp_path, mixed_precision=True, **common)
    elif case == "runtime-seed":
        checkpoint_config = build_config(tmp_path, **common)
        active_config = build_config(tmp_path, **common)
        active_config.runtime.seed = 999
    elif case == "deterministic-runtime":
        checkpoint_config = build_config(tmp_path, **common)
        active_config = build_config(tmp_path, **common)
        active_config.runtime.deterministic_algorithms = False
    elif case == "metric-config":
        checkpoint_config = build_config(tmp_path, **common)
        active_config = build_config(tmp_path, **common)
        active_config.metrics.psnr.eps = 1e-8
    else:
        checkpoint_config = build_config(tmp_path, **common)
        active_config = build_config(tmp_path, **common)
        active_config.dataset.identifier = "different-dataset"

    path, _ = _write_checkpoint_for_config(
        tmp_path,
        checkpoint_config,
        name=f"resume-config-{case}",
    )
    _assert_rejected_load_is_atomic(
        path,
        active_config,
        match="resume-critical configuration mismatch",
    )


def test_target_epoch_below_completed_epoch_is_atomic(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    checkpoint_config = build_config(tmp_path, data_root=synthetic_data, epochs=2)
    active_config = build_config(tmp_path, data_root=synthetic_data, epochs=1)
    path, _ = _write_checkpoint_for_config(
        tmp_path,
        checkpoint_config,
        name="completed-epoch-two",
        completed_epoch=2,
    )

    _assert_rejected_load_is_atomic(
        path,
        active_config,
        match="target epoch count",
    )


def test_higher_epoch_and_allowed_runtime_differences_resume(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    checkpoint_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=tmp_path / "checkpoint-artifacts",
        epochs=1,
    )
    active_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=tmp_path / "new-artifacts",
        epochs=3,
    )
    active_config.training.pin_memory = True
    active_config.runtime.preferred_device = "auto"
    active_config.runtime.logging.level = "DEBUG"
    path, _ = _write_checkpoint_for_config(
        tmp_path,
        checkpoint_config,
        name="allowed-differences",
        completed_epoch=1,
    )
    model, optimizer, scheduler, scaler, generator = _build_live_runtime(active_config)

    loaded = load_checkpoint(
        model,
        path,
        torch.device("cpu"),
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        restore_rng=True,
        train_loader_generator=generator,
        config=active_config,
    )

    assert loaded["completed_epoch"] == 1
    assert active_config.training.epochs == 3


@pytest.mark.parametrize(
    "case",
    ["optimizer", "scheduler", "cpu-rng", "loader-rng"],
)
def test_malformed_resume_state_is_rejected_atomically(
    tmp_path: Path,
    synthetic_data: Path,
    case: str,
) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    _, checkpoint = _write_checkpoint_for_config(
        tmp_path,
        config,
        name=f"malformed-source-{case}",
    )
    if case == "optimizer":
        checkpoint["optimizer_state"]["param_groups"] = []
    elif case == "scheduler":
        checkpoint["scheduler_state"].pop("last_epoch")
    elif case == "cpu-rng":
        checkpoint["torch_rng_state"] = torch.zeros(2, dtype=torch.uint8)
    else:
        checkpoint["train_loader_generator_state"] = torch.zeros(2, dtype=torch.uint8)
    path = tmp_path / f"malformed-{case}.pt"
    torch.save(checkpoint, path)

    _assert_rejected_load_is_atomic(path, config, match="Checkpoint")


def test_malformed_amp_scaler_state_is_rejected_atomically(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    config = build_config(
        tmp_path,
        data_root=synthetic_data,
        mixed_precision=True,
    )
    _, checkpoint = _write_checkpoint_for_config(
        tmp_path,
        config,
        name="amp-source",
        with_scaler=True,
    )
    checkpoint["amp_scaler_state"] = {}
    path = tmp_path / "malformed-amp.pt"
    torch.save(checkpoint, path)

    _assert_rejected_load_is_atomic(
        path,
        config,
        match="AMP scaler|atomic preflight",
        with_scaler=True,
    )


def test_unexpected_live_restore_failure_rolls_back_all_state(
    tmp_path: Path,
    synthetic_data: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    path, _ = _write_checkpoint_for_config(tmp_path, config, name="rollback")
    model, optimizer, scheduler, scaler, generator = _build_live_runtime(config)
    torch.manual_seed(505)
    before = _snapshot_live_runtime(model, optimizer, scheduler, scaler, generator)
    optimizer_type = type(optimizer)
    original_load_state_dict = optimizer_type.load_state_dict
    calls = 0

    def fail_only_on_live_application(self: Any, state: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected live optimizer restore failure")
        return original_load_state_dict(self, state)

    monkeypatch.setattr(optimizer_type, "load_state_dict", fail_only_on_live_application)

    with pytest.raises(CheckpointError, match="rolled back"):
        load_checkpoint(
            model,
            path,
            torch.device("cpu"),
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=True,
            train_loader_generator=generator,
            config=config,
        )

    assert calls >= 3
    _assert_live_runtime_unchanged(
        before,
        model,
        optimizer,
        scheduler,
        scaler,
        generator,
    )


@pytest.mark.parametrize(
    "missing_key",
    [
        pytest.param("history", id="training-history"),
        pytest.param("epochs_since_improvement", id="early-stopping-state"),
        pytest.param("resume_critical_config", id="resume-critical-config"),
        pytest.param("torch_rng_state", id="global-rng-state"),
        pytest.param("train_loader_generator_state", id="loader-generator-state"),
    ],
)
def test_missing_resume_state_is_rejected(
    tmp_path: Path,
    synthetic_data: Path,
    missing_key: str,
) -> None:
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    checkpoint.pop(missing_key)
    path = tmp_path / f"missing_{missing_key}.pt"
    torch.save(checkpoint, path)

    with pytest.raises(CheckpointError, match="missing keys"):
        read_checkpoint(path, torch.device("cpu"))


def test_invalid_loader_generator_state_type_is_rejected(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    checkpoint["train_loader_generator_state"] = ("not", "a", "tensor")
    path = tmp_path / "invalid_generator.pt"
    torch.save(checkpoint, path)

    with pytest.raises(CheckpointError, match="train_loader_generator_state"):
        read_checkpoint(path, torch.device("cpu"))


def test_resume_rejects_loader_without_restorable_generator(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    path, _ = _write_valid_checkpoint(tmp_path, synthetic_data)
    model = build_model(config)
    before = {name: value.clone() for name, value in model.state_dict().items()}

    with pytest.raises(CheckpointError, match=r"DataLoader.*torch.Generator"):
        load_checkpoint(
            model,
            path,
            torch.device("cpu"),
            restore_rng=True,
            config=config,
        )

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0.0, atol=0.0)


def test_incompatible_model_configuration_is_rejected_before_mutation(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    checkpoint["effective_config"]["model"]["base_features"] = 4
    checkpoint["resume_critical_config"]["model"]["base_features"] = 4
    path = tmp_path / "incompatible_model_config.pt"
    torch.save(checkpoint, path)
    model = build_model(config)
    before = {name: value.clone() for name, value in model.state_dict().items()}

    with pytest.raises(CheckpointError, match="resume-critical configuration"):
        load_checkpoint(model, path, torch.device("cpu"), config=config)

    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0.0, atol=0.0)


def test_unsupported_checkpoint_format_is_rejected(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    _, checkpoint = _write_valid_checkpoint(tmp_path, synthetic_data)
    checkpoint["format_version"] = 2
    path = tmp_path / "format_v2.pt"
    torch.save(checkpoint, path)

    with pytest.raises(CheckpointError, match="Unsupported checkpoint format version"):
        read_checkpoint(path, torch.device("cpu"))


def test_model_only_checkpoint_is_rejected(tmp_path: Path, synthetic_data: Path) -> None:
    config = build_config(tmp_path, data_root=synthetic_data)
    path = tmp_path / "model_only.pt"
    torch.save(build_model(config).state_dict(), path)

    with pytest.raises(CheckpointError, match="complete resumable"):
        read_checkpoint(path, torch.device("cpu"))


class _OrderRecordingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, sample_count: int) -> None:
        self.tensors = _tensor_dataset(sample_count)
        self.order: list[int] = []

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        self.order.append(index)
        grayscale, target = self.tensors[index]
        return grayscale, target


def _recording_loaders(
    *,
    sample_count: int,
    batch_size: int,
    seed: int,
) -> tuple[
    tuple[DataLoader, DataLoader, DataLoader],
    _OrderRecordingDataset,
]:
    train_dataset = _OrderRecordingDataset(sample_count)
    evaluation_dataset = _tensor_dataset(2)
    generator = torch.Generator().manual_seed(seed)
    return (
        (
            DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
                num_workers=0,
            ),
            DataLoader(evaluation_dataset, batch_size=2, shuffle=False),
            DataLoader(evaluation_dataset, batch_size=2, shuffle=False),
        ),
        train_dataset,
    )


def _assert_checkpoint_training_state_equal(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> None:
    assert actual["completed_epoch"] == expected["completed_epoch"]
    assert actual["global_optimizer_step"] == expected["global_optimizer_step"]
    assert actual["history"] == expected["history"]
    assert actual["optimizer_state"]["param_groups"] == expected["optimizer_state"]["param_groups"]
    assert actual["scheduler_state"] == expected["scheduler_state"]
    assert actual["best_metric"] == expected["best_metric"]
    assert actual["best_metric_epoch"] == expected["best_metric_epoch"]
    assert actual["best_val_psnr"] == expected["best_val_psnr"]
    assert actual["epochs_since_improvement"] == expected["epochs_since_improvement"]
    torch.testing.assert_close(
        expected["train_loader_generator_state"],
        actual["train_loader_generator_state"],
        rtol=0.0,
        atol=0.0,
    )
    for name, expected_tensor in expected["model_state"].items():
        torch.testing.assert_close(
            expected_tensor,
            actual["model_state"][name],
            rtol=1e-6,
            atol=1e-7,
        )
    for parameter_id, expected_state in expected["optimizer_state"]["state"].items():
        actual_state = actual["optimizer_state"]["state"][parameter_id]
        for state_name, expected_value in expected_state.items():
            actual_value = actual_state[state_name]
            if isinstance(expected_value, torch.Tensor):
                torch.testing.assert_close(
                    expected_value,
                    actual_value,
                    rtol=1e-6,
                    atol=1e-7,
                )
            else:
                assert actual_value == expected_value


def test_shuffled_fresh_loader_resume_continues_next_epoch_order(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    device = torch.device("cpu")
    sample_count = 7
    batch_size = 2
    full_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=tmp_path / "full-shuffle",
        epochs=2,
        batch_size=batch_size,
        shuffle=True,
        optimizer_type="adam",
    )
    interrupted_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=tmp_path / "resumed-shuffle",
        epochs=1,
        batch_size=batch_size,
        shuffle=True,
        optimizer_type="adam",
    )
    resumed_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=tmp_path / "resumed-shuffle",
        epochs=2,
        batch_size=batch_size,
        shuffle=True,
        optimizer_type="adam",
    )

    full_loaders, full_dataset = _recording_loaders(
        sample_count=sample_count,
        batch_size=batch_size,
        seed=123,
    )
    torch.manual_seed(321)
    full_summary = train_model(
        full_config,
        device,
        dataloaders=full_loaders,
        resume=False,
        plot=False,
    )
    full_first_order = full_dataset.order[:sample_count]
    full_second_order = full_dataset.order[sample_count:]

    interrupted_loaders, interrupted_dataset = _recording_loaders(
        sample_count=sample_count,
        batch_size=batch_size,
        seed=123,
    )
    torch.manual_seed(321)
    train_model(
        interrupted_config,
        device,
        dataloaders=interrupted_loaders,
        resume=False,
        plot=False,
    )

    resumed_loaders, resumed_dataset = _recording_loaders(
        sample_count=sample_count,
        batch_size=batch_size,
        seed=123,
    )
    resumed_summary = train_model(
        resumed_config,
        device,
        dataloaders=resumed_loaders,
        resume=True,
        plot=False,
    )

    assert interrupted_dataset.order == full_first_order
    assert resumed_dataset.order == full_second_order
    assert resumed_dataset.order != full_first_order
    assert len(full_first_order) == len(full_second_order) == sample_count
    assert full_summary.global_optimizer_step == resumed_summary.global_optimizer_step
    assert full_summary.history == resumed_summary.history

    full_last = read_checkpoint(full_summary.last_checkpoint, device)
    resumed_last = read_checkpoint(resumed_summary.last_checkpoint, device)
    _assert_checkpoint_training_state_equal(full_last, resumed_last)
    full_best = read_checkpoint(full_summary.best_checkpoint, device)
    resumed_best = read_checkpoint(resumed_summary.best_checkpoint, device)
    _assert_checkpoint_training_state_equal(full_best, resumed_best)


def test_interrupted_resume_matches_uninterrupted_and_exports_png(
    tmp_path: Path,
    synthetic_data: Path,
) -> None:
    device = torch.device("cpu")
    full_directory = tmp_path / "full"
    resumed_directory = tmp_path / "resumed"
    full_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=full_directory,
        epochs=2,
    )
    interrupted_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=resumed_directory,
        epochs=1,
    )
    resumed_config = build_config(
        tmp_path,
        data_root=synthetic_data,
        model_directory=resumed_directory,
        epochs=2,
    )

    torch.manual_seed(321)
    full_summary = train_model(
        full_config,
        device,
        dataloaders=get_dataloaders(full_config),
        resume=False,
        plot=False,
    )

    torch.manual_seed(321)
    first_summary = train_model(
        interrupted_config,
        device,
        dataloaders=get_dataloaders(interrupted_config),
        resume=False,
        plot=False,
    )
    assert first_summary.epochs_completed == 1

    resumed_summary = train_model(
        resumed_config,
        device,
        dataloaders=get_dataloaders(resumed_config),
        resume=True,
        plot=False,
    )
    assert resumed_summary.epochs_completed == 2
    assert resumed_summary.global_optimizer_step == full_summary.global_optimizer_step

    full_checkpoint = read_checkpoint(full_summary.last_checkpoint, device)
    resumed_checkpoint = read_checkpoint(resumed_summary.last_checkpoint, device)
    assert resumed_checkpoint["completed_epoch"] == 2
    assert resumed_checkpoint["scheduler_state"] == full_checkpoint["scheduler_state"]
    assert resumed_checkpoint["history"] == full_checkpoint["history"]
    for name, expected in full_checkpoint["model_state"].items():
        torch.testing.assert_close(
            expected,
            resumed_checkpoint["model_state"][name],
            rtol=1e-6,
            atol=1e-7,
        )

    evaluation = evaluate_model(
        resumed_config,
        device,
        dataloaders=get_dataloaders(resumed_config),
        checkpoint=resumed_summary.best_checkpoint,
    )
    assert evaluation.sample_count == 2
    assert evaluation.loss >= 0.0

    source = sorted((synthetic_data / "test").glob("*_after.png"))[0]
    output_directory = tmp_path / "inference"
    inference = run_inference(
        checkpoint_path=resumed_summary.best_checkpoint,
        input_path=source,
        output_directory=output_directory,
        device=device,
    )
    assert inference.processed == 1
    exported = Path(inference.outputs[0])
    with Image.open(exported) as image:
        assert image.mode == "RGB"
        assert image.format == "PNG"
        assert image.size == (8, 8)
