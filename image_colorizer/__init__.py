"""Public package surface for the Image Colorizer toolkit."""

from .configuration import AppConfig, ConfigError, RuntimeConfig, load_app_config
from .runtime import initialize_runtime
from .training import (
    EvaluationResult,
    TrainingHistory,
    TrainingSummary,
    evaluate_model,
    train_model,
)

__all__ = [
    "AppConfig",
    "ConfigError",
    "EvaluationResult",
    "RuntimeConfig",
    "TrainingHistory",
    "TrainingSummary",
    "evaluate_model",
    "initialize_runtime",
    "load_app_config",
    "train_model",
]
