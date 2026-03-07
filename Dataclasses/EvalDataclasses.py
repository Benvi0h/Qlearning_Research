from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
from enum import Enum

from collections.abc import Sequence

from .DnnDataclassRegistry import DNNDataclassRegistry

class ModelEnums(Enum):
    EVAL_RESULTS = "EvalResults" 
    EVAL_CONFIG = "EvaluationConfig"

@DNNDataclassRegistry.register(name = ModelEnums.EVAL_RESULTS)
@dataclass(frozen=True, slots=True)
class EvalResults:
    avg_loss: float
    std_loss: float
    max_loss: float
    min_loss: float
    avg_acc: float
    std_acc: float
    max_acc: float
    min_acc: float

    @classmethod
    def from_metrics(
        cls,
        loss_values: Sequence[float],
        acc_values: Sequence[float],
    ) -> "EvalResults":
        """
        Create EvalResults from raw metric lists.
        """

        if not loss_values:
            raise ValueError("loss_values cannot be empty")

        if not acc_values:
            raise ValueError("acc_values cannot be empty")

        loss_array = np.asarray(loss_values, dtype=np.float64)
        acc_array = np.asarray(acc_values, dtype=np.float64)

        return cls(
            avg_loss=float(np.mean(loss_array)),
            std_loss=float(np.std(loss_array)),
            max_loss=float(np.max(loss_array)),
            min_loss=float(np.min(loss_array)),
            avg_acc=float(np.mean(acc_array)),
            std_acc=float(np.std(acc_array)),
            max_acc=float(np.max(acc_array)),
            min_acc=float(np.min(acc_array)),
        )
               

@DNNDataclassRegistry.register(name = ModelEnums.EVAL_CONFIG)
@dataclass(slots=True)
class EvaluationConfig:
    batch_size: int = 32
    n_episodes: int = 1000
    wil_p_value: float = 0.5
    sim_measure: str = "ttest"
    verbose: int = 1
    seed: int | None = None
 
    def validate(self, X_test: NDArray[np.float64 | np.int64], y_test: NDArray[np.float64 | np.int64] ) -> None:
        """Validate evaluation parameters and dataset consistency."""

        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        if self.n_episodes <= 0:
            raise ValueError("n_episodes must be > 0")

        if len(X_test) != len(y_test):
            raise ValueError("X_test and y_test must have the same length")

        if len(X_test) < self.batch_size:
            raise ValueError("batch_size cannot exceed dataset size")

    def set_seed(self) -> None:
        """Set reproducibility seed if provided."""
        if self.seed is not None:
            np.random.seed(self.seed)
